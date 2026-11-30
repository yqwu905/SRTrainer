"""Unified list-of-dicts JSON manifest parsing and training source validation."""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import logging
import math
import numbers
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from omegaconf import ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from config.schema import DataSourceConfig, TextPatchConfig
from config.validation import load_structured_config, validate_text_patch_config
from utils.text_geometry import canonical_quad_list

__all__ = [
    "TrainSample",
    "ValSample",
    "SourceStats",
    "is_valid_rel_path",
    "load_train_manifest",
    "load_val_manifest",
    "validate_sources_config",
]

_REQUIRED_SOURCE_KEYS: tuple[str, ...] = ("name", "root_dir", "json_path", "ratio")
_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class TrainSample:
    """Single training sample parsed from a unified list-of-dicts JSON manifest."""

    gt_path: Path
    lq_path: Path | None
    need_degradation: bool
    source_name: str = ""
    text_lines: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True)
class ValSample:
    """Single validation sample parsed from a unified list-of-dicts JSON manifest."""

    lq_path: Path
    gt_path: Path | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class SourceStats:
    """Per-source auto-detection statistics for a training manifest."""

    name: str
    total: int
    gt_only: int
    paired: int
    ratio: float = 1.0

    def format_summary(self) -> str:
        """Format the Rank-0 per-source auto-detection summary line."""
        return (
            f"[Data] {self.name}: {self.total} samples "
            f"(gt_only: {self.gt_only}, paired: {self.paired})"
        )


def is_valid_rel_path(val: Any) -> bool:
    """Return True iff ``val`` is a non-empty, non-whitespace string."""
    return isinstance(val, str) and len(val.strip()) > 0


def _normalize_omegaconf(obj: Any, context: str) -> Any:
    """Convert OmegaConf containers to plain Python objects, rejecting unresolved missing values."""
    if OmegaConf.is_config(obj):
        try:
            return OmegaConf.to_container(obj, resolve=True, throw_on_missing=True)
        except OmegaConfBaseException as exc:
            raise ValueError(f"Invalid OmegaConf configuration for {context}: {exc}") from exc
    return obj


def _validate_path_arg(val: Any, name: str) -> Path:
    """Validate a path argument accepting ``Path`` or non-empty, non-whitespace ``str``."""
    if isinstance(val, Path):
        return val
    if is_valid_rel_path(val):
        return Path(val)
    raise ValueError(f"{name} must be a Path or non-empty string, got {val!r}.")


@contextlib.contextmanager
def _gc_disabled() -> Iterator[None]:
    """Temporarily suspend cyclic GC while constructing large acyclic manifest structures."""
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _format_context(context: Any) -> str:
    if type(context) is str:
        return context
    if type(context) is tuple:
        return "".join(_format_context(part) for part in context)
    return str(context)


def _load_json_list(json_path: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    """Read and validate a non-empty list-of-dicts JSON manifest."""
    path = _validate_path_arg(json_path, "json_path")
    if not path.is_file():
        raise FileNotFoundError(f"Manifest JSON file not found: {path}")

    with _gc_disabled():
        try:
            raw_text = path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
            del raw_text
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse JSON manifest {path}: {exc}") from exc

        if type(raw) is not list:
            raise ValueError(
                f"Manifest {path} must be a JSON list of dicts, got {type(raw).__name__}."
            )
        if len(raw) == 0:
            raise ValueError(f"Manifest {path} must not be empty.")

        for idx, entry in enumerate(raw):
            if type(entry) is not dict:
                raise ValueError(
                    f"Manifest {path}[{idx}] must be a JSON object (dict), got {type(entry).__name__}."
                )

    return path, raw


def _parse_glyph_entry(raw: Any, context: Any) -> dict[str, Any]:
    if type(raw) is not dict and not isinstance(raw, Mapping):
        raise ValueError(
            f"{_format_context(context)}: glyph entry must be a dict, got {type(raw).__name__}."
        )
    ch = raw.get("char")
    if (type(ch) is not str and not isinstance(ch, str)) or len(ch) != 1 or ch.isspace():
        raise ValueError(
            f"{_format_context(context)}: each glyph needs a single non-whitespace 'char', got {ch!r}."
        )
    has_quad = "quad" in raw
    has_bbox = "bbox" in raw
    if has_quad == has_bbox:
        raise ValueError(
            f"{_format_context(context)}: glyph {ch!r} needs exactly one of 'quad' or 'bbox'."
        )
    geom = raw["quad"] if has_quad else raw["bbox"]
    try:
        pts = canonical_quad_list(geom)
    except ValueError:
        try:
            canonical_quad_list(geom, name=f"{_format_context(context)} glyph {ch!r}")
        except ValueError as formatted_exc:
            raise formatted_exc from formatted_exc.__cause__
    return {"char": ch, "quad": pts}


def _normalize_glyph_entry(raw: Any, context: str) -> dict[str, Any]:
    return _parse_glyph_entry(raw, context)


def _parse_text_lines(
    raw: Any,
    context: Any,
    *,
    image_alignment_valid: bool = True,
) -> tuple[dict[str, Any], ...]:
    if type(image_alignment_valid) is not bool:
        raise ValueError(
            f"{_format_context(context)}.alignment_valid must be a bool, "
            f"got {type(image_alignment_valid).__name__}."
        )
    if type(raw) is not list and not isinstance(raw, list):
        raise ValueError(
            f"{_format_context(context)}: text_lines must be a list, got {type(raw).__name__}."
        )
    normalized: list[dict[str, Any]] = []
    for idx, line in enumerate(raw):
        if type(line) is not dict and not isinstance(line, Mapping):
            raise ValueError(
                f"{_format_context(context)}[{idx}]: line entry must be a dict, "
                f"got {type(line).__name__}."
            )
        valid = line.get("valid", True)
        if type(valid) is not bool:
            raise ValueError(f"{_format_context(context)}[{idx}].valid must be a bool.")
        line_aligned = line.get("alignment_valid", True)
        if type(line_aligned) is not bool:
            raise ValueError(f"{_format_context(context)}[{idx}].alignment_valid must be a bool.")
        aligned = image_alignment_valid and line_aligned

        difficult = line.get("difficult", False)
        if type(difficult) is not bool:
            raise ValueError(f"{_format_context(context)}[{idx}].difficult must be a bool.")
        if difficult:
            valid = False
        ignore = line.get("ignore", False)
        if type(ignore) is not bool:
            raise ValueError(f"{_format_context(context)}[{idx}].ignore must be a bool.")
        if ignore:
            valid = False

        if "transcript" in line:
            transcript = line["transcript"]
        elif "transcription" in line:
            transcript = line["transcription"]
        elif "text" in line:
            transcript = line["text"]
        else:
            transcript = ""
        if transcript == "###" or transcript == "*":
            valid = False

        raw_glyphs = line.get("glyphs")
        if raw_glyphs is None:
            glyphs: list[dict[str, Any]] = []
        else:
            if type(raw_glyphs) is not list and not isinstance(raw_glyphs, list):
                raise ValueError(f"{_format_context(context)}[{idx}].glyphs must be a list.")
            glyphs = [
                _parse_glyph_entry(g, (context, "[", idx, "].glyphs[", g_idx, "]"))
                for g_idx, g in enumerate(raw_glyphs)
            ]

        entry: dict[str, Any] = {
            "valid": valid,
            "alignment_valid": aligned,
            "glyphs": glyphs,
        }
        if "quad" in line:
            geom_val = line["quad"]
            has_geom = True
        elif "points" in line:
            geom_val = line["points"]
            has_geom = True
        elif "bbox" in line:
            geom_val = line["bbox"]
            has_geom = True
        elif "box" in line:
            geom_val = line["box"]
            has_geom = True
        else:
            has_geom = False

        if has_geom:
            try:
                entry["quad"] = canonical_quad_list(geom_val)
            except ValueError:
                try:
                    canonical_quad_list(geom_val, name=f"{_format_context(context)}[{idx}]")
                except ValueError as formatted_exc:
                    raise formatted_exc from formatted_exc.__cause__
            if transcript and (type(transcript) is str or isinstance(transcript, str)):
                entry["transcript"] = transcript
        normalized.append(entry)
    return tuple(normalized)


def _normalize_text_lines(
    raw: Any,
    context: str,
    *,
    image_alignment_valid: bool = True,
) -> tuple[dict[str, Any], ...]:
    return _parse_text_lines(raw, context, image_alignment_valid=image_alignment_valid)


def _parse_flat_glyphs(raw: Any, context: Any) -> tuple[dict[str, Any], ...]:
    if type(raw) is not list and not isinstance(raw, list):
        raise ValueError(
            f"{_format_context(context)}: glyphs must be a list, got {type(raw).__name__}."
        )
    glyphs = [
        _parse_glyph_entry(g, (context, "[", g_idx, "]")) for g_idx, g in enumerate(raw)
    ]
    return ({"valid": True, "alignment_valid": True, "glyphs": glyphs},)


def _normalize_flat_glyphs(raw: Any, context: str) -> tuple[dict[str, Any], ...]:
    return _parse_flat_glyphs(raw, context)


def _normalize_glyph_key(raw_key: str) -> str:
    """Normalize an image path/key using pure string operations.

    Converts backslashes to ``/``, collapses redundant separators and ``.`` segments,
    and preserves case, meaningful spaces, and ``..`` segments without touching the filesystem.
    """
    replaced = raw_key.replace("\\", "/")
    is_abs = replaced.startswith("/")
    parts = [part for part in replaced.split("/") if part not in ("", ".")]
    if is_abs:
        return "/" + "/".join(parts)
    if not parts:
        return "."
    return "/".join(parts)


def _glyph_key_aliases(norm_key: str) -> tuple[str, str]:
    """Return ``(basename, stem)`` aliases from an already-normalized glyph key."""
    basename = PurePosixPath(norm_key).name
    if not basename:
        return "", ""
    base_path = PurePosixPath(basename)
    stem = base_path.stem if base_path.suffix.lower() in _IMAGE_SUFFIXES else basename
    return basename, stem


@dataclass(frozen=True)
class _ExternalGlyphsIndex:
    """Structured external glyph index separating exact full keys from basename/stem aliases."""

    source_path: Path
    exact: dict[str, tuple[dict[str, Any], ...]]
    by_basename: dict[str, set[str]]
    by_stem: dict[str, set[str]]


def _load_external_glyphs_map(glyphs_json: str | Path) -> _ExternalGlyphsIndex:
    path = _validate_path_arg(glyphs_json, "glyphs_json")
    if not path.is_file():
        raise FileNotFoundError(f"Glyph annotations JSON file not found: {path}")
    with _gc_disabled():
        try:
            raw_text = path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
            del raw_text
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse glyphs JSON {path}: {exc}") from exc
        if type(raw) is not dict:
            raise ValueError(
                f"Glyph annotations JSON {path} must map image names/stems to line lists, "
                f"got {type(raw).__name__}."
            )
        exact: dict[str, tuple[dict[str, Any], ...]] = {}
        raw_keys_by_norm: dict[str, str] = {}
        by_basename: dict[str, set[str]] = {}
        by_stem: dict[str, set[str]] = {}
        for raw_name, records in raw.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(f"{path}: image keys must be non-empty strings.")
            norm_key = _normalize_glyph_key(raw_name)
            if norm_key in exact:
                prev_raw = raw_keys_by_norm[norm_key]
                raise ValueError(
                    f"Duplicate normalized glyph key {norm_key!r} in {path}: "
                    f"raw keys {sorted((prev_raw, raw_name))!r} collide after path normalization."
                )
            if type(records) is dict or isinstance(records, Mapping):
                image_aligned = records.get("alignment_valid", True)
                if type(image_aligned) is not bool:
                    raise ValueError(
                        f"{path}:{raw_name}.alignment_valid must be a bool, "
                        f"got {type(image_aligned).__name__}."
                    )
                line_list = records.get("lines")
            else:
                image_aligned = True
                line_list = records
            parsed = _parse_text_lines(
                line_list,
                (path, ":", raw_name),
                image_alignment_valid=image_aligned,
            )
            exact[norm_key] = parsed
            raw_keys_by_norm[norm_key] = raw_name
            basename, stem = _glyph_key_aliases(norm_key)
            if basename:
                by_basename.setdefault(basename, set()).add(norm_key)
            if stem:
                by_stem.setdefault(stem, set()).add(norm_key)
        del raw
    return _ExternalGlyphsIndex(
        source_path=path,
        exact=exact,
        by_basename=by_basename,
        by_stem=by_stem,
    )


def _lookup_external_glyphs(
    index: _ExternalGlyphsIndex,
    raw_gt: str,
    *,
    manifest_path: Path,
    sample_idx: int,
    source_name: str,
) -> tuple[dict[str, Any], ...]:
    norm_gt = _normalize_glyph_key(raw_gt)
    if norm_gt in index.exact:
        return index.exact[norm_gt]

    gt_basename, gt_stem = _glyph_key_aliases(norm_gt)
    if gt_basename and gt_basename in index.by_basename:
        matches = index.by_basename[gt_basename]
        if len(matches) == 1:
            return index.exact[next(iter(matches))]
        candidates = sorted(matches)
        raise ValueError(
            f"Ambiguous external glyph annotation match in {index.source_path} for "
            f"Train manifest {manifest_path}[{sample_idx}] (source={source_name!r}, "
            f"gt={raw_gt!r}) at basename level {gt_basename!r}: candidates={candidates!r}."
        )

    if gt_stem and gt_stem in index.by_stem:
        matches = index.by_stem[gt_stem]
        if len(matches) == 1:
            return index.exact[next(iter(matches))]
        candidates = sorted(matches)
        raise ValueError(
            f"Ambiguous external glyph annotation match in {index.source_path} for "
            f"Train manifest {manifest_path}[{sample_idx}] (source={source_name!r}, "
            f"gt={raw_gt!r}) at stem level {gt_stem!r}: candidates={candidates!r}."
        )

    return ()


def load_train_manifest(
    json_path: str | Path,
    root_dir: str | Path,
    source_name: str = "",
    glyphs_json: str | Path | None = None,
) -> tuple[list[TrainSample], SourceStats]:
    """Parse a unified training JSON manifest with per-sample ``gt_only`` vs ``paired`` detection."""
    with _gc_disabled():
        path, entries = _load_json_list(json_path)
        root = _validate_path_arg(root_dir, "root_dir")

        if not isinstance(source_name, str):
            raise ValueError(f"source_name must be a string, got {type(source_name).__name__}.")
        resolved_name = source_name.strip() if source_name.strip() else path.stem

        external_glyphs = (
            _load_external_glyphs_map(glyphs_json) if glyphs_json is not None else None
        )

        samples: list[TrainSample] = []
        gt_only_count = 0
        paired_count = 0

        for idx, entry in enumerate(entries):
            raw_gt = entry.get("gt")
            if not is_valid_rel_path(raw_gt):
                raise ValueError(
                    f"Train manifest {path}[{idx}] (source={resolved_name!r}) is missing a valid "
                    f"non-empty 'gt' path, got {raw_gt!r}."
                )
            gt_path = root / raw_gt

            raw_lq = entry.get("lq")
            if raw_lq is None:
                lq_path: Path | None = None
                need_degradation = True
            elif type(raw_lq) is str or isinstance(raw_lq, str):
                if raw_lq.strip():
                    lq_path = root / raw_lq
                    need_degradation = False
                else:
                    lq_path = None
                    need_degradation = True
            else:
                raise ValueError(
                    f"Train manifest {path}[{idx}] (source={resolved_name!r}) has invalid 'lq' field: "
                    f"expected string or null, got {type(raw_lq).__name__}."
                )

            if need_degradation:
                gt_only_count += 1
            else:
                paired_count += 1

            sample_lines: tuple[dict[str, Any], ...] | None = None
            raw_text_lines = entry.get("text_lines")
            if raw_text_lines is not None:
                sample_lines = _parse_text_lines(
                    raw_text_lines,
                    ("Train manifest ", path, "[", idx, "].text_lines"),
                    image_alignment_valid=True,
                )
            elif (raw_glyphs := entry.get("glyphs")) is not None:
                sample_lines = _parse_flat_glyphs(
                    raw_glyphs,
                    ("Train manifest ", path, "[", idx, "].glyphs"),
                )
            elif external_glyphs is not None:
                sample_lines = _lookup_external_glyphs(
                    external_glyphs,
                    raw_gt,
                    manifest_path=path,
                    sample_idx=idx,
                    source_name=resolved_name,
                )

            samples.append(
                TrainSample(
                    gt_path=gt_path,
                    lq_path=lq_path,
                    need_degradation=need_degradation,
                    source_name=resolved_name,
                    text_lines=sample_lines,
                )
            )
        del entries

    stats = SourceStats(
        name=resolved_name,
        total=len(samples),
        gt_only=gt_only_count,
        paired=paired_count,
    )
    return samples, stats


def validate_sources_config(
    sources: Sequence[DataSourceConfig | Mapping[str, Any]] | ListConfig,
    has_degradation: bool,
    is_main_process: bool = True,
    logger: logging.Logger | None = None,
) -> tuple[list[list[TrainSample]], list[SourceStats]]:
    """Validate training ``data.sources``, parse all manifests, log Rank-0 stats, and fail-fast."""
    samples, stats, _, _ = _validate_sources_with_configs(
        sources, has_degradation, is_main_process, logger
    )
    return samples, stats


def _stringify_source_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, TextPatchConfig):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {key: _stringify_source_paths(val) for key, val in value.items()}
    return value


def _validate_sources_with_configs(
    sources: Sequence[DataSourceConfig | Mapping[str, Any]] | ListConfig,
    has_degradation: bool,
    is_main_process: bool,
    logger: logging.Logger | None,
) -> tuple[list[list[TrainSample]], list[SourceStats], list[DataSourceConfig], list[list[Any] | None]]:
    if not isinstance(has_degradation, bool):
        raise TypeError(
            f"has_degradation must be a bool, got {type(has_degradation).__name__}."
        )
    normalized_sources = _normalize_omegaconf(sources, "data.sources")
    if isinstance(normalized_sources, (str, bytes, Mapping)) or not isinstance(
        normalized_sources, Sequence
    ):
        raise ValueError(
            f"data.sources must be a non-empty sequence of source entries, "
            f"got {type(normalized_sources).__name__}."
        )
    if len(normalized_sources) == 0:
        raise ValueError("data.sources must be a non-empty list.")

    configs: list[DataSourceConfig] = []
    ratios: list[float] = []

    for idx, raw_src in enumerate(normalized_sources):
        if isinstance(raw_src, DataSourceConfig):
            src_cfg = load_structured_config(
                DataSourceConfig,
                _stringify_source_paths(asdict(raw_src)),
                context=f"data.sources[{idx}]",
            )
        else:
            src_map = _normalize_omegaconf(raw_src, f"data.sources[{idx}]")
            if not isinstance(src_map, Mapping):
                raise ValueError(
                    f"data.sources[{idx}] must be a DataSourceConfig or mapping, "
                    f"got {type(src_map).__name__}."
                )
            if "mode" in src_map:
                raise ValueError(
                    f"Legacy 'mode' key is not allowed in data.sources[{idx}] "
                    f"(name={src_map.get('name')!r}). Remove 'mode'; gt_only vs paired is "
                    "auto-detected per sample from JSON."
                )
            missing = [k for k in _REQUIRED_SOURCE_KEYS if k not in src_map]
            if missing:
                raise ValueError(
                    f"data.sources[{idx}] is missing required key(s): {', '.join(missing)}."
                )
            raw_ratio_pre = src_map["ratio"]
            if isinstance(raw_ratio_pre, bool) or not isinstance(raw_ratio_pre, numbers.Real):
                raise ValueError(
                    f"data.sources[{idx}]['ratio'] must be a finite real number >= 0, "
                    f"got {raw_ratio_pre!r}."
                )
            src_cfg = load_structured_config(
                DataSourceConfig, _stringify_source_paths(src_map), context=f"data.sources[{idx}]"
            )

        validate_text_patch_config(src_cfg.text_patch, field_prefix=f"data.sources[{idx}].text_patch")
        if not is_valid_rel_path(src_cfg.name):
            raise ValueError(
                f"data.sources[{idx}]['name'] must be a non-empty string, got {src_cfg.name!r}."
            )
        _validate_path_arg(src_cfg.root_dir, f"data.sources[{idx}]['root_dir']")
        _validate_path_arg(src_cfg.json_path, f"data.sources[{idx}]['json_path']")
        if src_cfg.glyphs_json is not None:
            _validate_path_arg(src_cfg.glyphs_json, f"data.sources[{idx}]['glyphs_json']")
        ratio_f = float(src_cfg.ratio)
        if not math.isfinite(ratio_f) or ratio_f < 0.0:
            raise ValueError(
                f"data.sources[{idx}]['ratio'] must be finite and >= 0, got {src_cfg.ratio!r}."
            )

        configs.append(src_cfg)
        ratios.append(ratio_f)

    if max(ratios) <= 0.0:
        raise ValueError(
            f"Sum of data.sources ratios must be finite and > 0, got {ratios!r}."
        )

    all_samples: list[list[TrainSample]] = []
    all_stats: list[SourceStats] = []
    all_patch_samples: list[list[Any] | None] = []
    for idx, src_cfg in enumerate(configs):
        samples, stats = load_train_manifest(
            json_path=src_cfg.json_path,
            root_dir=src_cfg.root_dir,
            source_name=src_cfg.name,
            glyphs_json=src_cfg.glyphs_json,
        )
        patch_samples: list[Any] | None = None
        if src_cfg.text_patch.is_configured():
            from data.text_patch import load_text_patch_manifest

            assert src_cfg.text_patch.json_path is not None and src_cfg.text_patch.root_dir is not None
            patch_samples = load_text_patch_manifest(
                src_cfg.text_patch.json_path,
                src_cfg.text_patch.root_dir,
                field_prefix=f"data.sources[{idx}].text_patch",
            )
        all_samples.append(samples)
        all_patch_samples.append(patch_samples)
        all_stats.append(
            SourceStats(
                name=stats.name,
                total=stats.total,
                gt_only=stats.gt_only,
                paired=stats.paired,
                ratio=float(src_cfg.ratio),
            )
        )

    if is_main_process:
        active_logger = logger if logger is not None else logging.getLogger("srtrainer")
        for st in all_stats:
            active_logger.info(st.format_summary())

    gt_only_sources = [st for st in all_stats if st.gt_only > 0]
    if not has_degradation and gt_only_sources:
        details = ", ".join(f"{st.name} ({st.gt_only} gt_only)" for st in gt_only_sources)
        raise ValueError(
            f"Found gt_only samples in [{details}], but degradation is not configured "
            "(has_degradation=False). Configure data.degradation or supply paired 'lq' "
            "paths for all samples."
        )

    return all_samples, all_stats, configs, all_patch_samples


def _resolve_val_path(raw_path: str, base_dir: Path | None, json_parent: Path) -> Path:
    """Resolve a validation image path relative to ``base_dir`` or the manifest directory."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if base_dir is not None:
        return base_dir / p
    candidate = json_parent / p
    if candidate.exists() or not p.exists():
        return candidate
    return p


def load_val_manifest(
    json_path: str | Path,
    root_dir: str | Path | None = None,
) -> list[ValSample]:
    """Parse a validation JSON manifest with required ``lq``, optional ``gt``, and full ``meta``."""
    path, entries = _load_json_list(json_path)

    if root_dir is None:
        base_dir: Path | None = None
    elif isinstance(root_dir, Path):
        base_dir = root_dir
    elif isinstance(root_dir, str):
        base_dir = Path(root_dir) if len(root_dir.strip()) > 0 else None
    else:
        raise ValueError(
            f"root_dir must be a Path, string, or None, got {type(root_dir).__name__}."
        )

    samples: list[ValSample] = []
    for idx, entry in enumerate(entries):
        raw_lq = entry.get("lq")
        if not is_valid_rel_path(raw_lq):
            raise ValueError(
                f"Validation manifest {path}[{idx}] is missing a valid non-empty 'lq' path, "
                f"got {raw_lq!r}."
            )
        lq_path = _resolve_val_path(raw_lq, base_dir, path.parent)

        raw_gt = entry.get("gt")
        if raw_gt is None:
            gt_path: Path | None = None
        elif isinstance(raw_gt, str):
            gt_path = (
                _resolve_val_path(raw_gt, base_dir, path.parent)
                if is_valid_rel_path(raw_gt)
                else None
            )
        else:
            raise ValueError(
                f"Validation manifest {path}[{idx}] has invalid 'gt' field: "
                f"expected string or null, got {type(raw_gt).__name__}."
            )

        meta: dict[str, Any] = {
            k: copy.deepcopy(v) for k, v in entry.items() if k not in ("lq", "gt")
        }
        meta["lq_path"] = str(lq_path)
        meta["gt_path"] = str(gt_path) if gt_path is not None else None
        meta["index"] = idx

        samples.append(ValSample(lq_path=lq_path, gt_path=gt_path, meta=meta))

    return samples
