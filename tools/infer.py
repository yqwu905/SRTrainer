"""Single-device offline inference on directories of PNG and JPG images."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig
from torch.nn import functional as F

from config import InferRootConfig, load_infer_config, register_configs
from engine.inferencer import TiledInferencer, compute_tile_starts
from models import build_infer_model
from utils.image import load_image, save_image
from utils.npu import setup_npu

setup_npu()
register_configs()

_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


@dataclass(frozen=True)
class InferItem:
    input_path: Path
    output_path: Path


@dataclass(frozen=True)
class InferSummary:
    total_images: int
    elapsed_sec: float
    images_per_sec: float
    output_dirs: tuple[Path, ...]

    @property
    def output_dir(self) -> Path:
        """First destination, retained for single-directory callers."""
        return self.output_dirs[0]


def collect_input_items(
    input_dir: str | Path | None, output_dir: Path, *, suffix: str, save_format: str,
) -> list[InferItem]:
    if not input_dir or not Path(input_dir).is_dir():
        raise ValueError(
            f"Expected an existing image directory in infer.input or infer.inputs, got {input_dir!r}."
        )
    items = [
        InferItem(path, output_dir / f"{path.stem}{suffix}.{save_format}")
        for path in sorted(Path(input_dir).iterdir())
        if path.suffix.lower() in {".png", ".jpg"} and path.is_file()
    ]
    if not items:
        raise ValueError(f"No .png or .jpg files found in {input_dir}.")
    return items


def _prepare_image(
    path: Path, inferencer: TiledInferencer, patch_counts: tuple[int, int] | None,
) -> torch.Tensor:
    image = load_image(path).unsqueeze(0)
    input_h, input_w = image.shape[-2:]
    if inferencer.tile_size is None:
        print(f"[Infer] image={path} | input(WxH)={input_w}x{input_h} | whole-image inference")
        return image

    tile_h, tile_w = inferencer.tile_size
    overlap = inferencer.tile_overlap
    h, w = input_h, input_w
    if patch_counts is not None:
        short_count, long_count = patch_counts
        rows, cols = (short_count, long_count) if w >= h else (long_count, short_count)
        h = tile_h + (rows - 1) * (tile_h - overlap)
        w = tile_w + (cols - 1) * (tile_w - overlap)
        if (h, w) != (input_h, input_w):
            image = F.interpolate(
                image, size=(h, w), mode="bicubic", align_corners=False, antialias=True,
            ).clamp_(0, 1)

    rows = len(compute_tile_starts(h, tile_h, overlap))
    cols = len(compute_tile_starts(w, tile_w, overlap))
    print(
        f"[Infer] image={path} | input(WxH)={input_w}x{input_h} | resized(WxH)={w}x{h} | "
        f"patch(WxH)={tile_w}x{tile_h} | overlap={overlap} | "
        f"grid(cols x rows)={cols}x{rows} | patches={cols * rows}"
    )
    return image


def run_infer(cfg: InferRootConfig | DictConfig | Mapping[str, Any]) -> InferSummary:
    infer_root = load_infer_config(cfg)
    inf = infer_root.infer
    directories: list[tuple[str | None, Path]] = [
        (entry.input, Path(entry.output_dir)) for entry in inf.inputs
    ]
    if not directories:
        directories = [(inf.input, Path(inf.output_dir))]

    items: list[InferItem] = []
    previous_inputs: set[Path] = set()
    previous_outputs: set[Path] = set()
    for input_dir, output_dir in directories:
        group = collect_input_items(
            input_dir, output_dir, suffix=inf.suffix, save_format=inf.save_format.value,
        )
        if len(directories) > 1:
            sources = {item.input_path.resolve() for item in group}
            destinations = {item.output_path.resolve() for item in group}
            conflicts = (
                (sources & previous_outputs)
                | (destinations & previous_inputs)
                | (destinations & previous_outputs)
            )
            if conflicts:
                raise ValueError(f"Overlapping infer.inputs entries would overwrite {min(conflicts)}.")
            previous_inputs.update(sources)
            previous_outputs.update(destinations)
        items.extend(group)

    device = torch.device(inf.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_infer_model(infer_root, device=device)
    inferencer = TiledInferencer.from_config(
        model=model, scale=infer_root.scale, tile_cfg=inf.tile,
        mixed_precision=inf.mixed_precision, device=device,
    )

    patch_counts = None
    if inf.tile.patch_num is not None:
        short_count, long_count = inf.tile.patch_num.split("x")
        patch_counts = (int(short_count), int(long_count))

    output_dirs = tuple(output_dir for _, output_dir in directories)
    for output_dir in output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for item in items:
        image = _prepare_image(item.input_path, inferencer, patch_counts)
        save_image(inferencer.infer_tensor(image), item.output_path)
    elapsed = max(time.perf_counter() - start, 1e-9)
    return InferSummary(len(items), elapsed, len(items) / elapsed, output_dirs)


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="infer")
def main(cfg: DictConfig) -> None:
    summary = run_infer(cfg)
    print(
        f"{summary.total_images} images in {summary.elapsed_sec:.2f}s "
        f"({summary.images_per_sec:.2f} img/s) saved to {', '.join(map(str, summary.output_dirs))}"
    )


if __name__ == "__main__":
    main()
