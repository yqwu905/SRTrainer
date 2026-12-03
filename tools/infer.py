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


def _resize_image(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if image.shape[-2:] == size:
        return image
    return F.interpolate(
        image, size=size, mode="bicubic", align_corners=False, antialias=True,
    ).clamp_(0, 1)


def _infer_image(
    path: Path, inferencer: TiledInferencer, patch_counts: tuple[int, int] | None,
) -> torch.Tensor:
    image = load_image(path).unsqueeze(0)
    input_h, input_w = image.shape[-2:]
    if inferencer.tile_size is None:
        print(f"[Infer] image={path} | input(WxH)={input_w}x{input_h} | whole-image inference")
        return inferencer.infer_tensor(image)

    tile_h, tile_w = inferencer.tile_size
    overlap = inferencer.tile_overlap
    content_h, content_w = input_h, input_w
    canvas_h, canvas_w = max(input_h, tile_h), max(input_w, tile_w)
    if patch_counts is not None:
        short_count, long_count = patch_counts
        rows, cols = (short_count, long_count) if input_w >= input_h else (long_count, short_count)
        canvas_h = tile_h + (rows - 1) * (tile_h - overlap)
        canvas_w = tile_w + (cols - 1) * (tile_w - overlap)

        ratio = min(canvas_h / input_h, canvas_w / input_w)
        content_h = max(1, round(input_h * ratio))
        content_w = max(1, round(input_w * ratio))
        image = _resize_image(image, (content_h, content_w))
        pad_h, pad_w = canvas_h - content_h, canvas_w - content_w
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")

    rows = len(compute_tile_starts(canvas_h, tile_h, overlap))
    cols = len(compute_tile_starts(canvas_w, tile_w, overlap))
    output = inferencer.infer_tensor(image)
    if patch_counts is not None:
        scale = inferencer.scale
        content = output[..., :content_h * scale, :content_w * scale]
        output = _resize_image(content.cpu(), (input_h, input_w))

    out_h, out_w = output.shape[-2:]
    print(
        f"[Infer] image={path} | input(WxH)={input_w}x{input_h} | resized(WxH)={content_w}x{content_h} | "
        f"canvas(WxH)={canvas_w}x{canvas_h} | patch(WxH)={tile_w}x{tile_h} | overlap={overlap} | "
        f"grid(cols x rows)={cols}x{rows} | patches={cols * rows} | output(WxH)={out_w}x{out_h}"
    )
    return output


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
        short_count, long_count = sorted(map(int, inf.tile.patch_num.split("x")))
        patch_counts = (short_count, long_count)

    output_dirs = tuple(output_dir for _, output_dir in directories)
    for output_dir in output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for item in items:
        output = _infer_image(item.input_path, inferencer, patch_counts)
        save_image(output, item.output_path)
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
