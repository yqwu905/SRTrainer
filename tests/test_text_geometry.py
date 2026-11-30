"""Unit tests for canonical_quad / canonical_quad_list parity and manifest hot-path invariants."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from data.manifest import load_train_manifest
from utils.text_geometry import canonical_quad, canonical_quad_list


def _reference_polygon_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    return (
        abs(
            float(
                np.sum(
                    pts[:, 0] * np.roll(pts[:, 1], -1) - pts[:, 1] * np.roll(pts[:, 0], -1)
                )
            )
        )
        * 0.5
    )


def _reference_canonical_quad(value: Any, name: str = "glyph") -> np.ndarray:
    """Original NumPy-based canonical_quad used as the bit-for-bit oracle."""
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name}: expected finite xyxy AABB or four cyclic (x, y) corners."
        ) from exc

    if points.shape == (4,):
        left, top, right, bottom = points
        if not np.isfinite(points).all() or right <= left or bottom <= top:
            raise ValueError(f"{name}: AABB must be finite with x1 > x0 and y1 > y0.")
        points = np.array(
            [[left, top], [right, top], [right, bottom], [left, bottom]],
            dtype=np.float64,
        )
    elif points.shape == (8,):
        points = points.reshape(4, 2)

    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError(f"{name}: expected finite xyxy AABB or four cyclic (x, y) corners.")

    edges = np.roll(points, -1, axis=0) - points
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if (
        not (np.all(cross > 1e-8) or np.all(cross < -1e-8))
        or _reference_polygon_area(points) < 1e-6
    ):
        raise ValueError(f"{name}: quad must be convex, non-degenerate, and cyclic (not crossed).")
    if np.all(cross < 0):
        points = points[[0, 3, 2, 1]]
    return points


def _assert_matches_reference(value: Any, name: str = "box") -> None:
    try:
        expected = _reference_canonical_quad(value, name=name)
    except Exception as ref_exc:
        with pytest.raises(type(ref_exc)) as actual_exc_info:
            canonical_quad(value, name=name)
        assert str(actual_exc_info.value) == str(ref_exc)
        with pytest.raises(type(ref_exc)) as list_exc_info:
            canonical_quad_list(value, name=name)
        assert str(list_exc_info.value) == str(ref_exc)
        return

    actual_arr = canonical_quad(value, name=name)
    actual_list = canonical_quad_list(value, name=name)
    assert actual_arr.dtype == np.float64
    assert actual_arr.shape == (4, 2)
    # Bit-for-bit equality (not approximate)
    assert np.array_equal(actual_arr, expected)
    assert actual_list == expected.tolist()


def test_canonical_quad_bit_exact_parity_on_random_quads() -> None:
    """Randomized parity test covering CW, CCW, concave, crossed, and near-degenerate quads."""
    rng = np.random.default_rng(2026)

    # 1. General random quads (includes CW, CCW, concave, crossed)
    for raw in rng.uniform(-1e4, 1e4, size=(2000, 4, 2)):
        as_list = raw.tolist()
        _assert_matches_reference(as_list, name="rand_list")
        _assert_matches_reference(raw, name="rand_ndarray")

    # 2. Small / near-threshold quads around 1e-8 cross and 1e-6 area
    for scale in (1e-4, 5e-4, 1e-3, 1.000001e-3, 1e-2):
        base = np.array([[0.0, 0.0], [scale, 0.0], [scale, scale], [0.0, scale]], dtype=np.float64)
        _assert_matches_reference(base.tolist(), name="near_thresh_cw")
        _assert_matches_reference(base[[0, 3, 2, 1]].tolist(), name="near_thresh_ccw")
        _assert_matches_reference([0.0, 0.0, scale, scale], name="near_thresh_aabb")

    # 3. Random AABBs (valid and invalid) and 8-float quads
    for raw_aabb in rng.uniform(-500.0, 500.0, size=(500, 4)):
        _assert_matches_reference(raw_aabb.tolist(), name="rand_aabb")
    for raw_flat in rng.uniform(-500.0, 500.0, size=(500, 8)):
        _assert_matches_reference(raw_flat.tolist(), name="rand_flat8")


@pytest.mark.parametrize(
    "value",
    [
        # Valid inputs across shapes and types
        [10, 20, 110, 45],
        (10.5, 20.25, 110.75, 45.5),
        [10, 20, 110, 20, 110, 45, 10, 45],
        (10.0, 20.0, 10.0, 45.0, 110.0, 45.0, 110.0, 20.0),  # CCW flat 8
        [[10, 20], [110, 20], [110, 45], [10, 45]],  # int 4x2
        ((10.0, 20.0), (10.0, 45.0), (110.0, 45.0), (110.0, 20.0)),  # CCW tuple 4x2
        [(10, 20), [110.0, 20], (110, 45.0), [10.0, 45]],  # mixed tuple/list & int/float
        np.array([[10, 20], [110, 20], [110, 45], [10, 45]], dtype=np.int32),
        np.array([10.0, 20.0, 110.0, 45.0], dtype=np.float32),
        np.array([10.0, 20.0, 110.0, 20.0, 110.0, 45.0, 10.0, 45.0], dtype=np.float64),
        torch.tensor([[10.0, 20.0], [110.0, 20.0], [110.0, 45.0], [10.0, 45.0]]),
        [True, False, 10, 10],  # bool fallback matches NumPy
        ["0", "0", "10", "10"],  # numeric string fallback matches NumPy
        [[np.float64(0.0), np.float64(0.0)], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        # Invalid inputs
        [10.0, 20.0, 10.0, 45.0],  # zero-width AABB
        [10.0, 45.0, 110.0, 20.0],  # inverted AABB
        [0.0, 0.0, float("nan"), 10.0],
        [0.0, 0.0, float("inf"), 10.0],
        [[0.0, 0.0], [10.0, 0.0], [float("nan"), 10.0], [0.0, 10.0]],
        [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]],  # bowtie crossed
        [[0.0, 0.0], [10.0, 0.0], [2.0, 2.0], [0.0, 10.0]],  # concave
        [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [10.0, 10.0]],  # collinear
        [[0.0, 0.0], [1e-4, 0.0], [1e-4, 1e-4], [0.0, 1e-4]],  # area < 1e-6
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0]],  # ragged
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],  # only 3 corners
        [1.0, 2.0, 3.0],
        None,
        "invalid",
        [10**400, 0, 10, 10],  # OverflowError parity
    ],
)
def test_canonical_quad_edge_cases_match_reference(value: Any) -> None:
    _assert_matches_reference(value, name="edge_case")


def test_load_train_manifest_preserves_gc_state_and_lazy_error_context(tmp_path: Path) -> None:
    good_manifest = tmp_path / "good.json"
    good_manifest.write_text(
        json.dumps(
            [
                {
                    "gt": "img0.png",
                    "text_lines": [
                        {
                            "transcript": "hello",
                            "quad": [[0, 0], [0, 10], [20, 10], [20, 0]],  # CCW
                        },
                        {
                            "text": "world",
                            "bbox": [5, 5, 25, 15],
                            "glyphs": [{"char": "w", "bbox": [5, 5, 10, 15]}],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert gc.isenabled()
    samples, stats = load_train_manifest(good_manifest, tmp_path)
    assert gc.isenabled()
    assert stats.total == 1
    assert samples[0].text_lines is not None
    assert samples[0].text_lines[0]["quad"] == [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]
    assert samples[0].text_lines[0]["transcript"] == "hello"
    assert samples[0].text_lines[0]["glyphs"] == []
    assert samples[0].text_lines[1]["quad"] == [[5.0, 5.0], [25.0, 5.0], [25.0, 15.0], [5.0, 15.0]]
    assert samples[0].text_lines[1]["transcript"] == "world"
    assert samples[0].text_lines[1]["glyphs"] == [
        {"char": "w", "quad": [[5.0, 5.0], [10.0, 5.0], [10.0, 15.0], [5.0, 15.0]]}
    ]

    # Caller's disabled GC state must remain disabled after loading.
    gc.disable()
    try:
        load_train_manifest(good_manifest, tmp_path)
        assert not gc.isenabled()
    finally:
        gc.enable()

    # Lazy error formatting must still report the exact manifest/line/glyph context and restore GC.
    bad_line_manifest = tmp_path / "bad_line.json"
    bad_line_manifest.write_text(
        json.dumps(
            [
                {
                    "gt": "img0.png",
                    "text_lines": [
                        {"quad": [[0, 0], [10, 0], [0, 10], [10, 10]]},  # crossed bowtie
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match=r"Train manifest .*bad_line\.json\[0\]\.text_lines\[0\]: quad must be convex",
    ):
        load_train_manifest(bad_line_manifest, tmp_path)
    assert gc.isenabled()

    bad_glyph_manifest = tmp_path / "bad_glyph.json"
    bad_glyph_manifest.write_text(
        json.dumps(
            [
                {
                    "gt": "img0.png",
                    "text_lines": [
                        {"glyphs": [{"char": "A", "bbox": [10, 10, 5, 20]}]},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match=r"Train manifest .*bad_glyph\.json\[0\]\.text_lines\[0\]\.glyphs\[0\] glyph 'A': AABB",
    ):
        load_train_manifest(bad_glyph_manifest, tmp_path)
    assert gc.isenabled()
