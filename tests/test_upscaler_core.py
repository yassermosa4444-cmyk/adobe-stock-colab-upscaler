"""Unit tests for upscaler_core Adobe Stock compliance, tiling, and color fix."""

from pathlib import Path
import numpy as np
from PIL import Image

from upscaler_core import (
    ADOBE_MAX_MB,
    ADOBE_MAX_MP,
    ADOBE_MIN_MP,
    MODEL_REGISTRY,
    cap_megapixels_lanczos,
    export_adobe_stock_jpeg,
    tiled_upscale_array,
    wavelet_color_fix,
)


def test_model_registry_commercial_safe():
    for name, meta in MODEL_REGISTRY.items():
        assert meta["license"] == "CC-BY-4.0", f"{name} must be commercial-safe CC-BY-4.0"
        assert meta["hf_repo"].startswith("Phips/")
        assert meta["github_url"].startswith("https://github.com/Phhofm/models/releases/download/")


def test_tiled_upscale_exact_stitching():
    rng = np.random.default_rng(42)
    src = rng.integers(0, 256, size=(120, 150, 3), dtype=np.uint8)

    def mock_4x(tile: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(tile, 4, axis=0), 4, axis=1)

    out = tiled_upscale_array(src, mock_4x, scale=4, tile_size=64, tile_overlap=16)
    expected = mock_4x(src)
    assert out.shape == (480, 600, 3)
    assert np.array_equal(out, expected)


def test_wavelet_color_fix_preserves_dimensions_and_shifts_tone():
    src = Image.new("RGB", (64, 64), (40, 100, 200))
    shifted_tgt = Image.new("RGB", (256, 256), (90, 150, 240))
    fixed = wavelet_color_fix(shifted_tgt, src, levels=3)
    assert fixed.size == (256, 256)
    mean_rgb = np.asarray(fixed, dtype=np.float32).mean(axis=(0, 1))
    assert np.allclose(mean_rgb, [40, 100, 200], atol=2.0)


def test_export_adobe_stock_jpeg_passes_specs(tmp_path: Path):
    # 2200 x 2000 = 4.4 MP (>= 4.0 MP minimum)
    arr = np.zeros((2000, 2200, 3), dtype=np.uint8)
    arr[:, :, 0] = 30
    arr[:, :, 1] = 120
    arr[:, :, 2] = 210
    img = Image.fromarray(arr, mode="RGB")

    out_file = tmp_path / "tech_render.jpg"
    report = export_adobe_stock_jpeg(img, out_file, quality=94)

    assert report.passed_adobe_specs is True
    assert report.has_srgb_icc is True
    assert ADOBE_MIN_MP <= report.megapixels <= ADOBE_MAX_MP
    assert report.size_mb <= ADOBE_MAX_MB
    assert report.warnings == []

    # Verify EXIF is stripped
    with Image.open(out_file) as saved:
        assert saved.format == "JPEG"
        assert saved.getexif() == {}
        assert saved.info.get("icc_profile") is not None


def test_export_flags_under_4mp(tmp_path: Path):
    img = Image.new("RGB", (1024, 1024), (10, 20, 30))
    report = export_adobe_stock_jpeg(img, tmp_path / "small.jpg", quality=94)
    assert report.passed_adobe_specs is False
    assert any("4 MP" in w for w in report.warnings)


def test_cap_megapixels_lanczos_caps_4k_x4_under_100mp():
    # Simulated 4K x 4 aspect ratio scaled down for fast memory test (15360x8640 -> 99.2 MP)
    # Test directly on 3840x2160 with max_mp=6.0 to verify exact math & even dimensions
    img = Image.new("RGB", (3840, 2160), (20, 40, 60))
    capped = cap_megapixels_lanczos(img, max_mp=6.0)
    assert capped.width % 2 == 0 and capped.height % 2 == 0
    assert (capped.width * capped.height) / 1_000_000.0 <= 6.05
    # Images already under cap are returned unchanged
    small = Image.new("RGB", (1000, 1000), (0, 0, 0))
    assert cap_megapixels_lanczos(small, max_mp=99.2).size == (1000, 1000)
