"""Core utilities for full-4x spandrel tiled upscaling and Adobe Stock sRGB JPEG export."""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageCms

# Commercial-safe (CC-BY-4.0) model registry verified on Hugging Face & Phhofm/models
MODEL_REGISTRY = {
    "4xRealWebPhoto_v4_dat2": {
        "hf_repo": "Phips/4xRealWebPhoto_v4_dat2",
        "filename": "4xRealWebPhoto_v4_dat2.pth",
        "github_url": "https://github.com/Phhofm/models/releases/download/4xRealWebPhoto_v4_dat2/4xRealWebPhoto_v4_dat2.pth",
        "arch": "DAT-2",
        "license": "CC-BY-4.0",
        "default_tile": 384,
        "recommended_color_fix": False,
        "notes": "Primary JPEG-native quality pick; preserves fine tech/UI edges without striping.",
    },
    "4xNomos2_realplksr_dysample": {
        "hf_repo": "Phips/4xNomos2_realplksr_dysample",
        "filename": "4xNomos2_realplksr_dysample.pth",
        "github_url": "https://github.com/Phhofm/models/releases/download/4xNomos2_realplksr_dysample/4xNomos2_realplksr_dysample.pth",
        "arch": "RealPLKSR",
        "license": "CC-BY-4.0",
        "default_tile": 512,
        "recommended_color_fix": True,
        "notes": "Fast mild-JPEG (down to Q70) DoF-preserving upscaler; pair with wavelet color fix.",
    },
    "4xNomos2_hq_dat2": {
        "hf_repo": "Phips/4xNomos2_hq_dat2",
        "filename": "4xNomos2_hq_dat2.pth",
        "github_url": "https://github.com/Phhofm/models/releases/download/4xNomos2_hq_dat2/4xNomos2_hq_dat2.pth",
        "arch": "DAT-2",
        "license": "CC-BY-4.0",
        "default_tile": 384,
        "recommended_color_fix": False,
        "notes": "Max detail for clean inputs; optionally pair with 1xDeJPG_realplksr_otf on blocky JPEGs.",
    },
    "1xDeJPG_realplksr_otf": {
        "hf_repo": "Phips/1xDeJPG_realplksr_otf",
        "filename": "1xDeJPG_realplksr_otf.pth",
        "github_url": "https://github.com/Phhofm/models/releases/download/1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf.pth",
        "arch": "RealPLKSR (1x)",
        "license": "CC-BY-4.0",
        "default_tile": 512,
        "recommended_color_fix": False,
        "notes": "Optional 1x JPEG artifact cleaner before non-degraded HQ upscalers.",
    },
}

ADOBE_MIN_MP = 4.0
ADOBE_MAX_MP = 100.0
ADOBE_MAX_MB = 45.0
ADOBE_SAFE_MB = 44.0


@dataclass
class ExportReport:
    output_path: str
    width: int
    height: int
    megapixels: float
    size_mb: float
    jpeg_quality_used: int
    has_srgb_icc: bool
    passed_adobe_specs: bool
    warnings: list[str]


def get_srgb_icc_bytes() -> bytes:
    """Return canonical sRGB ICC profile bytes via Pillow ImageCms."""
    profile = ImageCms.createProfile("sRGB")
    return ImageCms.ImageCmsProfile(profile).tobytes()


def convert_to_srgb_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image (RGBA, CMYK, P, ICC-tagged) cleanly into sRGB RGB."""
    icc = img.info.get("icc_profile")
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    elif img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg

    if icc:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst_profile = ImageCms.createProfile("sRGB")
            img = ImageCms.profileToProfile(img, src_profile, dst_profile, outputMode="RGB")
        except Exception:
            # Fallback to raw RGB if embedded profile is malformed
            pass
    return img


def wavelet_color_fix(target: Image.Image, source: Image.Image, levels: int = 5) -> Image.Image:
    """Transfer low-frequency color tone from source to upscaled target while keeping high-frequency detail.

    Counteracts slight saturation/color shift noted on RealPLKSR models (e.g. 4xNomos2_realplksr_dysample).
    Pure NumPy/Pillow implementation with zero extra dependencies.
    """
    src_resized = source.convert("RGB").resize(target.size, Image.Resampling.BICUBIC)
    tgt_arr = np.asarray(target.convert("RGB"), dtype=np.float32)
    src_arr = np.asarray(src_resized, dtype=np.float32)

    def _blur_pyramid(arr: np.ndarray, n_levels: int) -> np.ndarray:
        cur = arr
        h, w = cur.shape[:2]
        for i in range(n_levels):
            step = max(1, 2 ** i)
            sh = max(1, h // (step * 2))
            sw = max(1, w // (step * 2))
            small = np.asarray(
                Image.fromarray(np.clip(cur, 0, 255).astype(np.uint8)).resize(
                    (sw, sh), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            cur = np.asarray(
                Image.fromarray(np.clip(small, 0, 255).astype(np.uint8)).resize(
                    (w, h), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
        return cur

    tgt_low = _blur_pyramid(tgt_arr, levels)
    src_low = _blur_pyramid(src_arr, levels)
    tgt_high = tgt_arr - tgt_low
    fixed = np.clip(tgt_high + src_low, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(fixed, mode="RGB")


def tiled_upscale_array(
    img_rgb: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    scale: int = 4,
    tile_size: int = 384,
    tile_overlap: int = 32,
) -> np.ndarray:
    """Run tiled inference on an HxWx3 uint8 RGB array with overlap cropping to avoid seam lines.

    `infer_fn` takes an HxWx3 uint8 RGB tile and returns an (H*scale)x(W*scale)x3 uint8 RGB tile.
    """
    h, w, c = img_rgb.shape
    if c != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {img_rgb.shape}")

    out_h, out_w = h * scale, w * scale
    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            ofs_x = tx * tile_size
            ofs_y = ty * tile_size
            in_x0 = ofs_x
            in_x1 = min(ofs_x + tile_size, w)
            in_y0 = ofs_y
            in_y1 = min(ofs_y + tile_size, h)

            pad_x0 = max(in_x0 - tile_overlap, 0)
            pad_x1 = min(in_x1 + tile_overlap, w)
            pad_y0 = max(in_y0 - tile_overlap, 0)
            pad_y1 = min(in_y1 + tile_overlap, h)

            tile_in = img_rgb[pad_y0:pad_y1, pad_x0:pad_x1, :]
            tile_out = infer_fn(tile_in)

            crop_x0 = (in_x0 - pad_x0) * scale
            crop_x1 = (in_x1 - pad_x0) * scale
            crop_y0 = (in_y0 - pad_y0) * scale
            crop_y1 = (in_y1 - pad_y0) * scale

            output[in_y0 * scale : in_y1 * scale, in_x0 * scale : in_x1 * scale, :] = tile_out[
                crop_y0:crop_y1, crop_x0:crop_x1, :
            ]

    return output


def cap_megapixels_lanczos(img: Image.Image, max_mp: float = 99.2) -> Image.Image:
    """Downscale via Lanczos only if an image exceeds Adobe Stock's 100 MP ceiling (e.g. 4K x 4 = 132.7 MP)."""
    w, h = img.size
    mp = (w * h) / 1_000_000.0
    if mp <= max_mp:
        return img
    scale = math.sqrt(max_mp / mp)
    new_w = max(2, int(round((w * scale) / 2.0)) * 2)
    new_h = max(2, int(round((h * scale) / 2.0)) * 2)
    while (new_w * new_h) / 1_000_000.0 > 99.9:
        new_w -= 2
        new_h -= 2
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def export_adobe_stock_jpeg(
    img: Image.Image,
    output_path: str | Path,
    quality: int = 94,
    fallback_qualities: Tuple[int, ...] = (92, 90, 88),
) -> ExportReport:
    """Export an image as Adobe-Stock-compliant sRGB JPEG (4:4:4 chroma, stripped EXIF, <= 45 MB)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean_rgb = convert_to_srgb_rgb(img)
    srgb_icc = get_srgb_icc_bytes()
    w, h = clean_rgb.size
    mp = (w * h) / 1_000_000.0

    qualities_to_try = [quality] + [q for q in fallback_qualities if q < quality]
    used_quality = quality
    size_mb = 0.0

    for q in qualities_to_try:
        clean_rgb.save(
            out_path,
            format="JPEG",
            quality=q,
            subsampling=0,  # 4:4:4 chroma prevents banding on neon/dark tech gradients
            optimize=True,
            icc_profile=srgb_icc,
        )
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        used_quality = q
        if size_mb <= ADOBE_SAFE_MB:
            break

    warnings: list[str] = []
    if mp < ADOBE_MIN_MP:
        warnings.append(f"Below Adobe Stock 4 MP minimum ({mp:.2f} MP)")
    if mp > ADOBE_MAX_MP:
        warnings.append(f"Exceeds Adobe Stock 100 MP maximum ({mp:.2f} MP)")
    if size_mb > ADOBE_MAX_MB:
        warnings.append(f"Exceeds Adobe Stock 45 MB limit ({size_mb:.2f} MB)")

    with Image.open(out_path) as verify_img:
        has_icc = bool(verify_img.info.get("icc_profile"))

    passed = (ADOBE_MIN_MP <= mp <= ADOBE_MAX_MP) and (size_mb <= ADOBE_MAX_MB) and has_icc
    return ExportReport(
        output_path=str(out_path),
        width=w,
        height=h,
        megapixels=round(mp, 2),
        size_mb=round(size_mb, 2),
        jpeg_quality_used=used_quality,
        has_srgb_icc=has_icc,
        passed_adobe_specs=passed,
        warnings=warnings,
    )
