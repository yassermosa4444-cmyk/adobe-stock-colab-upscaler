"""Builds Adobe_Stock_4x_Upscaler_Colab.ipynb and validates Python syntax of every code cell."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).parent
CORE_CODE = (ROOT / "upscaler_core.py").read_text(encoding="utf-8")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str, form_title: str | None = None) -> dict:
    meta = {}
    if form_title:
        meta["cellView"] = "form"
    lines = code.strip().splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


CELL_1_SETUP = """#@title 1. Mount Google Drive, Check T4 GPU & Install Dependencies
import subprocess, sys, torch
from google.colab import drive

drive.mount('/content/drive')

if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU Ready: {gpu_name} ({vram_gb:.1f} GB VRAM) | PyTorch {torch.__version__}")

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "spandrel>=0.4.2", "huggingface_hub", "Pillow"])
print("Dependencies installed: spandrel, huggingface_hub, Pillow")
"""

CELL_2_CONFIG = """#@title 2. Configure Batches, Model & Adobe Stock Export Settings
from pathlib import Path

#@markdown ### Drive Folder Paths
SOURCE_ROOT = "/content/drive/MyDrive/Generated_AI_Images_4K" #@param {type:"string"}
OUTPUT_ROOT = "/content/drive/MyDrive/Adobe_Stock_Ready" #@param {type:"string"}
MODEL_CACHE_DIR = "/content/drive/MyDrive/Colab_Models/upscalers" #@param {type:"string"}

#@markdown ### Batches to Process (comma-separated folder names inside `Generated_AI_Images_4K`)
BATCHES_CSV = "Batch_1_Source_4K_Folder, Batch_2_Source_4K_Folder" #@param {type:"string"}

#@markdown ### Commercial-Safe (CC-BY-4.0) 4x Model Selection
MODEL_CHOICE = "4xRealWebPhoto_v4_dat2" #@param ["4xRealWebPhoto_v4_dat2", "4xNomos2_realplksr_dysample", "4xNomos2_hq_dat2"]
USE_1X_DEJPG_PREPASS = False #@param {type:"boolean"}
APPLY_WAVELET_COLOR_FIX = True #@param {type:"boolean"}

#@markdown ### Full 4x Tiling & Adobe Stock sRGB JPEG Settings (Zero Grain)
MAX_TARGET_MP = 99.2 #@param {type:"number"}
JPEG_QUALITY = 94 #@param {type:"slider", min:88, max:98, step:1}
TILE_SIZE = 0 #@param {type:"integer"}
TILE_OVERLAP = 32 #@param {type:"integer"}

BATCHES = [b.strip() for b in BATCHES_CSV.split(",") if b.strip()]
Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)
Path(MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)

print("Batches queued:", BATCHES)
print("Selected model:", MODEL_CHOICE, "| 1x DeJPG pre-pass:", USE_1X_DEJPG_PREPASS)
print("JPEG Quality:", JPEG_QUALITY, "| sRGB ICC: ON | Chroma: 4:4:4 | Grain: OFF | Full 4x: ON")
"""

CELL_2B_CORE = f"""#@title 2b. Load Core Upscaler & Adobe Stock Export Helpers (Verified Module)
{CORE_CODE}

import gc
import time
import urllib.request
import torch
import spandrel
from huggingface_hub import hf_hub_download

def ensure_model_weights(model_name: str, cache_dir: str) -> Path:
    meta = MODEL_REGISTRY[model_name]
    dest = Path(cache_dir) / meta["filename"]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Cached weight ready: {{dest.name}} ({{dest.stat().st_size / 1e6:.1f}} MB)")
        return dest

    print(f"Downloading {{model_name}} ({{meta['license']}}) from Hugging Face {{meta['hf_repo']}}...")
    try:
        dl = hf_hub_download(
            repo_id=meta["hf_repo"],
            filename=meta["filename"],
            local_dir=cache_dir,
        )
        return Path(dl)
    except Exception as e:
        print(f"Hugging Face fallback triggered ({{e}}). Downloading from GitHub Release...")
        urllib.request.urlretrieve(meta["github_url"], dest)
        return dest


def load_spandrel_model(model_name: str, cache_dir: str):
    weight_path = ensure_model_weights(model_name, cache_dir)
    model = spandrel.ModelLoader().load_from_file(str(weight_path))
    model.eval().cuda()
    use_fp16 = getattr(model, "supports_half", True)
    if use_fp16:
        model.half()
    return model, use_fp16


def run_spandrel_image(img_pil: Image.Image, model, use_fp16: bool, scale: int, tile_size: int, tile_overlap: int) -> Image.Image:
    rgb = np.array(convert_to_srgb_rgb(img_pil), dtype=np.uint8, copy=True)

    def _infer_tile(tile_rgb: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(tile_rgb)).permute(2, 0, 1).unsqueeze(0).float().div(255.0).cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(t)
        out_np = out.squeeze(0).float().clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        del t, out
        return out_np

    out_arr = tiled_upscale_array(rgb, _infer_tile, scale=scale, tile_size=tile_size, tile_overlap=tile_overlap)
    return Image.fromarray(out_arr, mode="RGB")

print("Core helpers & spandrel loader initialized.")
"""

CELL_3_AUDIT = """#@title 3. Read-Only Input Audit (Check Real Google Flow Dimensions & Projected 4x MP)
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

for batch_name in BATCHES:
    src_dir = Path(SOURCE_ROOT) / batch_name
    if not src_dir.exists():
        print(f"[MISSING] {src_dir}")
        continue
    files = sorted([p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    print(f"\\n=== {batch_name}: {len(files)} images ===")
    for p in files[:10]:
        with Image.open(p) as im:
            w, h = im.size
        in_mp = (w * h) / 1e6
        out_mp = (w * 4 * h * 4) / 1e6
        mb = p.stat().st_size / (1024 * 1024)
        flag = "OK" if 4.0 <= out_mp <= 100.0 else "CHECK MP"
        print(f"  {p.name:48s} | {w}x{h} ({in_mp:.2f} MP, {mb:.2f} MB) -> 4x: {w*4}x{h*4} ({out_mp:.2f} MP) [{flag}]")
    if len(files) > 10:
        print(f"  ... and {len(files) - 10} more files")
"""

CELL_4_SHOOTOUT = """#@title 4. 100% Zoom 3-Model Shootout (Test on 2 Batch 1 Samples Before Full Run)
from IPython.display import display
from PIL import ImageDraw

SHOOTOUT_MODELS = [
    "4xRealWebPhoto_v4_dat2",
    "4xNomos2_realplksr_dysample",
    "4xNomos2_hq_dat2",
]
NUM_SAMPLES = 2 #@param {type:"integer"}
CROP_SIZE = 512 #@param {type:"integer"}

first_batch_dir = Path(SOURCE_ROOT) / BATCHES[0]
sample_files = sorted([p for p in first_batch_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])[:NUM_SAMPLES]
comp_dir = Path(OUTPUT_ROOT) / "_comparisons"
comp_dir.mkdir(parents=True, exist_ok=True)

for sample_path in sample_files:
    print(f"\\nTesting 100% zoom crops on: {sample_path.name}")
    src_img = Image.open(sample_path)
    crops = []
    labels = []

    for m_name in SHOOTOUT_MODELS:
        meta = MODEL_REGISTRY[m_name]
        t0 = time.time()
        model, use_fp16 = load_spandrel_model(m_name, MODEL_CACHE_DIR)
        t_size = TILE_SIZE if TILE_SIZE > 0 else meta["default_tile"]
        up_img = run_spandrel_image(src_img, model, use_fp16, scale=4, tile_size=t_size, tile_overlap=TILE_OVERLAP)
        if meta["recommended_color_fix"] and APPLY_WAVELET_COLOR_FIX:
            up_img = wavelet_color_fix(up_img, src_img)
        elapsed = time.time() - t0

        cx, cy = up_img.width // 2, up_img.height // 2
        half = CROP_SIZE // 2
        crop = up_img.crop((max(0, cx - half), max(0, cy - half), min(up_img.width, cx + half), min(up_img.height, cy + half)))
        crops.append(crop)
        labels.append(f"{m_name} ({elapsed:.1f}s)")

        del model, up_img
        gc.collect()
        torch.cuda.empty_cache()

    strip = Image.new("RGB", (CROP_SIZE * len(crops), CROP_SIZE + 36), (18, 18, 18))
    draw = ImageDraw.Draw(strip)
    for idx, (crop, lbl) in enumerate(zip(crops, labels)):
        strip.paste(crop, (idx * CROP_SIZE, 36))
        draw.text((idx * CROP_SIZE + 10, 10), lbl, fill=(240, 240, 240))

    strip_path = comp_dir / f"shootout_100pct_{sample_path.stem}.jpg"
    strip.save(strip_path, quality=96, subsampling=0)
    print(f"Saved 100% zoom strip: {strip_path}")
    display(strip)
"""

CELL_5_BATCH_RUN = """#@title 5. Run Full-4x Resume-Safe Batch Upscaling & Adobe Stock sRGB Export
import csv

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
meta = MODEL_REGISTRY[MODEL_CHOICE]
active_tile = TILE_SIZE if TILE_SIZE > 0 else meta["default_tile"]
use_color_fix = APPLY_WAVELET_COLOR_FIX and meta["recommended_color_fix"]

print(f"Loading primary model: {MODEL_CHOICE} ({meta['arch']}, {meta['license']}) | tile={active_tile}")
main_model, main_fp16 = load_spandrel_model(MODEL_CHOICE, MODEL_CACHE_DIR)

dejpg_model, dejpg_fp16 = (None, False)
if USE_1X_DEJPG_PREPASS:
    print("Loading optional 1xDeJPG_realplksr_otf pre-pass...")
    dejpg_model, dejpg_fp16 = load_spandrel_model("1xDeJPG_realplksr_otf", MODEL_CACHE_DIR)

logs_dir = Path(OUTPUT_ROOT) / "_logs"
logs_dir.mkdir(parents=True, exist_ok=True)
all_rows = []

for batch_name in BATCHES:
    src_dir = Path(SOURCE_ROOT) / batch_name
    out_batch_name = batch_name.replace("_Source_4K_Folder", "_Ready").replace("_4K_Folder", "_Ready")
    out_dir = Path(OUTPUT_ROOT) / out_batch_name
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    print(f"\\n>>> Processing {batch_name} ({len(files)} images) -> {out_dir}")

    batch_rows = []
    for idx, src_path in enumerate(files, start=1):
        out_path = out_dir / f"{src_path.stem}.jpg"

        # Resume-safe skip if already exported and valid
        if out_path.exists() and out_path.stat().st_size > 100_000:
            with Image.open(out_path) as existing:
                ew, eh = existing.size
                has_icc = bool(existing.info.get("icc_profile"))
            emp = round((ew * eh) / 1e6, 2)
            emb = round(out_path.stat().st_size / (1024 * 1024), 2)
            if has_icc and ADOBE_MIN_MP <= emp <= ADOBE_MAX_MP and emb <= ADOBE_MAX_MB:
                print(f"[{idx}/{len(files)}] SKIP (already valid): {out_path.name} ({ew}x{eh}, {emp} MP, {emb} MB)")
                row = {
                    "batch": batch_name, "filename": out_path.name, "status": "SKIPPED_VALID",
                    "in_dims": "-", "out_dims": f"{ew}x{eh}", "mp": emp, "size_mb": emb,
                    "quality": "-", "srgb_icc": has_icc, "seconds": 0.0, "warnings": "",
                }
                batch_rows.append(row)
                all_rows.append(row)
                continue

        t0 = time.time()
        with Image.open(src_path) as raw_img:
            raw_img.load()
            in_w, in_h = raw_img.size
            work_img = convert_to_srgb_rgb(raw_img.copy())

        if dejpg_model is not None:
            work_img = run_spandrel_image(work_img, dejpg_model, dejpg_fp16, scale=1, tile_size=512, tile_overlap=32)

        up_img = run_spandrel_image(work_img, main_model, main_fp16, scale=4, tile_size=active_tile, tile_overlap=TILE_OVERLAP)
        if use_color_fix:
            up_img = wavelet_color_fix(up_img, work_img)

        up_img = cap_megapixels_lanczos(up_img, max_mp=MAX_TARGET_MP)
        report = export_adobe_stock_jpeg(up_img, out_path, quality=JPEG_QUALITY)
        elapsed = round(time.time() - t0, 1)

        status = "PASS" if report.passed_adobe_specs else "WARN"
        print(
            f"[{idx}/{len(files)}] {status}: {out_path.name} | {in_w}x{in_h} -> {report.width}x{report.height} "
            f"({report.megapixels} MP, {report.size_mb} MB, Q{report.jpeg_quality_used}, {elapsed}s)"
        )
        if report.warnings:
            print("   WARNINGS:", "; ".join(report.warnings))

        row = {
            "batch": batch_name,
            "filename": out_path.name,
            "status": status,
            "in_dims": f"{in_w}x{in_h}",
            "out_dims": f"{report.width}x{report.height}",
            "mp": report.megapixels,
            "size_mb": report.size_mb,
            "quality": report.jpeg_quality_used,
            "srgb_icc": report.has_srgb_icc,
            "seconds": elapsed,
            "warnings": "; ".join(report.warnings),
        }
        batch_rows.append(row)
        all_rows.append(row)

        del work_img, up_img
        gc.collect()
        torch.cuda.empty_cache()

    csv_path = logs_dir / f"{out_batch_name}_{MODEL_CHOICE}_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(batch_rows[0].keys()) if batch_rows else ["batch", "filename", "status"])
        writer.writeheader()
        writer.writerows(batch_rows)
    print(f"Saved batch audit log: {csv_path}")

del main_model
if dejpg_model is not None:
    del dejpg_model
gc.collect()
torch.cuda.empty_cache()
print("\\nAll queued batches finished!")
"""

CELL_6_SUMMARY = """#@title 6. Final Audit Summary Table
import pandas as pd

if not all_rows:
    print("No files processed in this session.")
else:
    df = pd.DataFrame(all_rows)
    display(df)
    passed = (df["status"].isin(["PASS", "SKIPPED_VALID"])).sum()
    warned = (df["status"] == "WARN").sum()
    print(f"\\nTotal: {len(df)} | Adobe Stock Compliant: {passed} | Warnings: {warned}")
"""


CELL_7_SFTP = """#@title 7. Optional: Cloud-to-Cloud SFTP Push Directly to Adobe Stock (Zero Local Download)
import getpass
import json
import subprocess
import sys
from pathlib import Path

#@markdown ### Adobe Stock SFTP Settings (from Contributor Portal -> Upload -> SFTP)
SFTP_HOST = "sftp.contributor.adobestock.com" #@param {type:"string"}
SFTP_PORT = 22 #@param {type:"integer"}
SFTP_USERNAME = "" #@param {type:"string"}
DRY_RUN = True #@param {type:"boolean"}

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "paramiko"])
import paramiko

ready_files = []
for batch_name in BATCHES:
    out_batch_name = batch_name.replace("_Source_4K_Folder", "_Ready").replace("_4K_Folder", "_Ready")
    out_dir = Path(OUTPUT_ROOT) / out_batch_name
    if out_dir.exists():
        ready_files.extend(sorted(out_dir.glob("*.jpg")))

ledger_path = Path(OUTPUT_ROOT) / "_logs" / "sftp_uploaded.json"
uploaded = set(json.loads(ledger_path.read_text(encoding="utf-8"))) if ledger_path.exists() else set()
pending = [p for p in ready_files if p.name not in uploaded]
print(f"Found {len(ready_files)} ready JPEGs | Already uploaded: {len(uploaded)} | Pending: {len(pending)}")

if DRY_RUN:
    print("DRY_RUN=True — no files uploaded. Uncheck DRY_RUN and re-run to push flat to Adobe Stock SFTP root.")
    for p in pending[:10]:
        print(f"  [WOULD UPLOAD] {p.name} ({p.stat().st_size / (1024*1024):.2f} MB)")
else:
    if not SFTP_USERNAME.strip():
        raise ValueError("Enter your Adobe Stock SFTP Contributor ID in SFTP_USERNAME above.")
    sftp_password = getpass.getpass("Paste your Adobe Stock SFTP generated password (hidden): ").strip()

    transport = paramiko.Transport((SFTP_HOST.strip(), int(SFTP_PORT)))
    transport.connect(username=SFTP_USERNAME.strip(), password=sftp_password)
    sftp = paramiko.SFTPClient.from_transport(transport)
    try:
        for idx, local_path in enumerate(pending, start=1):
            remote_name = local_path.name  # Flat root upload (no subfolders!)
            print(f"[{idx}/{len(pending)}] Uploading {remote_name} ({local_path.stat().st_size / (1024*1024):.2f} MB)...")
            sftp.put(str(local_path), remote_name)
            uploaded.add(remote_name)
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps(sorted(uploaded), indent=2), encoding="utf-8")
        print(f"\\nDone! Uploaded {len(pending)} files directly from Drive -> Adobe Stock SFTP root.")
        print("Next: Open Adobe Stock Contributor Portal -> Uploaded Files -> New tab to add metadata, check 'Created using generative AI tools', and Submit.")
    finally:
        sftp.close()
        transport.close()
"""

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
        },
        "language_info": {
            "name": "python",
        },
        "accelerator": "GPU",
    },
    "cells": [
        md_cell(
            "# Adobe Stock Full-4x AI Upscaler (Google Colab T4 + Drive)\n\n"
            "Direct Drive-to-Drive upscaling pipeline for Google Flow AI tech images.\n\n"
            "- **100% Commercial-Safe (`CC-BY-4.0`) models** via `spandrel` (MIT) — skips non-commercial `UltraSharpV2` / `ClearRealityV1`.\n"
            "- **Full 4x output** with **zero film grain**, **embedded sRGB ICC profile**, **4:4:4 chroma JPEG (Q94)**, stripped EXIF, and automatic **4–100 MP / <= 45 MB** checks.\n"
            "- **Resume-safe:** skips already-exported valid files if Free Colab disconnects."
        ),
        code_cell(CELL_1_SETUP, form_title="1. Setup"),
        code_cell(CELL_2_CONFIG, form_title="2. Config"),
        code_cell(CELL_2B_CORE, form_title="2b. Core"),
        code_cell(CELL_3_AUDIT, form_title="3. Input Audit"),
        code_cell(CELL_4_SHOOTOUT, form_title="4. 100% Zoom Shootout"),
        code_cell(CELL_5_BATCH_RUN, form_title="5. Full-4x Batch Run"),
        code_cell(CELL_6_SUMMARY, form_title="6. Audit Summary"),
        code_cell(CELL_7_SFTP, form_title="7. SFTP Push to Adobe Stock"),
    ],
}

# Validate Python syntax of every code cell (stripping Colab #@param/#@title comments cleanly)
for idx, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        ast.parse(src)

out_nb = ROOT / "Adobe_Stock_4x_Upscaler_Colab.ipynb"
out_nb.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Generated and syntax-verified {out_nb} ({len(notebook['cells'])} cells)")
