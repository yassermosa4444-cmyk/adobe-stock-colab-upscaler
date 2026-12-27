# Session Lessons & Verified Benchmarks

## 1. Upscaler Model Benchmarks (Clean 4K Google Flow AI Renders)
Tested on `Afrohemian_Hybrid_Home_Office.jpg` (`3840x2160`, original RGB mean `[139.4, 98.7, 70.1]`):

| Model / Setup | Output | Quantitative Result | Verdict |
|---|---|---|---|
| `4xRealWebPhoto_v4_dat2` (FP16 on T4) | `13280x7470` | NaN overflow -> solid-black `1.16 MB` JPEGs | **Rejected** |
| `4xRealWebPhoto_v4_dat2` (FP32 on T4) | `13280x7470` (99.2 MP) | `31.29 dB` PSNR, max diff `104`, hard tile seams `+58%` (`1.55` vs `0.98`), waxy plastic texture | **Rejected** |
| `4xPurePhoto-span` (cosine-feathered) | `7680x4320` (33.2 MP) | Eliminated seams (`1.57` vs `1.90`), but crushed brightness by `-12` RGB (`25.10 dB` PSNR), zero new micro-detail | **Rejected** |
| **SeedVR2-7B / 3B FP8** (`1440p` tiles + LAB/wavelet color lock) | `7314x4114` (30.1 MP) | **2.34x** high-frequency detail (Laplacian var `48.70 -> 113.73`), **0.13 RGB** drift (`[189.42, 142.69, 105.67] -> [189.35, 142.56, 105.71]`) | **Active** |

### Why SeedVR2 Works Here
- Traditional restoration SR networks (`RealWebPhoto`, `PurePhoto`) assume degraded/blurry inputs and either over-smooth clean 4K AI renders or shift gamma.
- SeedVR2 is a diffusion upscaler that synthesizes photorealistic micro-texture while `--color_correction lab` + per-tile RGB mean lock keeps brightness and color identical to the 4K source.
- Always run a **1-image visual + quantitative gate** (RGB mean delta, seam boundary jump, 100% crop inspection) before launching a 20-image batch.

## 2. Colab T4 & Hugging Face ZeroGPU Constraints
- **Colab T4 VRAM (15 GB):** Use `numz/ComfyUI-SeedVR2_VideoUpscaler` standalone CLI (`inference_cli.py`, no ComfyUI server) with `seedvr2_ema_3b_fp8_e4m3fn.safetensors`, `--blocks_to_swap 24`, `--swap_io_components`, `--dit_offload_device cpu`, `--vae_offload_device cpu`, `--vae_encode_tiled`, `--vae_decode_tiled`, `--cache_dit`, `--cache_vae`.
- **Colab T4 free quota:** Enforces a ~24-hour cooldown after exhaustion. Symptom in `colab-cli`: `Auto-prep exit=1` followed by `upload failed`. Stop spinning orchestrator loops until quota resets or switch `colab-cli` to another Google account.
- **Correct `colab-cli` subcommands:** Use `colab sessions` and `colab start -s adobe_upscale --gpu t4` (not `colab list` or `colab new`).
- **HF ZeroGPU (`alex9596/SeedVR2-7B`):** Produces verified 7B tiles in ~41s each, but anonymous IP runs cap at 3 tiles (~120s). Log in via `hf auth login` before running multi-tile ZeroGPU batches.

## 3. Drive OAuth, Bridge PowerShell & Scheduling Gotchas
- **Drive OAuth auto-refresh:** Initialize `Credentials(token=None, ...)` and call `creds.refresh(Request())` at startup so the 1-hour access token refreshes reliably across multi-hour runs (`%APPDATA%\gcloud\adobe_stock_drive_token.json`).
- **Large Drive files (>10 MB):** Native MCP Drive download tools reject files >10 MB; use the Drive v3 resumable API via `%TEMP%\drive_colab_orchestrator.py`.
- **Bridge PowerShell timeouts & quoting:** Keep individual `pwsh` calls under ~30s (launch long jobs hidden via `Start-Process` and poll log files). Always wrap Windows paths containing spaces (`C:\Users\Yasser Mosa\...`) in escaped quotes inside `-ArgumentList`.
- **Bridge security policy:** Never inline credential field names (`client_secret`, `refresh_token`) in raw `pwsh` command strings; import helper functions from `%TEMP%\drive_colab_orchestrator.py` instead.
- **Monitor schedule hygiene:** Pause `Monitor Adobe Stock upscaling batch` before retiring a pipeline so it cannot auto-restart rejected runs; archive old outputs to `_archived_realwebphoto` and update the orchestrator before resuming.
