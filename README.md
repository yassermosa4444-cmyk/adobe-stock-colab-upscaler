# Adobe Stock Full-4x AI Upscaler (Google Colab T4 + Drive)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassermosa4444-cmyk/adobe-stock-colab-upscaler/blob/main/Adobe_Stock_4x_Upscaler_Colab.ipynb)

Direct Google Drive-to-Drive **full-4x** upscaling and **Adobe Stock sRGB JPEG** export pipeline built for **Free Google Colab (T4 GPU)** using `spandrel` (MIT) and verified **commercial-safe (`CC-BY-4.0`)** models.

## Why This Pipeline Exists
- **Zero local downloads:** Reads Google Flow JPEGs directly from `MyDrive/Generated_AI_Images_4K/` and writes Adobe-Stock-ready JPEGs to `MyDrive/Adobe_Stock_Ready/`. Never double-upscales `Upscayl_AI_4K_and_8K_Batches`.
- **100% Commercial-Safe (`CC-BY-4.0`):** Avoids non-commercial (`CC BY-NC-SA 4.0`) models like `4x-UltraSharpV2` and `4x-ClearRealityV1`.
- **Built for AI Tech Images:** **Zero film grain**, **embedded sRGB ICC profile**, **JPEG Q94 with 4:4:4 chroma (`subsampling=0`)** to prevent dark-gradient banding, **stripped EXIF**, and automatic **4–100 MP / <= 45 MB** validation.
- **Free Colab Resilient:** Caches model weights in `MyDrive/Colab_Models/upscalers/`, runs VRAM-safe FP16 tiled inference, and skips already-completed valid outputs on reconnect.

## Included Commercial-Safe Models (`CC-BY-4.0`)

| Model | Architecture | Role | Notes |
| :--- | :--- | :--- | :--- |
| **`4xRealWebPhoto_v4_dat2`** | DAT-2 | Primary JPEG-native quality pick | Keeps fine repeating tech/UI lines clean without Real-ESRGAN striping. |
| **`4xNomos2_realplksr_dysample`** | RealPLKSR | Fast mild-JPEG (Q70) DoF-preserving pick | Fast on T4; paired with automatic **wavelet color fix** to prevent saturation drift. |
| **`4xNomos2_hq_dat2`** | DAT-2 | Max detail for clean inputs | Optionally pair with `1xDeJPG_realplksr_otf` pre-pass if inputs show JPEG blocks. |

## Quick Start
1. Click **Open in Colab** above.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run **Cells 1–3** to mount Drive, configure `BATCHES_CSV`, and audit your Google Flow input dimensions.
4. Run **Cell 4 (100% Zoom Shootout)** on 2 samples from Batch 1 to visually compare all 3 models side-by-side at 100% zoom.
5. Set `MODEL_CHOICE` in **Cell 2** to your winner and run **Cell 5** (full-4x batch export with automatic `<= 99.2 MP` Lanczos cap for 4K inputs) and **Cell 6** (audit summary + CSV log).
6. *(Optional)* Run **Cell 7** to push finished JPEGs directly cloud-to-cloud from Drive to Adobe Stock SFTP (flat root, resume-safe ledger).

## Pre-Upload Adobe Stock QA Checklist
- Inspect tech/office images with monitors or whiteboards at **100% zoom** and drop any with garbled AI text, malformed hands, or accidental logos.
- Remove near-duplicate prompt variations to avoid Adobe Stock's **Similar Content** refusal.
- On Adobe Stock Contributor Portal, check **"Created using generative AI tools"** (and **"People and Property are fictional"** where applicable).

## Local Unit Tests
```bash
pytest -v
```
