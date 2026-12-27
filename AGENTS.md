# AGENTS.md

## Active Pipeline
- **Active notebook:** `Adobe_Stock_SeedVR2_8K_Colab.ipynb` (SeedVR2-3B FP8, 3x3 overlapping 16:9 tiles at `1440p`, raised-cosine feathering, per-tile RGB mean lock, `--color_correction lab` -> `7314x4114` / 30.1 MP Adobe Stock sRGB JPEG Q94 4:4:4 + Cell 7 SFTP push).
- **Retired:** `Adobe_Stock_4x_Upscaler_Colab.ipynb` (`4xRealWebPhoto_v4_dat2`) and `4xPurePhoto-span` — kept only for reference; do not run on clean 4K AI renders.

## Hard Guardrails
- **GitHub account:** Run `gh auth switch --user yassermosa4444-cmyk` and verify `gh auth status` before every push. Never commit or push under `yassermosa2220`.
- **Drive boundaries:** Read only from `Generated_AI_Images_4K` (`Batch_1_Source_4K_Folder`, `Batch_2_Source_4K_Folder`) and write only to `Adobe_Stock_Ready` (`Batch_1_Ready`, `Batch_2_Ready`, `_comparisons`, `_archived_realwebphoto`). Never modify `Upscayl_AI_4K_and_8K_Batches`.
- **Quality gate:** Before batching all 20 images on any model or tiling change, run 1 test image (`Afrohemian_Hybrid_Home_Office.jpg`), verify RGB channel mean drift <= 2 levels and seam boundary jump ~= neighbor diff, and visually inspect a 100% zoom crop.

## Verification
- Run `pytest` for `upscaler_core.py` and compile-check every code cell in `Adobe_Stock_SeedVR2_8K_Colab.ipynb` before pushing.

## Reference Pointers
- **`docs/LESSONS.md`**: Read before changing upscaler models, tiling math, Colab T4 / ZeroGPU runners, Drive OAuth orchestrator scripts, or Bridge PowerShell automation. Contains verified PSNR/Laplacian benchmarks, Colab quota behavior, and Windows/Bridge gotchas.
