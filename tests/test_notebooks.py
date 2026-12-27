"""Automated syntax and guardrail checks for Colab notebooks."""

import json
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(REPO_ROOT.glob("*.ipynb"))


def _strip_colab_magics(source: str) -> str:
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            cleaned.append("pass")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_valid_json_and_compilable_cells(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat", 0) >= 4
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells, f"{nb_path.name} must contain at least one code cell"
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        compile(_strip_colab_magics(src), f"{nb_path.name}#cell_{idx}", "exec")


def test_seedvr2_notebook_guardrails():
    nb_path = REPO_ROOT / "Adobe_Stock_SeedVR2_8K_Colab.ipynb"
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    assert "seedvr2_ema_3b_fp8_e4m3fn.safetensors" in raw
    assert "--color_correction" in raw
    assert "createProfile('sRGB')" in raw
    assert "sftp.contributor.adobestock.com" in raw
