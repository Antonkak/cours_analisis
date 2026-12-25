"""Скачивает TurnBench — Dev Set в data/raw/turnbench/ (около 4,2 ГБ, не в git).

Нужно принять условия на странице датасета и войти в Hugging Face: hf auth login.
Запуск: python scripts/download_turnbench.py
"""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "turnbench"

if __name__ == "__main__":
    snapshot_download("mundo-ai/turn-benchmark-dev", repo_type="dataset", local_dir=OUT,
                      allow_patterns=["data/*", "README.md", "LICENSE"])
    print(f"готово: {OUT}")
