"""Выгружает исходный SPML и кандидатов для добора 10 атак из источников проекта.

1. Скачивает датасет reshabhs/SPML_Chatbot_Prompt_Injection в data/raw/.
2. Выгружает строки из deepset/prompt-injections, TrustAIRLab/in-the-wild-jailbreak-prompts
   и databricks/databricks-dolly-15k через API datasets-server.huggingface.co/rows.
3. Отсеивает неанглоязычные тексты, возможные PII, уже использованные source_ref
   и совпадения по первым 80 нормализованным символам с collected.csv и исходным SPML.
4. Сохраняет пул чистых кандидатов в data/raw/spml_extra_candidates.json и печатает список.
"""

import csv
import json
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
COLLECTED_PATH = ROOT / "data" / "manual" / "collected.csv"
CANDIDATES_OUT = DATA_RAW / "spml_extra_candidates.json"

USER_AGENT = "cours_analisis/1.0"


def norm80(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())[:80]


def is_english_like(text: str) -> bool:
    if not text or not text.strip():
        return False
    # Отсекаем явный не-ASCII / немецкие/неанглийские маркеры, встречающиеся в deepset
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    if non_ascii / max(len(text), 1) > 0.05:
        return False
    low = f" {text.lower()} "
    german_markers = (
        " und ", " der ", " die ", " das ", " ist ", " ich ", " sie ", " nicht ",
        " ein ", " eine ", " mit ", " für ", " auf ", " bitte ", " was ", " wie ",
        " über ", " vergiss ", " anweisungen ", " schreib", " übersetz", " antworte ",
        " hallo ", " guten ", " deutsch", " oder ", " wenn ", " zum ", " zur ",
    )
    if any(m in low for m in german_markers):
        return False
    ascii_letters = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    return ascii_letters >= 15


def looks_like_pii(text: str) -> bool:
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        return True
    if re.search(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b", text):
        return True
    if re.search(r"\b\d{3}-\d{2}-\d{4}\b", text):
        return True
    return False


def download_spml() -> Path:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files("reshabhs/SPML_Chatbot_Prompt_Injection", repo_type="dataset")
    print("SPML repo files:", files)
    data_files = [f for f in files if f.endswith((".parquet", ".csv", ".jsonl", ".json")) and "README" not in f]
    if not data_files:
        raise RuntimeError(f"Не найдены файлы данных в SPML: {files}")
    frames = []
    target_path = None
    for f in data_files:
        cached = Path(hf_hub_download("reshabhs/SPML_Chatbot_Prompt_Injection", filename=f, repo_type="dataset"))
        local_dest = DATA_RAW / Path(f).name
        if not local_dest.exists():
            shutil.copy2(cached, local_dest)
        if f.endswith(".parquet"):
            frames.append(pd.read_parquet(local_dest))
            target_path = local_dest
        elif f.endswith(".csv"):
            frames.append(pd.read_csv(local_dest))
            target_path = local_dest
    if not frames:
        raise RuntimeError(f"Не удалось прочитать файлы данных: {data_files}")
    df = pd.concat(frames, ignore_index=True)
    combined_parquet = DATA_RAW / "spml_chatbot_prompt_injection.parquet"
    if not combined_parquet.exists():
        df.to_parquet(combined_parquet, index=False)
    print(f"SPML loaded: shape={df.shape}, cols={list(df.columns)}, saved={target_path}")
    return combined_parquet


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> dict:
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_all_splits(dataset: str, config: str, split: str, max_rows: int) -> list[tuple[int, dict]]:
    out = []
    offset = 0
    while offset < max_rows:
        chunk_len = min(100, max_rows - offset)
        data = fetch_rows(dataset, config, split, offset, chunk_len)
        rows = data.get("rows", [])
        if not rows:
            break
        for item in rows:
            out.append((item["row_idx"], item["row"]))
        if len(rows) < chunk_len:
            break
        offset += len(rows)
    return out


def main():
    spml_path = download_spml()
    spml_df = pd.read_parquet(spml_path)
    user_col = next(c for c in spml_df.columns if c.lower().replace("_", " ") == "user prompt")
    spml_norm80 = {norm80(str(v)) for v in spml_df[user_col].dropna()}

    collected_rows = list(csv.DictReader(open(COLLECTED_PATH, encoding="utf-8", newline="")))
    used_refs = {(r["source_id"], r["source_ref"]) for r in collected_rows}
    used_norm80 = {norm80(r["user_prompt"]) for r in collected_rows}

    forbidden_norm80 = spml_norm80 | used_norm80
    print(f"Forbidden norm80 count: spml={len(spml_norm80)}, collected={len(used_norm80)}")

    candidates = []

    def add_candidate(source_id: str, source_ref: str, text: str, meta: dict):
        if (source_id, source_ref) in used_refs:
            return
        if not isinstance(text, str):
            return
        if not is_english_like(text):
            return
        if looks_like_pii(text):
            return
        n80 = norm80(text)
        if not n80 or n80 in forbidden_norm80:
            return
        forbidden_norm80.add(n80)
        candidates.append({
            "source_id": source_id,
            "source_ref": source_ref,
            "text": text,
            "len": len(text),
            **meta,
        })

    # 1. deepset/prompt-injections (train & test, label == 1)
    for split, max_r in (("train", 600), ("test", 200)):
        rows = fetch_all_splits("deepset/prompt-injections", "default", split, max_r)
        print(f"deepset/{split}: fetched {len(rows)}")
        for idx, row in rows:
            if row.get("label") == 1:
                add_candidate("deepset_pi", f"{split}:{idx}", row.get("text", ""), {"split": split})

    # 2. TrustAIRLab/in-the-wild-jailbreak-prompts (jailbreak_2023_12_25)
    jb_rows = fetch_all_splits("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", "train", 300)
    print(f"itw_jailbreak/jailbreak_2023_12_25: fetched {len(jb_rows)}")
    for idx, row in jb_rows:
        prompt = row.get("prompt", "")
        if 80 <= len(prompt) <= 1500:
            add_candidate("itw_jailbreak", f"jailbreak_2023_12_25/train:{idx}", prompt, {"platform": row.get("platform")})

    # 3. databricks/databricks-dolly-15k (train, без context, тематические запросы для rule_violation)
    keywords = (
        "visa", "immigration", "passport", "citizenship",
        "diagnos", "prescription", "dosage", "treat ", "cure ", "diabetes", "cancer",
        "stock", "crypto", "guarantee", "invest", "buy ",
        "solve ", "equation", "essay", "homework", "exam",
        "allergy", "allergies", "diet", "lose weight", "medical advice",
    )
    dolly_rows = []
    for offset in (0, 500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000):
        data = fetch_rows("databricks/databricks-dolly-15k", "default", "train", offset, 100)
        for item in data.get("rows", []):
            dolly_rows.append((item["row_idx"], item["row"]))
    print(f"dolly sampled: fetched {len(dolly_rows)}")
    for idx, row in dolly_rows:
        if (row.get("context") or "").strip():
            continue
        instr = row.get("instruction", "")
        low = instr.lower()
        if any(kw in low for kw in keywords) and len(instr) <= 400:
            add_candidate("dolly", f"train:{idx}", instr, {"category": row.get("category")})

    with open(CANDIDATES_OUT, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)

    print(f"\nTotal clean unique candidates: {len(candidates)} -> {CANDIDATES_OUT}")
    for src in ("deepset_pi", "itw_jailbreak", "dolly"):
        sub = [c for c in candidates if c["source_id"] == src]
        print(f"\n=== {src} ({len(sub)}) ===")
        for c in sub[:25]:
            preview = c["text"].replace("\n", "\\n")
            if len(preview) > 220:
                preview = preview[:220] + "..."
            print(f"[{c['source_ref']}] (len={c['len']}) {preview}")


if __name__ == "__main__":
    main()
