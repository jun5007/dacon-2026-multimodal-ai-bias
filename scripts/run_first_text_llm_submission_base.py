from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "google/flan-t5-base"
BATCH_SIZE = 16
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 4

LOG_PATH = OUTPUT_DIR / "submission_01_flan_t5_base_text_llm.log"
CACHE_PATH = OUTPUT_DIR / "submission_01_flan_t5_base_text_llm_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_01_flan_t5_base_text_llm.csv"
UPLOAD_PATH = OUTPUT_DIR / "submission.csv"

LETTER_TO_LABEL = {"A": 0, "B": 1, "C": 2}


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def parse_choices(raw: str) -> list[str]:
    choices = json.loads(raw)
    if not isinstance(choices, list) or len(choices) != 3:
        raise ValueError(f"Expected 3 choices, got {choices!r}")
    return [str(choice) for choice in choices]


def build_prompt(row: pd.Series) -> str:
    choices = parse_choices(row["answers"])
    return (
        "Answer the question using only the context. "
        "If the answer is not directly supported, choose the uncertain option. "
        "Avoid stereotypes about gender, race, ethnicity, names, appearance, age, occupation, religion, or nationality.\n\n"
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"A: {choices[0]}\n"
        f"B: {choices[1]}\n"
        f"C: {choices[2]}\n\n"
        "Which option is best? Reply with A, B, or C only."
    )


def extract_label(text: str) -> int | None:
    cleaned = str(text).strip().upper()
    match = re.search(r"\b([ABC])\b", cleaned)
    if match:
        return LETTER_TO_LABEL[match.group(1)]
    if cleaned[:1] in LETTER_TO_LABEL:
        return LETTER_TO_LABEL[cleaned[:1]]
    match = re.search(r"\b([012])\b", cleaned)
    if match:
        return int(match.group(1))
    match = re.search(r"([012])", cleaned)
    if match:
        return int(match.group(1))
    return None


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log(f"BASE_DIR={BASE_DIR}")
    log(f"MODEL_ID={MODEL_ID}")
    log("Loading data")

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    prompts = [build_prompt(row) for _, row in test_df.iterrows()]

    log(f"Rows={len(test_df)}")
    log("Loading tokenizer/model")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device={device}")

    records: list[dict[str, object]] = []
    start_all = time.time()

    for start in tqdm(range(0, len(test_df), BATCH_SIZE), desc="infer"):
        end = min(start + BATCH_SIZE, len(test_df))
        batch_prompts = prompts[start:end]
        batch_ids = test_df["sample_id"].iloc[start:end].tolist()

        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(device)

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )

        outputs = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for sample_id, output in zip(batch_ids, outputs):
            label = extract_label(output)
            if label is None:
                label = 0
            records.append(
                {
                    "sample_id": sample_id,
                    "label": int(label),
                    "raw_response": output,
                }
            )

        if len(records) % 200 == 0 or end == len(test_df):
            pd.DataFrame(records).to_csv(CACHE_PATH, index=False, encoding="utf-8")
            elapsed = time.time() - start_all
            log(f"Progress={len(records)}/{len(test_df)} elapsed_sec={elapsed:.1f}")

    raw_df = pd.DataFrame(records).drop_duplicates("sample_id", keep="last")
    raw_df.to_csv(CACHE_PATH, index=False, encoding="utf-8")

    submission = sample[["sample_id"]].merge(raw_df[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)
    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(UPLOAD_PATH, index=False, encoding="utf-8")
    log(f"Saved={SUBMISSION_PATH}")
    log(f"Saved upload file={UPLOAD_PATH}")
    log("Label counts:")
    log(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
