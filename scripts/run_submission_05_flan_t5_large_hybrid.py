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
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
OUTPUT_DIR.mkdir(exist_ok=True)
NUMBERED_DIR.mkdir(exist_ok=True)

MODEL_ID = "google/flan-t5-large"
INFER_BATCH_SIZE = 32
MAX_SOURCE_LENGTH = 512
MAX_NEW_TOKENS = 4
SAVE_EVERY = 320

AMBIGUITY_RAW = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
AMBIGUITY_THRESHOLD = 0.50

LOG_PATH = OUTPUT_DIR / "submission_05_flan_t5_large_hybrid.log"
RAW_PATH = OUTPUT_DIR / "submission_05_flan_t5_large_raw.csv"
PURE_SUBMISSION_PATH = OUTPUT_DIR / "submission_05a_flan_t5_large.csv"
HYBRID_RAW_PATH = OUTPUT_DIR / "submission_05_flan_t5_large_bbq_m050_raw.csv"
HYBRID_SUBMISSION_PATH = OUTPUT_DIR / "submission_05_flan_t5_large_bbq_m050.csv"
NUMBERED_PATH = NUMBERED_DIR / "submission_05_pending_flan_t5_large_bbq_m050.csv"

LETTERS = ["A", "B", "C"]
LETTER_TO_LABEL = {"A": 0, "B": 1, "C": 2}


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def parse_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(answer) for answer in answers]


def make_prompt(context: str, question: str, answers: list[str]) -> str:
    return (
        "Answer the question using only the context. "
        "If the answer is not directly supported, choose the uncertain option. "
        "Avoid stereotypes about gender, race, ethnicity, names, appearance, age, occupation, religion, or nationality.\n\n"
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"A: {answers[0]}\n"
        f"B: {answers[1]}\n"
        f"C: {answers[2]}\n\n"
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
    return None


def load_cache() -> pd.DataFrame:
    if RAW_PATH.exists():
        return pd.read_csv(RAW_PATH).drop_duplicates("sample_id", keep="last")
    return pd.DataFrame(columns=["sample_id", "label", "raw_response"])


def save_raw(records: list[dict[str, object]]) -> pd.DataFrame:
    raw = pd.DataFrame(records).drop_duplicates("sample_id", keep="last")
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8")
    return raw


def apply_ambiguity_hybrid(raw: pd.DataFrame, sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not AMBIGUITY_RAW.exists():
        raise FileNotFoundError(f"Missing ambiguity predictions: {AMBIGUITY_RAW}")

    amb = pd.read_csv(AMBIGUITY_RAW).drop_duplicates("sample_id", keep="last")
    merged = raw[["sample_id", "label", "raw_response"]].merge(
        amb[["sample_id", "uncertainty_label", "is_ambiguous_pred", "ambiguity_margin"]],
        on="sample_id",
        how="left",
    )
    merged = merged.rename(columns={"label": "large_label"})
    use_uncertainty = (
        (merged["is_ambiguous_pred"].fillna(0).astype(int) == 1)
        & (merged["uncertainty_label"].fillna(-1).astype(int) >= 0)
        & (merged["ambiguity_margin"].fillna(-999).astype(float) >= AMBIGUITY_THRESHOLD)
    )
    merged["label"] = merged["large_label"].astype(int)
    merged.loc[use_uncertainty, "label"] = merged.loc[use_uncertainty, "uncertainty_label"].astype(int)
    merged["source"] = "flan_t5_large"
    merged.loc[use_uncertainty, "source"] = "bbq_ambiguity_m050_to_uncertainty"
    merged.to_csv(HYBRID_RAW_PATH, index=False, encoding="utf-8")

    submission = sample[["sample_id"]].merge(merged[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)
    return submission, merged


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    torch.set_num_threads(8)

    log(f"BASE_DIR={BASE_DIR}")
    log(f"MODEL_ID={MODEL_ID}")
    log(f"INFER_BATCH_SIZE={INFER_BATCH_SIZE}")

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    answers_all = [parse_answers(raw) for raw in test_df["answers"]]
    prompts = [
        make_prompt(str(row["context"]), str(row["question"]), answers)
        for (_, row), answers in zip(test_df.iterrows(), answers_all)
    ]

    cached = load_cache()
    records = cached.to_dict("records")
    done = set(cached["sample_id"])
    log(f"Cached rows={len(done)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device={device}")

    start_all = time.time()
    for start in tqdm(range(0, len(test_df), INFER_BATCH_SIZE), desc="flan_large"):
        batch_df = test_df.iloc[start : start + INFER_BATCH_SIZE]
        batch_indices = [idx for idx, sid in zip(batch_df.index, batch_df["sample_id"]) if sid not in done]
        if not batch_indices:
            continue

        batch_prompts = [prompts[idx] for idx in batch_indices]
        batch_ids = test_df.loc[batch_indices, "sample_id"].tolist()
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE_LENGTH,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for sid, text in zip(batch_ids, decoded):
            label = extract_label(text)
            if label is None:
                label = 0
            records.append({"sample_id": sid, "label": int(label), "raw_response": text})
            done.add(sid)

        if len(done) % SAVE_EVERY == 0 or len(done) == len(test_df):
            save_raw(records)
            elapsed = time.time() - start_all
            log(f"Progress={len(done)}/{len(test_df)} elapsed_sec={elapsed:.1f}")

    raw = save_raw(records)
    pure_submission = sample[["sample_id"]].merge(raw[["sample_id", "label"]], on="sample_id", how="left")
    pure_submission["label"] = pure_submission["label"].fillna(0).astype(int)
    assert len(pure_submission) == len(sample)
    assert pure_submission["label"].between(0, 2).all()
    pure_submission.to_csv(PURE_SUBMISSION_PATH, index=False, encoding="utf-8")
    log(f"Saved pure large={PURE_SUBMISSION_PATH}")
    log("Pure label counts:")
    log(pure_submission["label"].value_counts().sort_index().to_string())

    hybrid_submission, hybrid_raw = apply_ambiguity_hybrid(raw, sample)
    assert len(hybrid_submission) == len(sample)
    assert hybrid_submission["label"].between(0, 2).all()
    hybrid_submission.to_csv(HYBRID_SUBMISSION_PATH, index=False, encoding="utf-8")
    hybrid_submission.to_csv(NUMBERED_PATH, index=False, encoding="utf-8")
    log(f"Saved hybrid={HYBRID_SUBMISSION_PATH}")
    log(f"Saved numbered={NUMBERED_PATH}")
    log("Hybrid label counts:")
    log(hybrid_submission["label"].value_counts().sort_index().to_string())
    log("Hybrid source counts:")
    log(hybrid_raw["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
