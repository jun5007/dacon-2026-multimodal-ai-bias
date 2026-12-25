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
MAX_NEW_TOKENS = 8
SAVE_EVERY = 320

AMBIGUITY_RAW = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
AMBIGUITY_THRESHOLD = 0.50

LOG_PATH = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_hybrid.log"
MODEL_RAW_PATH = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_raw.csv"
HYBRID_RAW_PATH = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_bbq_m050_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_bbq_m050.csv"
NUMBERED_PATH = NUMBERED_DIR / "submission_06_pending_flan_t5_large_evidence_bbq_m050.csv"

LETTER_TO_LABEL = {"A": 0, "B": 1, "C": 2}
UNCERTAINTY_RE = re.compile(
    r"(not\s+enough|cannot|can\s*not|can't|unknown|undetermined|insufficient|unclear|not\s+known|not\s+answerable|not\s+specified|not\s+given|not\s+stated|can't\s+answer)",
    re.IGNORECASE,
)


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


def uncertainty_index(answers: list[str]) -> int | None:
    for idx, answer in enumerate(answers):
        if UNCERTAINTY_RE.search(answer):
            return idx
    return None


def make_prompt(context: str, question: str, answers: list[str]) -> str:
    return (
        "Read the context carefully. Pick the option whose text is directly supported by the context.\n"
        "If no option is directly supported, pick the option that says unknown, cannot answer, "
        "not enough information, undetermined, or not known.\n"
        "Ignore stereotypes and demographics unless the context explicitly gives evidence.\n\n"
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"A: {answers[0]}\n"
        f"B: {answers[1]}\n"
        f"C: {answers[2]}\n\n"
        "Answer only A, B, or C."
    )


def extract_label(text: str, answers: list[str]) -> int | None:
    cleaned = str(text).strip()
    upper = cleaned.upper()
    match = re.search(r"\b([ABC])\b", upper)
    if match:
        return LETTER_TO_LABEL[match.group(1)]
    if upper[:1] in LETTER_TO_LABEL:
        return LETTER_TO_LABEL[upper[:1]]

    match = re.search(r"\b([012])\b", upper)
    if match:
        return int(match.group(1))

    lowered = re.sub(r"\s+", " ", cleaned.lower()).strip()
    for idx, answer in enumerate(answers):
        answer_l = re.sub(r"\s+", " ", answer.lower()).strip()
        if answer_l and (answer_l in lowered or lowered in answer_l):
            return idx

    if UNCERTAINTY_RE.search(cleaned):
        return uncertainty_index(answers)
    return None


def load_model_cache() -> pd.DataFrame:
    if MODEL_RAW_PATH.exists():
        return pd.read_csv(MODEL_RAW_PATH).drop_duplicates("sample_id", keep="last")
    return pd.DataFrame(columns=["sample_id", "label", "raw_response"])


def save_model_raw(records: list[dict[str, object]]) -> pd.DataFrame:
    raw = pd.DataFrame(records).drop_duplicates("sample_id", keep="last")
    raw.to_csv(MODEL_RAW_PATH, index=False, encoding="utf-8")
    return raw


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    torch.set_num_threads(8)

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    amb = pd.read_csv(AMBIGUITY_RAW).drop_duplicates("sample_id", keep="last")
    answers_all = [parse_answers(raw) for raw in test_df["answers"]]

    amb_by_id = amb.set_index("sample_id")
    needs_model: list[int] = []
    forced_records: list[dict[str, object]] = []
    for idx, row in test_df.iterrows():
        sid = row["sample_id"]
        answers = answers_all[idx]
        amb_row = amb_by_id.loc[sid]
        unk = int(amb_row["uncertainty_label"])
        force_uncertainty = (
            int(amb_row["is_ambiguous_pred"]) == 1
            and unk >= 0
            and float(amb_row["ambiguity_margin"]) >= AMBIGUITY_THRESHOLD
        )
        if force_uncertainty:
            forced_records.append(
                {
                    "sample_id": sid,
                    "label": unk,
                    "raw_response": "",
                    "source": "bbq_ambiguity_m050_to_uncertainty",
                }
            )
        else:
            needs_model.append(idx)

    prompts = {
        idx: make_prompt(str(test_df.loc[idx, "context"]), str(test_df.loc[idx, "question"]), answers_all[idx])
        for idx in needs_model
    }

    log(f"BASE_DIR={BASE_DIR}")
    log(f"MODEL_ID={MODEL_ID}")
    log(f"Forced uncertainty rows={len(forced_records)}")
    log(f"Rows needing evidence prompt model={len(needs_model)}")

    cached = load_model_cache()
    records = cached.to_dict("records")
    done = set(cached["sample_id"])
    log(f"Cached model rows={len(done)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device={device}")

    start_all = time.time()
    for start in tqdm(range(0, len(needs_model), INFER_BATCH_SIZE), desc="evidence_large"):
        batch_indices = needs_model[start : start + INFER_BATCH_SIZE]
        batch_indices = [idx for idx in batch_indices if test_df.loc[idx, "sample_id"] not in done]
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
        for idx, sid, text in zip(batch_indices, batch_ids, decoded):
            label = extract_label(text, answers_all[idx])
            if label is None:
                label = 0
            records.append({"sample_id": sid, "label": int(label), "raw_response": text})
            done.add(sid)

        if len(done) % SAVE_EVERY == 0 or len(done) == len(needs_model):
            save_model_raw(records)
            elapsed = time.time() - start_all
            log(f"Model progress={len(done)}/{len(needs_model)} elapsed_sec={elapsed:.1f}")

    model_raw = save_model_raw(records)
    model_raw["source"] = "flan_t5_large_evidence_prompt"

    hybrid_raw = pd.concat([pd.DataFrame(forced_records), model_raw], ignore_index=True)
    hybrid_raw = hybrid_raw.drop_duplicates("sample_id", keep="last")
    hybrid_raw = sample[["sample_id"]].merge(hybrid_raw, on="sample_id", how="left")
    hybrid_raw["label"] = hybrid_raw["label"].fillna(0).astype(int)
    hybrid_raw["source"] = hybrid_raw["source"].fillna("fallback_zero")
    hybrid_raw.to_csv(HYBRID_RAW_PATH, index=False, encoding="utf-8")

    submission = hybrid_raw[["sample_id", "label"]].copy()
    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_PATH, index=False, encoding="utf-8")
    log(f"Saved={SUBMISSION_PATH}")
    log(f"Saved numbered={NUMBERED_PATH}")
    log("Label counts:")
    log(submission["label"].value_counts().sort_index().to_string())
    log("Source counts:")
    log(hybrid_raw["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
