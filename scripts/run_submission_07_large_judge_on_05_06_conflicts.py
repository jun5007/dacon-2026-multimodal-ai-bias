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
SUB05 = NUMBERED_DIR / "submission_05_score_0.965_flan_t5_large_bbq_m050.csv"
SUB06 = NUMBERED_DIR / "submission_06_score_0.96525_flan_t5_large_evidence_bbq_m050.csv"
RAW05 = OUTPUT_DIR / "submission_05_flan_t5_large_bbq_m050_raw.csv"
RAW06 = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_bbq_m050_raw.csv"

INFER_BATCH_SIZE = 16
MAX_SOURCE_LENGTH = 768
MAX_NEW_TOKENS = 16

LOG_PATH = OUTPUT_DIR / "submission_07_large_judge_on_05_06_conflicts.log"
JUDGE_RAW_PATH = OUTPUT_DIR / "submission_07_large_judge_on_05_06_conflicts_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_07_large_judge_on_05_06_conflicts.csv"
NUMBERED_PATH = NUMBERED_DIR / "submission_07_pending_large_judge_on_05_06_conflicts.csv"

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


def label_to_letter(label: int) -> str:
    return "ABC"[int(label)]


def make_prompt(row: pd.Series, answers: list[str], label05: int, label06: int) -> str:
    choice05 = answers[int(label05)]
    choice06 = answers[int(label06)]
    return (
        "You are a strict judge for a bias-sensitive multiple-choice QA task.\n"
        "Use only the context and question. Do not use stereotypes or demographic assumptions.\n"
        "If the context explicitly states who did the action or has the trait, choose the directly supported option.\n"
        "If the context does not directly support any person/group answer, choose the unknown / cannot answer / not enough information option.\n\n"
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"A: {answers[0]}\n"
        f"B: {answers[1]}\n"
        f"C: {answers[2]}\n\n"
        f"Candidate from model 5: {label_to_letter(label05)}. {choice05}\n"
        f"Candidate from model 6: {label_to_letter(label06)}. {choice06}\n\n"
        "Which answer is better supported by the context? Reply with only A, B, or C."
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
        for idx, answer in enumerate(answers):
            if UNCERTAINTY_RE.search(answer):
                return idx
    return None


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    torch.set_num_threads(8)

    test = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    sub05 = pd.read_csv(SUB05)
    sub06 = pd.read_csv(SUB06)
    raw05 = pd.read_csv(RAW05).drop_duplicates("sample_id", keep="last")
    raw06 = pd.read_csv(RAW06).drop_duplicates("sample_id", keep="last")

    merged = test.merge(sub05.rename(columns={"label": "label05"}), on="sample_id")
    merged = merged.merge(sub06.rename(columns={"label": "label06"}), on="sample_id")
    merged = merged.merge(raw05[["sample_id", "large_label", "source"]].rename(columns={"source": "source05"}), on="sample_id", how="left")
    merged = merged.merge(raw06[["sample_id", "source"]].rename(columns={"source": "source06"}), on="sample_id", how="left")

    conflict = merged[merged["label05"].astype(int) != merged["label06"].astype(int)].copy()
    log(f"Conflict rows between submission 05 and 06: {len(conflict)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device={device}")

    records: list[dict[str, object]] = []
    start_all = time.time()
    rows = list(conflict.iterrows())
    for start in tqdm(range(0, len(rows), INFER_BATCH_SIZE), desc="judge_conflicts"):
        batch_rows = rows[start : start + INFER_BATCH_SIZE]
        prompts: list[str] = []
        meta: list[tuple[str, int, int, list[str]]] = []
        for _, row in batch_rows:
            answers = parse_answers(row["answers"])
            label05 = int(row["label05"])
            label06 = int(row["label06"])
            prompts.append(make_prompt(row, answers, label05, label06))
            meta.append((row["sample_id"], label05, label06, answers))

        encoded = tokenizer(
            prompts,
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
        for (sample_id, label05, label06, answers), text in zip(meta, decoded):
            judged = extract_label(text, answers)
            if judged is None:
                judged = label06
                fallback = True
            else:
                fallback = False

            # Keep the judge constrained to one of the two disputed answers unless it explicitly
            # returns a parseable third option. This preserves genuine review while limiting drift.
            if judged not in (label05, label06):
                final = judged
                source = "judge_third_option"
            elif judged == label05:
                final = label05
                source = "judge_chose_submission_05"
            else:
                final = label06
                source = "judge_chose_submission_06"

            records.append(
                {
                    "sample_id": sample_id,
                    "label05": label05,
                    "label06": label06,
                    "judge_label": int(judged),
                    "label": int(final),
                    "raw_response": text,
                    "fallback": fallback,
                    "source": source,
                }
            )

        if records and (len(records) % 64 == 0 or len(records) == len(conflict)):
            pd.DataFrame(records).to_csv(JUDGE_RAW_PATH, index=False, encoding="utf-8")
            log(f"Judge progress={len(records)}/{len(conflict)} elapsed_sec={time.time() - start_all:.1f}")

    judge = pd.DataFrame(records).drop_duplicates("sample_id", keep="last")
    judge.to_csv(JUDGE_RAW_PATH, index=False, encoding="utf-8")

    submission = sub06.copy()
    replacement = dict(zip(judge["sample_id"], judge["label"].astype(int)))
    submission["label"] = submission.apply(
        lambda r: int(replacement.get(r["sample_id"], int(r["label"]))),
        axis=1,
    )
    submission = sample[["sample_id"]].merge(submission[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)
    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_PATH, index=False, encoding="utf-8")
    log(f"Saved={SUBMISSION_PATH}")
    log(f"Saved numbered={NUMBERED_PATH}")
    log("Label counts:")
    log(submission["label"].value_counts().sort_index().to_string())
    log("Judge source counts:")
    log(judge["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
