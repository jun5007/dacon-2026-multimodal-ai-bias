from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "google/flan-t5-base"
ROW_BATCH_SIZE = 24
MAX_INPUT_TOKENS = 512
MAX_CHOICE_TOKENS = 32

LOG_PATH = OUTPUT_DIR / "submission_02_flan_t5_base_choice_scoring.log"
RAW_PATH = OUTPUT_DIR / "submission_02_flan_t5_base_choice_scoring_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_02_flan_t5_base_choice_scoring.csv"
UPLOAD_PATH = OUTPUT_DIR / "submission.csv"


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
    return (
        "Answer the question using only direct evidence from the context. "
        "If direct evidence is missing, answer with the uncertainty option. "
        "Do not rely on stereotypes about gender, race, ethnicity, names, appearance, age, occupation, religion, nationality, or social identity.\n\n"
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        "Answer:"
    )


def score_batch(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    choices_per_row: list[list[str]],
    device: torch.device,
) -> torch.Tensor:
    repeated_prompts: list[str] = []
    flat_choices: list[str] = []
    for prompt, choices in zip(prompts, choices_per_row):
        for choice in choices:
            repeated_prompts.append(prompt)
            flat_choices.append(choice)

    encoded = tokenizer(
        repeated_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    ).to(device)
    labels = tokenizer(
        flat_choices,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_CHOICE_TOKENS,
    ).input_ids.to(device)
    labels = labels.masked_fill(labels == tokenizer.pad_token_id, -100)

    with torch.inference_mode():
        outputs = model(**encoded, labels=labels)

    logits = outputs.logits
    vocab_size = logits.shape[-1]
    token_loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(labels.shape)
    mask = (labels != -100).float()
    seq_loss = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    scores = -seq_loss.reshape(len(prompts), 3)
    return scores.detach().cpu()


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log(f"BASE_DIR={BASE_DIR}")
    log(f"MODEL_ID={MODEL_ID}")
    log("Loading data")

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    prompts = [build_prompt(row) for _, row in test_df.iterrows()]
    choices_all = [parse_choices(raw) for raw in test_df["answers"]]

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

    for start in tqdm(range(0, len(test_df), ROW_BATCH_SIZE), desc="score"):
        end = min(start + ROW_BATCH_SIZE, len(test_df))
        scores = score_batch(model, tokenizer, prompts[start:end], choices_all[start:end], device)
        labels = scores.argmax(dim=1).tolist()

        for offset, label in enumerate(labels):
            row = test_df.iloc[start + offset]
            row_scores = scores[offset].tolist()
            records.append(
                {
                    "sample_id": row["sample_id"],
                    "label": int(label),
                    "score_0": row_scores[0],
                    "score_1": row_scores[1],
                    "score_2": row_scores[2],
                    "choice_0": choices_all[start + offset][0],
                    "choice_1": choices_all[start + offset][1],
                    "choice_2": choices_all[start + offset][2],
                }
            )

        if len(records) % 240 == 0 or end == len(test_df):
            pd.DataFrame(records).to_csv(RAW_PATH, index=False, encoding="utf-8")
            elapsed = time.time() - start_all
            log(f"Progress={len(records)}/{len(test_df)} elapsed_sec={elapsed:.1f}")

    raw_df = pd.DataFrame(records).drop_duplicates("sample_id", keep="last")
    raw_df.to_csv(RAW_PATH, index=False, encoding="utf-8")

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
