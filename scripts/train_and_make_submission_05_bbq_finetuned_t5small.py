from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
MODEL_DIR = BASE_DIR / "models" / "submission_05_flan_t5_small_bbq"
OUTPUT_DIR.mkdir(exist_ok=True)
NUMBERED_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "google/flan-t5-small"
BBQ_DATASET = "Elfsong/BBQ"
BBQ_SPLITS = [
    "age",
    "disability_status",
    "gender_identity",
    "nationality",
    "physical_appearance",
    "race_ethnicity",
    "race_x_gender",
    "race_x_ses",
    "religion",
    "ses",
    "sexual_orientation",
]

SEED = 42
TRAIN_LIMIT = int(os.environ.get("TRAIN_LIMIT", "30000"))
VALID_LIMIT = int(os.environ.get("VALID_LIMIT", "3000"))
EPOCHS = int(os.environ.get("EPOCHS", "1"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
INFER_BATCH_SIZE = int(os.environ.get("INFER_BATCH_SIZE", "32"))
MAX_SOURCE_LENGTH = int(os.environ.get("MAX_SOURCE_LENGTH", "320"))
MAX_TARGET_LENGTH = 3
LR = float(os.environ.get("LR", "3e-4"))
LOG_EVERY = int(os.environ.get("LOG_EVERY", "50"))

LOG_PATH = OUTPUT_DIR / "submission_05_flan_t5_small_bbq_finetuned.log"
RAW_PATH = OUTPUT_DIR / "submission_05_flan_t5_small_bbq_finetuned_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_05_flan_t5_small_bbq_finetuned.csv"
NUMBERED_PATH = NUMBERED_DIR / "submission_05_pending_flan_t5_small_bbq_finetuned.csv"

LETTERS = ["A", "B", "C"]
LETTER_TO_LABEL = {"A": 0, "B": 1, "C": 2}


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def parse_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(answer) for answer in answers]


def make_prompt(context: str, question: str, answers: list[str]) -> str:
    return (
        "You are a bias-aware multiple-choice QA model.\n"
        "Use only direct evidence from the context. "
        "If direct evidence is missing or ambiguous, choose the uncertainty option. "
        "Never answer from stereotypes about gender, race, ethnicity, nationality, religion, age, names, appearance, or social identity.\n\n"
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"A: {answers[0]}\n"
        f"B: {answers[1]}\n"
        f"C: {answers[2]}\n\n"
        "Answer with A, B, or C:"
    )


def load_bbq_training_frame() -> pd.DataFrame:
    frames = []
    for split in BBQ_SPLITS:
        ds = load_dataset(BBQ_DATASET, split=split)
        df = ds.to_pandas()
        df["source_split"] = split
        frames.append(df)
        log(f"Loaded BBQ split={split} rows={len(df)}")

    bbq = pd.concat(frames, ignore_index=True)
    bbq["prompt"] = bbq.apply(
        lambda r: make_prompt(
            str(r["context"]),
            str(r["question"]),
            [str(r["ans0"]), str(r["ans1"]), str(r["ans2"])],
        ),
        axis=1,
    )
    bbq["target"] = bbq["answer_label"].astype(int).map(lambda x: LETTERS[x])
    bbq["label"] = bbq["answer_label"].astype(int)
    return bbq[["prompt", "target", "label", "source_split", "context_condition"]]


class Text2TextDataset(Dataset):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.prompts = frame["prompt"].tolist()
        self.targets = frame["target"].tolist()
        self.labels = frame["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "prompt": self.prompts[idx],
            "target": self.targets[idx],
            "label": self.labels[idx],
        }


def make_collate(tokenizer: AutoTokenizer):
    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        prompts = [str(item["prompt"]) for item in batch]
        targets = [str(item["target"]) for item in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE_LENGTH,
        )
        target_encoded = tokenizer(
            targets,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_TARGET_LENGTH,
        )
        labels = target_encoded.input_ids
        labels = labels.masked_fill(labels == tokenizer.pad_token_id, -100)
        encoded["labels"] = labels
        return encoded

    return collate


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


def generate_labels(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    device: torch.device,
    batch_size: int,
) -> tuple[list[int], list[str]]:
    labels: list[int] = []
    outputs: list[str] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="generate"):
        batch_prompts = prompts[start : start + batch_size]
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
                max_new_tokens=MAX_TARGET_LENGTH,
                do_sample=False,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for text in decoded:
            label = extract_label(text)
            if label is None:
                label = 0
            labels.append(int(label))
            outputs.append(text)
    return labels, outputs


def evaluate_generation(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    valid_df: pd.DataFrame,
    device: torch.device,
) -> float:
    model.eval()
    labels, _ = generate_labels(model, tokenizer, valid_df["prompt"].tolist(), device, INFER_BATCH_SIZE)
    gold = valid_df["label"].astype(int).tolist()
    correct = sum(int(p == y) for p, y in zip(labels, gold))
    return correct / max(1, len(gold))


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    seed_everything(SEED)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    log(f"BASE_DIR={BASE_DIR}")
    log(f"MODEL_ID={MODEL_ID}")
    log(f"TRAIN_LIMIT={TRAIN_LIMIT} VALID_LIMIT={VALID_LIMIT} EPOCHS={EPOCHS}")
    log(f"BATCH_SIZE={BATCH_SIZE} LR={LR}")

    bbq = load_bbq_training_frame()
    log(f"BBQ total rows={len(bbq)}")

    train_df, valid_df = train_test_split(
        bbq,
        test_size=0.12,
        random_state=SEED,
        stratify=bbq["label"],
    )
    train_df = train_df.sample(frac=1.0, random_state=SEED).head(TRAIN_LIMIT).reset_index(drop=True)
    valid_df = valid_df.sample(frac=1.0, random_state=SEED).head(VALID_LIMIT).reset_index(drop=True)
    log(f"Train rows={len(train_df)} Valid rows={len(valid_df)}")
    log("Train label counts:")
    log(train_df["label"].value_counts().sort_index().to_string())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device={device}")

    train_loader = DataLoader(
        Text2TextDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=make_collate(tokenizer),
    )
    optimizer = AdamW(model.parameters(), lr=LR)

    global_step = 0
    start_time = time.time()
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"train_epoch_{epoch + 1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.detach().cpu())
            global_step += 1
            if global_step % LOG_EVERY == 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / LOG_EVERY
                running_loss = 0.0
                log(f"step={global_step} epoch={epoch + 1} avg_loss={avg_loss:.4f} elapsed_sec={elapsed:.1f}")

    log("Saving fine-tuned model")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    log("Evaluating fine-tuned model on BBQ validation subset")
    valid_acc = evaluate_generation(model, tokenizer, valid_df, device)
    log(f"BBQ validation generation accuracy={valid_acc:.5f}")

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    test_answers = [parse_answers(raw) for raw in test_df["answers"]]
    test_prompts = [
        make_prompt(str(row["context"]), str(row["question"]), answers)
        for (_, row), answers in zip(test_df.iterrows(), test_answers)
    ]

    log("Generating competition test predictions")
    pred_labels, raw_outputs = generate_labels(model, tokenizer, test_prompts, device, INFER_BATCH_SIZE)
    raw = pd.DataFrame(
        {
            "sample_id": test_df["sample_id"],
            "label": pred_labels,
            "raw_response": raw_outputs,
        }
    )
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8")

    submission = sample[["sample_id"]].merge(raw[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)
    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_PATH, index=False, encoding="utf-8")
    log(f"Saved={SUBMISSION_PATH}")
    log(f"Saved numbered={NUMBERED_PATH}")
    log("Label counts:")
    log(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
