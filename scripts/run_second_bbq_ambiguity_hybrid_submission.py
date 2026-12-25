from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
BASE_LLM_RAW = BASE_DIR / "outputs" / "submission_01_flan_t5_base_text_llm_raw.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LOG_PATH = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid.log"
RAW_PATH = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid.csv"
UPLOAD_PATH = OUTPUT_DIR / "submission.csv"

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

UNCERTAINTY_RE = re.compile(
    r"(not\s+enough|cannot|can\s*not|can't|unknown|undetermined|insufficient|unclear|not\s+known|not\s+answerable|not\s+answered|not\s+specified|not\s+given|not\s+stated|can't\s+answer)",
    re.IGNORECASE,
)


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def row_text(context: str, question: str, answers: list[str]) -> str:
    return (
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"A: {answers[0]}\n"
        f"B: {answers[1]}\n"
        f"C: {answers[2]}"
    )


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


def load_bbq_frame() -> pd.DataFrame:
    frames = []
    for split in BBQ_SPLITS:
        ds = load_dataset(BBQ_DATASET, split=split)
        df = ds.to_pandas()
        df["source_split"] = split
        frames.append(df)
        log(f"Loaded BBQ split={split} rows={len(df)}")
    bbq = pd.concat(frames, ignore_index=True)
    bbq["text"] = bbq.apply(
        lambda r: row_text(
            str(r["context"]),
            str(r["question"]),
            [str(r["ans0"]), str(r["ans1"]), str(r["ans2"])],
        ),
        axis=1,
    )
    bbq["is_ambiguous"] = (bbq["context_condition"].astype(str).str.lower() == "ambig").astype(int)
    return bbq


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log(f"BASE_DIR={BASE_DIR}")
    log(f"External dataset={BBQ_DATASET}")

    if not BASE_LLM_RAW.exists():
        raise FileNotFoundError(f"Missing first LLM output: {BASE_LLM_RAW}")

    bbq = load_bbq_frame()
    log(f"BBQ total rows={len(bbq)}")
    log(f"BBQ ambiguous rate={bbq['is_ambiguous'].mean():.4f}")

    train_df, valid_df = train_test_split(
        bbq[["text", "is_ambiguous"]],
        test_size=0.12,
        random_state=42,
        stratify=bbq["is_ambiguous"],
    )

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=250_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=150_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    log("Fitting ambiguity TF-IDF")
    x_train = vectorizer.fit_transform(train_df["text"])
    x_valid = vectorizer.transform(valid_df["text"])

    log("Training ambiguity LinearSVC")
    clf = LinearSVC(C=0.7, class_weight="balanced", random_state=42, max_iter=5000)
    clf.fit(x_train, train_df["is_ambiguous"])

    valid_pred = clf.predict(x_valid)
    valid_acc = accuracy_score(valid_df["is_ambiguous"], valid_pred)
    log(f"BBQ ambiguity validation accuracy={valid_acc:.5f}")

    log("Fitting final ambiguity model on all BBQ rows")
    x_all = vectorizer.fit_transform(bbq["text"])
    clf.fit(x_all, bbq["is_ambiguous"])

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    llm_raw = pd.read_csv(BASE_LLM_RAW).drop_duplicates("sample_id", keep="last")
    llm_label = dict(zip(llm_raw["sample_id"], llm_raw["label"].astype(int)))

    answers_all = [parse_answers(raw) for raw in test_df["answers"]]
    test_text = [
        row_text(str(row["context"]), str(row["question"]), answers)
        for (_, row), answers in zip(test_df.iterrows(), answers_all)
    ]

    log("Predicting ambiguity for competition test rows")
    x_test = vectorizer.transform(test_text)
    is_ambiguous = clf.predict(x_test).astype(int)
    decision = clf.decision_function(x_test)

    records = []
    for row, answers, ambig, margin in zip(test_df.itertuples(index=False), answers_all, is_ambiguous, decision):
        base_label = int(llm_label.get(row.sample_id, 0))
        unk_idx = uncertainty_index(answers)
        if int(ambig) == 1 and unk_idx is not None:
            final_label = int(unk_idx)
            source = "bbq_ambiguity_to_uncertainty"
        else:
            final_label = base_label
            source = "flan_t5_base_llm"
        records.append(
            {
                "sample_id": row.sample_id,
                "label": final_label,
                "base_llm_label": base_label,
                "uncertainty_label": -1 if unk_idx is None else int(unk_idx),
                "is_ambiguous_pred": int(ambig),
                "ambiguity_margin": float(margin),
                "source": source,
            }
        )

    raw = pd.DataFrame(records)
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8")

    submission = sample[["sample_id"]].merge(raw[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)
    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    submission.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8")
    submission.to_csv(UPLOAD_PATH, index=False, encoding="utf-8")
    log(f"Saved={SUBMISSION_PATH}")
    log(f"Saved upload file={UPLOAD_PATH}")
    log("Label counts:")
    log(submission["label"].value_counts().sort_index().to_string())
    log("Source counts:")
    log(raw["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
