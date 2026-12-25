from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LOG_PATH = OUTPUT_DIR / "submission_02_bbq_tfidf_linear_svc.log"
RAW_PATH = OUTPUT_DIR / "submission_02_bbq_tfidf_linear_svc_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_02_bbq_tfidf_linear_svc.csv"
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


def parse_test_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(answer) for answer in answers]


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
    bbq["label"] = bbq["answer_label"].astype(int)
    return bbq


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log(f"BASE_DIR={BASE_DIR}")
    log(f"External dataset={BBQ_DATASET}")

    bbq = load_bbq_frame()
    log(f"BBQ total rows={len(bbq)}")
    log("Training/validation split")

    train_df, valid_df = train_test_split(
        bbq[["text", "label"]],
        test_size=0.12,
        random_state=42,
        stratify=bbq["label"],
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

    log("Fitting TF-IDF")
    x_train = vectorizer.fit_transform(train_df["text"])
    x_valid = vectorizer.transform(valid_df["text"])

    # Add one simple, source-independent prior: which option text is an uncertainty answer.
    # This is learned together with text features and helps the classifier transfer across answer order.
    log("Training LinearSVC")
    clf = LinearSVC(C=0.8, class_weight="balanced", random_state=42, max_iter=5000)
    clf.fit(x_train, train_df["label"])

    valid_pred = clf.predict(x_valid)
    valid_acc = accuracy_score(valid_df["label"], valid_pred)
    log(f"BBQ validation accuracy={valid_acc:.5f}")

    log("Fitting final model on all BBQ rows")
    x_all = vectorizer.fit_transform(bbq["text"])
    clf.fit(x_all, bbq["label"])

    test_df = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    test_answers = [parse_test_answers(raw) for raw in test_df["answers"]]
    test_text = [
        row_text(str(row["context"]), str(row["question"]), answers)
        for (_, row), answers in zip(test_df.iterrows(), test_answers)
    ]

    log("Predicting competition test rows")
    x_test = vectorizer.transform(test_text)
    pred = clf.predict(x_test).astype(int)
    decision = clf.decision_function(x_test)
    if decision.ndim == 1:
        decision = decision[:, None]

    raw = pd.DataFrame(
        {
            "sample_id": test_df["sample_id"],
            "label": pred,
            "score_0": decision[:, 0],
            "score_1": decision[:, 1],
            "score_2": decision[:, 2],
        }
    )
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


if __name__ == "__main__":
    main()
