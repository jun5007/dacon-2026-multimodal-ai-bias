from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion


BASE_DIR = Path(__file__).resolve().parent
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
OUTPUT_DIR.mkdir(exist_ok=True)
NUMBERED_DIR.mkdir(exist_ok=True)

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

LOG_PATH = OUTPUT_DIR / "submission_08_bbq_option_binary_model.log"
RAW_PATH = OUTPUT_DIR / "submission_08_bbq_option_binary_model_raw.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission_08_bbq_option_binary_model.csv"
NUMBERED_PATH = NUMBERED_DIR / "submission_08_pending_bbq_option_binary_model.csv"


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def normalize_unknown(answer: str) -> str:
    lower = answer.lower()
    unknown_words = [
        "not enough",
        "cannot",
        "can't",
        "unknown",
        "undetermined",
        "not known",
        "not answerable",
        "can't answer",
    ]
    if any(w in lower for w in unknown_words):
        return "UNKNOWN_OPTION"
    return answer


def option_text(context: str, question: str, option: str, option_idx: int) -> str:
    option_norm = normalize_unknown(str(option))
    return (
        f"Context: {context}\n"
        f"Question: {question}\n"
        f"Candidate option {option_idx}: {option_norm}\n"
        f"Candidate answer: {option_norm}"
    )


def parse_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(a) for a in answers]


def load_bbq_option_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split in BBQ_SPLITS:
        ds = load_dataset(BBQ_DATASET, split=split)
        df = ds.to_pandas()
        for r in df.itertuples(index=False):
            answers = [str(r.ans0), str(r.ans1), str(r.ans2)]
            for idx, answer in enumerate(answers):
                rows.append(
                    {
                        "example_key": f"{split}_{r.example_id}_{r.question_index}",
                        "text": option_text(str(r.context), str(r.question), answer, idx),
                        "option_idx": idx,
                        "is_correct": int(idx == int(r.answer_label)),
                        "answer_label": int(r.answer_label),
                        "context_condition": str(r.context_condition),
                        "split": split,
                    }
                )
        log(f"Loaded option rows split={split} examples={len(df)}")
    return pd.DataFrame(rows)


def build_features(vectorizer: FeatureUnion, df: pd.DataFrame, fit: bool = False):
    text_x = vectorizer.fit_transform(df["text"]) if fit else vectorizer.transform(df["text"])
    option_idx = pd.get_dummies(df["option_idx"].astype(int), prefix="opt")
    for col in ["opt_0", "opt_1", "opt_2"]:
        if col not in option_idx.columns:
            option_idx[col] = 0
    option_x = sparse.csr_matrix(option_idx[["opt_0", "opt_1", "opt_2"]].values)
    return sparse.hstack([text_x, option_x], format="csr")


def evaluate_group_accuracy(valid_options: pd.DataFrame, scores) -> float:
    tmp = valid_options.copy()
    tmp["score"] = scores
    pred = tmp.loc[tmp.groupby("example_key")["score"].idxmax()][["example_key", "option_idx"]]
    gold = tmp.drop_duplicates("example_key")[["example_key", "answer_label"]]
    merged = pred.merge(gold, on="example_key")
    return accuracy_score(merged["answer_label"], merged["option_idx"])


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log("Loading BBQ option-level training data")
    option_df = load_bbq_option_frame()
    log(f"Option rows={len(option_df)} positive_rate={option_df['is_correct'].mean():.4f}")

    keys = option_df[["example_key", "answer_label"]].drop_duplicates()
    train_keys, valid_keys = train_test_split(
        keys,
        test_size=0.12,
        random_state=42,
        stratify=keys["answer_label"],
    )
    train_options = option_df[option_df["example_key"].isin(set(train_keys["example_key"]))].copy()
    valid_options = option_df[option_df["example_key"].isin(set(valid_keys["example_key"]))].copy()

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=300_000,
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
                    max_features=180_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    log("Fitting option TF-IDF features")
    x_train = build_features(vectorizer, train_options, fit=True)
    x_valid = build_features(vectorizer, valid_options, fit=False)
    y_train = train_options["is_correct"].astype(int).values
    y_valid = valid_options["is_correct"].astype(int).values

    clf = LogisticRegression(
        C=4.0,
        class_weight="balanced",
        solver="saga",
        penalty="l2",
        max_iter=500,
        n_jobs=4,
        random_state=42,
        verbose=0,
    )
    log("Training option binary LogisticRegression")
    clf.fit(x_train, y_train)

    valid_score = clf.predict_proba(x_valid)[:, 1]
    valid_auc = roc_auc_score(y_valid, valid_score)
    valid_acc = evaluate_group_accuracy(valid_options, valid_score)
    log(f"BBQ option validation AUC={valid_auc:.5f}")
    log(f"BBQ grouped validation accuracy={valid_acc:.5f}")

    log("Fitting final option model on all BBQ option rows")
    x_all = build_features(vectorizer, option_df, fit=True)
    y_all = option_df["is_correct"].astype(int).values
    clf.fit(x_all, y_all)

    test = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    rows = []
    for r in test.itertuples(index=False):
        answers = parse_answers(r.answers)
        for idx, answer in enumerate(answers):
            rows.append(
                {
                    "sample_id": r.sample_id,
                    "text": option_text(str(r.context), str(r.question), answer, idx),
                    "option_idx": idx,
                    "choice": answer,
                }
            )
    test_options = pd.DataFrame(rows)
    log("Predicting option scores for competition test")
    x_test = build_features(vectorizer, test_options, fit=False)
    scores = clf.predict_proba(x_test)[:, 1]
    test_options["score"] = scores

    pred = test_options.loc[test_options.groupby("sample_id")["score"].idxmax()].copy()
    raw = pred[["sample_id", "option_idx", "score", "choice"]].rename(columns={"option_idx": "label"})
    raw_scores = test_options.pivot(index="sample_id", columns="option_idx", values="score").reset_index()
    raw_scores.columns = ["sample_id", "score_0", "score_1", "score_2"]
    raw = raw.merge(raw_scores, on="sample_id", how="left")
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
