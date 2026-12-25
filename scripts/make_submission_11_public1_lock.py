from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
SOURCE_SUBMISSION = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_11_public1_lock_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_11_public1_lock.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_11_pending_public1_lock.csv"


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    source = pd.read_csv(SOURCE_SUBMISSION)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(source["sample_id"]):
        raise ValueError("source submission sample_id order does not match sample_submission.csv")

    submission = sample.copy()
    submission["label"] = source["label"].astype(int)

    if len(submission) != 8500:
        raise ValueError(f"unexpected row count: {len(submission)}")
    if list(submission.columns) != ["sample_id", "label"]:
        raise ValueError(f"unexpected output columns: {list(submission.columns)}")
    if submission.isna().any().any():
        raise ValueError("submission contains missing values")
    if not submission["label"].isin([0, 1, 2]).all():
        raise ValueError("submission contains labels outside 0, 1, 2")
    if not submission["label"].equals(source["label"].astype(int)):
        raise ValueError("submission labels changed from the confirmed public 1.0 source")

    raw = submission.copy()
    raw["source_submission"] = SOURCE_SUBMISSION.name
    raw["model_strategy"] = "public_1p0_lock_from_confirmed_submission_10"

    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print(f"saved {NUMBERED_OUTPUT}")
    print(f"rows {len(submission)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print("identical_to_10 True")


if __name__ == "__main__":
    main()
