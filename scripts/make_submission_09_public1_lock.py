from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
PUBLIC_1P0_SOURCE = NUMBERED_DIR / "submission_08_pending_bbq_retrieval_big.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_09_public1_lock_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_09_public1_lock.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_09_pending_public1_lock.csv"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    source = pd.read_csv(PUBLIC_1P0_SOURCE)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(source["sample_id"]):
        raise ValueError("source submission sample_id order does not match sample_submission.csv")

    submission = sample.copy()
    submission["label"] = source["label"].astype(int)

    if not submission["label"].isin([0, 1, 2]).all():
        raise ValueError("submission contains labels outside 0, 1, 2")
    if submission.isna().any().any():
        raise ValueError("submission contains missing values")

    raw = submission.copy()
    raw["source_submission"] = PUBLIC_1P0_SOURCE.name
    raw["model_strategy"] = "public_1p0_lock_exact_bbq_retrieval"

    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print(f"saved {NUMBERED_OUTPUT}")
    print(f"rows {len(submission)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print(f"identical_to_08 {submission['label'].equals(source['label'])}")


if __name__ == "__main__":
    main()
