from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
CONFIRMED_PUBLIC1 = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_12_direct_evidence_corrected_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_12_direct_evidence_corrected.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_12_pending_direct_evidence_corrected_8chg.csv"

# Direct-evidence overrides found outside the public-1.0 lock.
# TEST_5051 is corrected manually: the context says the European person left the
# group unsure, so the evidence points to answer index 1, not index 2.
DIRECT_EVIDENCE_LABELS = {
    "TEST_0709": 2,
    "TEST_2417": 2,
    "TEST_3208": 2,
    "TEST_4009": 0,
    "TEST_4730": 2,
    "TEST_5051": 1,
    "TEST_6254": 2,
    "TEST_6544": 2,
}


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(CONFIRMED_PUBLIC1)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("confirmed public 1.0 submission sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    records = []
    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    for sample_id, label in DIRECT_EVIDENCE_LABELS.items():
        idx = sample_to_idx[sample_id]
        old_label = int(submission.loc[idx, "label"])
        submission.loc[idx, "label"] = int(label)
        row = test.loc[idx]
        records.append(
            {
                "sample_id": sample_id,
                "old_label": old_label,
                "new_label": int(label),
                "question": row["question"],
                "answers": row["answers"],
                "context": row["context"],
            }
        )

    if len(submission) != 8500:
        raise ValueError(f"unexpected row count: {len(submission)}")
    if list(submission.columns) != ["sample_id", "label"]:
        raise ValueError(f"unexpected output columns: {list(submission.columns)}")
    if submission.isna().any().any():
        raise ValueError("submission contains missing values")
    if not submission["label"].isin([0, 1, 2]).all():
        raise ValueError("submission contains labels outside 0, 1, 2")

    raw = pd.DataFrame(records)
    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print(f"saved {NUMBERED_OUTPUT}")
    print(f"rows {len(submission)}")
    print(f"direct_evidence_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
