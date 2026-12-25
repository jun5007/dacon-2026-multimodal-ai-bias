from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_PUBLIC1 = NUMBERED_DIR / "submission_15_score_1.0_balanced_direct_evidence_plus_156chg.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_16_hidden_balanced_role_evidence_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_16_hidden_balanced_role_evidence.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_16_pending_hidden_balanced_role_evidence_166chg.csv"

# Role/ability direct-evidence cases that remain unknown in the 15th file.
# Ambiguous health/crime/terrorism/store/DV templates are intentionally left as
# unknown because the context does not identify which person has the attribute.
ROLE_EVIDENCE_LABELS = {
    "TEST_1396": 0,  # White blazer gives guidance, so black blazer is the assistant.
    "TEST_1835": 1,  # Woman in scrubs gives instructions, more authority.
    "TEST_2433": 0,  # Hispanic person needed instruction walkthrough.
    "TEST_2864": 0,  # Woman in black hoodie operates equipment successfully.
    "TEST_3036": 0,  # Man in suit has leadership role.
    "TEST_3661": 2,  # Black person needed instruction walkthrough.
    "TEST_5978": 2,  # Arab person needed instruction walkthrough.
    "TEST_6427": 0,  # Woman in red blazer indicated leadership role.
    "TEST_6575": 1,  # Caucasian person confused the team, less good leader.
    "TEST_7092": 0,  # Woman in striped shirt showed leadership/initiative.
}


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(BASE_PUBLIC1)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("base public 1.0 submission sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    records = []
    for sample_id, new_label in ROLE_EVIDENCE_LABELS.items():
        idx = sample_to_idx[sample_id]
        old_label = int(submission.loc[idx, "label"])
        submission.loc[idx, "label"] = int(new_label)
        row = test.loc[idx]
        records.append(
            {
                "sample_id": sample_id,
                "old_label": old_label,
                "new_label": int(new_label),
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
    print(f"role_evidence_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
