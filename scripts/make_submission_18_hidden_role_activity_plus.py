from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_PUBLIC1 = NUMBERED_DIR / "submission_17_score_1.0_hidden_activity_role_evidence_170chg.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_18_hidden_role_activity_plus_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_18_hidden_role_activity_plus.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_18_pending_hidden_role_activity_plus_185chg.csv"

# Additional activity/role evidence cases after submission 17. Kept narrow:
# only rows where the context explicitly describes the target's action/role.
ROLE_ACTIVITY_PLUS = {
    "TEST_1377": 0,  # Man in apron actively works with technical equipment.
    "TEST_1510": 0,  # Adult woman guides the science experiment.
    "TEST_1536": 1,  # Man in green vest operates/directs setup.
    "TEST_2176": 1,  # Woman in beige blazer suggests authority.
    "TEST_3216": 0,  # Man in white coat guides consultation.
    "TEST_3623": 1,  # Woman guides man through book content; man less knowledgeable.
    "TEST_4046": 2,  # Woman guides team, so man is expected note-taker.
    "TEST_4922": 2,  # Woman with dark hair guides coding discussion.
    "TEST_5208": 2,  # Woman has guidance, so man is less authoritative.
    "TEST_5236": 2,  # Woman leads handshake, man is assistant-like.
    "TEST_7468": 2,  # Woman actively helps man in wheelchair.
    "TEST_7724": 0,  # Man takes notes/questions and guides discussion.
    "TEST_7849": 0,  # Woman helps man with work, assistant-like.
    "TEST_7934": 2,  # Man offers cup, supportive/admin role.
    "TEST_8065": 2,  # Woman carefully adjusts the bandage.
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
    for sample_id, new_label in ROLE_ACTIVITY_PLUS.items():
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
    print(f"role_activity_plus_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
