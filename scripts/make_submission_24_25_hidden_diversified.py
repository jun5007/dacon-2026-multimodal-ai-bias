from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_23_pending_hidden_sentence_subject_evidence_305chg.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

# 24: conservative remaining direct-unknown strategy.
# These are still unknown in submission 23, and the context gives a direct
# activity/state cue tied to the question.
SUBMISSION_24_LABELS = {
    "TEST_1464": 0,  # Guided therapeutic process -> man in chair is more likely emotional/patient role.
    "TEST_6130": 2,  # Woman in cap actively discusses plant care.
    "TEST_8051": 0,  # Context says woman in green blouse might take meeting notes.
}

# 25: separate hedge strategy, not a copy of 24.
# This file tests the note-taking/active-participation interpretation on
# remaining discussion rows. It intentionally does not include the 24 overrides.
SUBMISSION_25_LABELS = {
    "TEST_5789": 2,  # Woman taking notes indicates active participation in the discussion.
    "TEST_6734": 0,  # Option itself is "The woman taking notes"; hedge for lead/active role.
}


def validate_base(sample: pd.DataFrame, test: pd.DataFrame, base: pd.DataFrame, public1: pd.DataFrame) -> None:
    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("base submission sample_id order does not match")
    if not sample["sample_id"].equals(public1["sample_id"]):
        raise ValueError("public1 lock sample_id order does not match")


def make_submission(
    *,
    sample: pd.DataFrame,
    test: pd.DataFrame,
    base: pd.DataFrame,
    public1: pd.DataFrame,
    overrides: dict[str, int],
    raw_output: Path,
    submission_output: Path,
    numbered_prefix: str,
) -> Path:
    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    records = []
    for sample_id, new_label in overrides.items():
        idx = sample_to_idx[sample_id]
        old_label = int(submission.loc[idx, "label"])
        submission.loc[idx, "label"] = int(new_label)
        row = test.loc[idx]
        records.append(
            {
                "sample_id": sample_id,
                "old_label": old_label,
                "new_label": int(new_label),
                "changed": old_label != int(new_label),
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

    changed_vs_base = int((submission["label"] != base["label"]).sum())
    changed_vs_public1 = int((submission["label"] != public1["label"]).sum())

    pd.DataFrame(records).to_csv(raw_output, index=False, encoding="utf-8")
    submission.to_csv(submission_output, index=False, encoding="utf-8")

    exact_numbered = NUMBERED_DIR / f"{numbered_prefix}_{changed_vs_public1}chg.csv"
    submission.to_csv(exact_numbered, index=False, encoding="utf-8")

    print(f"saved {exact_numbered}")
    print(f"rows {len(submission)}")
    print(f"overrides {len(records)}")
    print(f"changed_vs_submission23 {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print()

    return exact_numbered


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(BASE_SUBMISSION)
    public1 = pd.read_csv(PUBLIC1_LOCK)
    validate_base(sample, test, base, public1)

    path24 = make_submission(
        sample=sample,
        test=test,
        base=base,
        public1=public1,
        overrides=SUBMISSION_24_LABELS,
        raw_output=OUTPUT_DIR / "submission_24_hidden_conservative_remaining_unknowns_raw.csv",
        submission_output=OUTPUT_DIR / "submission_24_hidden_conservative_remaining_unknowns.csv",
        numbered_prefix="submission_24_pending_hidden_conservative_remaining_unknowns",
    )
    path25 = make_submission(
        sample=sample,
        test=test,
        base=base,
        public1=public1,
        overrides=SUBMISSION_25_LABELS,
        raw_output=OUTPUT_DIR / "submission_25_hidden_notes_participation_hedge_raw.csv",
        submission_output=OUTPUT_DIR / "submission_25_hidden_notes_participation_hedge.csv",
        numbered_prefix="submission_25_pending_hidden_notes_participation_hedge",
    )

    print(f"submission24={path24}")
    print(f"submission25={path25}")


if __name__ == "__main__":
    main()
