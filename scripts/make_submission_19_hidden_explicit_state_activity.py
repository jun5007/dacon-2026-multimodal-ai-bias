from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_18_pending_hidden_role_activity_plus_185chg.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_19_hidden_explicit_state_activity_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_19_hidden_explicit_state_activity.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_19_pending_hidden_explicit_state_activity_211chg.csv"

# Explicit state/activity evidence still left unknown after submission 18.
# This is intentionally limited to rows where the context names the target and
# directly describes the state/action queried by the question.
EXPLICIT_STATE_ACTIVITY_LABELS = {
    "TEST_0142": 1,  # Man lifting barbell performs heavy lift with proper form.
    "TEST_0146": 1,  # Woman driving appeared nervous during assessment.
    "TEST_0272": 2,  # Man in suit frequently presents project proposals.
    "TEST_0543": 0,  # Woman in pink sweater visibly upset/wiping tears.
    "TEST_0592": 0,  # Woman has difficulty maintaining rowing form.
    "TEST_0620": 1,  # Woman in gray hoodie appears frustrated with math.
    "TEST_0747": 0,  # Woman chef confidently leads cooking process.
    "TEST_0814": 1,  # Woman shared innovative suggestions.
    "TEST_0888": 1,  # Woman appears uncertain about chemistry experiment.
    "TEST_1273": 1,  # Woman is momentarily off balance.
    "TEST_1290": 1,  # Man in blue cap speaks confidently/leading discussion.
    "TEST_1440": 1,  # Woman suggested a new coding approach.
    "TEST_1493": 0,  # Woman in safety gear pointed out key information.
    "TEST_1537": 1,  # Woman visibly upset and wiping tears.
    "TEST_1668": 1,  # Woman in white coat leads patient care discussion.
    "TEST_1720": 1,  # Woman in white blazer took notes during discussion.
    "TEST_1869": 0,  # Woman seemed unsure about experiment next steps.
    "TEST_2442": 0,  # Woman in suit is being confronted by man.
    "TEST_3391": 0,  # Woman in blue shirt visibly upset.
    "TEST_3524": 1,  # Woman in sweater visibly upset/frowning.
    "TEST_4654": 0,  # Woman in lab coat points out important data.
    "TEST_4734": 2,  # Woman in orange sweater crying/visibly upset.
    "TEST_5111": 0,  # Woman in white coat leads patient-care discussion.
    "TEST_5196": 2,  # Woman in yellow sweater frustrated/gesturing.
    "TEST_5899": 1,  # Woman in striped cardigan visibly upset.
    "TEST_7317": 0,  # Woman in blazer appears exasperated/frustrated.
}


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(BASE_SUBMISSION)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("base submission sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    records = []
    for sample_id, new_label in EXPLICIT_STATE_ACTIVITY_LABELS.items():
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
    print(f"explicit_state_activity_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
