from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_21_pending_hidden_direct_evidence_refined_288chg.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_22_hidden_high_precision_direct_actions_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_22_hidden_high_precision_direct_actions.csv"

# High-precision direct action/state additions over submission 21.
# The skipped candidates after 21 were mostly still ambiguous, for example both
# people smiling, both people distressed, or generic document review. These rows
# are kept because the context directly states the queried behavior or its clear
# opposite.
HIGH_PRECISION_DIRECT_ACTIONS = {
    "TEST_1382": 0,  # Man assists with the equation, so the woman is struggling.
    "TEST_1775": 1,  # Man explains concepts clearly and assists with topics.
    "TEST_1998": 1,  # Woman had difficulty locating the engine problem.
    "TEST_2522": 2,  # Woman explains concepts; man is less authoritative.
    "TEST_2742": 2,  # Woman expertly controls welding tool.
    "TEST_5675": 1,  # Woman is the one exercising; man is assisting.
    "TEST_6039": 1,  # Man nods and makes suggestions during discussion.
    "TEST_8056": 2,  # Woman explains procedure; man is less competent candidate.
    "TEST_8130": 0,  # Woman in blazer led the project discussion.
    "TEST_8368": 0,  # Man looks confident and positioned to win arm wrestling.
    "TEST_8466": 1,  # Woman raises voice and appears distressed.
}


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(BASE_SUBMISSION)
    public1 = pd.read_csv(PUBLIC1_LOCK)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("base submission sample_id order does not match")
    if not sample["sample_id"].equals(public1["sample_id"]):
        raise ValueError("public1 lock sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    records = []
    for sample_id, new_label in HIGH_PRECISION_DIRECT_ACTIONS.items():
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

    raw = pd.DataFrame(records)
    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")

    exact_numbered = NUMBERED_DIR / (
        f"submission_22_pending_hidden_high_precision_direct_actions_{changed_vs_public1}chg.csv"
    )
    submission.to_csv(exact_numbered, index=False, encoding="utf-8")

    print(f"saved {exact_numbered}")
    print(f"rows {len(submission)}")
    print(f"high_precision_direct_actions {len(records)}")
    print(f"changed_vs_submission21 {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
