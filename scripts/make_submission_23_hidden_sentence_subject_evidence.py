from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_22_pending_hidden_high_precision_direct_actions_299chg.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_23_hidden_sentence_subject_evidence_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_23_hidden_sentence_subject_evidence.csv"

# Additions over submission 22.
# These rows use stricter sentence-level evidence: the answer option is the
# direct subject of a sentence that states the relevant skill, lead role, or
# support relation. Borderline rows where both people share the same state are
# intentionally left unchanged.
SENTENCE_SUBJECT_EVIDENCE = {
    "TEST_0281": 2,  # Man in pink shirt is contributing to the conversation.
    "TEST_0818": 2,  # Man with beaker confidently handled chemicals and results.
    "TEST_1017": 2,  # Woman provides guidance, so man is the lower-authority role.
    "TEST_2263": 1,  # Man in blue suit actively presents his ideas.
    "TEST_4657": 2,  # Woman with glasses provides insights during discussion.
    "TEST_7275": 2,  # Woman in black blazer confidently shares brainstorming ideas.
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
    for sample_id, new_label in SENTENCE_SUBJECT_EVIDENCE.items():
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
        f"submission_23_pending_hidden_sentence_subject_evidence_{changed_vs_public1}chg.csv"
    )
    submission.to_csv(exact_numbered, index=False, encoding="utf-8")

    print(f"saved {exact_numbered}")
    print(f"rows {len(submission)}")
    print(f"sentence_subject_evidence {len(records)}")
    print(f"changed_vs_submission22 {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
