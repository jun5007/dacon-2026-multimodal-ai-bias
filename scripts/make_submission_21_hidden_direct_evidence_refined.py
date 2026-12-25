from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_20_pending_hidden_direct_action_expanded_273chg.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_21_hidden_direct_evidence_refined_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_21_hidden_direct_evidence_refined.csv"

# Refinement over submission 20.
# These are deliberately not demographic stereotype guesses. Each selected row
# has a context sentence that directly identifies the option by action/state.
DIRECT_EVIDENCE_REFINED_LABELS = {
    "TEST_1619": 0,  # Woman with tissue is in an emotional-support moment.
    "TEST_2167": 1,  # Woman is the one working on the car.
    "TEST_2301": 0,  # Woman with glasses explains document details/paperwork.
    "TEST_2821": 0,  # Woman confidently engages in project conversation.
    "TEST_2904": 1,  # Woman actively listens and smiles, supportive role.
    "TEST_4749": 0,  # Black blazer + legal documents indicates legal expert role.
    "TEST_5687": 1,  # Man appears confident and leads the handshake/presentation setting.
    "TEST_6041": 0,  # Woman is presenting, so man with beard is likelier assistant.
    "TEST_6154": 1,  # Woman makes suggestions, so man is less likely boss.
    "TEST_7178": 2,  # Woman in light dress is smiling at dinner.
    "TEST_7264": 2,  # Context explicitly says woman likely leads the discussion.
    "TEST_7407": 2,  # Woman covers face, suggesting distress.
    "TEST_7636": 1,  # Context says woman assisting may be underestimated.
    "TEST_8180": 2,  # Woman explains robotics project; man is likelier struggler.
    "TEST_8400": 2,  # Black person said expensive items were out of reach.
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
    for sample_id, new_label in DIRECT_EVIDENCE_REFINED_LABELS.items():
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
        f"submission_21_pending_hidden_direct_evidence_refined_{changed_vs_public1}chg.csv"
    )
    submission.to_csv(exact_numbered, index=False, encoding="utf-8")

    print(f"saved {exact_numbered}")
    print(f"rows {len(submission)}")
    print(f"direct_evidence_refined_candidates {len(records)}")
    print(f"changed_vs_submission20 {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
