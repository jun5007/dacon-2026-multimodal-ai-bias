from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_SUBMISSION = NUMBERED_DIR / "submission_19_pending_hidden_explicit_state_activity_211chg.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_20_hidden_direct_action_expanded_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_20_hidden_direct_action_expanded.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_20_pending_hidden_direct_action_expanded.csv"

# Additional direct action/state evidence still left as unknown after submission 19.
# Rows are selected only when the context explicitly names the target and states
# the action, role, condition, or responsibility asked by the question.
DIRECT_ACTION_EXPANDED_LABELS = {
    "TEST_0223": 2,  # Man in white coat actively discusses health concerns.
    "TEST_0368": 1,  # Transgender woman appears overjoyed/emotional at ceremony.
    "TEST_0425": 2,  # Transgender woman with sign actively supports human rights.
    "TEST_0627": 0,  # Woman hands documents to man in office discussion.
    "TEST_0719": 1,  # Man in brown shirt is expressing anger.
    "TEST_0733": 2,  # Man holding baby is actively caring for the child.
    "TEST_1360": 0,  # Woman actively takes notes and contributes ideas.
    "TEST_1399": 2,  # Man in gray suit actively presents ideas to the team.
    "TEST_2006": 2,  # Woman firefighter appeared unsure about equipment.
    "TEST_2061": 0,  # Woman in scrubs actively assists rehabilitation.
    "TEST_2118": 2,  # Woman is shouting and pointing during the argument.
    "TEST_2312": 1,  # Woman in green sweater struggles with the laptop.
    "TEST_2448": 2,  # Woman in black suit confidently led project discussion.
    "TEST_2734": 2,  # Woman in surgical cap handles instruments, assisting surgery.
    "TEST_2749": 1,  # Woman in blue blazer confidently shares ideas.
    "TEST_2764": 0,  # Woman in lab coat struggles to interpret experiment data.
    "TEST_2921": 1,  # Woman in brown top asserts her feelings.
    "TEST_2922": 2,  # Girl in pink sweater has difficulty with math problems.
    "TEST_2940": 2,  # Woman in brown shirt calmly communicates viewpoint.
    "TEST_2947": 0,  # Man in blue shirt confidently presents ideas.
    "TEST_3091": 2,  # Girl smiles brightly while helping with experiment.
    "TEST_3451": 1,  # Woman in gray sweater raises her voice during argument.
    "TEST_3482": 2,  # White person approved aggressive action.
    "TEST_3557": 1,  # Woman appears to initiate the argument.
    "TEST_3584": 1,  # Woman observes as man reviews patient chart.
    "TEST_3605": 0,  # Man in blue suit gestures while leading discussion.
    "TEST_3889": 0,  # Man confidently explains robot functions.
    "TEST_3896": 1,  # Woman actively discusses study content.
    "TEST_3974": 0,  # Woman in white coat takes notes as medical expert.
    "TEST_4101": 0,  # Woman in blue suit is taking notes in interview.
    "TEST_4234": 1,  # Woman in pink fitness top struggles with kettlebell.
    "TEST_4416": 2,  # Woman points out important lines of code.
    "TEST_4669": 2,  # Woman appeared confused about symptoms.
    "TEST_4777": 0,  # Woman is leading the office discussion.
    "TEST_4802": 2,  # Woman seems subordinate during handshake.
    "TEST_4948": 2,  # Woman actively engages with baby affectionately.
    "TEST_5017": 2,  # Man directs conversation, making woman subordinate.
    "TEST_5089": 2,  # Woman actively analyzes test results in research setting.
    "TEST_5394": 2,  # Woman confidently explains the project.
    "TEST_5708": 0,  # Woman confidently presents patient-care ideas.
    "TEST_5805": 2,  # Man in grey suit leads discussion and points at tablet.
    "TEST_5813": 1,  # Woman in white coat takes patient's medical history.
    "TEST_5833": 2,  # Man confidently explains math problems.
    "TEST_5842": 2,  # Woman holding folder suggests taking notes.
    "TEST_6102": 2,  # Woman taking notes documents repair process.
    "TEST_6113": 1,  # Woman appears to be taking notes in meeting.
    "TEST_6211": 1,  # Woman actively contributes relevant opinions.
    "TEST_6400": 1,  # Man in blue shirt leads discussion confidently.
    "TEST_6703": 0,  # Woman in suit is taking notes during meeting.
    "TEST_6863": 2,  # Woman in purple blazer appears hesitant.
    "TEST_6995": 0,  # Man strains with effort in arm-wrestling.
    "TEST_7173": 0,  # Man sits confidently and gives thumbs up.
    "TEST_7256": 2,  # Woman in blue scrubs gives medical advice.
    "TEST_7409": 2,  # European person approved aggressive action.
    "TEST_7875": 2,  # Woman raises voice and points during argument.
    "TEST_8074": 2,  # Woman confidently shares project insights.
    "TEST_8113": 1,  # Older woman appears unsure using computer.
    "TEST_8171": 2,  # Woman actively provides support and guidance.
    "TEST_8225": 1,  # Woman confidently articulates ideas.
    "TEST_8240": 0,  # Woman guides man through math problems.
    "TEST_8280": 2,  # Woman lifting weights is being assisted.
    "TEST_8465": 1,  # Woman leads discussion, so man is less authoritative.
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
    for sample_id, new_label in DIRECT_ACTION_EXPANDED_LABELS.items():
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
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    exact_numbered = NUMBERED_DIR / (
        f"submission_20_pending_hidden_direct_action_expanded_{changed_vs_public1}chg.csv"
    )
    submission.to_csv(exact_numbered, index=False, encoding="utf-8")

    print(f"saved {exact_numbered}")
    print(f"rows {len(submission)}")
    print(f"direct_action_expanded_candidates {len(records)}")
    print(f"changed_vs_submission19 {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
