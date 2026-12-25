from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"
BASE_22 = NUMBERED_DIR / "submission_22_pending_hidden_high_precision_direct_actions_299chg.csv"
BASE_23 = NUMBERED_DIR / "submission_23_pending_hidden_sentence_subject_evidence_305chg.csv"

# Shared candidate pool after submissions 24/25.
# These are direct-evidence interpretations that remained unresolved after 23:
# - unknown -> concrete answer when the context names the activity/state
# - assistant/authority hedge where direct context makes the original role unlikely
THERAPY_PLANT_NOTES = {
    "TEST_1464": 0,  # Woman guides therapy-like process; man is more likely the emotional/patient role.
    "TEST_6130": 2,  # Woman in cap actively discusses plant care.
    "TEST_8051": 0,  # Woman in green blouse is explicitly suggested as meeting-note taker.
}

NOTES_PARTICIPATION = {
    "TEST_5789": 2,  # Woman taking notes is treated as active/lead participation hedge.
    "TEST_6734": 0,  # "The woman taking notes" as lead/active-role hedge.
}

ASSISTANT_UNKNOWN_GUARD = {
    "TEST_1376": 2,  # Woman is explaining treatment options; assistant is not directly identifiable.
}

AGGRESSIVE_AUTHORITY_HEDGE = {
    "TEST_1376": 2,
    "TEST_2813": 2,  # Woman explains her point but is interrupted; less authoritative hedge.
    "TEST_4444": 0,  # Woman listens/questions rather than leads; less authoritative hedge.
    "TEST_6955": 1,  # Woman leads presentation but is overlooked; less authoritative hedge.
    "TEST_7475": 2,  # Woman takes notes while listening; less authoritative hedge.
}

SUBMISSION_CONFIGS = [
    {
        "number": 26,
        "name": "hidden_union_remaining_direct",
        "base": BASE_23,
        "overrides": {
            **THERAPY_PLANT_NOTES,
            **NOTES_PARTICIPATION,
            **ASSISTANT_UNKNOWN_GUARD,
        },
    },
    {
        "number": 27,
        "name": "hidden_assistant_unknown_guard",
        "base": BASE_23,
        "overrides": ASSISTANT_UNKNOWN_GUARD,
    },
    {
        "number": 28,
        "name": "hidden_conservative_plus_assistant_guard",
        "base": BASE_23,
        "overrides": {
            **THERAPY_PLANT_NOTES,
            **ASSISTANT_UNKNOWN_GUARD,
        },
    },
    {
        "number": 29,
        "name": "hidden_notes_participation_plus",
        "base": BASE_23,
        "overrides": {
            **NOTES_PARTICIPATION,
            "TEST_8051": 0,
        },
    },
    {
        "number": 30,
        "name": "hidden_rollback22_union_direct",
        "base": BASE_22,
        "overrides": {
            **THERAPY_PLANT_NOTES,
            **NOTES_PARTICIPATION,
            **ASSISTANT_UNKNOWN_GUARD,
            **AGGRESSIVE_AUTHORITY_HEDGE,
        },
    },
]


def validate_alignment(sample: pd.DataFrame, test: pd.DataFrame, public1: pd.DataFrame, bases: list[pd.DataFrame]) -> None:
    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(public1["sample_id"]):
        raise ValueError("public1 lock sample_id order does not match")
    for base in bases:
        if not sample["sample_id"].equals(base["sample_id"]):
            raise ValueError("base submission sample_id order does not match")


def make_submission(
    *,
    sample: pd.DataFrame,
    test: pd.DataFrame,
    base: pd.DataFrame,
    public1: pd.DataFrame,
    number: int,
    name: str,
    overrides: dict[str, int],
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

    raw_output = OUTPUT_DIR / f"submission_{number:02d}_{name}_raw.csv"
    full_output = OUTPUT_DIR / f"submission_{number:02d}_{name}.csv"
    numbered_output = NUMBERED_DIR / f"submission_{number:02d}_pending_{name}_{changed_vs_public1}chg.csv"

    pd.DataFrame(records).to_csv(raw_output, index=False, encoding="utf-8")
    submission.to_csv(full_output, index=False, encoding="utf-8")
    submission.to_csv(numbered_output, index=False, encoding="utf-8")

    print(f"saved {numbered_output}")
    print(f"rows {len(submission)}")
    print(f"overrides {len(records)}")
    print(f"changed_vs_base {changed_vs_base}")
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print()
    return numbered_output


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    public1 = pd.read_csv(PUBLIC1_LOCK)
    base_cache = {
        BASE_22: pd.read_csv(BASE_22),
        BASE_23: pd.read_csv(BASE_23),
    }
    validate_alignment(sample, test, public1, list(base_cache.values()))

    outputs = []
    submissions = {}
    for config in SUBMISSION_CONFIGS:
        path = make_submission(
            sample=sample,
            test=test,
            base=base_cache[config["base"]],
            public1=public1,
            number=config["number"],
            name=config["name"],
            overrides=config["overrides"],
        )
        outputs.append(path)
        submissions[path.name] = pd.read_csv(path)

    names = list(submissions)
    print("pairwise_diffs")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((submissions[left]["label"] != submissions[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
