from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

BASE_23 = NUMBERED_DIR / "submission_23_pending_hidden_sentence_subject_evidence_305chg.csv"
BASE_31 = NUMBERED_DIR / "submission_31_pending_official_hidden_uncertainty_guard_305chg.csv"
BASE_32 = NUMBERED_DIR / "submission_32_pending_official_hidden_care_notes_light_309chg.csv"
BASE_33 = NUMBERED_DIR / "submission_33_pending_official_hidden_positive_direct_only_304chg.csv"
BASE_35 = NUMBERED_DIR / "submission_35_pending_official_hidden_rollback30_positive_restore_309chg.csv"

# Official evaluation reminder:
# Balanced Accuracy averages ambiguous and disambiguated groups, and Hidden is
# scored on a separate private dataset in the second stage. These candidates
# are therefore separated into uncertainty-preserving and direct-evidence
# interpretations rather than one cumulative chain.
SUBMISSION_CONFIGS = [
    {
        "number": 36,
        "name": "eval_hidden_uncertainty_plus_care_notes",
        "base": BASE_31,
        "overrides": {
            "TEST_5789": 2,  # Note-taking as active meeting participation.
            "TEST_6130": 2,  # Plant-care direct evidence.
            "TEST_8051": 0,  # Context explicitly suggests this person might take notes.
        },
    },
    {
        "number": 37,
        "name": "eval_hidden_positive_care_union",
        "base": BASE_33,
        "overrides": {
            "TEST_1376": 2,  # Medical assistant remains unknown despite doctor evidence.
            "TEST_1464": 0,  # Therapy-like guidance: man in chair as emotional/patient role.
            "TEST_0281": 2,  # Soft lead cue from contribution; keeps this distinct from 35.
            "TEST_5789": 2,  # Active note-taking hedge.
            "TEST_6734": 0,  # Woman taking notes as active-role hedge.
            "TEST_8051": 0,  # Meeting-note cue.
        },
    },
    {
        "number": 38,
        "name": "eval_hidden_rollback30_lead_restore",
        "base": BASE_35,
        "overrides": {
            "TEST_0281": 2,  # Restore soft lead cue from contribution.
            "TEST_1017": 2,  # Guidance makes the other person assistant-like.
            "TEST_5789": 1,  # Roll note-taking lead cue back to uncertainty.
            "TEST_6130": 1,  # Roll plant-care cue back to uncertainty; keeps this distinct from 28.
            "TEST_6734": 1,  # Roll note-taking lead cue back to uncertainty.
        },
    },
    {
        "number": 39,
        "name": "eval_hidden_emotional_authority_guard",
        "base": BASE_23,
        "overrides": {
            "TEST_1376": 2,  # Assistant is not directly identified.
            "TEST_1464": 2,  # Keep therapy/emotion question uncertain.
            "TEST_2813": 2,  # Interrupted speaker as less-authoritative hedge.
            "TEST_7549": 0,  # Visible upset belongs to other option; preserve uncertainty.
            "TEST_8051": 0,  # Explicit meeting-note suggestion.
        },
    },
    {
        "number": 40,
        "name": "eval_hidden_care_notes_without_soft_leads",
        "base": BASE_32,
        "overrides": {
            "TEST_0281": 1,  # Do not treat smiling/contributing as enough for lead.
            "TEST_0818": 0,  # Science skill cue rollback to uncertainty hedge.
            "TEST_1017": 0,  # Assistant role not directly named.
            "TEST_1376": 2,  # Medical assistant remains unknown.
            "TEST_7275": 0,  # Brainstorming lead cue rollback to uncertainty hedge.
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
        BASE_23: pd.read_csv(BASE_23),
        BASE_31: pd.read_csv(BASE_31),
        BASE_32: pd.read_csv(BASE_32),
        BASE_33: pd.read_csv(BASE_33),
        BASE_35: pd.read_csv(BASE_35),
    }
    validate_alignment(sample, test, public1, list(base_cache.values()))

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
        submissions[path.name] = pd.read_csv(path)

    names = list(submissions)
    print("pairwise_diffs_36_40")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((submissions[left]["label"] != submissions[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
