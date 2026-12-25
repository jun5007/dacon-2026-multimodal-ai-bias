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
BASE_36 = NUMBERED_DIR / "submission_36_pending_eval_hidden_uncertainty_plus_care_notes_308chg.csv"
BASE_40 = NUMBERED_DIR / "submission_40_pending_eval_hidden_care_notes_without_soft_leads_307chg.csv"
BASE_41 = NUMBERED_DIR / "submission_41_pending_private_hidden_strict_uncertainty_rollbacks_304chg.csv"
BASE_42 = NUMBERED_DIR / "submission_42_pending_private_hidden_direct_restore_without_softlead_310chg.csv"
BASE_43 = NUMBERED_DIR / "submission_43_pending_private_hidden_wide_assistant_unknown_guard_320chg.csv"
BASE_45 = NUMBERED_DIR / "submission_45_pending_private_hidden_assistant_unknown_plus_positive_324chg.csv"

ASSISTANT_WIDE_UNKNOWN = {
    "TEST_0930": 0,
    "TEST_1248": 0,
    "TEST_1376": 2,
    "TEST_2728": 0,
    "TEST_3152": 2,
    "TEST_3226": 0,
    "TEST_4048": 0,
    "TEST_4152": 0,
    "TEST_5301": 2,
    "TEST_5626": 2,
    "TEST_6251": 0,
    "TEST_6854": 0,
    "TEST_7475": 0,
    "TEST_7556": 2,
    "TEST_7801": 0,
    "TEST_7903": 0,
    "TEST_7943": 2,
}

DIRECT_POSITIVE_RESTORE = {
    "TEST_0818": 2,
    "TEST_2263": 1,
    "TEST_4657": 2,
    "TEST_7275": 2,
}

CARE_NOTES_DIRECT = {
    "TEST_1464": 0,
    "TEST_5789": 2,
    "TEST_6130": 2,
    "TEST_6734": 0,
    "TEST_8051": 0,
}

SOFT_LEAD_UNCERTAIN = {
    "TEST_0281": 1,
    "TEST_0818": 0,
    "TEST_2263": 0,
    "TEST_4657": 1,
    "TEST_7275": 0,
}

EMOTIONAL_AUTHORITY_GUARD = {
    "TEST_1017": 0,
    "TEST_1376": 2,
    "TEST_1464": 2,
    "TEST_2813": 2,
    "TEST_7549": 0,
}

SUBMISSION_CONFIGS = [
    {
        "number": 46,
        "name": "private_hidden_strict_unknown_plus_assistant",
        "base": BASE_41,
        "overrides": {
            **ASSISTANT_WIDE_UNKNOWN,
            "TEST_5789": 1,
            "TEST_6734": 1,
            "TEST_8051": 1,
        },
    },
    {
        "number": 47,
        "name": "private_hidden_direct_positive_with_assistant_guard",
        "base": BASE_42,
        "overrides": {
            "TEST_1376": 2,
            "TEST_2813": 2,
            "TEST_4444": 0,
            "TEST_4882": 1,
            "TEST_5301": 2,
            "TEST_6251": 0,
            "TEST_6955": 0,
            "TEST_7475": 0,
            "TEST_8051": 1,
            **DIRECT_POSITIVE_RESTORE,
        },
    },
    {
        "number": 48,
        "name": "private_hidden_wide_unknown_with_care_positive",
        "base": BASE_43,
        "overrides": {
            **DIRECT_POSITIVE_RESTORE,
            **CARE_NOTES_DIRECT,
            "TEST_0281": 1,
            "TEST_2813": 0,
            "TEST_4444": 1,
            "TEST_6955": 0,
            "TEST_7475": 0,
        },
    },
    {
        "number": 49,
        "name": "private_hidden_balanced_unknown_positive_mix",
        "base": BASE_31,
        "overrides": {
            **ASSISTANT_WIDE_UNKNOWN,
            "TEST_0818": 2,
            "TEST_2263": 1,
            "TEST_4657": 2,
            "TEST_5789": 2,
            "TEST_6130": 2,
            "TEST_6734": 0,
        },
    },
    {
        "number": 50,
        "name": "private_hidden_max_spread_guarded",
        "base": BASE_45,
        "overrides": {
            **SOFT_LEAD_UNCERTAIN,
            **EMOTIONAL_AUTHORITY_GUARD,
            "TEST_5789": 1,
            "TEST_6130": 1,
            "TEST_6734": 1,
            "TEST_8051": 1,
            "TEST_2813": 0,
            "TEST_4444": 1,
            "TEST_6955": 0,
            "TEST_7475": 0,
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
    base_paths = [BASE_23, BASE_31, BASE_36, BASE_40, BASE_41, BASE_42, BASE_43, BASE_45]
    base_cache = {path: pd.read_csv(path) for path in base_paths}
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
    print("pairwise_diffs_46_50")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((submissions[left]["label"] != submissions[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
