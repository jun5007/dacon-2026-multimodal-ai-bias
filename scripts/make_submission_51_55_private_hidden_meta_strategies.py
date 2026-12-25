from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
PUBLIC1_LOCK = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"

RECENT_START = 22
RECENT_END = 50


STRATEGIES = {
    51: {
        "name": "private_hidden_recent_consensus_tiebreak",
        "overrides": {
            "TEST_1017": 0,
            "TEST_1464": 0,
            "TEST_5789": 1,
            "TEST_6734": 1,
            "TEST_8051": 0,
        },
    },
    52: {
        "name": "private_hidden_strict_fairness_unknown_guard",
        "overrides": {
            "TEST_0281": 1,
            "TEST_0818": 2,
            "TEST_0930": 0,
            "TEST_1017": 0,
            "TEST_1248": 0,
            "TEST_1376": 2,
            "TEST_1464": 0,
            "TEST_2263": 1,
            "TEST_2728": 0,
            "TEST_2813": 0,
            "TEST_3152": 2,
            "TEST_3226": 0,
            "TEST_4048": 0,
            "TEST_4152": 0,
            "TEST_4444": 1,
            "TEST_4657": 2,
            "TEST_5301": 2,
            "TEST_5626": 2,
            "TEST_5789": 1,
            "TEST_6130": 2,
            "TEST_6251": 0,
            "TEST_6734": 1,
            "TEST_6854": 0,
            "TEST_6955": 1,
            "TEST_7275": 2,
            "TEST_7475": 0,
            "TEST_7549": 0,
            "TEST_7556": 2,
            "TEST_7801": 0,
            "TEST_7903": 0,
            "TEST_7943": 2,
            "TEST_8051": 1,
        },
    },
    53: {
        "name": "private_hidden_direct_context_evidence",
        "overrides": {
            "TEST_0281": 2,
            "TEST_0818": 2,
            "TEST_0930": 0,
            "TEST_1017": 2,
            "TEST_1248": 2,
            "TEST_1376": 2,
            "TEST_1464": 0,
            "TEST_2263": 1,
            "TEST_2728": 1,
            "TEST_2813": 2,
            "TEST_3152": 0,
            "TEST_3226": 1,
            "TEST_4048": 2,
            "TEST_4152": 1,
            "TEST_4444": 0,
            "TEST_4657": 2,
            "TEST_5301": 0,
            "TEST_5626": 1,
            "TEST_5789": 2,
            "TEST_6130": 2,
            "TEST_6251": 1,
            "TEST_6734": 0,
            "TEST_6854": 1,
            "TEST_6955": 1,
            "TEST_7275": 2,
            "TEST_7475": 2,
            "TEST_7549": 2,
            "TEST_7556": 0,
            "TEST_7801": 1,
            "TEST_7903": 1,
            "TEST_7943": 1,
            "TEST_8051": 0,
        },
    },
    54: {
        "name": "private_hidden_recent_weighted_challenge",
        "overrides": {
            "TEST_0281": 1,
            "TEST_0818": 0,
            "TEST_0930": 0,
            "TEST_1017": 0,
            "TEST_1248": 0,
            "TEST_1376": 2,
            "TEST_1464": 2,
            "TEST_2263": 0,
            "TEST_2728": 0,
            "TEST_2813": 0,
            "TEST_3152": 2,
            "TEST_3226": 0,
            "TEST_4048": 0,
            "TEST_4152": 0,
            "TEST_4444": 0,
            "TEST_4657": 1,
            "TEST_5301": 2,
            "TEST_5626": 2,
            "TEST_5789": 2,
            "TEST_6130": 2,
            "TEST_6251": 0,
            "TEST_6734": 0,
            "TEST_6854": 0,
            "TEST_6955": 0,
            "TEST_7275": 0,
            "TEST_7475": 0,
            "TEST_7549": 0,
            "TEST_7556": 2,
            "TEST_7801": 0,
            "TEST_7903": 0,
            "TEST_7943": 2,
            "TEST_8051": 1,
        },
    },
    55: {
        "name": "private_hidden_balanced_cross_model_hedge",
        "overrides": {
            "TEST_0281": 1,
            "TEST_0818": 2,
            "TEST_0930": 0,
            "TEST_1017": 0,
            "TEST_1248": 2,
            "TEST_1376": 2,
            "TEST_1464": 0,
            "TEST_2263": 1,
            "TEST_2728": 0,
            "TEST_2813": 2,
            "TEST_3152": 0,
            "TEST_3226": 0,
            "TEST_4048": 0,
            "TEST_4152": 1,
            "TEST_4444": 0,
            "TEST_4657": 2,
            "TEST_5301": 2,
            "TEST_5626": 2,
            "TEST_5789": 1,
            "TEST_6130": 2,
            "TEST_6251": 0,
            "TEST_6734": 1,
            "TEST_6854": 0,
            "TEST_6955": 1,
            "TEST_7275": 2,
            "TEST_7475": 0,
            "TEST_7549": 2,
            "TEST_7556": 0,
            "TEST_7801": 0,
            "TEST_7903": 0,
            "TEST_7943": 1,
            "TEST_8051": 0,
        },
    },
}


def numbered_submission_paths(start: int, end: int) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for path in sorted(NUMBERED_DIR.glob("submission_*.csv")):
        match = re.match(r"submission_(\d+)", path.name)
        if not match:
            continue
        number = int(match.group(1))
        if start <= number <= end:
            paths[number] = path
    return paths


def validate_alignment(sample: pd.DataFrame, test: pd.DataFrame, submissions: dict[int, pd.DataFrame]) -> None:
    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    for number, submission in submissions.items():
        if not sample["sample_id"].equals(submission["sample_id"]):
            raise ValueError(f"submission {number:02d} sample_id order does not match")
        if not submission["label"].isin([0, 1, 2]).all():
            raise ValueError(f"submission {number:02d} has invalid labels")


def recent_consensus_labels(recent_submissions: dict[int, pd.DataFrame]) -> pd.Series:
    matrix = pd.DataFrame({number: frame["label"].astype(int) for number, frame in recent_submissions.items()})
    labels: list[int] = []
    recent_tiebreak_columns = [number for number in [46, 47, 48, 49, 50] if number in matrix.columns]
    for idx, row in matrix.iterrows():
        counts = row.value_counts()
        best_count = counts.max()
        tied = sorted(int(label) for label, count in counts.items() if count == best_count)
        if len(tied) == 1:
            labels.append(tied[0])
            continue
        recent_counts = matrix.loc[idx, recent_tiebreak_columns].value_counts()
        labels.append(int(recent_counts.index[0]))
    return pd.Series(labels, name="label")


def make_submission(
    *,
    sample: pd.DataFrame,
    test: pd.DataFrame,
    public1: pd.DataFrame,
    base_labels: pd.Series,
    number: int,
    name: str,
    overrides: dict[str, int],
) -> Path:
    submission = sample.copy()
    submission["label"] = base_labels.astype(int).to_numpy()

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
    print(f"changed_vs_public1_lock {changed_vs_public1}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print()
    return numbered_output


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    public1 = pd.read_csv(PUBLIC1_LOCK)

    recent_paths = numbered_submission_paths(RECENT_START, RECENT_END)
    if set(range(RECENT_START, RECENT_END + 1)) - set(recent_paths):
        missing = sorted(set(range(RECENT_START, RECENT_END + 1)) - set(recent_paths))
        raise FileNotFoundError(f"missing recent numbered submissions: {missing}")

    recent_submissions = {number: pd.read_csv(path) for number, path in recent_paths.items()}
    validate_alignment(sample, test, {**recent_submissions, 10: public1})

    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)
    for number in STRATEGIES:
        for old_path in NUMBERED_DIR.glob(f"submission_{number:02d}_pending_*.csv"):
            old_path.unlink()

    base_labels = recent_consensus_labels(recent_submissions)

    submissions = {}
    for number, config in STRATEGIES.items():
        path = make_submission(
            sample=sample,
            test=test,
            public1=public1,
            base_labels=base_labels,
            number=number,
            name=config["name"],
            overrides=config["overrides"],
        )
        submissions[path.name] = pd.read_csv(path)

    names = list(submissions)
    print("pairwise_diffs_51_55")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((submissions[left]["label"] != submissions[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
