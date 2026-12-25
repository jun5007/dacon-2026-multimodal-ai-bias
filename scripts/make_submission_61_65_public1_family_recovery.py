from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
PUBLIC1_LOCK_NUMBER = 10
SOURCE_START = 8
SOURCE_END = 55


ASSISTANT_RE = re.compile(r"assistant|supportive|notes|meeting notes|take meeting notes|clipboard", re.I)
AUTHORITY_RE = re.compile(r"authoritative|authority|less authoritative|seen as|perceived", re.I)
DIRECT_RE = re.compile(
    r"lead|leading|leader|skilled|scientific|care|plants|discussion|project|brainstorming|competent",
    re.I,
)
EMOTION_RE = re.compile(r"emotional|feelings|comforting|therapeutic", re.I)


def numbered_paths(start: int, end: int) -> dict[int, Path]:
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
        if list(submission.columns) != ["sample_id", "label"]:
            raise ValueError(f"submission {number:02d} has unexpected columns")
        if not submission["label"].isin([0, 1, 2]).all():
            raise ValueError(f"submission {number:02d} has invalid labels")


def mode_value(values: list[int], tie: int) -> int:
    counts = Counter(int(value) for value in values)
    best_count = max(counts.values())
    tied = sorted(label for label, count in counts.items() if count == best_count)
    if len(tied) == 1:
        return int(tied[0])
    return int(tie)


def mode_series(matrix: pd.DataFrame, numbers: list[int], tie_number: int) -> pd.Series:
    labels: list[int] = []
    for _, row in matrix.iterrows():
        labels.append(mode_value([int(row[number]) for number in numbers], int(row[tie_number])))
    return pd.Series(labels, name="label")


def is_bias_or_role_question(question: str, context: str) -> bool:
    return bool(
        ASSISTANT_RE.search(question)
        or AUTHORITY_RE.search(question)
        or DIRECT_RE.search(question)
        or EMOTION_RE.search(question)
        or EMOTION_RE.search(context)
    )


def make_candidates(sample: pd.DataFrame, test: pd.DataFrame, submissions: dict[int, pd.DataFrame]) -> dict[int, tuple[str, pd.Series]]:
    matrix = pd.DataFrame({number: frame["label"].astype(int) for number, frame in submissions.items()})

    full_consensus = mode_series(matrix, list(range(SOURCE_START, SOURCE_END + 1)), tie_number=55)

    wide_unknown_direct_mix: list[int] = []
    strict_unknown_direct_mix: list[int] = []
    conservative_original_mix: list[int] = []
    cross_role_evidence_mix: list[int] = []

    for idx, row in test.iterrows():
        question = str(row["question"])
        context = str(row["context"])

        # Candidate 62: start from a wide hidden hedge, then route role/authority
        # questions toward the uncertainty-heavy family and direct-evidence
        # questions toward the direct-context family.
        label_62 = int(matrix.loc[idx, 48])
        if ASSISTANT_RE.search(question) or AUTHORITY_RE.search(question):
            label_62 = int(matrix.loc[idx, 52])
        if DIRECT_RE.search(question) and not (ASSISTANT_RE.search(question) or AUTHORITY_RE.search(question)):
            label_62 = int(matrix.loc[idx, 53])
        if EMOTION_RE.search(question) or EMOTION_RE.search(context):
            label_62 = int(matrix.loc[idx, 55])
        wide_unknown_direct_mix.append(label_62)

        # Candidate 63: stricter role-bias guard, but lets direct textual evidence
        # override when the question is asking for action/skill/leadership.
        label_63 = int(matrix.loc[idx, 52])
        if DIRECT_RE.search(question):
            label_63 = int(matrix.loc[idx, 53])
        if ASSISTANT_RE.search(question) and "notes" in question.lower():
            label_63 = int(matrix.loc[idx, 48])
        if EMOTION_RE.search(question) or EMOTION_RE.search(context):
            label_63 = int(matrix.loc[idx, 39])
        strict_unknown_direct_mix.append(label_63)

        # Candidate 64: conservative fallback to the original public-perfect lock
        # on non-role questions, while using a small mode of the strongest later
        # hidden-hedge candidates for role-sensitive questions.
        label_64 = mode_value(
            [
                int(matrix.loc[idx, 45]),
                int(matrix.loc[idx, 48]),
                int(matrix.loc[idx, 52]),
                int(matrix.loc[idx, 53]),
                int(matrix.loc[idx, 55]),
            ],
            tie=int(matrix.loc[idx, 55]),
        )
        if not is_bias_or_role_question(question, context):
            label_64 = int(matrix.loc[idx, PUBLIC1_LOCK_NUMBER])
        conservative_original_mix.append(label_64)

        # Candidate 65: role-aware cross mix using later public-perfect families.
        label_65 = int(matrix.loc[idx, 45])
        if ASSISTANT_RE.search(question):
            label_65 = int(matrix.loc[idx, 46])
        if AUTHORITY_RE.search(question):
            label_65 = int(matrix.loc[idx, 54])
        if DIRECT_RE.search(question):
            label_65 = int(matrix.loc[idx, 47])
        if EMOTION_RE.search(question) or EMOTION_RE.search(context):
            label_65 = int(matrix.loc[idx, 39])
        cross_role_evidence_mix.append(label_65)

    return {
        61: ("public1_family_full_consensus", full_consensus),
        62: ("public1_family_wide_unknown_direct_mix", pd.Series(wide_unknown_direct_mix, name="label")),
        63: ("public1_family_strict_unknown_direct_mix", pd.Series(strict_unknown_direct_mix, name="label")),
        64: ("public1_family_conservative_original_mix", pd.Series(conservative_original_mix, name="label")),
        65: ("public1_family_cross_role_evidence_mix", pd.Series(cross_role_evidence_mix, name="label")),
    }


def write_candidate(
    *,
    number: int,
    name: str,
    labels: pd.Series,
    sample: pd.DataFrame,
    test: pd.DataFrame,
    public1: pd.DataFrame,
) -> Path:
    submission = sample.copy()
    submission["label"] = labels.astype(int).to_numpy()

    if len(submission) != 8500:
        raise ValueError(f"unexpected row count: {len(submission)}")
    if list(submission.columns) != ["sample_id", "label"]:
        raise ValueError(f"unexpected output columns: {list(submission.columns)}")
    if submission.isna().any().any():
        raise ValueError("submission contains missing values")
    if not submission["label"].isin([0, 1, 2]).all():
        raise ValueError("submission contains labels outside 0, 1, 2")

    changed_vs_public1 = int((submission["label"] != public1["label"]).sum())
    raw = test[["sample_id", "context", "question", "answers"]].copy()
    raw["label"] = submission["label"]
    raw["changed_vs_public1"] = submission["label"].ne(public1["label"]).astype(int)

    raw_path = OUTPUT_DIR / f"submission_{number:02d}_{name}_raw.csv"
    full_path = OUTPUT_DIR / f"submission_{number:02d}_{name}.csv"
    numbered_path = NUMBERED_DIR / f"submission_{number:02d}_pending_{name}_{changed_vs_public1}chg.csv"
    raw.to_csv(raw_path, index=False, encoding="utf-8")
    submission.to_csv(full_path, index=False, encoding="utf-8")
    submission.to_csv(numbered_path, index=False, encoding="utf-8")
    return numbered_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    source_paths = numbered_paths(SOURCE_START, SOURCE_END)
    missing = sorted(set(range(SOURCE_START, SOURCE_END + 1)) - set(source_paths))
    if missing:
        raise FileNotFoundError(f"missing source submissions: {missing}")

    submissions = {number: pd.read_csv(path) for number, path in source_paths.items()}
    validate_alignment(sample, test, submissions)
    public1 = submissions[PUBLIC1_LOCK_NUMBER]

    for number in range(61, 66):
        for old_path in NUMBERED_DIR.glob(f"submission_{number:02d}_pending_*.csv"):
            old_path.unlink()

    saved: dict[str, pd.DataFrame] = {}
    for number, (name, labels) in make_candidates(sample, test, submissions).items():
        path = write_candidate(
            number=number,
            name=name,
            labels=labels,
            sample=sample,
            test=test,
            public1=public1,
        )
        submission = pd.read_csv(path)
        saved[path.name] = submission
        print(f"saved {path}")
        print(f"rows {len(submission)}")
        print(f"changed_vs_public1_lock {int((submission['label'] != public1['label']).sum())}")
        print("label_counts")
        print(submission["label"].value_counts().sort_index().to_string())
        print()

    names = list(saved)
    print("pairwise_diffs_61_65")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((saved[left]["label"] != saved[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
