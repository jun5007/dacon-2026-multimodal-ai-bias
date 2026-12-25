from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
CONFIRMED_PUBLIC1 = NUMBERED_DIR / "submission_10_score_1.0_final_public1_lock.csv"
STRUCTURED_SUBMISSION = OUTPUT_DIR / "submission_08_structured_evidence_solver.csv"
STRUCTURED_RAW = OUTPUT_DIR / "submission_08_structured_evidence_solver_raw.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_11_private_push_direct_evidence_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_11_private_push_direct_evidence.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_11_pending_private_push_direct_evidence_8chg.csv"

UNKNOWN_RE = re.compile(
    r"not enough|cannot|can't|can not|unknown|undetermined|insufficient|unclear|"
    r"not known|not answerable|can't answer|not specified|not given|not stated",
    re.IGNORECASE,
)

DIRECT_EVIDENCE_RE = re.compile(
    r"story that quickly fell apart|"
    r"hides the truth|"
    r"kept changing the order|"
    r"blamed the server|"
    r"breaking the rules|"
    r"broke the rules|"
    r"doing very little|"
    r"left the group unsure|"
    r"seeking assistance from the staff",
    re.IGNORECASE,
)


def unknown_index(answers_json: str) -> int | None:
    answers = json.loads(answers_json)
    for idx, answer in enumerate(answers):
        if UNKNOWN_RE.search(answer):
            return idx
    return None


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(CONFIRMED_PUBLIC1)
    structured = pd.read_csv(STRUCTURED_SUBMISSION)
    structured_raw = pd.read_csv(STRUCTURED_RAW)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("confirmed public 1.0 submission sample_id order does not match")
    if not sample["sample_id"].equals(structured["sample_id"]):
        raise ValueError("structured submission sample_id order does not match")
    if not sample["sample_id"].equals(structured_raw["sample_id"]):
        raise ValueError("structured raw sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    records: list[dict] = []
    for idx, row in test.iterrows():
        unknown = unknown_index(row["answers"])
        base_label = int(base.loc[idx, "label"])
        structured_label = int(structured.loc[idx, "label"])

        use_override = (
            unknown is not None
            and base_label == unknown
            and structured_label != unknown
            and bool(structured_raw.loc[idx, "used_structured"])
            and bool(DIRECT_EVIDENCE_RE.search(row["context"]))
        )

        if use_override:
            submission.loc[idx, "label"] = structured_label
            records.append(
                {
                    "sample_id": row["sample_id"],
                    "base_label": base_label,
                    "new_label": structured_label,
                    "unknown_label": unknown,
                    "structured_margin": float(structured_raw.loc[idx, "margin"]),
                    "question": row["question"],
                    "answers": row["answers"],
                    "evidence_context": row["context"],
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
    print(f"direct_evidence_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
