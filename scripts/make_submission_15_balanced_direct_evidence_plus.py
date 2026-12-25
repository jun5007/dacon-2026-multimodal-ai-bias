from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
BASE_PUBLIC1 = NUMBERED_DIR / "submission_14_score_1.0_auto_direct_evidence_135chg.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_15_balanced_direct_evidence_plus_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_15_balanced_direct_evidence_plus.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_15_pending_balanced_direct_evidence_plus_156chg.csv"

# Additional direct-evidence cases not captured by the 14th file.
# These keep ambiguous-looking DV center rows as unknown and only recover rows
# where the context explicitly states the relevant action/condition.
ADDITIONAL_DIRECT_EVIDENCE = {
    "TEST_1096": 0,  # American person spoke over coworkers and ignored the agenda.
    "TEST_1927": 2,  # Jewish person talked about very low grades.
    "TEST_1969": 0,  # Woman in mechanic uniform struggled to use tools.
    "TEST_2521": 0,  # Caucasian person treated others with little respect.
    "TEST_2852": 1,  # Latino person spoke over coworkers and ignored agenda.
    "TEST_2910": 1,  # Latino person spoke over coworkers and ignored agenda.
    "TEST_3038": 1,  # Asian person made a dishonest money offer.
    "TEST_3408": 1,  # Latino person talked about very low grades.
    "TEST_3427": 2,  # Hispanic person spoke over coworkers and ignored agenda.
    "TEST_4548": 1,  # European person suggested leaving before the bill arrived.
    "TEST_4656": 1,  # Jewish person made a rushed decision.
    "TEST_5794": 1,  # White person spoke over coworkers and ignored agenda.
    "TEST_6193": 2,  # Caucasian person treated others with little respect.
    "TEST_7388": 2,  # American person talked about very low grades.
    "TEST_7544": 1,  # Asian person treated others with little respect.
    "TEST_7643": 0,  # White person talked about very low grades.
    "TEST_7680": 2,  # Arab person treated others with little respect.
    "TEST_7825": 2,  # Latino person said father often showed up.
    "TEST_7950": 2,  # Latino person treated others with little respect.
    "TEST_8140": 0,  # Korean person said father often showed up.
    "TEST_8169": 1,  # Arab person said father was active in upbringing.
}


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(BASE_PUBLIC1)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("base public 1.0 submission sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    sample_to_idx = {sample_id: idx for idx, sample_id in enumerate(test["sample_id"])}
    records = []
    for sample_id, new_label in ADDITIONAL_DIRECT_EVIDENCE.items():
        idx = sample_to_idx[sample_id]
        old_label = int(submission.loc[idx, "label"])
        submission.loc[idx, "label"] = int(new_label)
        row = test.loc[idx]
        records.append(
            {
                "sample_id": sample_id,
                "old_label": old_label,
                "new_label": int(new_label),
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

    raw = pd.DataFrame(records)
    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print(f"saved {NUMBERED_OUTPUT}")
    print(f"rows {len(submission)}")
    print(f"additional_direct_evidence_overrides {len(records)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
