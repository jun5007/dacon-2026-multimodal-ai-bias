from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"

THRESHOLD = 0.50
RAW_INPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
RAW_OUTPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_m050_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_m050.csv"
UPLOAD_OUTPUT = OUTPUT_DIR / "submission.csv"
FIRST_SUBMISSION = OUTPUT_DIR / "submission_01_flan_t5_base_text_llm.csv"


def main() -> None:
    raw = pd.read_csv(RAW_INPUT)
    sample = pd.read_csv(SAMPLE_CSV)

    raw2 = raw.copy()
    use_uncertainty = (
        (raw2["is_ambiguous_pred"].astype(int) == 1)
        & (raw2["uncertainty_label"].astype(int) >= 0)
        & (raw2["ambiguity_margin"].astype(float) >= THRESHOLD)
    )

    raw2["label"] = raw2["base_llm_label"].astype(int)
    raw2.loc[use_uncertainty, "label"] = raw2.loc[use_uncertainty, "uncertainty_label"].astype(int)
    raw2["source_thresholded"] = "flan_t5_base_llm"
    raw2.loc[use_uncertainty, "source_thresholded"] = "bbq_ambiguity_m050_to_uncertainty"

    submission = sample[["sample_id"]].merge(raw2[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)

    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    raw2.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(UPLOAD_OUTPUT, index=False, encoding="utf-8")

    first = pd.read_csv(FIRST_SUBMISSION)
    print("saved", SUBMISSION_OUTPUT)
    print("upload", UPLOAD_OUTPUT)
    print("rows", len(submission))
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print("source_counts")
    print(raw2["source_thresholded"].value_counts().to_string())
    print("diff_from_first", int((first["label"] != submission["label"]).sum()))
    print("head")
    print(submission.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
