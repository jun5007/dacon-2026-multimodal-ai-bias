from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"

THRESHOLD = 0.35
RAW_INPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
RAW_OUTPUT = OUTPUT_DIR / "submission_03_bbq_ambiguity_hybrid_m035_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_03_bbq_ambiguity_hybrid_m035.csv"
UPLOAD_OUTPUT = OUTPUT_DIR / "submission.csv"
SECOND_SUBMISSION = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_m050.csv"


def main() -> None:
    raw = pd.read_csv(RAW_INPUT)
    sample = pd.read_csv(SAMPLE_CSV)

    use_uncertainty = (
        (raw["is_ambiguous_pred"].astype(int) == 1)
        & (raw["uncertainty_label"].astype(int) >= 0)
        & (raw["ambiguity_margin"].astype(float) >= THRESHOLD)
    )

    output = raw.copy()
    output["label"] = output["base_llm_label"].astype(int)
    output.loc[use_uncertainty, "label"] = output.loc[use_uncertainty, "uncertainty_label"].astype(int)
    output["source_thresholded"] = "flan_t5_base_llm"
    output.loc[use_uncertainty, "source_thresholded"] = "bbq_ambiguity_m035_to_uncertainty"

    submission = sample[["sample_id"]].merge(output[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)

    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    output.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(UPLOAD_OUTPUT, index=False, encoding="utf-8")

    second = pd.read_csv(SECOND_SUBMISSION)
    print("saved", SUBMISSION_OUTPUT)
    print("upload", UPLOAD_OUTPUT)
    print("rows", len(submission))
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print("source_counts")
    print(output["source_thresholded"].value_counts().to_string())
    print("diff_from_second", int((second["label"] != submission["label"]).sum()))
    print("head")
    print(submission.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
