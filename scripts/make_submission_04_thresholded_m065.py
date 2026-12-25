from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"

THRESHOLD = 0.65
RAW_INPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
RAW_OUTPUT = OUTPUT_DIR / "submission_04_bbq_ambiguity_hybrid_m065_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_04_bbq_ambiguity_hybrid_m065.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_04_pending_m065.csv"


def main() -> None:
    NUMBERED_DIR.mkdir(exist_ok=True)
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
    output.loc[use_uncertainty, "source_thresholded"] = "bbq_ambiguity_m065_to_uncertainty"

    submission = sample[["sample_id"]].merge(output[["sample_id", "label"]], on="sample_id", how="left")
    submission["label"] = submission["label"].fillna(0).astype(int)

    assert len(submission) == len(sample)
    assert submission["label"].between(0, 2).all()

    output.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    second = pd.read_csv(NUMBERED_DIR / "submission_02_score_0.81075.csv")
    third = pd.read_csv(NUMBERED_DIR / "submission_03_score_0.81075.csv")

    print("saved", SUBMISSION_OUTPUT)
    print("numbered", NUMBERED_OUTPUT)
    print("rows", len(submission))
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print("source_counts")
    print(output["source_thresholded"].value_counts().to_string())
    print("diff_from_submission_02", int((second["label"] != submission["label"]).sum()))
    print("diff_from_submission_03", int((third["label"] != submission["label"]).sum()))
    print("head")
    print(submission.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
