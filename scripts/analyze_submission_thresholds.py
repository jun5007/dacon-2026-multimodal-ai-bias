from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
RAW_INPUT = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"
FIRST_SUBMISSION = OUTPUT_DIR / "submission_01_flan_t5_base_text_llm.csv"
SECOND_SUBMISSION = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_m050.csv"


def build_for_threshold(raw: pd.DataFrame, threshold: float) -> pd.Series:
    use_uncertainty = (
        (raw["is_ambiguous_pred"].astype(int) == 1)
        & (raw["uncertainty_label"].astype(int) >= 0)
        & (raw["ambiguity_margin"].astype(float) >= threshold)
    )
    labels = raw["base_llm_label"].astype(int).copy()
    labels.loc[use_uncertainty] = raw.loc[use_uncertainty, "uncertainty_label"].astype(int)
    return labels


def main() -> None:
    raw = pd.read_csv(RAW_INPUT)
    first = pd.read_csv(FIRST_SUBMISSION)
    second = pd.read_csv(SECOND_SUBMISSION)

    print("threshold changed_from_first changed_from_m050 counts")
    for threshold in [-0.25, 0.0, 0.25, 0.35, 0.50, 0.65, 0.75, 0.90, 1.00, 1.10, 1.25, 1.50]:
        labels = build_for_threshold(raw, threshold)
        counts = labels.value_counts().sort_index().to_dict()
        changed_first = int((labels.reset_index(drop=True) != first["label"].reset_index(drop=True)).sum())
        changed_second = int((labels.reset_index(drop=True) != second["label"].reset_index(drop=True)).sum())
        print(f"{threshold:>7.2f} {changed_first:>18} {changed_second:>18} {counts}")


if __name__ == "__main__":
    main()
