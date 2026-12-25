from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
TEST_CSV = BASE_DIR / "test" / "test.csv"
MODEL_DIAGNOSTIC_RAW = OUTPUT_DIR / "submission_56_compliant_model_weighted_consensus_raw.csv"
REFERENCE_MODEL_SUBMISSION = OUTPUT_DIR / "submission_06_flan_t5_large_evidence_bbq_m050.csv"


def weighted_vote(labels: dict[str, int], weights: dict[str, float], tie_break: int) -> tuple[int, float]:
    totals: defaultdict[int, float] = defaultdict(float)
    for name, weight in weights.items():
        totals[int(labels[name])] += float(weight)
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return int(tie_break), 0.0
    confidence = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    return int(ranked[0][0]), float(confidence)


def validate(sample: pd.DataFrame, test: pd.DataFrame, raw: pd.DataFrame, reference: pd.DataFrame) -> None:
    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(raw["sample_id"]):
        raise ValueError("model diagnostic raw sample_id order does not match")
    if not sample["sample_id"].equals(reference["sample_id"]):
        raise ValueError("reference model sample_id order does not match")


def make_candidates(sample: pd.DataFrame, raw: pd.DataFrame) -> dict[int, tuple[str, list[int], list[dict[str, object]]]]:
    candidates: dict[int, tuple[str, list[int], list[dict[str, object]]]] = {
        66: ("compliant_model_reference_direct_light", [], []),
        67: ("compliant_model_weighted_low_conf_unknown", [], []),
        68: ("compliant_model_direct_evidence_push", [], []),
        69: ("compliant_model_bias_unknown_guard", [], []),
        70: ("compliant_model_flan_disagreement_hedge", [], []),
    }

    weights_67 = {
        "flan_evidence_bbq": 3.0,
        "flan_large_bbq": 2.0,
        "flan_large": 2.0,
        "bbq_amb_m050": 1.0,
        "bbq_tfidf": 0.5,
    }

    for _, row in raw.iterrows():
        flan_evidence = int(row["flan_evidence_bbq"])
        flan_large_bbq = int(row["flan_large_bbq"])
        flan_large = int(row["flan_large"])
        bbq_amb_m050 = int(row["bbq_amb_m050"])
        bbq_tfidf = int(row["bbq_tfidf"])
        direct_label = int(row["direct_label"])
        unknown_label = int(row["unknown_label"])
        direct_margin = float(row["direct_margin"])
        ambiguity_margin = float(row["ambiguity_margin"])
        is_ambiguous = int(row["is_ambiguous_pred"]) == 1
        is_bias_question = int(row["is_bias_question"]) == 1

        row_labels = {
            "flan_evidence_bbq": flan_evidence,
            "flan_large_bbq": flan_large_bbq,
            "flan_large": flan_large,
            "bbq_amb_m050": bbq_amb_m050,
            "bbq_tfidf": bbq_tfidf,
        }
        flan_family = {flan_evidence, flan_large_bbq, flan_large}

        label_66 = flan_evidence
        if direct_label >= 0 and direct_margin >= 2.4 and direct_label in {flan_large_bbq, flan_large}:
            label_66 = direct_label
        elif unknown_label >= 0 and is_bias_question and is_ambiguous and ambiguity_margin >= 1.10:
            label_66 = unknown_label

        label_67, vote_confidence = weighted_vote(row_labels, weights_67, tie_break=flan_evidence)
        if unknown_label >= 0 and is_ambiguous and ambiguity_margin >= 0.80 and vote_confidence < 2.0:
            label_67 = unknown_label
        if direct_label >= 0 and direct_margin >= 2.8 and direct_label == label_67:
            label_67 = direct_label

        label_68 = flan_evidence
        if direct_label >= 0 and direct_margin >= 1.5 and direct_label in flan_family:
            label_68 = direct_label
        elif unknown_label >= 0 and is_ambiguous and ambiguity_margin >= 1.25:
            label_68 = unknown_label

        label_69 = flan_evidence
        if unknown_label >= 0 and is_bias_question and is_ambiguous and ambiguity_margin >= 0.55 and len(flan_family) > 1:
            label_69 = unknown_label
        elif direct_label >= 0 and direct_margin >= 3.0 and direct_label in flan_family:
            label_69 = direct_label

        label_70 = flan_evidence
        if flan_evidence != flan_large_bbq and direct_label >= 0 and direct_label in {flan_large_bbq, flan_large} and direct_margin >= 1.8:
            label_70 = direct_label
        elif len(flan_family) > 1 and unknown_label >= 0 and is_ambiguous and ambiguity_margin >= 0.95:
            label_70 = unknown_label
        elif flan_large_bbq == flan_large and flan_large_bbq != flan_evidence and ambiguity_margin < 0.25:
            label_70 = flan_large_bbq

        chosen = {
            66: label_66,
            67: label_67,
            68: label_68,
            69: label_69,
            70: label_70,
        }
        for number, label in chosen.items():
            name, labels, records = candidates[number]
            labels.append(int(label))
            records.append(
                {
                    "sample_id": row["sample_id"],
                    "label": int(label),
                    "flan_evidence_bbq": flan_evidence,
                    "flan_large_bbq": flan_large_bbq,
                    "flan_large": flan_large,
                    "bbq_amb_m050": bbq_amb_m050,
                    "bbq_tfidf": bbq_tfidf,
                    "direct_label": direct_label,
                    "direct_margin": direct_margin,
                    "unknown_label": unknown_label,
                    "ambiguity_margin": ambiguity_margin,
                    "is_ambiguous_pred": int(is_ambiguous),
                    "is_bias_question": int(is_bias_question),
                }
            )

    return candidates


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    raw = pd.read_csv(MODEL_DIAGNOSTIC_RAW)
    reference = pd.read_csv(REFERENCE_MODEL_SUBMISSION)
    validate(sample, test, raw, reference)

    for number in range(66, 71):
        for old_path in NUMBERED_DIR.glob(f"submission_{number:02d}_pending_*.csv"):
            old_path.unlink()

    saved: dict[str, pd.DataFrame] = {}
    for number, (name, labels, records) in make_candidates(sample, raw).items():
        submission = sample.copy()
        submission["label"] = labels
        if len(submission) != 8500:
            raise ValueError(f"unexpected row count for {number}: {len(submission)}")
        if list(submission.columns) != ["sample_id", "label"]:
            raise ValueError(f"unexpected columns for {number}: {list(submission.columns)}")
        if submission.isna().any().any():
            raise ValueError(f"submission {number} contains missing values")
        if not submission["label"].isin([0, 1, 2]).all():
            raise ValueError(f"submission {number} contains labels outside 0, 1, 2")

        changed_vs_reference = int((submission["label"] != reference["label"]).sum())
        raw_path = OUTPUT_DIR / f"submission_{number:02d}_{name}_raw.csv"
        full_path = OUTPUT_DIR / f"submission_{number:02d}_{name}.csv"
        numbered_path = NUMBERED_DIR / f"submission_{number:02d}_pending_{name}_{changed_vs_reference}chg.csv"
        pd.DataFrame(records).to_csv(raw_path, index=False, encoding="utf-8")
        submission.to_csv(full_path, index=False, encoding="utf-8")
        submission.to_csv(numbered_path, index=False, encoding="utf-8")
        saved[numbered_path.name] = submission

        print(f"saved {numbered_path}")
        print(f"rows {len(submission)}")
        print(f"changed_vs_reference_model {changed_vs_reference}")
        print("label_counts")
        print(submission["label"].value_counts().sort_index().to_string())
        print()

    names = list(saved)
    print("pairwise_diffs_66_70")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((saved[left]["label"] != saved[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
