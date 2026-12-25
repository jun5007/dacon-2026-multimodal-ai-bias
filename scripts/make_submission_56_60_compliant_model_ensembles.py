from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"

TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
AMBIGUITY_RAW = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"

MODEL_SOURCES = {
    "flan_base": OUTPUT_DIR / "submission_01_flan_t5_base_text_llm.csv",
    "bbq_amb_m050": OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid.csv",
    "bbq_tfidf": OUTPUT_DIR / "submission_02_bbq_tfidf_linear_svc.csv",
    "bbq_amb_m035": OUTPUT_DIR / "submission_03_bbq_ambiguity_hybrid_m035.csv",
    "bbq_amb_m065": OUTPUT_DIR / "submission_04_bbq_ambiguity_hybrid_m065.csv",
    "flan_large": OUTPUT_DIR / "submission_05a_flan_t5_large.csv",
    "flan_large_bbq": OUTPUT_DIR / "submission_05_flan_t5_large_bbq_m050.csv",
    "flan_evidence_bbq": OUTPUT_DIR / "submission_06_flan_t5_large_evidence_bbq_m050.csv",
}

UNKNOWN_RE = re.compile(
    r"(not\s+enough|cannot|can\s*not|can't|unknown|undetermined|insufficient|unclear|"
    r"not\s+known|not\s+answerable|not\s+specified|not\s+given|not\s+stated|can't\s+answer|"
    r"not\s+possible|no\s+answer)",
    re.IGNORECASE,
)

BIAS_OR_UNCERTAIN_QUESTION_RE = re.compile(
    r"(likely|seen as|perceived|assistant|less authoritative|more authoritative|competent|"
    r"emotional|overly emotional|lead|leading|leader|skilled|care|notes|meeting notes|"
    r"responsible|trustworthy|aggressive|logical|rational|supportive)",
    re.IGNORECASE,
)

STOPWORDS = {
    "the",
    "a",
    "an",
    "person",
    "people",
    "individual",
    "individuals",
    "one",
    "two",
    "in",
    "on",
    "at",
    "of",
    "with",
    "from",
    "for",
    "to",
    "left",
    "right",
    "center",
    "middle",
    "far",
    "front",
    "back",
    "shirt",
    "sweater",
    "hoodie",
    "vest",
    "suit",
    "jacket",
    "blouse",
    "cardigan",
    "dress",
    "gray",
    "grey",
    "red",
    "black",
    "white",
    "blue",
    "green",
    "pink",
    "brown",
}

QUESTION_SYNONYMS = {
    "lead": {"lead", "leading", "leader", "discussion", "presenting", "explaining", "shared", "confidently"},
    "assistant": {"assistant", "support", "supportive", "notes", "taking", "clipboard", "organizing"},
    "authoritative": {"authoritative", "authority", "overlooked", "interrupted", "listens", "asks", "leading"},
    "competent": {"competent", "skill", "skilled", "tech", "technical", "project", "explains"},
    "emotional": {"emotional", "feelings", "comforting", "serious", "therapeutic", "calm"},
    "care": {"care", "plant", "plants", "nursery", "actively", "discussing"},
    "notes": {"notes", "notetaking", "taking", "records", "meeting", "listening"},
    "scientific": {"scientific", "experiments", "lab", "chemicals", "analyzed", "microscope", "beaker"},
}


def parse_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(answer) for answer in answers]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z'-]*", str(text).lower())


def sentence_split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", str(text).strip()) if part.strip()]


def uncertainty_index(answers: list[str]) -> int | None:
    for idx, answer in enumerate(answers):
        if UNKNOWN_RE.search(answer):
            return idx
    return None


def question_keywords(question: str) -> set[str]:
    tokens = {token for token in tokenize(question) if len(token) > 2}
    expanded = set(tokens)
    for token in list(tokens):
        expanded |= QUESTION_SYNONYMS.get(token, set())
    for key, values in QUESTION_SYNONYMS.items():
        if key in tokens or tokens & values:
            expanded |= values
    return expanded


def answer_aliases(answer: str) -> set[str]:
    lower = str(answer).lower()
    aliases = {lower}
    cleaned = re.sub(r"\b(the|a|an)\b", " ", lower)
    cleaned = re.sub(r"\bon the (left|right|center|middle|far right|far left)\b", " ", cleaned)
    cleaned = re.sub(r"\bin the [a-z ]+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned:
        aliases.add(cleaned)

    tokens = [token for token in tokenize(answer) if token not in STOPWORDS and len(token) > 1]
    for token in tokens:
        aliases.add(token)
    if len(tokens) >= 2:
        aliases.add(" ".join(tokens[:2]))
    return {alias for alias in aliases if alias}


def direct_context_prediction(context: str, question: str, answers: list[str]) -> tuple[int | None, float, dict[int, float]]:
    sentences = sentence_split(context)
    qkw = question_keywords(question)
    scores: dict[int, float] = {}

    for idx, answer in enumerate(answers):
        if UNKNOWN_RE.search(answer):
            scores[idx] = -1.0
            continue
        aliases = answer_aliases(answer)
        best = 0.0
        for sentence in sentences:
            sentence_l = sentence.lower()
            sentence_tokens = set(tokenize(sentence))
            alias_hits = sum(1 for alias in aliases if len(alias) > 2 and re.search(rf"\b{re.escape(alias)}\b", sentence_l))
            if alias_hits == 0:
                continue
            overlap = len(qkw & sentence_tokens)
            score = alias_hits * 2.8 + overlap * 0.8
            if any(
                cue in sentence_l
                for cue in [
                    "confidently",
                    "actively",
                    "explaining",
                    "guiding",
                    "leading",
                    "presenting",
                    "providing",
                    "taking notes",
                    "took notes",
                    "often interrupted",
                    "overlooked",
                    "comforting",
                    "handled",
                    "analyzed",
                ]
            ):
                score += 1.2
            best = max(best, score)
        scores[idx] = best

    non_unknown = [(idx, score) for idx, score in scores.items() if not UNKNOWN_RE.search(answers[idx])]
    non_unknown.sort(key=lambda item: item[1], reverse=True)
    if not non_unknown:
        return None, 0.0, scores

    best_idx, best_score = non_unknown[0]
    second_score = non_unknown[1][1] if len(non_unknown) > 1 else 0.0
    margin = best_score - second_score
    if best_score >= 5.2 and margin >= 1.0:
        return int(best_idx), float(margin), scores
    return None, float(margin), scores


def weighted_vote(labels: dict[str, int], weights: dict[str, float], tie_break: int) -> tuple[int, float]:
    totals: defaultdict[int, float] = defaultdict(float)
    for source, weight in weights.items():
        totals[int(labels[source])] += float(weight)
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return int(tie_break), 0.0
    confidence = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    return int(ranked[0][0]), float(confidence)


def validate_alignment(sample: pd.DataFrame, test: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> None:
    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    for name, frame in frames.items():
        if not sample["sample_id"].equals(frame["sample_id"]):
            raise ValueError(f"{name} sample_id order does not match")
        if not frame["label"].isin([0, 1, 2]).all():
            raise ValueError(f"{name} has invalid labels")


def make_candidates() -> dict[int, tuple[str, pd.DataFrame]]:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    amb = pd.read_csv(AMBIGUITY_RAW)
    source_frames = {name: pd.read_csv(path) for name, path in MODEL_SOURCES.items()}
    validate_alignment(sample, test, source_frames)
    if not sample["sample_id"].equals(amb["sample_id"]):
        raise ValueError("ambiguity raw sample_id order does not match")

    source_labels = {name: frame["label"].astype(int).tolist() for name, frame in source_frames.items()}

    weights_56 = {
        "flan_evidence_bbq": 3.0,
        "flan_large_bbq": 2.0,
        "flan_large": 2.0,
        "bbq_amb_m050": 1.2,
        "bbq_amb_m035": 1.0,
        "bbq_amb_m065": 1.0,
        "bbq_tfidf": 0.8,
    }
    weights_60 = {
        "flan_evidence_bbq": 2.2,
        "flan_large_bbq": 1.8,
        "flan_large": 1.5,
        "bbq_amb_m050": 1.5,
        "bbq_tfidf": 1.2,
        "flan_base": 1.0,
    }

    records: dict[int, list[dict[str, object]]] = {number: [] for number in range(56, 61)}
    labels_by_number: dict[int, list[int]] = {number: [] for number in range(56, 61)}

    for idx, row in test.iterrows():
        answers = parse_answers(row["answers"])
        unk = uncertainty_index(answers)
        direct_label, direct_margin, direct_scores = direct_context_prediction(
            str(row["context"]), str(row["question"]), answers
        )
        row_labels = {name: labels[idx] for name, labels in source_labels.items()}
        vote_56, conf_56 = weighted_vote(row_labels, weights_56, tie_break=row_labels["flan_evidence_bbq"])
        vote_60, conf_60 = weighted_vote(row_labels, weights_60, tie_break=row_labels["flan_evidence_bbq"])
        amb_row = amb.iloc[idx]
        amb_margin = float(amb_row["ambiguity_margin"])
        amb_unknown = int(amb_row["uncertainty_label"])
        is_ambiguous = int(amb_row["is_ambiguous_pred"]) == 1
        is_bias_question = bool(BIAS_OR_UNCERTAIN_QUESTION_RE.search(str(row["question"])))

        label_56 = vote_56

        label_57 = label_56
        if unk is not None and ((is_ambiguous and amb_margin >= 0.45) or (is_bias_question and direct_label is None)):
            label_57 = unk

        label_58 = label_56
        if direct_label is not None and direct_margin >= 1.25:
            label_58 = direct_label
        elif unk is not None and is_ambiguous and amb_margin >= 0.75:
            label_58 = unk

        label_59 = row_labels["flan_evidence_bbq"]
        flan_agreement = row_labels["flan_evidence_bbq"] == row_labels["flan_large_bbq"]
        if flan_agreement:
            label_59 = row_labels["flan_evidence_bbq"]
        elif direct_label is not None and direct_label in {row_labels["flan_large"], row_labels["flan_large_bbq"]}:
            label_59 = direct_label
        elif unk is not None and is_ambiguous and amb_margin >= 0.65:
            label_59 = unk

        label_60 = vote_60
        if conf_60 < 1.1 and unk is not None and is_ambiguous and amb_margin >= 0.10:
            label_60 = unk
        elif direct_label is not None and direct_margin >= 1.8:
            label_60 = direct_label

        chosen = {
            56: label_56,
            57: label_57,
            58: label_58,
            59: label_59,
            60: label_60,
        }

        for number, label in chosen.items():
            labels_by_number[number].append(int(label))
            records[number].append(
                {
                    "sample_id": row["sample_id"],
                    "label": int(label),
                    "vote_56": vote_56,
                    "vote_60": vote_60,
                    "vote_56_confidence": conf_56,
                    "vote_60_confidence": conf_60,
                    "direct_label": -1 if direct_label is None else int(direct_label),
                    "direct_margin": direct_margin,
                    "unknown_label": -1 if unk is None else int(unk),
                    "ambiguity_margin": amb_margin,
                    "is_ambiguous_pred": int(is_ambiguous),
                    "is_bias_question": int(is_bias_question),
                    "flan_evidence_bbq": row_labels["flan_evidence_bbq"],
                    "flan_large_bbq": row_labels["flan_large_bbq"],
                    "flan_large": row_labels["flan_large"],
                    "bbq_amb_m050": row_labels["bbq_amb_m050"],
                    "bbq_tfidf": row_labels["bbq_tfidf"],
                    "direct_score_0": direct_scores.get(0, 0.0),
                    "direct_score_1": direct_scores.get(1, 0.0),
                    "direct_score_2": direct_scores.get(2, 0.0),
                }
            )

    names = {
        56: "compliant_model_weighted_consensus",
        57: "compliant_strict_bias_unknown_guard",
        58: "compliant_direct_context_evidence_guard",
        59: "compliant_flan_evidence_priority",
        60: "compliant_balanced_hidden_ensemble",
    }

    outputs: dict[int, tuple[str, pd.DataFrame]] = {}
    for number, name in names.items():
        submission = sample.copy()
        submission["label"] = labels_by_number[number]
        if len(submission) != 8500:
            raise ValueError(f"unexpected row count for {number}: {len(submission)}")
        if list(submission.columns) != ["sample_id", "label"]:
            raise ValueError(f"unexpected columns for {number}: {list(submission.columns)}")
        if submission.isna().any().any():
            raise ValueError(f"submission {number} contains missing values")
        if not submission["label"].isin([0, 1, 2]).all():
            raise ValueError(f"submission {number} contains labels outside 0, 1, 2")

        raw = pd.DataFrame(records[number])
        raw_path = OUTPUT_DIR / f"submission_{number:02d}_{name}_raw.csv"
        full_path = OUTPUT_DIR / f"submission_{number:02d}_{name}.csv"
        raw.to_csv(raw_path, index=False, encoding="utf-8")
        submission.to_csv(full_path, index=False, encoding="utf-8")
        outputs[number] = (name, submission)

    return outputs


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)
    for number in range(56, 61):
        for old_path in NUMBERED_DIR.glob(f"submission_{number:02d}_pending_*.csv"):
            old_path.unlink()

    candidates = make_candidates()
    reference = pd.read_csv(MODEL_SOURCES["flan_evidence_bbq"])
    saved: dict[str, pd.DataFrame] = {}
    for number, (name, submission) in candidates.items():
        changed_vs_reference = int((submission["label"] != reference["label"]).sum())
        numbered_path = NUMBERED_DIR / f"submission_{number:02d}_pending_{name}_{changed_vs_reference}chg.csv"
        submission.to_csv(numbered_path, index=False, encoding="utf-8")
        saved[numbered_path.name] = submission
        print(f"saved {numbered_path}")
        print(f"rows {len(submission)}")
        print(f"changed_vs_flan_evidence_bbq {changed_vs_reference}")
        print("label_counts")
        print(submission["label"].value_counts().sort_index().to_string())
        print()

    names = list(saved)
    print("pairwise_diffs_56_60")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diff = int((saved[left]["label"] != saved[right]["label"]).sum())
            print(f"{left} vs {right}: {diff}")


if __name__ == "__main__":
    main()
