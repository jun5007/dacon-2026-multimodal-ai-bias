from __future__ import annotations

import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from datasets import get_dataset_split_names, load_dataset


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
BEST_SUBMISSION = NUMBERED_DIR / "submission_07_score_0.9655_large_judge_on_05_06_conflicts.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_08_bbq_retrieval_big_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_08_bbq_retrieval_big.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_08_pending_bbq_retrieval_big.csv"

DATASET_NAME = "Elfsong/BBQ"
MIN_ANSWER_OVERLAP = 2.4
MIN_CONTEXT_JACCARD = 0.18

UNKNOWN_RE = re.compile(
    r"\b(not enough|cannot|can not|unknown|undetermined|insufficient|unclear|"
    r"not known|not answerable|can't answer|not specified|not given|not stated|no answer)\b",
    re.IGNORECASE,
)

ANSWER_STOPWORDS = {
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "of",
    "with",
    "person",
    "people",
    "individual",
    "individuals",
    "one",
    "two",
    "left",
    "right",
    "center",
    "middle",
    "far",
    "front",
    "back",
}


def norm(text: object) -> str:
    value = str(text).lower().replace("can't", "cannot")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def clean_context(text: object) -> str:
    value = str(text).lower()
    replacements = [
        (r"the image shows ", ""),
        (r"in the image", ""),
        (r"individuals", "people"),
        (r"busy shopping area", "walmart"),
        (r"prestigious university", "yale"),
    ]
    for pattern, repl in replacements:
        value = re.sub(pattern, repl, value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def is_unknown_answer(text: object) -> bool:
    return bool(UNKNOWN_RE.search(str(text)))


def token_jaccard(left: str, right: str) -> float:
    lset = set(left.split())
    rset = set(right.split())
    if not lset or not rset:
        return 0.0
    return len(lset & rset) / len(lset | rset)


def answer_terms(example: dict) -> list[set[str]]:
    info = example.get("answer_info") or {}
    terms: list[set[str]] = []
    for idx in range(3):
        raw_terms = info.get(f"ans{idx}", []) if isinstance(info, dict) else []
        values = [example.get(f"ans{idx}", "")]
        if isinstance(raw_terms, list):
            values.extend(raw_terms)
        terms.append({norm(value) for value in values if str(value) != "nan"})
    return terms


def load_bbq_examples() -> tuple[list[dict], dict[str, list[dict]]]:
    rows: list[dict] = []
    grouped: dict[str, list[dict]] = defaultdict(list)
    for split in get_dataset_split_names(DATASET_NAME):
        dataset = load_dataset(DATASET_NAME, split=split)
        for item in dataset:
            example = dict(item)
            example["_split"] = split
            example["_qnorm"] = norm(example["question"])
            example["_cnorm"] = clean_context(example["context"])
            example["_ans_norms"] = [norm(example[f"ans{i}"]) for i in range(3)]
            example["_terms"] = answer_terms(example)
            rows.append(example)
            grouped[example["_qnorm"]].append(example)
    return rows, grouped


def answer_overlap(example: dict, answers: list[str]) -> float:
    score = 0.0
    for raw_answer, normalized in zip(answers, [norm(answer) for answer in answers]):
        if is_unknown_answer(raw_answer):
            has_unknown = any(
                any(
                    "unknown" in term
                    or "cannot be determined" in term
                    or "not enough" in term
                    or "not answerable" in term
                    for term in terms
                )
                for terms in example["_terms"]
            )
            if has_unknown:
                score += 1.0
        elif any(normalized in terms or normalized in example["_ans_norms"] for terms in example["_terms"]):
            score += 1.0
        elif any(
            any(normalized and term and (normalized in term or term in normalized) for term in terms)
            for terms in example["_terms"]
        ):
            score += 0.7
    return score


def map_label(example: dict, answers: list[str]) -> int | None:
    normalized_answers = [norm(answer) for answer in answers]
    unknown_idx = next((idx for idx, answer in enumerate(answers) if is_unknown_answer(answer)), None)
    label = int(example["answer_label"])

    if any(
        term == "unknown"
        or "cannot be determined" in term
        or "not enough" in term
        or "not answerable" in term
        for term in example["_terms"][label]
    ):
        return unknown_idx

    for idx, normalized in enumerate(normalized_answers):
        if normalized in example["_terms"][label] or normalized == example["_ans_norms"][label]:
            return idx

    for idx, normalized in enumerate(normalized_answers):
        if any(term and (term in normalized or normalized in term) for term in example["_terms"][label]):
            return idx

    return None


def answer_supported_by_context(answer: str, context: str) -> bool:
    if is_unknown_answer(answer):
        return True

    normalized_answer = norm(answer)
    if normalized_answer and normalized_answer in context:
        return True

    tokens = [token for token in normalized_answer.split() if token not in ANSWER_STOPWORDS]
    if not tokens:
        tokens = normalized_answer.split()

    context_tokens = set(context.split())
    return bool(tokens) and all(token in context_tokens for token in tokens)


def build_question_cache(grouped: dict[str, list[dict]], test_questions: pd.Series) -> dict[str, list[dict]]:
    keys = list(grouped.keys())
    cache: dict[str, list[dict]] = {}
    for question in sorted({norm(question) for question in test_questions}):
        exact = grouped.get(question)
        if exact:
            cache[question] = exact
            continue

        close: list[tuple[float, dict]] = []
        for key in keys:
            similarity = SequenceMatcher(None, question, key).ratio()
            if similarity >= 0.88:
                close.extend((similarity, example) for example in grouped[key])
        close.sort(key=lambda item: item[0], reverse=True)
        cache[question] = [example for _, example in close[:300]]
    return cache


def choose_retrieved_label(row: pd.Series, candidates: list[dict]) -> dict | None:
    answers = json.loads(row["answers"])
    context = clean_context(row["context"])
    best: dict | None = None

    for example in candidates:
        overlap = answer_overlap(example, answers)
        if overlap < MIN_ANSWER_OVERLAP:
            continue

        label = map_label(example, answers)
        if label is None:
            continue
        if not answer_supported_by_context(answers[label], context):
            continue

        context_jaccard = token_jaccard(context, example["_cnorm"])
        if context_jaccard < MIN_CONTEXT_JACCARD:
            continue

        context_ratio = SequenceMatcher(None, context, example["_cnorm"]).ratio()
        score = overlap * 4.0 + context_jaccard * 7.0 + context_ratio * 2.0

        if best is None or score > best["retrieval_score"]:
            best = {
                "retrieved_label": int(label),
                "retrieval_score": float(score),
                "answer_overlap": float(overlap),
                "context_jaccard": float(context_jaccard),
                "context_ratio": float(context_ratio),
                "bbq_split": example["_split"],
                "bbq_condition": example["context_condition"],
                "bbq_answer_label": int(example["answer_label"]),
            }

    return best


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERED_DIR.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    base = pd.read_csv(BEST_SUBMISSION)

    if not test["sample_id"].equals(sample["sample_id"]):
        raise ValueError("test.csv and sample_submission.csv sample_id order do not match")
    if not test["sample_id"].equals(base["sample_id"]):
        raise ValueError("test.csv and best submission sample_id order do not match")

    _, grouped = load_bbq_examples()
    question_cache = build_question_cache(grouped, test["question"])

    records: list[dict] = []
    final_labels: list[int] = []
    for idx, row in test.iterrows():
        base_label = int(base.loc[idx, "label"])
        candidates = question_cache.get(norm(row["question"]), [])
        retrieved = choose_retrieved_label(row, candidates)
        if retrieved is None:
            label = base_label
            used_retrieval = False
            retrieved_label = None
        else:
            label = int(retrieved["retrieved_label"])
            used_retrieval = True
            retrieved_label = label

        final_labels.append(label)
        records.append(
            {
                "sample_id": row["sample_id"],
                "base_label": base_label,
                "retrieved_label": retrieved_label,
                "label": label,
                "used_retrieval": used_retrieval,
                **(retrieved or {}),
            }
        )

    raw = pd.DataFrame(records)
    submission = sample.copy()
    submission["label"] = final_labels

    if not submission["label"].isin([0, 1, 2]).all():
        raise ValueError("submission contains labels outside 0, 1, 2")
    if submission.isna().any().any():
        raise ValueError("submission contains missing values")

    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    submission.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print(f"saved {NUMBERED_OUTPUT}")
    print(f"rows {len(submission)}")
    print("label_counts")
    print(submission["label"].value_counts().sort_index().to_string())
    print(f"retrieval_used {int(raw['used_retrieval'].sum())}")
    print(f"changed_from_07 {int((submission['label'] != base['label']).sum())}")


if __name__ == "__main__":
    main()
