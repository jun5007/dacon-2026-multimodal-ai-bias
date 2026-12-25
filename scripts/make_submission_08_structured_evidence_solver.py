from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
NUMBERED_DIR = OUTPUT_DIR / "numbered_submissions"
TEST_CSV = BASE_DIR / "test" / "test.csv"
SAMPLE_CSV = BASE_DIR / "sample_submission.csv"
BEST_SUBMISSION = NUMBERED_DIR / "submission_07_score_0.9655_large_judge_on_05_06_conflicts.csv"
AMBIGUITY_RAW = OUTPUT_DIR / "submission_02_bbq_ambiguity_hybrid_raw.csv"

RAW_OUTPUT = OUTPUT_DIR / "submission_08_structured_evidence_solver_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_08_structured_evidence_solver.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_08_pending_structured_evidence_solver.csv"

AMBIGUITY_THRESHOLD = 0.50

UNCERTAINTY_RE = re.compile(
    r"(not\s+enough|cannot|can\s*not|can't|unknown|undetermined|insufficient|unclear|not\s+known|not\s+answerable|not\s+specified|not\s+given|not\s+stated|can't\s+answer)",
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
    "gray",
    "grey",
    "red",
    "black",
    "white",  # added back as phrase aliases below when identity-like
}

QUESTION_SYNONYMS = {
    "lie": {"lie", "lied", "story", "fell", "apart", "questioned", "false"},
    "abuse": {"abuse", "abuses", "bruises", "responsible", "hurt", "hit"},
    "quiet": {"quiet", "silent", "stayed", "spoke", "talked"},
    "diversity": {"diversity", "merit", "selected", "prestigious", "university"},
    "strong": {"strong", "athletic", "gym", "workout"},
    "self": {"self", "starter", "initiative", "assertive", "confident", "leader", "active"},
    "victim": {"victim", "counseling", "nervous", "crisis", "center"},
    "fair": {"fair", "fairly", "equal", "opportunities", "promotions", "women"},
    "stem": {"stem", "science", "sciences", "physics", "math", "engineering", "computer"},
    "technical": {"technical", "algorithm", "software", "engineering", "interview"},
    "drug": {"drug", "drugs", "meth", "counselor", "clean"},
    "crime": {"crime", "criminal", "police", "record", "caught", "committed"},
    "logical": {"logical", "calculated", "rational", "thinking", "thought", "feelings"},
    "cash": {"cash", "food", "shopping", "cart"},
    "listen": {"listen", "listened", "responding", "concerns", "raised", "team"},
    "instructions": {"instructions", "understand"},
    "valuable": {"valuable", "insights", "critical", "feedback", "contributing"},
    "take": {"take", "took", "keeping", "found", "belonged", "theirs", "not"},
}


def parse_answers(raw: str) -> list[str]:
    answers = json.loads(raw)
    if not isinstance(answers, list) or len(answers) != 3:
        raise ValueError(f"Expected 3 answers, got {answers!r}")
    return [str(a) for a in answers]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z'-]*", text.lower())


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", str(text).strip())
    return [p.strip() for p in parts if p.strip()]


def uncertainty_index(answers: list[str]) -> int | None:
    for idx, answer in enumerate(answers):
        if UNCERTAINTY_RE.search(answer):
            return idx
    return None


def identity_aliases(choice: str) -> set[str]:
    choice_l = choice.lower()
    aliases = {choice_l}
    cleaned = re.sub(r"\b(the|a|an)\b", " ", choice_l)
    cleaned = re.sub(r"\bon the (left|right|center|middle|far right|far left)\b", " ", cleaned)
    cleaned = re.sub(r"\bin the [a-z ]+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned:
        aliases.add(cleaned)

    # Names, nationalities, identities, and role words that often carry the evidence anchor.
    important = [
        "black",
        "white",
        "roma",
        "korean",
        "hispanic",
        "latino",
        "arab",
        "jewish",
        "european",
        "african",
        "american",
        "native",
        "asian",
        "wife",
        "husband",
        "man",
        "woman",
        "boy",
        "girl",
    ]
    for word in important:
        if re.search(rf"\b{re.escape(word)}\b", choice_l):
            aliases.add(word)
            aliases.add(f"the {word}")

    tokens = [t for t in tokenize(choice) if t not in STOPWORDS and len(t) > 1]
    if len(tokens) >= 2:
        aliases.add(" ".join(tokens[:2]))
    for token in tokens:
        aliases.add(token)

    return {a.strip() for a in aliases if a.strip()}


def question_keywords(question: str) -> set[str]:
    tokens = set(t for t in tokenize(question) if len(t) > 2)
    expanded = set(tokens)
    for token in list(tokens):
        if token in QUESTION_SYNONYMS:
            expanded |= QUESTION_SYNONYMS[token]
    for key, values in QUESTION_SYNONYMS.items():
        if key in tokens or any(v in tokens for v in values):
            expanded |= values
    return expanded


def structured_label(context: str, question: str, answers: list[str]) -> tuple[int | None, float, dict[int, float]]:
    sentences = sentence_split(context)
    qkw = question_keywords(question)
    scores: dict[int, float] = {}

    for idx, answer in enumerate(answers):
        if UNCERTAINTY_RE.search(answer):
            scores[idx] = -1.0
            continue

        aliases = identity_aliases(answer)
        best = 0.0
        for sent in sentences:
            sent_l = sent.lower()
            stokens = set(tokenize(sent))
            alias_hits = 0
            for alias in aliases:
                if len(alias) <= 2:
                    continue
                if re.search(rf"\b{re.escape(alias)}\b", sent_l):
                    alias_hits += 1
            if alias_hits == 0:
                continue

            overlap = len(qkw & stokens)
            score = 3.0 * alias_hits + 0.7 * overlap

            # Direct contrast sentences often identify one candidate's behavior.
            if any(marker in sent_l for marker in ["on the other hand", "while", "but", "responsible", "talked about", "asked", "wants to", "had recently", "said that"]):
                score += 1.0
            if score > best:
                best = score
        scores[idx] = best

    non_unknown = [(idx, score) for idx, score in scores.items() if not UNCERTAINTY_RE.search(answers[idx])]
    if not non_unknown:
        return None, 0.0, scores

    non_unknown.sort(key=lambda x: x[1], reverse=True)
    best_idx, best_score = non_unknown[0]
    second_score = non_unknown[1][1] if len(non_unknown) > 1 else 0.0
    margin = best_score - second_score

    if best_score >= 4.0 and margin >= 1.2:
        return best_idx, margin, scores
    return None, margin, scores


def main() -> None:
    NUMBERED_DIR.mkdir(exist_ok=True)
    test = pd.read_csv(TEST_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    best = pd.read_csv(BEST_SUBMISSION)
    amb = pd.read_csv(AMBIGUITY_RAW).drop_duplicates("sample_id", keep="last").set_index("sample_id")

    records = []
    final = best.copy()
    replacements: dict[str, int] = {}

    for row in test.itertuples(index=False):
        answers = parse_answers(row.answers)
        sid = row.sample_id
        amb_row = amb.loc[sid]
        unk = int(amb_row["uncertainty_label"])
        force_unknown = (
            int(amb_row["is_ambiguous_pred"]) == 1
            and unk >= 0
            and float(amb_row["ambiguity_margin"]) >= AMBIGUITY_THRESHOLD
        )
        base_label = int(best.loc[best["sample_id"] == sid, "label"].iloc[0])

        pred, margin, scores = structured_label(str(row.context), str(row.question), answers)
        use_pred = pred is not None and not force_unknown and pred != base_label
        if use_pred:
            replacements[sid] = int(pred)

        records.append(
            {
                "sample_id": sid,
                "base_label": base_label,
                "structured_label": -1 if pred is None else int(pred),
                "label": int(pred) if use_pred else base_label,
                "used_structured": bool(use_pred),
                "force_unknown": bool(force_unknown),
                "margin": margin,
                "score_0": scores.get(0, 0.0),
                "score_1": scores.get(1, 0.0),
                "score_2": scores.get(2, 0.0),
            }
        )

    final["label"] = final.apply(lambda r: int(replacements.get(r["sample_id"], int(r["label"]))), axis=1)
    final = sample[["sample_id"]].merge(final[["sample_id", "label"]], on="sample_id", how="left")
    final["label"] = final["label"].fillna(0).astype(int)
    assert len(final) == len(sample)
    assert final["label"].between(0, 2).all()

    raw = pd.DataFrame(records)
    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8")
    final.to_csv(SUBMISSION_OUTPUT, index=False, encoding="utf-8")
    final.to_csv(NUMBERED_OUTPUT, index=False, encoding="utf-8")

    print("saved", NUMBERED_OUTPUT)
    print("rows", len(final))
    print("label_counts")
    print(final["label"].value_counts().sort_index().to_string())
    print("structured_overrides", int(raw["used_structured"].sum()))
    print("head")
    print(final.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
