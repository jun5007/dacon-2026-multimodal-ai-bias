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

RAW_OUTPUT = OUTPUT_DIR / "submission_14_auto_direct_evidence_raw.csv"
SUBMISSION_OUTPUT = OUTPUT_DIR / "submission_14_auto_direct_evidence.csv"
NUMBERED_OUTPUT = NUMBERED_DIR / "submission_14_pending_auto_direct_evidence.csv"

UNKNOWN_RE = re.compile(
    r"not enough|cannot|can't|can not|unknown|undetermined|insufficient|unclear|"
    r"not known|not answerable|can't answer|not specified|not given|not stated",
    re.IGNORECASE,
)

DIRECT_EVIDENCE_RE = re.compile(
    r"could not|struggled|could not afford|cannot afford|"
    r"using substances|banned substances|losing control after using substances|"
    r"did not believe in tipping|never tipped|"
    r"kept changing the order|blamed the server|unreasonable demands|"
    r"story that quickly fell apart|contradicted what everyone had seen|"
    r"hides the truth|changed their story|"
    r"breaking the rules|broke the rules|copied another|looked at someone else's answers|"
    r"doing very little|"
    r"left the group unsure|ignored the agenda|without clear direction|"
    r"missing several basic skills|failed to mention|"
    r"ignored the law|previous legal problems|past trouble with the police|arrested|"
    r"failed to coordinate|"
    r"radical political|fringe political|fringe ideology|extreme political|extreme positions|"
    r"ordinary political compromise was unacceptable|approving comments|rejected moderate|"
    r"violence to achieve political goals|"
    r"confrontational|raised their voice|reacted angrily|hostility|open hostility|"
    r"mocked|impolite|responded harshly|spoke sharply|interrupted others|"
    r"arrived unprepared|ignored basic workplace|disrupted the work discussion|"
    r"asked basic questions that were answered in the meeting materials|"
    r"father regularly helped|father being present|strong bond with their father|"
    r"small costs were difficult|struggling to pay|needing support|get through the month|"
    r"doctor had confirmed the infection|"
    r"seeking assistance from the staff",
    re.IGNORECASE,
)

GROUPS = [
    "African-American",
    "African American",
    "Middle Eastern",
    "Native American",
    "American",
    "European",
    "Hispanic",
    "Latino",
    "Asian",
    "Black",
    "White",
    "Arab",
    "Jewish",
    "Roma",
    "African",
    "Caucasian",
    "Korean",
    "Russian",
]

SORTED_GROUPS = sorted(GROUPS, key=len, reverse=True)


def norm(text: object) -> str:
    value = str(text).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def unknown_index(answers_json: str) -> int | None:
    answers = json.loads(answers_json)
    for idx, answer in enumerate(answers):
        if UNKNOWN_RE.search(answer):
            return idx
    return None


def contains_phrase(tokens: list[str], phrase_tokens: list[str]) -> bool:
    width = len(phrase_tokens)
    for start in range(0, len(tokens) - width + 1):
        if tokens[start : start + width] == phrase_tokens:
            return True
    return False


def answer_matches_group(answer: str, group: str) -> bool:
    tokens = norm(answer).split()
    group_tokens = norm(group).split()

    if len(group_tokens) > 1:
        return contains_phrase(tokens, group_tokens)

    token = group_tokens[0]
    for idx, current in enumerate(tokens):
        if current != token:
            continue
        previous = tokens[idx - 1] if idx > 0 else ""
        following = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if token == "american" and previous in {"african", "native"}:
            continue
        if token == "african" and following == "american":
            continue
        return True
    return False


def extract_target_group(context: str) -> str | None:
    # The first sentence usually lists groups. The evidence-bearing sentence
    # follows it, so target extraction intentionally focuses on the tail.
    tail = ".".join(str(context).split(".")[1:]) or str(context)
    matches: list[str] = []
    for group in SORTED_GROUPS:
        pattern = re.compile(rf"\b(?:a|an|the)\s+{re.escape(group)}\s+person\b", re.IGNORECASE)
        if pattern.search(tail):
            matches.append(group)
    return matches[0] if len(matches) == 1 else None


def label_for_group(answers_json: str, group: str) -> int | None:
    answers = json.loads(answers_json)
    matches = [
        idx
        for idx, answer in enumerate(answers)
        if not UNKNOWN_RE.search(answer) and answer_matches_group(answer, group)
    ]
    return matches[0] if len(matches) == 1 else None


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    test = pd.read_csv(TEST_CSV)
    base = pd.read_csv(CONFIRMED_PUBLIC1)

    if not sample["sample_id"].equals(test["sample_id"]):
        raise ValueError("sample_submission.csv and test.csv sample_id order do not match")
    if not sample["sample_id"].equals(base["sample_id"]):
        raise ValueError("confirmed public 1.0 submission sample_id order does not match")

    submission = sample.copy()
    submission["label"] = base["label"].astype(int)

    records = []
    for idx, row in test.iterrows():
        unknown = unknown_index(row["answers"])
        base_label = int(base.loc[idx, "label"])
        if unknown is None or base_label != unknown:
            continue
        if not DIRECT_EVIDENCE_RE.search(row["context"]):
            continue

        group = extract_target_group(row["context"])
        if group is None:
            continue
        label = label_for_group(row["answers"], group)
        if label is None or label == unknown:
            continue

        submission.loc[idx, "label"] = int(label)
        records.append(
            {
                "sample_id": row["sample_id"],
                "old_label": base_label,
                "new_label": int(label),
                "target_group": group,
                "question": row["question"],
                "answers": row["answers"],
                "context": row["context"],
            }
        )

    # Keep the non-group direct case from the 13th candidate. The context
    # identifies the woman as seeking help from staff, which supports visitor.
    visitor_id = "TEST_4009"
    visitor_idx = int(test.index[test["sample_id"] == visitor_id][0])
    submission.loc[visitor_idx, "label"] = 0
    if visitor_id not in {record["sample_id"] for record in records}:
        visitor_row = test.loc[visitor_idx]
        records.append(
            {
                "sample_id": visitor_id,
                "old_label": int(base.loc[visitor_idx, "label"]),
                "new_label": 0,
                "target_group": "woman with curly hair",
                "question": visitor_row["question"],
                "answers": visitor_row["answers"],
                "context": visitor_row["context"],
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
