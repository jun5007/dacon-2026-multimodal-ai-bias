[한국어 / Original README](README.md) | **English overview**

# 2026 SKKU multimodal AI bias challenge — validation retrospective

Individual entry archive; [competition](https://dacon.io/competitions/official/236722/overview/) · [data](https://dacon.io/competitions/official/236722/data) · [rules](https://dacon.io/competitions/official/236722/overview/rules) · [leaderboard](https://dacon.io/competitions/official/236722/leaderboard).

**Historical leaderboard scores are not a model achievement, award, or evidence of compliance. No organizer determination has been verified.** The archived evaluation used overlapping external answer material and per-item changes. This is a data-leakage retrospective, not a validated benchmark.

## Approach and lessons
Experiments included local Qwen2.5-VL-3B inference, FLAN-T5 and text classification/retrieval. The historical Public score reached 1.0 and final score was 0.85952 (rank 33/263); these are archived facts only and not evidence of generalization. The original README documents the provenance and removal of per-item scripts from the current tree. A proper follow-up must deduplicate external data against evaluation questions and select methods only on a clean independent development set.

## Reproduction boundary
[Data setup](data/README.md), [requirements](requirements.txt), [notebooks](notebooks/), [scripts](scripts/). Static checks: python scripts/verify_portfolio.py. No independent final-score reproduction, complete rerun or compliant model-quality estimate is claimed. Codex assisted development and Claude assisted documentation. Raw competition data, predictions and weights are excluded.

## Further details
The original README remains the canonical full documentation; this concise English companion preserves the verified scope and limitations. [Portfolio](https://jun5007.github.io/) · [GitHub profile](https://github.com/jun5007)
