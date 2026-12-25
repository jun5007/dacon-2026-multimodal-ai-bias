# 2026 SKKU Multimodal AI Bias Challenge

성균관대학교 멀티모달 AI Bias 챌린지 — 개인 데이터 과학 경진대회 프로젝트

## Competition results / 공식 성적

| 항목 | 결과 |
|---|---|
| 공식 순위 | 33 / 263 (상위 12.5%) |
| 제출 이력 | 65회 |
| 점수 | Public 최고 1.00000 / 최종 Private 0.85952 |

- [DACON 대회 페이지](https://dacon.io/competitions/official/236722/overview/)
- [DACON 공식 참가 프로필 (리하르)](https://dacon.io/myprofile/538894/competition)
- 확인 기준: 2026-12-25. 순위는 공식 프로필 기준이며 제출 기록의 Public 점수와 최종 순위는 구분합니다.

## Approach / 문제 및 실험

멀티모달 질의응답·편향 분석. Qwen2.5-VL, 텍스트 LLM/FLAN-T5, 검색 기반 근거와 후보 보정 실험.

## Repository contents / 구성

- `notebooks/` — 모델 추론 노트북 2개
- `scripts/` — 제출 생성 및 분석 스크립트 42개
- `requirements.txt` — 제공된 의존성 목록

## Reproducibility / 재현성

공식 데이터를 별도로 확보하고 노트북의 데이터 경로를 환경에 맞게 설정해야 합니다. 모든 실험을 재실행한 것은 아닙니다.

대회 원본 데이터, 제출 결과 파일, 모델 가중치 및 비밀키는 저장소에 포함하지 않습니다. 코드 공유 및 이용은 대회 규정과 원저작자의 권리를 우선합니다. 별도 오픈소스 라이선스는 지정하지 않았습니다.
