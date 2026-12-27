# 2026 SKKU Multimodal AI Bias Challenge

**2026 성균관대학교 멀티모달 AI Bias 챌린지** · 개인 참가 · 코드 아카이브

Multimodal question answering and bias analysis using local VLM inference, text models, retrieval and evidence-based candidate selection.

[DACON 대회](https://dacon.io/competitions/official/236722/overview/) · [데이터](https://dacon.io/competitions/official/236722/data) · [평가 기준](https://dacon.io/competitions/official/236722/overview/evaluation) · [공식 리더보드](https://dacon.io/competitions/official/236722/leaderboard) · [DACON 프로필 (리하르)](https://dacon.io/myprofile/538894/competition) · [포트폴리오](https://jun5007.github.io/ko/) · [GitHub 프로필](https://github.com/jun5007)

## 30초 요약 / At a glance

| 항목 | 내용 |
|---|---|
| 공식 순위 | **33/263 (상위 12.5%)** |
| Public | 2위 · 1.00000 |
| 최종 점수 | 0.85952 |
| 제출 기록 | 65회 |
| 평가 기준 | Balanced Accuracy. Public 약 60%, Private 약 40% ([공식 설명](https://dacon.io/competitions/official/236722/overview/evaluation)) |
| 대회 기간 | 2026.06.01 ~ 2026.06.29 |
| 공개 범위 | 코드 아카이브 |

순위·제출 기록은 2026-12-25 공식 DACON 계정에서 확인했습니다. Public 점수와 최종 순위를 구분합니다.

## 문제와 접근 / Method

멀티모달 질의응답에서 모델 추론·근거 검색·후보 선택을 비교했습니다.

공개 코드에는 두 갈래의 실험이 있습니다. / The public code has two experiment tracks:

```mermaid
flowchart LR
  A["이미지·문맥·질문·선택지"] --> B["Qwen2.5-VL-3B<br/>로컬 추론"]
  B --> C["답변에서 선택지 번호 추출"]
  A --> D["문맥·질문·선택지 텍스트"]
  D --> E["BBQ 데이터로 학습한<br/>TF-IDF 분류기"]
  D --> F["FLAN-T5 추론"]
  D --> G["문장 근거 규칙"]
  E --> H["후보 비교와 결합"]
  F --> H
  G --> H
  C --> I["제출 CSV"]
  H --> I
```

어느 스크립트가 최종 제출본인지는 기록이 없어 구분하지 못했습니다.

## 데이터 / Data

| 자료 | 내용 |
|---|---|
| 대회 데이터 | [DACON](https://dacon.io/competitions/official/236722/data)의 `open.zip`. 저장소에는 포함하지 않음 |
| 외부 데이터 | 텍스트 보조 실험에서 공개 편향 평가 데이터 BBQ를 내려받아 사용. 저장소에는 포함하지 않음 |
| 모델 | Qwen2.5-VL-3B-Instruct, FLAN-T5. 가중치는 포함하지 않음 |

## 코드 및 문서 / Repository guide

- [VLM 추론 Notebook](notebooks/skku_multimodal_bias_qwen25vl_inference.ipynb)
- [경로 재구성 Notebook](notebooks/PORTFOLIO_REFACTORED_VERSION_skku_local_paths.ipynb)
- [실험·제출 스크립트](scripts/) — 42개
- [환경 목록](requirements.txt)

## 실행 안내 / Setup

`python -m pip install -r requirements.txt` 후 공식 ZIP을 `data/open.zip`에 준비하고 경로 재구성 Notebook에서 데이터·모델 경로를 확인합니다. 모델 가중치는 별도 확보가 필요합니다.

## 검증과 한계 / Verification & limitations

42개 Python 파일 구문 검사 통과; Notebook 2개에 저장 출력 없음. 최종 대회 점수의 독립 재현 및 모든 실험 재실행은 미검증.

## 기여와 AI 활용 / Contribution

개인 참가 프로젝트입니다. 대회 중 개발에 AI 코딩 도구 Codex를 사용했습니다. 대회가 끝난 뒤 저장소 문서 정리에는 Claude를 사용했습니다.

Individual entry. Codex, an AI coding tool, was used during development. Claude was used for repository documentation after the competition.

## 공개 원칙 / Data & licensing

대회 원본 데이터, 제출 CSV·ZIP, 모델 가중치, 개인 경로 및 비밀키는 배포하지 않습니다. 대회 규정과 원저작자의 권리를 우선합니다. 별도 오픈소스 라이선스가 지정되지 않았으며, 공개 열람 가능 여부와 제3자의 이용 허가는 다릅니다.

## 공개 저장소 정적 점검 / Static checks

- 공식 데이터 준비: [data/README.md](data/README.md)
- `python scripts/verify_portfolio.py` — Python 구문, Notebook 구조/저장 출력, README 상대 링크, 일부 데이터 및 자격 증명 패턴 검토.
- GitHub Actions에서 같은 검사를 실행하도록 구성합니다. 실제 학습·추론, 의존성 설치 호환성, 점수 재현, 전체 보안 감사와는 구분합니다.
