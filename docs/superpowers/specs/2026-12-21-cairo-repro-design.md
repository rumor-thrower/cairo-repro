# CAIRO 재현 설계 (구현 + 오라클 검증, 실험 제외)

- 작성일: 2026-12-21
- 논문: *Profiling What Matters: Context-Aware Item Profiles from Large-Scale Metadata for LLM Recommenders* (arXiv:2608.20801, CIKM '26)
- 공식 구현체: https://github.com/rgbeing/CAIRO (기준 커밋 `aedbce8`)
- 참조 세션: [핵심 논문 메소드 재현 실험](#local_5e80cf17-0b01-42ca-889e-504c06902607)

## 1. 의도와 목적

- CAIRO의 핵심 세 단계(extraction, profiler, reranking)를 Python 패키지로 직접 구현합니다.
- 보고서의 근거는 실험 수치가 아니라 **공식 구현체와의 동작 일치를 보여 주는 테스트**입니다.
- 제출은 2026-12-30 16:00입니다(세션 메모 기준). 기간이 짧으므로 범위를 줄입니다.

## 2. 목표 / 비목표 / 안티 목표

**목표**
- 결정적 부분(프롬프트 조립, 응답 파싱, 데이터 분할, 20개 후보 구성, HR/nDCG@5,10, 코사인 기반 trait 선택, 프로파일러 순전파)이 공식 구현체와 같은 값을 냅니다.
- LLM이 낀 단계는 가짜 응답으로 로직(정상, 빈 응답, 깨진 JSON, 재시도)을 테스트합니다.
- 프로파일러 학습은 작은 데이터에서 손실이 내려가는지만 확인합니다.

**비목표**
- 논문 표 재현, 실험, LLM API 호출(gpt-4o-mini 포함).
- refinement 단계(공식 README에서도 optional).
- GPU, SageMaker, Binder 환경.

**안티 목표**
- 공식 출력을 패키지 코드에 복사하거나, 오라클 파일을 패키지가 import하는 것.
- 테스트 기대값을 현재 구현에서 뽑아 맞추는 것(순환 검증).

## 3. 환경 분리 (이 문서의 핵심 결정)

두 환경을 완전히 나눕니다.

| 환경 | 용도 | 포함 의존성 | 위치 |
|---|---|---|---|
| `cairo_mock` 패키지 환경 | 패키지 구현과 단위 테스트 | `torch`, `numpy`, `pandas`, `pytest` | 프로젝트 `env.yml` / `requirements-dev.txt` |
| 오라클 환경 | 공식 코드 실행과 BGE-M3 임베딩으로 기대값 생성 | 공식 코드 의존성, `FlagEmbedding`, `torch` CPU, 아래 고정 버전 | 프로젝트 밖 별도 venv, 또는 `oracle/env.yml`로 분리 |

**오라클 환경의 고정 버전** (2026-12-21 CPU 시험으로 동작 확인)
- `torch==2.8.0` (CPU)
- `transformers==4.44.2`
- `datasets==3.0.1`
- `huggingface_hub==0.25.2`
- `peft==0.13.2`
- `FlagEmbedding==1.3.5`

**규칙**
- 패키지 환경은 오라클 환경의 패키지를 설치하지 않습니다. 패키지 테스트는 오라클 파일(JSON/NPZ)만 읽습니다.
- 오라클 생성 스크립트는 오라클 환경에서만 실행합니다. 생성물은 커밋합니다(소형 입력에 한함).
- 오라클 환경 구성과 실행 명령은 `oracle/README.md`에 적습니다.

**근거와 한계**
- BGE-M3 임베딩은 같은 입력에서 비트 단위로 같은 값을 냈습니다(`max abs diff 0.0`). 그래서 기대값으로 고정할 수 있습니다.
- 위 버전 조합은 임베딩 시험 한 번으로만 확인했습니다. 공식 파이프라인 전체가 이 조합에서 도는지는 **아직 미확인**입니다.
- 모델 캐시는 약 4.3GB(`~/.cache/huggingface/hub/models--BAAI--bge-m3`)이고 루트 디스크 사용률은 95%입니다.

## 4. 파이프라인 (범위 내)

```
Amazon 리뷰/메타데이터 (jsonl)
  → 구조화: 객관 특징(feature), 주관 trait
  → 프로파일러: 카테고리 임베딩 + 컨트롤러 가중치 → top-4 → MLP 점수
  → trait 선택 (BGE-M3 코사인, 임계값 0.5 — 공식 코드 기준)
  → 재순위화: 프롬프트 조립 → LLM(교체 가능) → 응답 파싱 → 지표
```

## 5. 설계 결정 (★ = 제가 정한 것, 검토 필요)

| # | 항목 | 결정 | 근거 |
|---|---|---|---|
| D1 | 오라클 환경 | 패키지 환경과 분리 (위 3절) | 사용자 승인 |
| D2 | 기준 커밋 | 공식 `aedbce8` 고정 | 세션에서 읽은 버전 |
| D3 | 임베딩 | 오라클은 BGE-M3 실제 값, 패키지 테스트는 고정 기대값 로드 | 비트 단위 재현 확인됨 |
| D4 | refinement | 제외 | 세션 합의 |
| D5 | LLM | 교체 가능한 클라이언트 인터페이스, 테스트는 가짜 응답 | 실험 보류 |
| D6 | 지표 | 정답 하나 기준 nDCG@5,10, Recall@5,10 | 세션 계획 |
| D7 | 데이터 분할 | leave-last-two-out (test: 마지막, valid: 그 앞) | 논문 5.1.1 |
| D8 | 후보 음성 | BPR-MF top-50 미관측에서 19개 무작위 ★ | 논문에 규칙 없음, 가정으로 기록 |
| D9 | ablation | `objective_ablation`, `subjective_ablation` 스위치 추가 | 논문 Table 5, 6 대응 (PDF 미확인, 추정) |
| D10 | 프로파일러 | 공식 구조(카테고리 임베딩, 컨트롤러, top-4, MLP [64,16], 임베딩 16)를 따름 | 공식 코드 읽음 |

## 6. 검증 방식

1. **결정적 부분**: 오라클 JSON과 값 비교(허용 오차 명시). 예: 프롬프트 문자열 일치, 파싱 결과 일치, 지표 값 일치.
2. **임베딩 의존 부분**: 오라클 NPZ를 로드해 코사인과 trait 선택 결과를 비교합니다.
3. **LLM 부분**: 가짜 응답으로 정상, 빈 응답, 깨진 JSON, 재시도를 테스트합니다.
4. **학습**: 작은 데이터에서 손실이 줄어드는지만 확인합니다.
5. **금지 검사**: 패키지 코드에 오라클 값 리터럴이 들어 있으면 실패하는 테스트를 둡니다(세션의 `find_literals` 방식).

## 7. 열린 항목 (구현 전 확인)

- **O1 결과 (2026-12-21):** 공식 파이프라인은 **오프라인 end-to-end로 실행할 수 없습니다.** 프로파일러(`profiler/main.py`)는 추출 단계 산출물(`final_keys.json`, `extracted_values.jsonl`, `subjective_profiles.json`, `user_profiles.json`)을 입력으로 읽는데, 이 산출물은 LLM 호출로 만들어지며 저장소에 없습니다.
  - **오라클 방식 변경:** 단계별 오라클을 만듭니다. 손으로 만든 소형 입력을 공식 함수에 넣어 기대값을 얻습니다. 예: `reranking/metrics.py`의 `compute_metrics`, `reranking/prompt_builder.py`의 `build_rerank_info`, `profiler/AdaFS/model.py`의 `AdaFS_hard` 순전파.
  - **오라클 환경 확인:** Python 3.11, `torch 2.8.0+cpu`, `transformers 4.44.2`, `numpy 2.4.6`, `pandas 3.0.3`, `scikit-learn 1.8.0`, `peft 0.13.2`, `datasets 3.0.1`, `huggingface_hub 0.25.2`. 공식 모듈(`profiler`, `extraction`, `reranking`)과 `FlagEmbedding`이 import됩니다(`uv` 사용, 위치 `/tmp/cairo_oracle/oracle_venv`).
  - 스모크 테스트: 공식 `compute_metrics([1,2,6,11,30], ks=(5,10))`가 nDCG@5 0.32619, Recall@5 0.4, nDCG@10 0.39743, Recall@10 0.6을 냈습니다.
  - 기준 커밋은 `aedbce8`입니다(임시 클론, 미커밋).
- **지표 정정:** 공식 `compute_metrics`의 기본 `ks`는 (5, 10, 20)입니다. 패키지도 같은 K를 씁니다.
- **O2 (결정, 2026-12-21):** 데이터는 공식 저장소의 Video Games 샘플(파일당 100줄)만 씁니다. 오라클 입력과 패키지 테스트 모두 이 샘플을 씁니다.
- **O3 (결정, 2026-12-21):** 재현 패키지는 `cairo_mock`과 분리된 새 프로젝트로 만듭니다. `cairo_mock`의 mock 코드는 건드리지 않습니다. README가 "재현이 아님"이라고 밝히고 있어서 섞지 않습니다. 저장소 생성(템플릿 사용, 비공개)은 사용자 확인 후에 합니다.
- **O4 (결정, 2026-12-21):** `cairo_mock/repro/`(미커밋)는 `cairo_mock`에 커밋하지 않습니다. 새 프로젝트로 옮길 코드만 골라 옮기고, 나머지는 버립니다. 옮기기 전까지 현 위치에 둡니다.

## 8. 범위 밖 / 나중에

- 전체 실험, 논문 표 재현, 시드 평균, 비용 추정.
- 데이터 재배포 주의(Amazon 데이터는 인용만 하고 재배포하지 않습니다).
