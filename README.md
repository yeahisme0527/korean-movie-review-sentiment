# 🎬 한국어 영화 리뷰 감성 분석 (Korean Movie Review Sentiment Analysis)

한국어 영화 리뷰 텍스트를 **긍정(POSITIVE) / 부정(NEGATIVE)** 으로 분류하는 이진 감성 분석 프로젝트입니다.
서로 다른 TF-IDF 피처로 학습한 **Logistic Regression + Complement Naive Bayes 가중 앙상블**에
검증셋에서 탐색한 최적 threshold를 적용해 최종 라벨을 예측합니다.

분류 경쟁(개인 제출) 과제로 진행되었으며, 순위 기준 지표는 **MCC**입니다.

## 📌 개요

- **과제**: 한국어 영화 리뷰 이진 감성 분류 (분류 경쟁 · 개인 제출)
- **데이터 규모**: 학습 약 15만 행 / 테스트 약 5만 행 (`text`, `label`)
- **평가 지표**: MCC (Matthews Correlation Coefficient)
- **실행 환경**: Google Colab (대용량 데이터로 로컬보다 안정적)
- **재현성**: `RANDOM_STATE = 42` 고정

## 🔧 모델 구성 — LR40 DualFeature Ensemble

두 모델이 **서로 다른 TF-IDF 피처**를 사용해 예측 다양성을 극대화한 것이 핵심입니다.

| 모델 | TF-IDF 피처 | 하이퍼파라미터 |
|---|---|---|
| Logistic Regression | word(1,2) + char_wb(2,7) + char_raw(3,6) | C=3.0, max_iter=5000 |
| Complement Naive Bayes | word(1,3) + char_wb(2,9) + char_raw(2,7) | alpha=0.03 |

- **앙상블 가중치**: `LR 0.75 + NB 0.25` (확률 가중 평균)
- **Threshold**: 0.15~0.85 구간을 탐색해 **validation MCC가 최대가 되는 지점**을 최종 임계값으로 선택
- 한국어 형태소 분석기 **PeCab** 기반 토큰화 + 특수문자 정리 + 불용어 제거

## 🔄 파이프라인

```text
데이터 로드 → 전처리(PeCab 토큰화) → train/validation 분할(stratify)
→ LR용 / NB용 TF-IDF 피처 각각 fit → LR · ComplementNB 학습
→ 예측 확률 가중 평균(0.75/0.25) → threshold 탐색(MCC 최대)
→ 혼동행렬 점검 → 전체 train 재학습 → 테스트 예측
→ submission CSV 생성(49,997행) → 앙상블 final_pipeline.pkl 저장
```

최종 제출 모델은 LR·NB·피처 변환기·가중치·threshold를 하나로 묶은 사용자 정의 클래스
`LR40DualFeatureEnsemble`로 직렬화됩니다.

## 📂 파일 구성

```
korean-movie-review-sentiment/
├── movie_review_sentiment.ipynb              ← 분석 노트북 (전처리·학습·앙상블·제출)
├── submission_LR40_DualFeature_Ensemble.csv  ← 테스트 예측 결과 (49,997행)
├── ASSIGNMENT_student_guide.md               ← 과제(분류 경쟁) 안내서
└── README.md
```

> 학습된 최종 모델 `final_pipeline.pkl`(약 110MB)은 GitHub 100MB 제한을 초과해 저장소에서 제외했습니다.
> 노트북 마지막 셀에서 전체 데이터로 동일 모델을 재생성할 수 있습니다.

## 🛠️ 주요 라이브러리

`scikit-learn` · `pandas` · `numpy` · `pecab` · `koreanize-matplotlib`

## 🤖 AI 도구 활용 명시

코드 작성 일부와 문서화에 생성형 AI의 도움을 받았으며, 모델 설계·실험·결과 해석·검증은 직접 수행하였습니다.

---

*가천대학교 빅데이터경영전공 · 황예은 (202431652)*
