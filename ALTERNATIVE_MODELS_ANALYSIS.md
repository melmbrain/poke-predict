# 대체 자산(Alternative Asset) 가격 예측 모델 분석

## 연구 배경

포켓몬 카드와 같은 수집품(collectibles)은 전통적인 금융 자산과는 다른 특성을 가진 **대체 투자 자산**입니다. 이에 적합한 모델을 찾기 위해 학술 연구를 조사했습니다.

### 조사한 학술 연구 분야

1. **미술품 시장 (Art Market)**
   - Hedonic Regression for Picasso paintings (Journal of Alternative Investments)
   - Quantile regression for heterogeneous pricing

2. **와인 투자 (Wine Investment)**
   - Hedonic pricing models for vintage wines
   - Quality-based characteristic valuation

3. **빈티지 수집품 (Vintage Collectibles)**
   - Hot Wheels cars pricing (Emerald Insight 2024)
   - Trading cards as alternative investments

4. **금융 자산 (Financial Assets)**
   - GARCH models for volatility clustering
   - Quantile regression for heterogeneous markets
   - Machine learning for asset pricing (Review of Financial Studies)

---

## 구현한 모델들

### 1. **Hedonic Regression (헤도닉 회귀)**

#### 이론적 배경
- 미술품, 와인, 부동산 가격 결정에 사용
- 아이템을 구성 특성(characteristics)으로 분해하여 각 특성의 가치를 추정
- 예: 그림 가격 = f(작가, 크기, 시대, 상태, 희소성)

#### 포켓몬 카드 적용
카드를 다음 특성으로 분해:
- **Rarity Tier** (희귀도 등급): common ~ ultra_rare
- **Scarcity Index** (희소성 지수): 카테고리 내 상대적 희소성
- **Investment Grade** (투자 등급): 가격 안정성 기반 분류
- **Market Liquidity** (시장 유동성): 거래 빈도
- **Premium Ratio** (프리미엄 비율): 판매가/구매가
- **Vintage Score** (빈티지 점수): 카드 연식
- **Price Percentile** (가격 백분위): 카테고리 내 가격 순위

#### 결과
- **MAE: 329.76 yen**
- MAPE: 133.04%
- R²: 0.9997
- Directional Accuracy: 94.70%

**분석**:
- 기본 모델보다는 낮은 성능
- 하지만 특성 기반 해석이 가능 (어떤 특성이 가격에 영향을 주는지)
- 더 많은 데이터와 외부 특성(포켓몬 인기도 등) 추가 시 개선 가능

---

### 2. **GARCH + ML Hybrid (변동성 모델)**

#### 이론적 배경
- GARCH: Generalized Autoregressive Conditional Heteroskedasticity
- 금융 시장의 시간 가변 변동성(time-varying volatility) 모델링
- 변동성 군집(volatility clustering) 포착: 높은 변동성은 함께 발생

#### 포켓몬 카드 적용
1. 개별 카드에 대해 GARCH(1,1) 모델 학습
2. 조건부 변동성(conditional volatility) 예측
3. 변동성을 추가 특성으로 ML 모델에 투입

**변동성 의미**:
- 안정적 카드 vs 가격이 급변하는 카드 식별
- 리스크 평가 가능
- 시장 이벤트 시 가격 불확실성 모델링

#### 결과
- **MAE: 118.67 yen** ⭐ (매우 우수!)
- MAPE: 97.10%
- R²: 0.9999
- Directional Accuracy: 90.81%

**분석**:
- XGBoost와 거의 동등한 성능
- 변동성 정보가 가격 예측에 기여
- 추가 이점: 리스크/불확실성 추정 가능

---

### 3. **Gradient Boosting Quantile Regression (분위 회귀)**

#### 이론적 배경
- 전통적 회귀: 평균(mean) 예측
- 분위 회귀: 다양한 분위수(quantile) 예측 (10%, 50%, 90% 등)
- 이질적(heterogeneous) 가격 분포에 적합
- 아웃라이어(이상치)에 강건

#### 포켓몬 카드 적용
- 가격 범위가 매우 넓음: 10엔 ~ 9,000,000엔
- 평균 대신 중앙값(median) 예측
- 예측 구간(prediction interval) 제공 가능

학습한 분위수:
- **q=0.1**: 낮은 가격 예측 (보수적)
- **q=0.5**: 중앙값 예측
- **q=0.9**: 높은 가격 예측 (낙관적)

#### 결과
- **MAE: 5,280.36 yen** (낮은 성능)
- MAPE: 50.18%
- R²: 0.2573
- Directional Accuracy: 94.49%

**분석**:
- 이번 데이터셋에서는 성능 저조
- 이유: 일별 가격 변화가 작아 분위 간 차이가 미미
- 더 긴 기간 데이터와 극단적 가격 변동 시 유용할 수 있음

---

### 4. **Hybrid Alternative Asset Model (하이브리드 모델)**

#### 컨셉
여러 연구의 Best Practice를 결합:
- Hedonic features (특성 기반 가격)
- Time series features (시간적 패턴)
- Volatility features (불확실성)
- Market features (시장 수준 집계)

Random Forest 사용 (연구 결과 수집품에 효과적)

#### 추가 특성
- Price acceleration (가격 가속도)
- Volatility ratio (변동성 비율)
- 모든 hedonic 특성 통합

#### 결과
- **MAE: 695.47 yen**
- MAPE: 56.87%
- R²: 0.9980
- Directional Accuracy: 73.09%

**분석**:
- 기대보다 낮은 성능
- 너무 많은 특성으로 과적합(overfitting) 가능성
- Feature importance 분석 필요

---

## 전체 모델 비교

### 순위 (MAE 기준)

| 순위 | 모델 | MAE (yen) | 유형 |
|------|------|-----------|------|
| 🥇 1 | **Moving Average (3-day)** | **69.22** | Baseline |
| 🥈 2 | **GARCH + ML Hybrid** | **118.67** | Alternative Asset |
| 🥉 3 | **XGBoost** | **118.97** | ML Baseline |
| 4 | Hedonic Regression | 329.76 | Alternative Asset |
| 5 | Hybrid Model | 695.47 | Alternative Asset |
| 6 | GB Quantile | 5,280.36 | Alternative Asset |

### 주요 발견

#### ✅ 효과적인 대체 자산 모델
**GARCH + ML Hybrid**가 가장 성공적:
- MAE 118.67엔으로 XGBoost와 거의 동등
- 변동성 정보 추가가 유용
- 리스크 평가 기능 제공

#### ⚠️ 제한적 효과
Hedonic Regression과 Quantile Regression은 이번 데이터에서 제한적:
- **이유 1**: 데이터 기간이 짧음 (15일)
- **이유 2**: 가격 변동이 매우 안정적 (R² = 0.9999)
- **이유 3**: 외부 특성 부족 (포켓몬 인기도, 토너먼트 결과 등)

#### 💡 시사점
포켓몬 카드 시장 특성:
- 일별 가격은 매우 안정적 (autocorrelation 높음)
- 단기 예측에는 단순 모델이 효과적
- 대체 자산 모델의 진가는 장기 예측과 리스크 평가에서 발휘

---

## 특성 중요도 분석 (Hybrid Model)

### Top 10 중요 특성

| 순위 | 특성 | 중요도 | 유형 |
|------|------|--------|------|
| 1 | avg_price_lifetime | 22.14% | Card-level |
| 2 | min_price_lifetime | 21.10% | Card-level |
| 3 | buy_price_ma_7d | 12.44% | Time series |
| 4 | max_price_lifetime | 12.35% | Card-level |
| 5 | buy_price_ma_3d | 11.05% | Time series |
| 6 | price_percentile | 10.01% | **Hedonic** |
| 7 | buy_price_ema | 8.22% | Time series |
| 8 | price_spread_pct | 0.99% | Market |
| 9 | price_spread | 0.75% | Market |
| 10 | price_vs_market_ratio | 0.38% | Market |

### 분석
- **카드 고유 특성**이 가장 중요 (avg, min, max price)
- **시계열 특성**도 중요 (MA, EMA)
- **Hedonic 특성** 중 price_percentile이 6위로 유의미
- 대부분의 hedonic 특성은 하위권 → 더 많은 데이터 필요

---

## 실무 적용 권장사항

### 현재 데이터 (15일) 기준

**1순위: Moving Average (3-day)**
- MAE: 69.22엔
- 가장 간단하고 정확
- 실시간 예측 가능

**2순위: GARCH + ML Hybrid**
- MAE: 118.67엔
- 변동성 정보 제공
- 리스크 관리가 중요한 경우

### 향후 개선 방안

#### 1. 데이터 수집 (최우선)
- **목표**: 30-60일 이상의 데이터
- 더 긴 시계열로 계절성, 트렌드 파악
- GARCH, Quantile 모델의 효과 향상

#### 2. 외부 특성 추가
수집품 연구에서 중요한 특성:

**포켓몬 특성**:
- 포켓몬 캐릭터 인기도
- 애니메이션/영화 개봉 일정
- 게임 출시 일정

**카드 특성**:
- 카드 세트 출시일
- 카드 희귀도 (공식 등급)
- 카드 상태/그레이딩 (PSA 등급)
- 초판 여부

**시장 특성**:
- 토너먼트 결과
- 소셜 미디어 트렌드
- 경매 거래량
- 계절성 (크리스마스, 명절 등)

#### 3. 모델 개선
30일+ 데이터 확보 시:

**Hedonic Regression 개선**:
```python
features = [
    'pokemon_popularity',  # 포켓몬 인기도
    'card_rarity_official',  # 공식 희귀도
    'set_age',  # 세트 연식
    'character_type',  # 타입 (불, 물 등)
    'tournament_usage',  # 토너먼트 사용률
    'grading_score'  # PSA/BGS 점수
]
```

**시계열 모델**:
- Prophet (Facebook): 계절성, 이벤트 효과
- LSTM with 30+ days lookback
- Temporal Fusion Transformer

**Ensemble**:
```python
final_prediction = (
    0.3 * GARCH_prediction +
    0.3 * Hedonic_prediction +
    0.2 * XGBoost_prediction +
    0.2 * Prophet_prediction
)
```

#### 4. 카테고리별 모델
- 일반 카드용 모델
- 희귀 카드용 모델 (가격 > 10,000엔)
- 초희귀 카드용 모델 (가격 > 100,000엔)

각 세그먼트의 특성이 다르므로 별도 모델 학습

---

## 학술 연구 시사점 적용

### 1. 시장 세분화 (Market Segmentation)
미술품 시장 연구에서 발견:
- 저가 작품과 고가 작품은 다른 평가 체계 사용
- 포켓몬 카드도 가격대별 다른 모델 필요

### 2. 희소성의 가치 (Scarcity Premium)
수집품 연구의 공통 발견:
- 희소성이 프리미엄의 주요 동인
- 현재 구현한 `scarcity_index` 확장 필요

### 3. 유동성 할인 (Liquidity Discount)
대체 자산 연구:
- 거래가 드문 자산은 할인되어 거래
- `market_liquidity` 특성이 이를 반영

### 4. 감정적 가치 (Emotional Value)
- 향수(nostalgia), 팬덤이 가격에 영향
- 소셜 미디어 감성 분석 추가 고려

---

## 결론

### 주요 성과
1. ✅ 대체 자산 가격 결정 모델 4종 구현
2. ✅ GARCH + ML Hybrid가 실용적 성능 달성 (MAE: 118.67엔)
3. ✅ Hedonic 특성 엔지니어링 완료
4. ✅ 학술 연구 기반 접근법 검증

### 한계점
- 짧은 데이터 기간 (15일)으로 대체 자산 모델의 강점 제한
- 외부 특성 부족 (포켓몬 인기도, 이벤트 등)
- 가격 안정성이 높아 복잡한 모델 불필요

### 최종 추천

**현재 (15일 데이터)**:
```
Production Model: Moving Average (3-day)
Risk Model: GARCH + ML Hybrid
```

**30+ 일 데이터 확보 시**:
```
Main Model: GARCH + ML Hybrid
Alternative: Hedonic Regression (with external features)
Ensemble: Weighted combination
```

**장기 (60+ 일)**:
```
Main: Prophet + GARCH
Segment Models: Price-tier specific models
Risk Assessment: Quantile Regression
```

---

## 참고 문헌

### 학술 논문
1. "The Right Price for Art Collectibles" - Journal of Alternative Investments
2. "Evaluating collectibles as alternative investments: hedonic pricing of vintage Hot Wheels" - Emerald Insight 2024
3. "Empirical Asset Pricing via Machine Learning" - Review of Financial Studies
4. "Deep Learning in Asset Pricing" - Yale Economics

### 실무 응용
- PokeNet: Stanford CS230 Project
- Pokemon TCG Market Analysis
- Trading Card Market Research (2024-2025)

---

## 생성된 파일

### 코드
- `alternative_asset_models.py` - 대체 자산 모델 구현
- `compare_alternative_models.py` - 비교 프레임워크

### 결과
- `alternative_model_comparison.png` - 성능 비교 차트
- `alternative_predictions_sample.png` - 샘플 예측 시각화
- `alternative_model_report.txt` - 상세 리포트
- `ALTERNATIVE_MODELS_ANALYSIS.md` - 본 분석 문서

---

**작성일**: 2025-11-05
**데이터**: 2025-10-20 ~ 2025-11-03 (15일)
**모델**: Hedonic Regression, GARCH, Quantile Regression, Hybrid
