# Pokemon Card Price Predictor 사용 가이드

## 빠른 시작

### 대화형 모드 (추천)
```bash
python pokemon_price_predictor.py
```

### 카드 검색
```bash
python pokemon_price_predictor.py --search "피카츄"
python pokemon_price_predictor.py -s "ヒカリ SAR"
```

### 카드 분석 및 예측
```bash
python pokemon_price_predictor.py --analyze "munch_pikachu"
python pokemon_price_predictor.py -a "モンスターボール"
```

### 카드 ID로 분석
```bash
python pokemon_price_predictor.py --card-id "S8a-G 002/015"
python pokemon_price_predictor.py -c "288/SM-P"
```

### 고가 카드 목록
```bash
python pokemon_price_predictor.py --list
python pokemon_price_predictor.py -l --top 50
```

---

## 대화형 모드 명령어

| 명령어 | 설명 | 예시 |
|--------|------|------|
| `search <검색어>` | 카드 검색 | `search 피카츄` |
| `analyze <카드명>` | 카드 분석 | `analyze munch_pikachu` |
| `top [N]` | 고가 카드 TOP N | `top 30` |
| `help` | 도움말 | `help` |
| `quit` | 종료 | `quit` |

---

## 데이터 구조

### 주요 파일
- `all_data_with_promos.csv` - 통합 가격 데이터 (3.7M+ rows)
- `pokemon_price_model_*.pkl` - 학습된 모델
- `model_metadata_*.pkl` - 모델 메타데이터

### 데이터 컬럼
- `日付` - 날짜
- `カードID` - 카드 ID
- `カード名` - 카드명
- `カードラッシュ買取` - 매입가
- `カードラッシュ販売` - 판매가
- `カードラッシュ在庫` - 재고
- `カテゴリ` - 카테고리 (プロモ, 高レア, 通常)

---

## 파이프라인 실행

### 1. 데이터 통합
```bash
python scripts/integrate_promo_data.py
```

### 2. 전처리
```bash
python scripts/core/data_preprocessing.py
```

### 3. 모델 학습
```bash
python scripts/core/train_full_model.py
```

---

## 예측 결과 해석

### 기간별 예측
- **단기 (1-2주)**: 현재 시장 상황 유지
- **중기 (1-3개월)**: 시즌/이벤트 영향
- **장기 (6개월-1년)**: 희소성 반영
- **초장기 (2년+)**: 빈티지 가치

### 카드 타입별 성장률
- **SAR**: 높은 성장성 (1.3x)
- **프로모**: 희소성 기반 성장 (1.4x)
- **UR/MUR**: 안정적 성장 (1.25x)
- **일반**: 기본 성장 (1.1x)

---

## 주의사항

1. 예측은 과거 데이터 기반이며 실제와 다를 수 있음
2. 시장 상황, 이벤트, 재판 등 예측 불가 요인 존재
3. 투자 결정은 본인 판단으로

---

## 문의

프로젝트 관련 문의는 이슈로 등록해주세요.
