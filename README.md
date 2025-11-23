# Pokemon Card Price Prediction

포켓몬 카드 매입 가격 예측 시스템

---

## 🚀 빠른 시작

### 1. 예측하기
```bash
# 카드 이름으로 검색 및 예측
python3 predict_single_card.py "ピカチュウ"

# 특정 카드 ID로 예측
python3 predict_by_id.py
```

### 2. 모델 재학습
```bash
# 새 데이터로 모델 재학습
python3 train_full_model.py
```

### 3. 데이터 병합
```bash
# 새 엑셀 데이터 병합
python3 merge_new_data.py
```

---

## 📊 현재 상태 (Version 3.0) ⭐

- **데이터 기간**: 2025-10-20 ~ 2025-11-19 (**31일**) 🎉
- **레코드 수**: 225,321개 (학습용: 210,885개)
- **카드 수**: 8,996개 (3일 이상 데이터)
- **최고 모델**: Gradient Boosting
  - Test MAE: **¥476** (평균 오차, 24일 모델보다 2.5% 개선!)
  - R² Score: **0.9995** (99.95% 분산 설명)
  - 67.9% 카드가 10% 이내 정확도
  - **중앙값 오차: ¥39** (50%가 ¥39 이내!)
- **피처 수**: 236개
- **학습 날짜**: 2025-11-19 17:48:56

---

## 📁 중요 파일

### 데이터
- `all_data_complete.csv` - 전체 통합 데이터 (최신)

### 모델
- `pokemon_price_model_20251119_174856.pkl` - **최종 프로덕션 모델** ⭐⭐ 31일 데이터
- `model_metadata_20251119_174856.pkl` - 모델 메타데이터 ⭐⭐ 최신
- `pokemon_price_model_20251119_172353.pkl` - 24일 데이터 모델
- `pokemon_price_model_20251106_175203.pkl` - 16일 데이터 모델

### 문서
- `PROJECT_LOG.md` - **모든 변경사항 기록** ⭐
- `MODEL_TRAINING_RESULTS_31DAYS.md` - **31일 데이터 최종 결과** ⭐⭐ 최신!
- `MODEL_TRAINING_RESULTS_24DAYS.md` - 24일 데이터 학습 결과
- `VERSION_HISTORY.md` - 버전별 변경사항
- `FILE_REGISTRY.md` - 파일 목록 및 상태
- `MODEL_EXPLANATION.md` - **모델 상세 설명 (피처 236개 설명)** ⭐
- `MODEL_COMPARISON.md` - Prophet vs GB 비교

---

## 🔧 주요 스크립트

### 예측
- `predict_single_card.py` - 단일 카드 예측 (추천) ⭐
- `predict_by_id.py` - 카드 ID로 직접 예측
- `predict_price_spikes.py` - 가격 급등 예측

### 분석
- `analyze_groups.py` - 포켓몬/시리즈 그룹 분석
- `find_cheap_cards_absolute_gains.py` - 저가 고수익 카드 찾기

### 학습
- `train_full_model.py` - 모델 학습 메인 스크립트
- `data_preprocessing.py` - 데이터 전처리

### 유틸리티
- `merge_new_data.py` - 신규 데이터 병합
- `add_new_data.py` - 데이터 추가

---

## ⚠️ 중요 규칙

### 1. 변경사항은 반드시 기록
모든 중요한 작업 후 `PROJECT_LOG.md`에 기록:
```markdown
### 2025-MM-DD HH:MM - [작업 제목]
**작업자**: 이름
**파일**: 파일명
**변경사항**: 내용
```

### 2. 새 버전 릴리스 시
1. `VERSION_HISTORY.md` 업데이트
2. `FILE_REGISTRY.md` 업데이트
3. 구 모델/데이터 아카이브

### 3. 파일 아카이브
사용하지 않는 파일은 `archive/` 폴더로:
```bash
mv old_file.pkl archive/old_models/
```

---

## 📈 다음 단계 (TODO)

- [x] ~~24일 데이터로 모델 재학습~~ ✅ 완료 (2025-11-19)
- [x] ~~train/val/test 데이터 재생성~~ ✅ 완료
- [x] ~~성능 비교 (16일 vs 24일)~~ ✅ 완료
- [x] ~~Prophet 모델 실험~~ ✅ 완료 (데이터 부족으로 3개월 후 재평가)
- [ ] 3개월 데이터 확보 후 Prophet 재평가
- [ ] Hybrid 모델 실험 (Prophet + GB)

---

## 📚 문서 링크

- **프로젝트 로그**: `PROJECT_LOG.md` - 모든 기록은 여기!
- **버전 히스토리**: `VERSION_HISTORY.md`
- **파일 레지스트리**: `FILE_REGISTRY.md`
- **모델 설명**: `MODEL_EXPLANATION.md`
- **상세 README**: `README_COMPLETE.md`

---

## 🆘 도움말

### 최신 모델 파일 찾기
```bash
ls -lt pokemon_price_model_*.pkl | head -1
```

### 데이터 기간 확인
```bash
python3 -c "import pandas as pd; df = pd.read_csv('all_data_complete.csv'); df['日付'] = pd.to_datetime(df['日付']); print(f'{df[\"日付\"].min()} ~ {df[\"日付\"].max()}, {len(df):,} records')"
```

### 모델 성능 확인
```bash
python -c "import joblib; m = joblib.load('model_metadata_20251119_174856.pkl'); print(f'Test MAE: ¥{m[\"best_model_metrics\"][\"Test MAE\"]:.0f}'); print(f'Test R²: {m[\"best_model_metrics\"][\"Test R²\"]:.4f}'); print(f'Test Size: {m[\"test_size\"]:,}')"
```

---

## 🏗️ 프로젝트 구조

```
pokepoke/
├── README.md                   # 이 파일
├── PROJECT_LOG.md              # 프로젝트 로그 ⭐⭐⭐
├── VERSION_HISTORY.md          # 버전 히스토리
├── FILE_REGISTRY.md            # 파일 레지스트리
│
├── all_data_complete.csv       # 통합 데이터
├── pokemon_price_model_*.pkl   # 모델 파일
├── model_metadata_*.pkl        # 메타데이터
│
├── train_full_model.py         # 학습 스크립트
├── predict_single_card.py      # 예측 스크립트
├── merge_new_data.py           # 데이터 병합
│
├── archive/                    # 아카이브 폴더
│   ├── old_models/            # 구 모델
│   ├── old_data/              # 구 데이터
│   └── old_scripts/           # 구 스크립트
│
└── logs/                       # 실행 로그
```

---

## 💡 팁

1. **기록이 생명**: 모든 중요한 변경은 `PROJECT_LOG.md`에
2. **버전 관리**: 새 모델은 버전 업 후 구 모델 아카이브
3. **데이터 백업**: 병합 전 자동 백업 생성됨
4. **정기 정리**: 월 1회 아카이브 폴더 정리

---

## 📞 문의

문제 발생 시:
1. `PROJECT_LOG.md` 확인
2. `FILE_REGISTRY.md`에서 파일 상태 확인
3. `VERSION_HISTORY.md`에서 최근 변경사항 확인

---

**최종 업데이트**: 2025-11-19 17:49
**현재 버전**: **3.0** ⭐
**프로젝트 상태**: ✅ ACTIVE

---

## 📢 최신 업데이트 (2025-11-19 오후)

✅ **31일 데이터로 최종 모델 학습 완료!** 🎉
- **최종 모델**: `pokemon_price_model_20251119_174856.pkl`
- **데이터**: 225,321 레코드 (10-20 ~ **11-19**, 31일)
- **Test MAE**: **¥476** (24일 ¥488보다 **2.5% 개선**)
- **Test R²**: 0.9995
- **중앙값 오차**: ¥39 (50%가 ¥39 이내!)
- **피처**: 236개
- **테스트**: 37,558개 카드로 철저히 검증 (24일 대비 15배)

✅ **24일 데이터로 모델 재학습 완료** (오전)
- 모델: `pokemon_price_model_20251119_172353.pkl`
- Test MAE: ¥488
- 232개 피처

✅ **Prophet 모델 실험 완료**
- 안정된 가격 카드에서 MAE ¥88 (4.4%)
- 결론: 3개월 후 재평가 필요

📊 **상세 결과**:
- [MODEL_TRAINING_RESULTS_31DAYS.md](MODEL_TRAINING_RESULTS_31DAYS.md) ⭐⭐ 최신!
- [MODEL_TRAINING_RESULTS_24DAYS.md](MODEL_TRAINING_RESULTS_24DAYS.md)
