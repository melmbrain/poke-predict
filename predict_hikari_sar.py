"""
ヒカリ SAR (M2 115/080) 가격 예측

현재 가격 추이:
- 10/20: 5,700엔
- 11/07: 3,700엔 (계속 하락 중)

예측 요인:
- 여성 트레이너 SAR (고가치 요소)
- M2 팩 신규 출시 (초기 공급 과잉)
- 유사 카드 비교 (마리, 리리에 등)
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 60)
print("ヒカリ SAR (M2 115/080) 가격 예측")
print("=" * 60)

# 현재 데이터 로드
data_file = 'all_data_with_promos.csv'
df = pd.read_csv(data_file, encoding='utf-8-sig')

# ヒカリ SAR 데이터 추출
hikari_df = df[df['カードID'].str.contains('115/080', na=False) &
               df['カード名'].str.contains('ヒカリ', na=False)]

print("\n[현재 가격 추이]")
hikari_df = hikari_df.sort_values('日付')
for _, row in hikari_df.tail(10).iterrows():
    print(f"  {row['日付']}: {row['カードラッシュ買取']:,.0f}엔 (판매: {row.get('カードラッシュ販売', 'N/A')})")

current_price = hikari_df['カードラッシュ買取'].iloc[-1]
print(f"\n현재 매입가: {current_price:,.0f}엔")

# 유사 카드 분석 (여성 트레이너 SAR)
print("\n[유사 카드 가격 비교 - 여성 트레이너 SAR]")

similar_patterns = [
    ('マリィ', 'SAR'),
    ('リーリエ', 'SAR'),
    ('ナンジャモ', 'SAR'),
    ('アセロラ', 'SAR'),
    ('ミモザ', 'SAR'),
    ('カエデ', 'SAR'),
]

similar_prices = []
for name, rarity in similar_patterns:
    similar = df[df['カード名'].str.contains(name, na=False) &
                 df['カードID'].str.contains(rarity, na=False)]
    if len(similar) > 0:
        latest = similar.sort_values('日付').iloc[-1]
        price = latest['カードラッシュ買取']
        if price > 0:
            similar_prices.append(price)
            print(f"  {name} {rarity}: {price:,.0f}엔")

if similar_prices:
    avg_similar = np.mean(similar_prices)
    median_similar = np.median(similar_prices)
    print(f"\n  유사 카드 평균: {avg_similar:,.0f}엔")
    print(f"  유사 카드 중앙값: {median_similar:,.0f}엔")

# 신규 팩 가격 패턴 분석
print("\n[신규 팩 SAR 가격 패턴 분석]")

# 최근 팩 출시 후 SAR 가격 변동 패턴
# 일반적으로: 출시 후 1-2주 하락 → 안정화 → 인기카드 상승
print("  일반 패턴:")
print("  - 출시 1-2주: 공급 과잉으로 20-40% 하락")
print("  - 1-3개월: 가격 안정화")
print("  - 3-6개월: 인기도에 따라 차별화")

# 예측 시나리오
print("\n" + "=" * 60)
print("예측 시나리오")
print("=" * 60)

# ヒカリ 특성 분석
print("\n[ヒカリ 카드 특성]")
print("  ✓ 여성 트레이너 (고가치 요소)")
print("  ✓ SAR (Special Art Rare)")
print("  ✓ M2 팩 (최신 팩)")
print("  ✓ 인기 캐릭터 (DP 시리즈 히로인)")

# 가격 예측
print("\n[가격 예측]")

# 단기 (1-2주)
short_term_low = current_price * 0.8
short_term_high = current_price * 1.0
print(f"\n1. 단기 (1-2주):")
print(f"   예상 범위: {short_term_low:,.0f} ~ {short_term_high:,.0f}엔")
print(f"   이유: 아직 공급 과잉 기간, 추가 하락 가능성")

# 중기 (1-3개월)
mid_term_low = current_price * 1.2
mid_term_high = current_price * 2.0
print(f"\n2. 중기 (1-3개월):")
print(f"   예상 범위: {mid_term_low:,.0f} ~ {mid_term_high:,.0f}엔")
print(f"   이유: 공급 감소 후 안정화, 여성 트레이너 프리미엄")

# 장기 (6개월-1년)
if similar_prices:
    # 유사 카드 가격 기반 예측
    # ヒカリ는 DP 시리즈 인기 캐릭터이므로 상위권 예상
    long_term_low = max(8000, avg_similar * 0.5)
    long_term_high = min(50000, avg_similar * 1.5)
else:
    long_term_low = 8000
    long_term_high = 30000

print(f"\n3. 장기 (6개월-1년):")
print(f"   예상 범위: {long_term_low:,.0f} ~ {long_term_high:,.0f}엔")
print(f"   이유: 여성 트레이너 SAR 평균 수렴, DP 캐릭터 인기")

# 결론
print("\n" + "=" * 60)
print("결론")
print("=" * 60)

print(f"""
현재 {current_price:,.0f}엔은 출시 초기 공급 과잉으로 인한 저평가입니다.

추천:
1. 현재 매수 고려 - 여성 트레이너 SAR 치고 저렴
2. 추가 하락 시 추가 매수 - 3,000엔 이하는 좋은 기회
3. 목표가: 중기 {mid_term_high:,.0f}엔, 장기 {long_term_high:,.0f}엔

리스크:
- M2 팩 재판 시 추가 하락 가능
- 다른 ヒカリ 카드 출시 시 경쟁

유사 카드 대비:
- 현재가 대비 유사 카드 평균까지 {(avg_similar/current_price - 1)*100:.0f}% 상승 여력
""" if similar_prices else f"""
현재 {current_price:,.0f}엔은 출시 초기 공급 과잉으로 인한 저평가입니다.

추천:
1. 현재 매수 고려 - 여성 트레이너 SAR 치고 저렴
2. 추가 하락 시 추가 매수 - 3,000엔 이하는 좋은 기회
3. 목표가: 중기 {mid_term_high:,.0f}엔, 장기 {long_term_high:,.0f}엔
""")

print("=" * 60)
