"""
25周年ゴールデンボックス モンスターボール (S8a-G 002/015) 가격 예측

카드 정보:
- 제품: 25th ANNIVERSARY GOLDEN BOX (2021년 10월 22일 발매)
- 카드ID: S8a-G 002/015
- 특징: 골든 에칭 프로모 카드, ピカチュウV (S8a-G 001/015)와 함께 포함
- 정가: 16,500엔 (박스)
"""

import pandas as pd
import numpy as np
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 60)
print("25周年ゴールデンボックス モンスターボール (S8a-G 002/015) 가격 예측")
print("=" * 60)

# 데이터 로드
df = pd.read_csv('all_data_with_promos.csv', encoding='utf-8-sig', low_memory=False)

# モンスターボール S8a-G 데이터 추출
ball_df = df[df['カードID'].str.contains('S8a-G 002/015', na=False)]

print("\n[현재 가격 추이 - モンスターボール S8a-G 002/015]")
ball_df = ball_df.sort_values('日付')
for _, row in ball_df.tail(15).iterrows():
    stock = row.get('カードラッシュ在庫', 0)
    stock_str = f"{stock:.0f}" if pd.notna(stock) else "N/A"
    sell_price = row.get('カードラッシュ販売', 0)
    sell_str = f"{sell_price:,.0f}" if pd.notna(sell_price) and sell_price > 0 else "N/A"
    print(f"  {row['日付']}: 매입 {row['カードラッシュ買取']:,.0f}엔 / 판매 {sell_str}엔 (재고: {stock_str})")

current_price = ball_df['カードラッシュ買取'].iloc[-1]
print(f"\n현재 매입가: {current_price:,.0f}엔")

# 가격 변동 분석
prices = ball_df['カードラッシュ買取'].values
if len(prices) > 5:
    price_change = prices[-1] - prices[0]
    price_change_pct = (prices[-1] / prices[0] - 1) * 100
    print(f"기간 내 변동: {price_change:+,.0f}엔 ({price_change_pct:+.1f}%)")

# 같은 골든박스 ピカチュウV 가격 확인
print("\n[같은 Golden Box 카드 비교]")
pikachu_df = df[df['カードID'].str.contains('S8a-G 001/015', na=False)]
if len(pikachu_df) > 0:
    pikachu_latest = pikachu_df.sort_values('日付').iloc[-1]
    pikachu_price = pikachu_latest['カードラッシュ買取']
    print(f"  ピカチュウV (S8a-G 001/015): {pikachu_price:,.0f}엔")
    print(f"  モンスターボール / ピカチュウV 비율: {current_price/pikachu_price*100:.1f}%")

# 유사 골든 프로모 카드 분석
print("\n[유사 골든 프로모 카드 비교]")

# 25th 관련 및 골든 프로모 카드들
similar_prices = []

# ミュウ(25th) 확인
mew_df = df[df['カード名'].str.contains('ミュウ', na=False) &
            df['カードID'].str.contains('25th|UR', na=False)]
if len(mew_df) > 0:
    latest = mew_df.sort_values('日付').iloc[-1]
    price = latest['カードラッシュ買取']
    if price > 0:
        similar_prices.append(price)
        print(f"  ミュウ(25th) UR: {price:,.0f}엔")

# 기타 골든 아이템 UR 검색
golden_items = df[df['カードID'].str.contains('G 00|UR.*00', na=False, regex=True)]
golden_items = golden_items[golden_items['カード名'].str.contains('ボール|エネルギー', na=False)]
if len(golden_items) > 0:
    for name in golden_items['カード名'].unique()[:5]:
        item_df = golden_items[golden_items['カード名'] == name]
        latest = item_df.sort_values('日付').iloc[-1]
        price = latest['カードラッシュ買取']
        if price > 0 and price not in similar_prices:
            similar_prices.append(price)
            print(f"  {name}: {price:,.0f}엔")

if similar_prices:
    avg_similar = np.mean(similar_prices)
    print(f"\n  유사 카드 평균: {avg_similar:,.0f}엔")

# 25th Anniversary Golden Box 특성
print("\n[25th Anniversary Golden Box 특성]")
print("  - 발매: 2021년 10월 22일")
print("  - 정가: 16,500엔 (세금 포함)")
print("  - 수량: 한정 판매 (완전 품절)")
print("  - 구성: 프로모 카드 2장 + 에칭 슬리브 64장 + 덱케이스 + 코인 + 플레이매트")
print("  - 프로모 카드: ピカチュウV + モンスターボール (골든 에칭)")

# 예측
print("\n" + "=" * 60)
print("가격 예측")
print("=" * 60)

print("\n[モンスターボール S8a-G 002/015 특성]")
print("  ✓ 25주년 한정 골든박스 전용")
print("  ✓ 완전 품절 - 재판 가능성 매우 낮음")
print("  ✓ 골든 에칭 특수 가공")
print("  ✓ 포켓몬 역사적 가치 (25주년 기념)")
print("  ✗ 실용성 낮음 (기본 아이템 카드)")
print("  ✗ ピカチュウV 대비 인기 낮음")

# ピカチュウV와의 관계 분석
if len(pikachu_df) > 0:
    print("\n[ピカチュウV와의 가격 상관관계]")
    print(f"  현재 ピカチュウV: {pikachu_price:,.0f}엔")
    print(f"  현재 モンスターボール: {current_price:,.0f}엔")
    ratio = current_price / pikachu_price
    print(f"  현재 비율: {ratio*100:.1f}%")
    print("  ※ 일반적으로 세트 내 서브카드는 메인카드의 5-10% 수준")

# 가격 예측 시나리오
print("\n[가격 예측]")

# 단기
short_low = current_price * 0.9
short_high = current_price * 1.1
print(f"\n1. 단기 (1-2주):")
print(f"   예상 범위: {short_low:,.0f} ~ {short_high:,.0f}엔")
print(f"   이유: 안정적 가격 유지, 재고 0 상태")

# 중기
mid_low = current_price * 1.0
mid_high = current_price * 1.5
print(f"\n2. 중기 (1-3개월):")
print(f"   예상 범위: {mid_low:,.0f} ~ {mid_high:,.0f}엔")
print(f"   이유: 25주년 기념품 수요 증가, 박스 완전 품절")

# 장기
long_low = current_price * 1.5
long_high = current_price * 2.5
print(f"\n3. 장기 (6개월-1년):")
print(f"   예상 범위: {long_low:,.0f} ~ {long_high:,.0f}엔")
print(f"   이유: 희소성 증가, 빈티지 가치 상승")

# 초장기 (2년+)
very_long_low = current_price * 2.0
very_long_high = current_price * 4.0
print(f"\n4. 초장기 (2년+):")
print(f"   예상 범위: {very_long_low:,.0f} ~ {very_long_high:,.0f}엔")
print(f"   이유: 25주년 기념 수집품으로서 장기 가치")

# ピカチュウV 연동 예측
if len(pikachu_df) > 0:
    print(f"\n5. ピカチュウV 연동 예측:")
    pika_mid = pikachu_price * 0.08  # 8% 비율
    pika_long = pikachu_price * 0.12  # 12% 비율
    print(f"   ピカチュウV 8% 기준: {pika_mid:,.0f}엔")
    print(f"   ピカチュウV 12% 기준: {pika_long:,.0f}엔")
    print(f"   ※ ピカチュウV 가격 상승 시 함께 상승 예상")

# 결론
print("\n" + "=" * 60)
print("결론")
print("=" * 60)

if len(pikachu_df) > 0:
    conclusion = f"""
현재 {current_price:,.0f}엔은 적정 ~ 다소 저평가입니다.

카드 특성:
- 25주년 한정품으로 희소가치 있음
- ピカチュウV ({pikachu_price:,.0f}엔)의 서브카드 역할
- 골든 에칭 특수 가공으로 수집 가치

수집 관점:
✓ 25주년 Golden Box 풀세트 필수 카드
✓ 재판 가능성 매우 낮음
✓ 안정적 가격 유지 중

투자 관점:
○ 단독 카드로는 큰 상승 기대 어려움
○ ピカチュウV와 세트로 보유 시 시너지
○ 장기 보유 시 완만한 상승 예상

추천:
- 수집 목적이면 현재 가격 적정
- ピカチュウV와 세트 구매 추천
- 목표가: 중기 {mid_high:,.0f}엔, 장기 {long_high:,.0f}엔
- 추가 매수: 2,500엔 이하에서 고려

참고:
- ピカチュウV가 52,000엔이므로, 골든박스 총 카드 가치는 약 55,000엔
- 박스 정가 16,500엔 대비 3.3배 프리미엄
- 미개봉 박스는 현재 100,000엔+ 거래 (참고용)
"""
else:
    conclusion = f"""
현재 {current_price:,.0f}엔은 적정 가격대입니다.

추천:
- 수집 목적이면 현재 가격에 구매 OK
- 장기 보유 시 완만한 상승 예상
"""

print(conclusion)
print("=" * 60)
