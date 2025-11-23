"""
ムンク展コラボ プロモカード 5종 가격 예측

카드 정보:
- 이벤트: ムンク展 (2018년 10월 - 2019년 1월, 도쿄도미술관)
- 발매일: 2018년 11월~12월
- 구성: 5종 프로모카드
  1. ピカチュウ (288/SM-P) - 상위
  2. ミミッキュ (289/SM-P) - 상위
  3. コダック (286/SM-P) - 하위
  4. イーブイ (287/SM-P) - 하위
  5. モクロー (290/SM-P) - 하위 (추가 배포)

특징:
- 에드바르 뭉크 "절규" 오마주 일러스트
- 한정 배포 (미술관 현장 판매)
- 세계적으로 유명한 콜라보
"""

import pandas as pd
import numpy as np
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 70)
print("ムンク展コラボ プロモカード 5종 가격 예측")
print("=" * 70)

# 데이터 로드
df = pd.read_csv('all_data_with_promos.csv', encoding='utf-8-sig', low_memory=False)

# 뭉크 카드 정의
munch_cards = {
    'munch_pikachu': {'name': 'ピカチュウ', 'tier': '상위', 'card_id': '288/SM-P'},
    'munch_mimikyu': {'name': 'ミミッキュ', 'tier': '상위', 'card_id': '289/SM-P'},
    'munch_koduck': {'name': 'コダック', 'tier': '하위', 'card_id': '286/SM-P'},
    'munch_eevee': {'name': 'イーブイ', 'tier': '하위', 'card_id': '287/SM-P'},
    'モクロームンク': {'name': 'モクロー', 'tier': '하위', 'card_id': '290/SM-P'},
}

# 각 카드별 현재 가격 및 추이 분석
card_data = {}

print("\n" + "=" * 70)
print("현재 가격 현황")
print("=" * 70)

for card_key, info in munch_cards.items():
    # 카드 데이터 추출
    card_df = df[df['カード名'].str.contains(card_key, na=False, regex=False)]

    if len(card_df) == 0:
        print(f"\n{info['name']} ({info['tier']}): 데이터 없음")
        continue

    card_df = card_df.sort_values('日付')

    # 현재 가격
    current_price = card_df['カードラッシュ買取'].iloc[-1]

    # 초기 가격
    initial_price = card_df['カードラッシュ買取'].iloc[0]

    # 최고/최저
    max_price = card_df['カードラッシュ買取'].max()
    min_price = card_df['カードラッシュ買取'].min()

    # 변동률
    total_change = (current_price / initial_price - 1) * 100 if initial_price > 0 else 0

    card_data[card_key] = {
        'info': info,
        'current': current_price,
        'initial': initial_price,
        'max': max_price,
        'min': min_price,
        'change': total_change,
        'df': card_df
    }

    print(f"\n[{info['name']}] ({info['tier']}) - {info['card_id']}")
    print(f"  현재 매입가: {current_price:,.0f}엔")
    print(f"  초기 가격: {initial_price:,.0f}엔")
    print(f"  최고가: {max_price:,.0f}엔 / 최저가: {min_price:,.0f}엔")
    print(f"  총 변동: {total_change:+,.1f}%")

# 가격 순위 정렬
sorted_cards = sorted(card_data.items(), key=lambda x: x[1]['current'], reverse=True)

print("\n" + "=" * 70)
print("가격 순위")
print("=" * 70)

for rank, (key, data) in enumerate(sorted_cards, 1):
    info = data['info']
    print(f"{rank}. {info['name']} ({info['tier']}): {data['current']:,.0f}엔")

# 하위 3개 카드 상세 분석
print("\n" + "=" * 70)
print("하위 3개 카드 상세 분석 (집중 분석)")
print("=" * 70)

lower_cards = ['munch_koduck', 'munch_eevee', 'モクロームンク']

for card_key in lower_cards:
    if card_key not in card_data:
        continue

    data = card_data[card_key]
    info = data['info']
    card_df = data['df']

    print(f"\n{'='*50}")
    print(f"{info['name']} ({info['card_id']}) 상세 분석")
    print(f"{'='*50}")

    # 최근 가격 추이
    print("\n[최근 가격 추이]")
    recent = card_df.tail(10)
    for _, row in recent.iterrows():
        print(f"  {row['日付']}: {row['カードラッシュ買取']:,.0f}엔")

    # 가격 변동 패턴 분석
    prices = card_df['カードラッシュ買取'].values

    # 최근 30일 변동
    if len(prices) >= 30:
        recent_30 = prices[-30:]
        recent_change = (recent_30[-1] / recent_30[0] - 1) * 100
        print(f"\n  최근 30일 변동: {recent_change:+.1f}%")

    # 변동성 (표준편차)
    volatility = np.std(prices) / np.mean(prices) * 100
    print(f"  변동성 (CV): {volatility:.1f}%")

    # 상위 카드와의 비율
    if 'munch_pikachu' in card_data:
        pika_price = card_data['munch_pikachu']['current']
        ratio = data['current'] / pika_price * 100
        print(f"  피카츄 대비 비율: {ratio:.1f}%")

# 예측 시나리오
print("\n" + "=" * 70)
print("가격 예측")
print("=" * 70)

# 상위 2개 (간략)
print("\n[상위 2개 - 간략 예측]")
for card_key in ['munch_pikachu', 'munch_mimikyu']:
    if card_key not in card_data:
        continue

    data = card_data[card_key]
    info = data['info']
    current = data['current']

    print(f"\n{info['name']} ({info['tier']}):")
    print(f"  현재: {current:,.0f}엔")
    print(f"  단기: {current*0.95:,.0f} ~ {current*1.1:,.0f}엔")
    print(f"  중기: {current*1.1:,.0f} ~ {current*1.5:,.0f}엔")
    print(f"  장기: {current*1.5:,.0f} ~ {current*2.5:,.0f}엔")
    print(f"  ※ 희소성 높고 구하기 어려움 - 안정적 상승 예상")

# 하위 3개 (상세)
print("\n\n[하위 3개 - 상세 예측]")

for card_key in lower_cards:
    if card_key not in card_data:
        continue

    data = card_data[card_key]
    info = data['info']
    current = data['current']

    print(f"\n{'='*50}")
    print(f"{info['name']} ({info['card_id']}) 가격 예측")
    print(f"{'='*50}")

    print(f"\n현재 매입가: {current:,.0f}엔")

    # 카드별 특성 분석
    if card_key == 'munch_koduck':
        print("\n[카드 특성]")
        print("  ✓ 코다리 - 인기 포켓몬")
        print("  ✓ 절규 포즈와 매칭 (원작 오마주)")
        print("  ✓ 중간 희소성")
        print("  ○ 상위 2개보다 접근성 좋음")

        multipliers = {
            'short': (0.95, 1.1),
            'mid': (1.2, 1.8),
            'long': (1.8, 3.0),
            'very_long': (2.5, 4.0)
        }

    elif card_key == 'munch_eevee':
        print("\n[카드 특성]")
        print("  ✓ 이브이 - 높은 인기")
        print("  ✓ 이브이 팬층 두터움")
        print("  ✓ 귀여운 일러스트")
        print("  ○ 코다리보다 가격 상승 여력 높음")

        multipliers = {
            'short': (0.95, 1.15),
            'mid': (1.3, 2.0),
            'long': (2.0, 3.5),
            'very_long': (3.0, 5.0)
        }

    else:  # モクロームンク
        print("\n[카드 특성]")
        print("  ✓ 모크로 - 7세대 스타터")
        print("  ✓ 추가 배포 카드 (후기 배포)")
        print("  ✓ 가장 저렴 - 진입 장벽 낮음")
        print("  △ 다른 4종 대비 인기 낮음")

        multipliers = {
            'short': (0.9, 1.1),
            'mid': (1.1, 1.5),
            'long': (1.5, 2.5),
            'very_long': (2.0, 3.5)
        }

    # 예측
    print("\n[가격 예측]")

    short_low = current * multipliers['short'][0]
    short_high = current * multipliers['short'][1]
    print(f"\n1. 단기 (1-2주):")
    print(f"   예상: {short_low:,.0f} ~ {short_high:,.0f}엔")

    mid_low = current * multipliers['mid'][0]
    mid_high = current * multipliers['mid'][1]
    print(f"\n2. 중기 (1-3개월):")
    print(f"   예상: {mid_low:,.0f} ~ {mid_high:,.0f}엔")

    long_low = current * multipliers['long'][0]
    long_high = current * multipliers['long'][1]
    print(f"\n3. 장기 (6개월-1년):")
    print(f"   예상: {long_low:,.0f} ~ {long_high:,.0f}엔")

    very_long_low = current * multipliers['very_long'][0]
    very_long_high = current * multipliers['very_long'][1]
    print(f"\n4. 초장기 (2년+):")
    print(f"   예상: {very_long_low:,.0f} ~ {very_long_high:,.0f}엔")

# 종합 결론
print("\n" + "=" * 70)
print("종합 결론")
print("=" * 70)

# 가격 비교
if 'munch_pikachu' in card_data:
    pika = card_data['munch_pikachu']['current']

    print("\n[현재 가격 비교표]")
    print("-" * 50)
    print(f"{'카드':<15} {'현재가':>10} {'피카츄 대비':>12}")
    print("-" * 50)

    for key, data in sorted_cards:
        info = data['info']
        ratio = data['current'] / pika * 100
        print(f"{info['name']:<15} {data['current']:>10,.0f}엔 {ratio:>10.1f}%")
    print("-" * 50)

print(f"""
[뭉크 콜라보 카드 종합 분석]

공통 특성:
- 2018년 뭉크 전시회 한정 프로모
- 세계적 아트 콜라보 (희소가치 높음)
- 재판 가능성 0% (전시회 종료)
- 해외 수집가 수요 지속

상위 2개 (피카츄, 미미큐):
- 구하기 매우 어려움 (말씀하신 대로)
- 안정적 우상향 예상
- 장기 보유 시 프리미엄 증가

하위 3개 (코다리, 이브이, 모크로):
- 상대적으로 접근성 좋음
- 상승 여력 높음 (현재 저평가)
- 세트 완성 수요 증가 예상

투자 추천 순위 (하위 3개 중):
1. イーブイ - 이브이 팬층 + 가격 상승 여력
2. コダック - 절규 오마주 + 안정적 인기
3. モクロー - 가장 저렴한 진입점

수집 전략:
- 현재가에 하위 3개 매수 고려
- 장기 보유 전제 (1년+)
- 풀세트 완성 시 시너지 효과
""")

print("=" * 70)
