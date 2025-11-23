#!/usr/bin/env python3
"""
Find best cheap cards (¥1,000-3,000) based on ABSOLUTE YEN GAINS
Not percentages - focus on actual yen amount you can make
"""

import pandas as pd
import numpy as np

print("="*80)
print("CHEAP CARDS (¥1,000-3,000) - ABSOLUTE YEN GAIN ANALYSIS")
print("="*80)
print()

# ============================================================================
# LOAD OCTOBER DATA
# ============================================================================
print("📦 Loading October historical data...")

xlsx_file = '/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-10 (1).xlsx'
xl = pd.ExcelFile(xlsx_file)
date_sheets = [s for s in xl.sheet_names if s.startswith('2025')]

all_data = []
for sheet in date_sheets:
    df = pd.read_excel(xlsx_file, sheet_name=sheet)
    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

print(f"✅ Loaded {len(combined):,} records")
print()

# ============================================================================
# ANALYZE BY ABSOLUTE YEN GAINS (not percentages!)
# ============================================================================
print("="*80)
print("KEY INSIGHT: For cheap cards, ABSOLUTE YEN GAIN matters, not %")
print("="*80)
print()
print("Example:")
print("  ¥200 → ¥500 = +150% but only +¥300 (pocket change)")
print("  ¥2,000 → ¥3,000 = +50% but +¥1,000 (better gain!)")
print()

candidates = []

for card_id in combined['カードID'].unique():
    card_data = combined[combined['カードID'] == card_id].sort_values('日付')

    if len(card_data) >= 7:  # At least 7 days
        card_name = card_data.iloc[0]['カード名']
        prices = card_data['カードラッシュ買取'].values
        dates = card_data['日付'].values

        current_price = prices[-1]

        # Only cards in 1000-3000 range
        if 1000 <= current_price <= 3000:
            # Check if prices changed
            if prices.std() > 0:
                first_price = prices[0]

                # Calculate ABSOLUTE yen gains (not %)
                absolute_gain = current_price - first_price

                # Calculate momentum
                if len(prices) >= 10:
                    early_avg = prices[:5].mean()
                    recent_avg = prices[-5:].mean()
                    recent_momentum_yen = recent_avg - early_avg
                else:
                    early_avg = prices[:3].mean()
                    recent_avg = prices[-3:].mean()
                    recent_momentum_yen = recent_avg - early_avg

                # For percentage (still useful for comparison)
                recent_momentum_pct = ((recent_avg - early_avg) / early_avg * 100) if early_avg > 0 else 0

                volatility = (prices.std() / prices.mean() * 100) if prices.mean() > 0 else 0

                # Calculate trend consistency
                price_diffs = np.diff(prices)
                up_days = np.sum(price_diffs > 0)
                trend_consistency = (up_days / len(price_diffs) * 100) if len(price_diffs) > 0 else 0

                # CRITERIA:
                # 1. Positive momentum in YEN (at least +100 yen recently)
                # 2. Not too volatile (under 80%)
                # 3. Current price 1000-3000 (our range)

                if recent_momentum_yen > 100 and volatility < 80:
                    candidates.append({
                        'card_name': card_name,
                        'current_price': current_price,
                        'start_price': first_price,
                        'min_price': prices.min(),
                        'max_price': prices.max(),
                        'absolute_gain': absolute_gain,
                        'recent_momentum_yen': recent_momentum_yen,  # KEY METRIC
                        'recent_momentum_pct': recent_momentum_pct,
                        'volatility': volatility,
                        'trend_consistency': trend_consistency,
                        'data_points': len(prices),
                        'first_date': dates[0],
                        'last_date': dates[-1]
                    })

# Sort by ABSOLUTE YEN MOMENTUM (not percentage!)
df = pd.DataFrame(candidates).sort_values('recent_momentum_yen', ascending=False)

print(f"✅ Found {len(df)} cards with +¥100+ recent momentum")
print()

# ============================================================================
# TOP 10 BY ABSOLUTE YEN GAINS
# ============================================================================
print("="*80)
print("TOP 10 CHEAP CARDS (¥1,000-3,000) BY ABSOLUTE YEN GAIN")
print("="*80)
print()
print("Ranked by ABSOLUTE YEN gained (recent momentum), not percentage!")
print()

for i, row in df.head(10).iterrows():
    print(f"{'='*80}")
    print(f"#{i+1}. {row['card_name']}")
    print(f"{'='*80}")

    print(f"\n💰 PRICE:")
    print(f"   Current:  ¥{row['current_price']:>6,}")
    print(f"   Start:    ¥{row['start_price']:>6,} ({row['first_date']})")
    print(f"   Range:    ¥{row['min_price']:>6,} - ¥{row['max_price']:>6,}")

    print(f"\n📈 ABSOLUTE YEN GAINS (What Matters!):")
    print(f"   Recent momentum: +¥{row['recent_momentum_yen']:>6,.0f} 🔥")
    print(f"   Total gain:      +¥{row['absolute_gain']:>6,.0f}")
    print(f"   (For comparison: {row['recent_momentum_pct']:>5.1f}%)")

    print(f"\n📊 QUALITY:")
    print(f"   Volatility:    {row['volatility']:>5.1f}%")
    print(f"   Consistency:   {row['trend_consistency']:>5.1f}% up days")
    print(f"   Data points:   {row['data_points']} days")

    # Assessment
    print(f"\n✅ WHY THIS CARD:")

    if row['recent_momentum_yen'] >= 500:
        print(f"   🔥 EXCELLENT absolute gain: +¥{row['recent_momentum_yen']:.0f}")
    elif row['recent_momentum_yen'] >= 300:
        print(f"   ✅ GOOD absolute gain: +¥{row['recent_momentum_yen']:.0f}")
    else:
        print(f"   ✅ Decent absolute gain: +¥{row['recent_momentum_yen']:.0f}")

    if row['volatility'] < 25:
        print(f"   ✅ Low volatility ({row['volatility']:.1f}%) - stable")
    elif row['volatility'] < 50:
        print(f"   ⚠️  Moderate volatility ({row['volatility']:.1f}%)")
    else:
        print(f"   ⚠️  High volatility ({row['volatility']:.1f}%) - riskier")

    if row['trend_consistency'] > 15:
        print(f"   ✅ Good consistency ({row['trend_consistency']:.0f}% up days)")
    else:
        print(f"   ⚠️  Low consistency ({row['trend_consistency']:.0f}% up days - big jumps)")

    # Projected 1-month gain
    projected_gain = row['recent_momentum_yen'] * 2.5  # Extrapolate
    projected_price = row['current_price'] + projected_gain

    print(f"\n🎯 1-MONTH PROJECTION:")
    print(f"   If trend continues: ¥{row['current_price']:,} → ¥{projected_price:,.0f}")
    print(f"   Potential gain: +¥{projected_gain:,.0f}")
    print()

# ============================================================================
# SUMMARY & COMPARISON
# ============================================================================
print("\n" + "="*80)
print("SUMMARY: WHY ABSOLUTE YEN GAINS MATTER")
print("="*80)

if len(df) >= 3:
    print(f"""
Top 3 cards by ABSOLUTE YEN gains:

1. {df.iloc[0]['card_name']}
   Current: ¥{df.iloc[0]['current_price']:,}
   Recent gain: +¥{df.iloc[0]['recent_momentum_yen']:.0f} ({df.iloc[0]['recent_momentum_pct']:.1f}%)

2. {df.iloc[1]['card_name']}
   Current: ¥{df.iloc[1]['current_price']:,}
   Recent gain: +¥{df.iloc[1]['recent_momentum_yen']:.0f} ({df.iloc[1]['recent_momentum_pct']:.1f}%)

3. {df.iloc[2]['card_name']}
   Current: ¥{df.iloc[2]['current_price']:,}
   Recent gain: +¥{df.iloc[2]['recent_momentum_yen']:.0f} ({df.iloc[2]['recent_momentum_pct']:.1f}%)

💡 KEY INSIGHT:
   For cheap cards (¥1K-3K), look for ABSOLUTE YEN gains (¥300+)
   Percentages can be misleading!

   A ¥200 card going to ¥500 is +150% but only +¥300
   A ¥2,000 card going to ¥2,500 is +25% but +¥500 (better!)
""")

print("="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)
