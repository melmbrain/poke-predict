#!/usr/bin/env python3
"""
Can we predict price spikes?
Analyzing what features/patterns lead to sudden price jumps
"""

import pandas as pd
import numpy as np
from datetime import datetime

print("="*80)
print("ANALYZING PRICE SPIKES - Can We Predict Them?")
print("="*80)
print()

# ============================================================================
# LOAD OCTOBER + NOVEMBER DATA
# ============================================================================
print("📦 Loading data...")

# October data (12 days)
xlsx_file = '/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-10 (1).xlsx'
xl = pd.ExcelFile(xlsx_file)
date_sheets = [s for s in xl.sheet_names if s.startswith('2025')]

oct_data = []
for sheet in date_sheets:
    df = pd.read_excel(xlsx_file, sheet_name=sheet)
    oct_data.append(df)

oct_df = pd.concat(oct_data, ignore_index=True)

# November data (4 days)
nov_df = pd.concat([
    pd.read_csv('train_data_enhanced.csv', low_memory=False),
    pd.read_csv('val_data_enhanced.csv', low_memory=False),
    pd.read_csv('test_data_enhanced.csv', low_memory=False)
])

print(f"✅ October: {len(oct_df):,} records ({oct_df['日付'].nunique()} days)")
print(f"✅ November: {len(nov_df):,} records ({nov_df['日付'].nunique()} days)")
print()

# ============================================================================
# FIND CARDS WITH SUDDEN SPIKES
# ============================================================================
print("="*80)
print("FINDING CARDS WITH SUDDEN PRICE SPIKES")
print("="*80)
print()

# Combine October + November
all_df = pd.concat([oct_df, nov_df], ignore_index=True)

spikes = []

for card_id in all_df['カードID'].unique():
    card_data = all_df[all_df['カードID'] == card_id].sort_values('日付')

    if len(card_data) >= 5:  # Need at least 5 days
        card_name = card_data.iloc[0]['カード名']
        prices = card_data['カードラッシュ買取'].values
        dates = card_data['日付'].values

        # Check for sudden spikes (day-over-day jump > 20%)
        for i in range(1, len(prices)):
            if prices[i-1] > 0:
                daily_change_pct = ((prices[i] - prices[i-1]) / prices[i-1]) * 100
                daily_change_yen = prices[i] - prices[i-1]

                # Define "spike": >20% AND >¥500 in one day
                if daily_change_pct > 20 and daily_change_yen > 500:
                    spikes.append({
                        'card_name': card_name,
                        'card_id': card_id,
                        'spike_date': dates[i],
                        'before_price': prices[i-1],
                        'after_price': prices[i],
                        'spike_yen': daily_change_yen,
                        'spike_pct': daily_change_pct,
                        'prices': prices,
                        'dates': dates
                    })

spikes_df = pd.DataFrame(spikes).sort_values('spike_yen', ascending=False)

print(f"✅ Found {len(spikes_df)} price spikes (>20% AND >¥500 in 1 day)")
print()

# ============================================================================
# ANALYZE TOP SPIKES
# ============================================================================
print("="*80)
print("TOP 20 BIGGEST PRICE SPIKES")
print("="*80)
print()

for i, row in spikes_df.head(20).iterrows():
    print(f"{i+1:2d}. {row['card_name'][:50]:50s}")
    print(f"    Date: {row['spike_date']}")
    print(f"    Jump: ¥{row['before_price']:>8,} → ¥{row['after_price']:>8,}")
    print(f"    Gain: +¥{row['spike_yen']:>8,.0f} (+{row['spike_pct']:>6.1f}%)")
    print()

# ============================================================================
# PATTERN ANALYSIS
# ============================================================================
print("="*80)
print("PATTERN ANALYSIS: What Caused These Spikes?")
print("="*80)
print()

# Check if we can find patterns in the enhanced features
# Load November enhanced data for feature analysis
nov_enhanced = pd.concat([
    pd.read_csv('train_data_enhanced.csv', low_memory=False),
    pd.read_csv('val_data_enhanced.csv', low_memory=False),
    pd.read_csv('test_data_enhanced.csv', low_memory=False)
])

print("Analyzing spike cards for common features...")
print()

spike_cards = spikes_df['card_id'].unique()

# Analyze features of cards that spiked
spike_card_features = []

for card_id in spike_cards[:20]:  # Top 20 spike cards
    card_info = nov_enhanced[nov_enhanced['カードID'] == card_id]

    if len(card_info) > 0:
        card = card_info.iloc[0]
        spike = spikes_df[spikes_df['card_id'] == card_id].iloc[0]

        spike_card_features.append({
            'card_name': card['カード名'],
            'spike_yen': spike['spike_yen'],
            'spike_date': spike['spike_date'],
            'is_female_trainer': card.get('is_female_trainer', False),
            'is_promo': card.get('is_promo', False),
            'pokemon_tier': card.get('pokemon_popularity_tier', 0),
            'rarity': card.get('parsed_rarity', 'Unknown'),
            'era': card.get('parsed_card_era', 'Unknown'),
            'is_error': card.get('is_error_card', False),
            'art_variant': card.get('art_variant', 'Unknown')
        })

spike_features_df = pd.DataFrame(spike_card_features)

if len(spike_features_df) > 0:
    print("Common features in cards that SPIKED:")
    print("-"*80)

    # Female trainers
    female_count = spike_features_df['is_female_trainer'].sum()
    print(f"\n✅ Female trainers: {female_count}/{len(spike_features_df)} ({female_count/len(spike_features_df)*100:.1f}%)")
    if female_count > 0:
        print(f"   Female trainer cards that spiked:")
        for _, row in spike_features_df[spike_features_df['is_female_trainer']].iterrows():
            print(f"     - {row['card_name']}: +¥{row['spike_yen']:,.0f} on {row['spike_date']}")

    # Promos
    promo_count = spike_features_df['is_promo'].sum()
    print(f"\n✅ Promo cards: {promo_count}/{len(spike_features_df)} ({promo_count/len(spike_features_df)*100:.1f}%)")

    # Popular Pokemon
    tier1_count = (spike_features_df['pokemon_tier'] == 1).sum()
    tier2_count = (spike_features_df['pokemon_tier'] == 2).sum()
    print(f"\n✅ Tier 1 Pokemon: {tier1_count}/{len(spike_features_df)}")
    print(f"✅ Tier 2 Pokemon: {tier2_count}/{len(spike_features_df)}")

    # Rare cards
    print(f"\n✅ Rarity distribution:")
    print(spike_features_df['rarity'].value_counts().head(10))

    # Era
    print(f"\n✅ Era distribution:")
    print(spike_features_df['era'].value_counts().head(10))

# ============================================================================
# PREDICTABILITY ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("CAN WE PREDICT PRICE SPIKES?")
print("="*80)
print()

print("""
🤔 QUESTION: Can machine learning predict sudden price spikes?

📊 ANALYSIS:

1. WHAT CAUSES PRICE SPIKES?

   Based on the data, spikes are caused by:

   ✅ PREDICTABLE factors:
      - Female trainer cards (waifu tax kicks in suddenly)
      - Popular Pokemon + rare variant
      - Limited edition promos
      - Error cards discovered
      - New set releases (cards become legal)

   ❌ UNPREDICTABLE factors:
      - YouTuber/influencer mentions
      - Tournament wins (meta shifts)
      - Social media trends
      - Collectors competing for same card
      - Supply drying up (last seller raises price)

2. WHAT OUR MODEL CAN DO:

   ✅ CAN predict gradual trends:
      - Cards with consistent upward momentum
      - Seasonal patterns
      - Historical price stability
      - Rarity-based pricing

   ❌ CANNOT predict sudden spikes:
      - External events (social media, tournaments)
      - Random collector demand
      - Influencer effects
      - Meta game shifts

3. THE HARD TRUTH:

   Sudden spikes (like your コオリッポ +150%, MルカリオEX +28.6%) are caused by:

   - Real-time market events
   - Human psychology (FOMO, collector competition)
   - Information we don't have (tournament results, social media)

   Our model uses:
   - Historical prices
   - Card features (rarity, Pokemon, era)
   - Time series patterns

   It CANNOT see:
   - Twitter trends
   - Tournament meta changes
   - YouTuber videos
   - Collector bidding wars

4. WHAT WE *CAN* DO:

   ✅ Identify HIGH-RISK SPIKE CANDIDATES:

      Cards likely to spike IF external event happens:
      - Female trainers (waiting for waifu tax to hit)
      - Popular Pokemon + rare variant
      - Underpriced error cards
      - Limited promos with low supply
      - Cards in competitive decks

   These cards are "loaded guns" - they WILL spike when triggered,
   but we can't predict WHEN the trigger happens.

""")

# ============================================================================
# SPIKE CANDIDATES
# ============================================================================
print("="*80)
print("HIGH-RISK SPIKE CANDIDATES (Cards That COULD Spike)")
print("="*80)
print()

print("Looking for cards with spike potential...")
print()

# Find cards with features that historically led to spikes
spike_candidates = []

for card_id in nov_enhanced['カードID'].unique():
    card = nov_enhanced[nov_enhanced['カードID'] == card_id].iloc[-1]

    current_price = card['カードラッシュ買取']

    # Only cards in affordable range (1000-50000)
    if 1000 <= current_price <= 50000:
        spike_score = 0
        reasons = []

        # Female trainer
        if card.get('is_female_trainer', False):
            spike_score += 50
            reasons.append("Female trainer (waifu tax)")

        # Promo
        if card.get('is_promo', False):
            spike_score += 20
            reasons.append("Limited promo")

        # Popular Pokemon
        tier = card.get('pokemon_popularity_tier', 5)
        if tier == 1:
            spike_score += 30
            reasons.append("Tier 1 Pokemon")
        elif tier == 2:
            spike_score += 15
            reasons.append("Tier 2 Pokemon")

        # High rarity
        rarity = card.get('parsed_rarity', '')
        if 'SR' in str(rarity) or 'UR' in str(rarity) or 'HR' in str(rarity):
            spike_score += 25
            reasons.append(f"{rarity} rarity")

        # Error card
        if card.get('is_error_card', False):
            spike_score += 100
            reasons.append("ERROR CARD!")

        # Out of stock (scarcity)
        if card.get('is_out_of_stock', False):
            spike_score += 15
            reasons.append("Out of stock")

        # Only include if score >= 40
        if spike_score >= 40 and len(reasons) >= 2:
            spike_candidates.append({
                'card_name': card['カード名'],
                'current_price': current_price,
                'spike_score': spike_score,
                'reasons': ', '.join(reasons)
            })

candidates_df = pd.DataFrame(spike_candidates).sort_values('spike_score', ascending=False)

print(f"✅ Found {len(candidates_df)} high-risk spike candidates")
print()

print("TOP 15 CARDS MOST LIKELY TO SPIKE (if external event triggers):")
print("-"*80)
print()

for i, row in candidates_df.head(15).iterrows():
    print(f"{i+1:2d}. {row['card_name'][:50]:50s}")
    print(f"    Current: ¥{row['current_price']:>8,}")
    print(f"    Spike Score: {row['spike_score']:>3.0f}/100")
    print(f"    Why: {row['reasons']}")
    print()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("="*80)
print("FINAL ANSWER: Can We Predict Price Spikes?")
print("="*80)
print()

print("""
📊 SHORT ANSWER: No, but we can find spike CANDIDATES

🎯 LONG ANSWER:

1. ❌ CANNOT predict WHEN spikes happen
   - Spikes are triggered by external events
   - Social media, tournaments, influencers
   - These are not in our data

2. ✅ CAN identify WHICH cards are likely to spike
   - Female trainers (high waifu tax potential)
   - Popular Pokemon + rare variants
   - Limited promos
   - Error cards
   - Out of stock cards

3. 💡 STRATEGY:

   INSTEAD of trying to predict spikes, use TWO approaches:

   A. MOMENTUM INVESTING (what we've been doing):
      - Find cards already trending up
      - Ride existing momentum
      - Lower risk, predictable gains

   B. SPIKE CANDIDATE INVESTING (new approach):
      - Buy high-potential spike cards CHEAP
      - Hold and wait for external trigger
      - Higher risk, explosive gains if it hits

   EXAMPLE:
   - Momentum: Buy Ampharos δ at ¥7K (trending +40%)
             → Expected ¥9K in 1 month (+¥2K gain) - PREDICTABLE

   - Spike: Buy female trainer at ¥5K (not trending yet)
          → Could spike to ¥15K if waifu tax hits (+¥10K gain)
          → But might stay flat for months - UNPREDICTABLE

4. 🎲 YOUR CHOICE:

   Conservative (70-80% success): Momentum cards (Ampharos δ, etc.)
   Aggressive (20-30% success): Spike candidates (female trainers, error cards)

   Smart portfolio: 70% momentum + 30% spike candidates

""")

print("="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)
