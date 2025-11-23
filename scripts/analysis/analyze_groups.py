#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pokemon Card Group Analysis
- Group by Pokemon name (same Pokemon, different variants)
- Group by series (BW-P, XY, SV, etc.)
- Analyze stock and sell price patterns
"""

import pandas as pd
import numpy as np
import sys
import io
import re
from collections import defaultdict

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("="*80)
print("POKEMON CARD GROUP ANALYSIS")
print("="*80)
print()

# Load data
df = pd.read_csv('all_data_complete.csv', low_memory=False)
df['日付'] = pd.to_datetime(df['日付'])

print(f"Total records: {len(df):,}")
print(f"Unique cards: {df['カードID'].nunique():,}")
print(f"Date range: {df['日付'].min()} to {df['日付'].max()}")
print()

# ============================================================================
# 1. EXTRACT SERIES FROM CARD ID
# ============================================================================
print("="*80)
print("1. SERIES ANALYSIS")
print("="*80)
print()

def extract_series(card_id):
    """Extract series from card ID (e.g., 'BW-P P 167/BW-P' -> 'BW-P')"""
    if pd.isna(card_id):
        return 'Unknown'

    card_id = str(card_id)

    # Common series patterns
    series_patterns = [
        (r'^(SV\d+[A-Z]?)', 'SV'),      # SV1, SV2a, SV11B, etc.
        (r'^(BW-P)', 'BW-P'),            # BW Promo
        (r'^(XY-P)', 'XY-P'),            # XY Promo
        (r'^(SM-P)', 'SM-P'),            # Sun/Moon Promo
        (r'^(S-P)', 'S-P'),              # Sword/Shield Promo
        (r'^(SV-P)', 'SV-P'),            # Scarlet/Violet Promo
        (r'^(P \d+/BW-P)', 'BW-P'),      # BW Promo variant
        (r'^(P \d+/XY-P)', 'XY-P'),      # XY Promo variant
        (r'^(P \d+/SM-P)', 'SM-P'),      # SM Promo variant
        (r'^(P \d+/S-P)', 'S-P'),        # S Promo variant
        (r'^(P \d+/SV-P)', 'SV-P'),      # SV Promo variant
        (r'^(PROMO)', 'PROMO'),          # Generic promo
        (r'^(XY\d+)', 'XY'),             # XY1, XY2, etc.
        (r'^(sm\d+[a-z]?)', 'SM'),       # sm1, sm2a, etc.
        (r'^(S\d+[a-z]?)', 'S'),         # S1, S2a, etc. (Sword/Shield)
        (r'^(PR)', 'PR'),                # Prism
        (r'^(AR)', 'AR'),                # Amazing Rare
        (r'^(SAR)', 'SAR'),              # Special Art Rare
        (r'^(SR)', 'SR'),                # Secret Rare
    ]

    for pattern, series_name in series_patterns:
        if re.match(pattern, card_id):
            return series_name

    return 'Other'

df['series'] = df['カードID'].apply(extract_series)

print("Series distribution:")
print("-"*80)
series_stats = df.groupby('series').agg({
    'カードID': 'nunique',
    'カードラッシュ買取': ['mean', 'median', 'min', 'max']
}).round(0)

series_stats.columns = ['Unique Cards', 'Avg Price', 'Median Price', 'Min Price', 'Max Price']
series_stats = series_stats.sort_values('Unique Cards', ascending=False)

print(series_stats.head(20).to_string())
print()

# ============================================================================
# 2. EXTRACT POKEMON NAME
# ============================================================================
print("="*80)
print("2. POKEMON GROUPING ANALYSIS")
print("="*80)
print()

def extract_pokemon_name(card_name):
    """Extract Pokemon name from card name"""
    if pd.isna(card_name):
        return 'Unknown'

    card_name = str(card_name)

    # Remove common suffixes
    name = re.sub(r'(EX|GX|VMAX|VSTAR|V-UNION|BREAK|Prime|LEGEND|LV\.X|ex|δ-デルタ種)', '', card_name)
    name = re.sub(r'\([^)]+\)', '', name)  # Remove parentheses
    name = re.sub(r'(仕様|プロモ|ミラー|キラ|ホロ)', '', name)

    # Take first word (usually Pokemon name)
    name = name.strip()
    words = name.split()
    if words:
        return words[0]
    return 'Unknown'

df['pokemon'] = df['カード名'].apply(extract_pokemon_name)

print("Top 20 Pokemon by number of variants:")
print("-"*80)
pokemon_variants = df.groupby('pokemon').agg({
    'カードID': 'nunique',
    'カードラッシュ買取': ['mean', 'median', 'max']
}).round(0)

pokemon_variants.columns = ['Variants', 'Avg Price', 'Median Price', 'Max Price']
pokemon_variants = pokemon_variants.sort_values('Variants', ascending=False)

print(pokemon_variants.head(20).to_string())
print()

# ============================================================================
# 3. STOCK ANALYSIS
# ============================================================================
print("="*80)
print("3. STOCK LEVEL ANALYSIS")
print("="*80)
print()

# Get latest data for each card
latest_df = df.sort_values('日付').groupby('カードID').tail(1)

print(f"Total cards analyzed: {len(latest_df):,}")
print()

# Stock distribution
print("Stock level distribution:")
print("-"*80)
stock_bins = [0, 1, 3, 6, 11, 51, 1000000]
stock_labels = ['Out of Stock', '1-2 (Ultra Rare)', '3-5 (Rare)', '6-10 (Limited)', '11-50 (Available)', '50+ (Common)']
latest_df['stock_category'] = pd.cut(latest_df['カードラッシュ在庫'], bins=stock_bins, labels=stock_labels, right=False)

stock_stats = latest_df.groupby('stock_category').agg({
    'カードID': 'count',
    'カードラッシュ買取': ['mean', 'median']
}).round(0)

stock_stats.columns = ['Count', 'Avg Price', 'Median Price']
print(stock_stats.to_string())
print()

# Stock vs Price correlation
print("Stock vs Price correlation:")
print("-"*80)
# Remove outliers for correlation
valid_stock = latest_df[(latest_df['カードラッシュ在庫'] > 0) & (latest_df['カードラッシュ在庫'] < 100)]
correlation = valid_stock['カードラッシュ在庫'].corr(valid_stock['カードラッシュ買取'])
print(f"Correlation coefficient: {correlation:.3f}")
if correlation < -0.3:
    print("→ Strong NEGATIVE correlation: Lower stock = Higher price")
elif correlation < -0.1:
    print("→ Weak NEGATIVE correlation: Lower stock tends to have higher price")
else:
    print("→ No clear correlation")
print()

# ============================================================================
# 4. SELL PRICE vs BUY PRICE ANALYSIS
# ============================================================================
print("="*80)
print("4. SELL PRICE vs BUY PRICE ANALYSIS")
print("="*80)
print()

# Calculate spread
latest_df['price_spread'] = latest_df['カードラッシュ販売'] - latest_df['カードラッシュ買取']
latest_df['spread_ratio'] = (latest_df['price_spread'] / latest_df['カードラッシュ買取']).replace([np.inf, -np.inf], np.nan)

print("Price spread statistics:")
print("-"*80)
print(f"Average spread: ¥{latest_df['price_spread'].mean():,.0f}")
print(f"Median spread:  ¥{latest_df['price_spread'].median():,.0f}")
print(f"Average spread ratio: {latest_df['spread_ratio'].mean():.1%}")
print(f"Median spread ratio:  {latest_df['spread_ratio'].median():.1%}")
print()

# Spread by price category
print("Spread ratio by price category:")
print("-"*80)
price_bins = [0, 500, 1000, 5000, 10000, 50000, 1000000000]
price_labels = ['¥0-500', '¥500-1K', '¥1K-5K', '¥5K-10K', '¥10K-50K', '¥50K+']
latest_df['price_category'] = pd.cut(latest_df['カードラッシュ買取'], bins=price_bins, labels=price_labels)

spread_by_price = latest_df.groupby('price_category').agg({
    'カードID': 'count',
    'spread_ratio': 'median'
}).round(3)

spread_by_price.columns = ['Count', 'Median Spread Ratio']
print(spread_by_price.to_string())
print()

# ============================================================================
# 5. POKEMON GROUP CORRELATION
# ============================================================================
print("="*80)
print("5. POKEMON GROUP PRICE CORRELATION")
print("="*80)
print()

print("Checking if variants of same Pokemon move together...")
print("-"*80)

# Pick top 5 Pokemon with most variants
top_pokemon = pokemon_variants.head(5).index.tolist()

for pokemon in top_pokemon:
    pokemon_cards = df[df['pokemon'] == pokemon]
    unique_cards = pokemon_cards['カードID'].nunique()

    if unique_cards < 2:
        continue

    # Get price movements over time
    pivot = pokemon_cards.pivot_table(
        index='日付',
        columns='カードID',
        values='カードラッシュ買取'
    )

    # Calculate correlation matrix
    corr_matrix = pivot.corr()

    # Get average correlation (excluding diagonal)
    n = len(corr_matrix)
    if n > 1:
        avg_corr = (corr_matrix.sum().sum() - n) / (n * (n - 1))

        print(f"\n{pokemon}: {unique_cards} variants")
        print(f"  Average correlation: {avg_corr:.3f}")
        if avg_corr > 0.7:
            print(f"  → HIGH correlation: Variants move together")
        elif avg_corr > 0.4:
            print(f"  → MEDIUM correlation: Some co-movement")
        else:
            print(f"  → LOW correlation: Independent movements")

print()

# ============================================================================
# 6. SERIES GROUP CORRELATION
# ============================================================================
print("="*80)
print("6. SERIES GROUP PRICE CORRELATION")
print("="*80)
print()

print("Checking if cards in same series move together...")
print("-"*80)

# Pick top 5 series with most cards
top_series = df['series'].value_counts().head(5).index.tolist()

for series in top_series:
    if series == 'Unknown' or series == 'Other':
        continue

    series_cards = df[df['series'] == series]
    unique_cards = series_cards['カードID'].nunique()

    if unique_cards < 5:
        continue

    # Sample random 20 cards if too many (for performance)
    if unique_cards > 20:
        sample_cards = series_cards['カードID'].drop_duplicates().sample(20).tolist()
        series_cards = series_cards[series_cards['カードID'].isin(sample_cards)]

    # Get price movements over time
    pivot = series_cards.pivot_table(
        index='日付',
        columns='カードID',
        values='カードラッシュ買取'
    )

    # Calculate correlation matrix
    corr_matrix = pivot.corr()

    # Get average correlation (excluding diagonal)
    n = len(corr_matrix)
    if n > 1:
        avg_corr = (corr_matrix.sum().sum() - n) / (n * (n - 1))

        print(f"\n{series}: {unique_cards} cards (sampled {n})")
        print(f"  Average correlation: {avg_corr:.3f}")
        if avg_corr > 0.5:
            print(f"  → HIGH correlation: Series moves together")
        elif avg_corr > 0.3:
            print(f"  → MEDIUM correlation: Some co-movement")
        else:
            print(f"  → LOW correlation: Independent movements")

print()

# ============================================================================
# 7. RECOMMENDATIONS
# ============================================================================
print("="*80)
print("7. RECOMMENDATIONS FOR MODEL IMPROVEMENT")
print("="*80)
print()

print("""
Based on the analysis, here are features to add to the model:

1. POKEMON GROUP FEATURES:
   - Pokemon group average price (avg price of all variants)
   - Pokemon group price momentum (avg price change across variants)
   - Number of variants for this Pokemon
   - Rarity rank within Pokemon group
   - Price percentile within Pokemon group

2. SERIES GROUP FEATURES:
   - Series average price
   - Series price momentum
   - Card age within series (days since series release)
   - Position in series (card number / total cards)

3. STOCK & AVAILABILITY FEATURES:
   - Stock level (already exists but can enhance)
   - Days out of stock
   - Stock velocity (rate of stock decrease)
   - Stock vs series average stock ratio

4. PRICE SPREAD FEATURES:
   - Sell/buy price ratio (already exists)
   - Spread compared to series average
   - Spread trend over time

5. MERCARI MARKET FEATURES:
   - Mercari vs CardRush price premium
   - Mercari sales velocity
   - Mercari availability (has sales or not)

These features will help the model understand that:
- When one Pikachu card rises, other Pikachu cards tend to rise
- When BW-P series is hot, other BW-P cards benefit
- Low stock + high sell price = likely price increase
- High Mercari premium = high demand signal
""")

print("="*80)
print("ANALYSIS COMPLETE")
print("="*80)
