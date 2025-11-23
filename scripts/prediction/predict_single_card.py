#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pokemon Card Price Prediction - Single Card Predictor
Predicts tomorrow's buy price for a specific card
"""

import pandas as pd
import numpy as np
import joblib
import sys
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8', errors='replace')

print("="*80)
print("POKEMON CARD PRICE PREDICTION - SINGLE CARD PREDICTOR")
print("="*80)
print()

# ============================================================================
# 1. LOAD LATEST MODEL
# ============================================================================
print("Loading model...")

# Find latest model file
import glob
import os

model_files = glob.glob('pokemon_price_model_*.pkl')
if not model_files:
    print("Error: No model files found!")
    print("Please run train_full_model.py first to train a model.")
    sys.exit(1)

# Sort by timestamp (filename format: pokemon_price_model_YYYYMMDD_HHMMSS.pkl)
latest_model_file = sorted(model_files)[-1]
latest_metadata_file = latest_model_file.replace('pokemon_price_model_', 'model_metadata_')

print(f"  Model file: {latest_model_file}")
print(f"  Metadata file: {latest_metadata_file}")

# Load model and metadata
model = joblib.load(latest_model_file)
metadata = joblib.load(latest_metadata_file)

print(f"  Model type: {metadata['model_type']}")
print(f"  Trained on: {metadata['training_date'][:10]}")
print(f"  Validation MAE: ¥{metadata['best_model_metrics']['Val MAE']:,.0f}")
print()

# ============================================================================
# 2. LOAD DATA
# ============================================================================
print("Loading data...")

# Load all available data
try:
    all_data = pd.read_csv('all_data_complete.csv', low_memory=False)
    all_data['日付'] = pd.to_datetime(all_data['日付'])
    print(f"  Loaded {len(all_data):,} records")
    print(f"  Date range: {all_data['日付'].min()} to {all_data['日付'].max()}")
    print(f"  Unique cards: {all_data['カードID'].nunique():,}")
except FileNotFoundError:
    print("Error: all_data_complete.csv not found!")
    sys.exit(1)

print()

# ============================================================================
# 3. SEARCH FOR CARD
# ============================================================================
print("="*80)
print("SEARCH FOR CARD")
print("="*80)
print()

# Get user input
if len(sys.argv) > 1:
    # Command line argument
    search_term = ' '.join(sys.argv[1:])
else:
    # Interactive input
    print("Enter card name to search (Korean, Japanese, or English):")
    search_term = input("> ").strip()

if not search_term:
    print("Error: No search term provided!")
    sys.exit(1)

print(f"\nSearching for: {search_term}")
print()

# Search in card names (case-insensitive, partial match)
matching_cards = all_data[
    all_data['カード名'].str.contains(search_term, case=False, na=False)
]['カード名'].unique()

if len(matching_cards) == 0:
    print(f"No cards found matching '{search_term}'")
    print("\nTry:")
    print("  - Using Japanese name (e.g., 'ピカチュウ')")
    print("  - Using partial name (e.g., 'リザードン')")
    print("  - Checking spelling")
    sys.exit(1)

print(f"Found {len(matching_cards)} matching cards:")
print("-"*80)

for i, card_name in enumerate(matching_cards[:20], 1):
    # Get latest price for this card
    card_data = all_data[all_data['カード名'] == card_name].sort_values('日付')
    latest_price = card_data.iloc[-1]['カードラッシュ買取']
    print(f"{i:2d}. {card_name[:70]:70s} (¥{latest_price:>8,.0f})")

if len(matching_cards) > 20:
    print(f"\n... and {len(matching_cards) - 20} more cards (showing first 20)")

print()

# Select card
if len(matching_cards) == 1:
    selected_card_name = matching_cards[0]
    print(f"Auto-selected: {selected_card_name}")
else:
    print("Enter the number of the card to predict (or 0 to cancel):")
    print("(If running non-interactively, will auto-select #1)")
    try:
        selection = int(input("> ").strip())
        if selection == 0:
            print("Cancelled.")
            sys.exit(0)
        if selection < 1 or selection > min(len(matching_cards), 20):
            print(f"Invalid selection. Please enter 1-{min(len(matching_cards), 20)}")
            sys.exit(1)
        selected_card_name = matching_cards[selection - 1]
    except (ValueError, EOFError):
        # Auto-select first card if running non-interactively
        selected_card_name = matching_cards[0]
        print(f"Auto-selected #1: {selected_card_name}")

print()

# ============================================================================
# 4. PREPARE FEATURES FOR PREDICTION
# ============================================================================
print("="*80)
print("PREPARING PREDICTION")
print("="*80)
print()

# Get card data
card_data = all_data[all_data['カード名'] == selected_card_name].copy()
card_data = card_data.sort_values('日付')

if len(card_data) < 3:
    print(f"Error: Not enough historical data for this card (need 3+ days, have {len(card_data)})")
    sys.exit(1)

print(f"Card: {selected_card_name}")
print(f"Available data: {len(card_data)} days ({card_data['日付'].min()} to {card_data['日付'].max()})")
print()

# Use latest data point
latest_data = card_data.iloc[-1:].copy()

# Need to run through preprocessing to generate features
print("Generating features...")
from data_preprocessing import PokemonDataPreprocessor

preprocessor = PokemonDataPreprocessor()
preprocessor.df = card_data.copy()
preprocessor.clean_data()
preprocessor.engineer_features()

# Get the last row (latest data with features)
if len(preprocessor.df) == 0:
    print("Error: No valid data after preprocessing (card may not have enough history)")
    sys.exit(1)

latest_features = preprocessor.df.iloc[-1:].copy()

# Extract feature values
feature_names = metadata['feature_names']

# Create a dataframe with all required features (fill missing columns with 0)
X_pred = pd.DataFrame(0, index=latest_features.index, columns=feature_names)

# Fill in the features that exist
for col in feature_names:
    if col in latest_features.columns:
        X_pred[col] = latest_features[col].values
    else:
        X_pred[col] = 0  # Missing one-hot encoded features default to 0

# Clean data
X_pred = X_pred.fillna(0).replace([np.inf, -np.inf], 0)

print(f"  Generated {len(feature_names)} features")
print()

# ============================================================================
# 5. MAKE PREDICTION
# ============================================================================
print("="*80)
print("PREDICTION RESULT")
print("="*80)
print()

# Current price
current_price = latest_data['カードラッシュ買取'].values[0]
current_date = latest_data['日付'].values[0]

# Predict tomorrow's price
predicted_price = model.predict(X_pred)[0]

# Calculate change
price_change = predicted_price - current_price
price_change_pct = (price_change / current_price) * 100 if current_price > 0 else 0

# Format output
print(f"Card: {selected_card_name[:70]}")
print(f"Current Date: {pd.to_datetime(current_date).strftime('%Y-%m-%d')}")
print()
print(f"Current Price (今日):        ¥{current_price:>10,.0f}")
print(f"Predicted Price (明日):      ¥{predicted_price:>10,.0f}")
print()

if price_change >= 0:
    print(f"Expected Change:             +¥{price_change:>9,.0f}  (+{price_change_pct:>5.1f}%)")
else:
    print(f"Expected Change:             -¥{abs(price_change):>9,.0f}  ({price_change_pct:>5.1f}%)")

print()

# ============================================================================
# 6. PRICE HISTORY
# ============================================================================
print("="*80)
print("RECENT PRICE HISTORY (Last 10 days)")
print("="*80)
print()

recent_data = card_data.tail(10)

print(f"{'Date':12s}  {'Buy Price':>12s}  {'Change':>12s}")
print("-"*80)

for i, row in recent_data.iterrows():
    date_str = pd.to_datetime(row['日付']).strftime('%Y-%m-%d')
    buy_price = row['カードラッシュ買取']

    if i > 0:
        prev_price = recent_data.loc[i-1, 'カードラッシュ買取'] if i-1 in recent_data.index else buy_price
        change = buy_price - prev_price
        change_pct = (change / prev_price * 100) if prev_price > 0 else 0

        if change > 0:
            change_str = f"+¥{change:>7,.0f} (+{change_pct:>4.1f}%)"
        elif change < 0:
            change_str = f"-¥{abs(change):>7,.0f} ({change_pct:>4.1f}%)"
        else:
            change_str = "         --"
    else:
        change_str = "         --"

    print(f"{date_str:12s}  ¥{buy_price:>10,.0f}  {change_str:>12s}")

# Add prediction
predicted_date = pd.to_datetime(current_date) + timedelta(days=1)
predicted_date_str = predicted_date.strftime('%Y-%m-%d')

if price_change > 0:
    change_str = f"+¥{price_change:>7,.0f} (+{price_change_pct:>4.1f}%)"
elif price_change < 0:
    change_str = f"-¥{abs(price_change):>7,.0f} ({price_change_pct:>4.1f}%)"
else:
    change_str = "         --"

print(f"{predicted_date_str:12s}  ¥{predicted_price:>10,.0f}  {change_str:>12s}  [PREDICTED]")

print()

# ============================================================================
# 7. CONFIDENCE ESTIMATE
# ============================================================================
print("="*80)
print("CONFIDENCE ESTIMATE")
print("="*80)
print()

# Calculate volatility (standard deviation of recent price changes)
if len(card_data) >= 5:
    recent_prices = card_data.tail(7)['カードラッシュ買取'].values
    price_changes_pct = np.diff(recent_prices) / recent_prices[:-1] * 100
    volatility = np.std(price_changes_pct)

    # Expected error based on validation MAE and volatility
    expected_error = metadata['best_model_metrics']['Val MAE']
    expected_error_pct = (expected_error / current_price * 100) if current_price > 0 else 0

    print(f"Model Validation Error: ±¥{expected_error:,.0f} (±{expected_error_pct:.1f}%)")
    print(f"Card Volatility (7d):   ±{volatility:.1f}%")
    print()

    # Prediction range
    lower_bound = predicted_price - expected_error
    upper_bound = predicted_price + expected_error

    print(f"Predicted Range (90% confidence):")
    print(f"  Low:  ¥{lower_bound:>10,.0f}")
    print(f"  Mid:  ¥{predicted_price:>10,.0f}")
    print(f"  High: ¥{upper_bound:>10,.0f}")
    print()

    # Confidence assessment
    if volatility < 3:
        confidence = "HIGH"
        confidence_desc = "Card has stable price history"
    elif volatility < 10:
        confidence = "MEDIUM"
        confidence_desc = "Card has moderate price fluctuations"
    else:
        confidence = "LOW"
        confidence_desc = "Card has high volatility - prediction uncertain"

    print(f"Prediction Confidence: {confidence}")
    print(f"  {confidence_desc}")

print()
print("="*80)
print("DONE")
print("="*80)
