#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predict price by exact Card ID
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

# Load model
import glob
model_files = sorted(glob.glob('pokemon_price_model_*.pkl'))
latest_model = model_files[-1]
latest_metadata = latest_model.replace('pokemon_price_model_', 'model_metadata_')

model = joblib.load(latest_model)
metadata = joblib.load(latest_metadata)

# Load data
all_data = pd.read_csv('all_data_complete.csv', low_memory=False)
all_data['日付'] = pd.to_datetime(all_data['日付'])

# Get card by ID
card_id = 'BW-P P 167/BW-P'
card_data = all_data[all_data['カードID'] == card_id].copy()
card_data = card_data.sort_values('日付')

if len(card_data) == 0:
    print(f"Card ID {card_id} not found")
    sys.exit(1)

card_name = card_data.iloc[0]['カード名']
print(f"Card ID: {card_id}")
print(f"Card Name: {card_name}")
print(f"Data points: {len(card_data)}")
print()

# Preprocess
from data_preprocessing import PokemonDataPreprocessor
preprocessor = PokemonDataPreprocessor()
preprocessor.df = card_data.copy()
preprocessor.clean_data()
preprocessor.engineer_features()

if len(preprocessor.df) == 0:
    print("No valid data after preprocessing")
    sys.exit(1)

latest_features = preprocessor.df.iloc[-1:].copy()
feature_names = metadata['feature_names']

# Create feature matrix
X_pred = pd.DataFrame(0, index=latest_features.index, columns=feature_names)
for col in feature_names:
    if col in latest_features.columns:
        X_pred[col] = latest_features[col].values
    else:
        X_pred[col] = 0
X_pred = X_pred.fillna(0).replace([np.inf, -np.inf], 0)

# Predict
current_price = card_data.iloc[-1]['カードラッシュ買取']
current_date = card_data.iloc[-1]['日付']
predicted_price = model.predict(X_pred)[0]
change = predicted_price - current_price
change_pct = (change / current_price * 100) if current_price > 0 else 0

print("="*80)
print("PREDICTION RESULT")
print("="*80)
print()
print(f"Current Date: {pd.to_datetime(current_date).strftime('%Y-%m-%d')}")
print(f"Current Price (11/04):  ¥{current_price:>10,.0f}")
print(f"Predicted Price (11/05): ¥{predicted_price:>10,.0f}")
print()
if change >= 0:
    print(f"Expected Change:        +¥{change:>9,.0f}  (+{change_pct:>5.1f}%)")
else:
    print(f"Expected Change:        -¥{abs(change):>9,.0f}  ({change_pct:>5.1f}%)")
print()

# Price history
print("="*80)
print("RECENT PRICE HISTORY (Last 10 days)")
print("="*80)
print()
recent = card_data.tail(10)
print(f"{'Date':12s}  {'Buy Price':>12s}")
print("-"*80)
for _, row in recent.iterrows():
    date_str = pd.to_datetime(row['日付']).strftime('%Y-%m-%d')
    price = row['カードラッシュ買取']
    print(f"{date_str:12s}  ¥{price:>10,.0f}")

predicted_date = pd.to_datetime(current_date) + timedelta(days=1)
print(f"{predicted_date.strftime('%Y-%m-%d'):12s}  ¥{predicted_price:>10,.0f}  [PREDICTED]")
print()
print("="*80)
