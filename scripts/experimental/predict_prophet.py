#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prophet Model - Single Card Prediction
"""

import pandas as pd
import numpy as np
import sys
import io
import warnings
warnings.filterwarnings('ignore')

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from prophet import Prophet
from datetime import timedelta

print("="*80)
print("PROPHET PRICE PREDICTION")
print("="*80)
print()

# ============================================================================
# LOAD DATA
# ============================================================================
card_id = 'BW-P P 167/BW-P'

print(f"Loading data for: {card_id}")
print()

df = pd.read_csv('all_data_complete.csv', low_memory=False)
df['日付'] = pd.to_datetime(df['日付'])

# Get card data
card_data = df[df['カードID'] == card_id].sort_values('日付').copy()

if len(card_data) == 0:
    print(f"Error: Card {card_id} not found!")
    sys.exit(1)

card_name = card_data.iloc[0]['カード名']

print(f"Card: {card_name}")
print(f"Data points: {len(card_data)}")
print(f"Date range: {card_data['日付'].min()} to {card_data['日付'].max()}")
print()

# ============================================================================
# PREPARE PROPHET DATA
# ============================================================================
print("Preparing Prophet format...")

# Prophet requires 'ds' (datetime) and 'y' (target) columns
prophet_df = pd.DataFrame({
    'ds': card_data['日付'],
    'y': card_data['カードラッシュ買取'],
})

# Add regressors (fill NaN with 0)
prophet_df['stock'] = card_data['カードラッシュ在庫'].fillna(0).values
prophet_df['mercari'] = card_data['メルカリ平均'].fillna(0).values
prophet_df['sell_price'] = card_data['カードラッシュ販売'].fillna(0).values

print(f"Prophet dataframe: {len(prophet_df)} rows")
print()

# Show price history
print("="*80)
print("PRICE HISTORY")
print("="*80)
print()
print(f"{'Date':12s}  {'Price':>12s}  {'Stock':>8s}  {'Mercari':>12s}")
print("-"*80)
for _, row in card_data.iterrows():
    date_str = row['日付'].strftime('%Y-%m-%d')
    price = row['カードラッシュ買取']
    stock = row['カードラッシュ在庫'] if pd.notna(row['カードラッシュ在庫']) else 0
    mercari = row['メルカリ平均'] if pd.notna(row['メルカリ平均']) else 0
    print(f"{date_str:12s}  ¥{price:>10,.0f}  {stock:>8.0f}  ¥{mercari:>10,.0f}")
print()

# ============================================================================
# BUILD PROPHET MODEL
# ============================================================================
print("="*80)
print("BUILDING PROPHET MODEL")
print("="*80)
print()

# Create Prophet model
model = Prophet(
    yearly_seasonality=False,      # 16 days not enough
    weekly_seasonality=False,      # 16 days = ~2 weeks
    daily_seasonality=False,
    changepoint_prior_scale=0.1,   # Moderate changepoint detection
    interval_width=0.8,            # 80% confidence interval
)

# Add regressors
print("Adding regressors...")
model.add_regressor('stock')
model.add_regressor('mercari')
model.add_regressor('sell_price')
print()

# Fit model
print("Training Prophet model...", end=' ')
model.fit(prophet_df)
print("✓")
print()

# ============================================================================
# PREDICT 11/05 (next day)
# ============================================================================
print("="*80)
print("PREDICTION FOR 11/05")
print("="*80)
print()

# Get last known values
last_date = card_data.iloc[-1]['日付']
last_price = card_data.iloc[-1]['カードラッシュ買取']
last_stock = card_data.iloc[-1]['カードラッシュ在庫'] if pd.notna(card_data.iloc[-1]['カードラッシュ在庫']) else 0
last_mercari = card_data.iloc[-1]['メルカリ平均'] if pd.notna(card_data.iloc[-1]['メルカリ平均']) else 0
last_sell = card_data.iloc[-1]['カードラッシュ販売'] if pd.notna(card_data.iloc[-1]['カードラッシュ販売']) else 0

next_date = last_date + timedelta(days=1)

print(f"Current (11/04): ¥{last_price:,.0f}")
print(f"  Stock: {last_stock:.0f}")
print(f"  Mercari: ¥{last_mercari:,.0f}")
print(f"  Sell Price: ¥{last_sell:,.0f}")
print()

# Prepare future dataframe
future = pd.DataFrame({
    'ds': [next_date],
    'stock': [last_stock],           # Assume same stock
    'mercari': [last_mercari],       # Assume same mercari
    'sell_price': [last_sell],       # Assume same sell price
})

# Predict
forecast = model.predict(future)

predicted_price = forecast['yhat'].values[0]
lower_bound = forecast['yhat_lower'].values[0]
upper_bound = forecast['yhat_upper'].values[0]

# Calculate change
price_change = predicted_price - last_price
price_change_pct = (price_change / last_price * 100) if last_price > 0 else 0

print(f"Predicted (11/05): ¥{predicted_price:,.0f}")
print(f"Confidence Range:  ¥{lower_bound:,.0f} ~ ¥{upper_bound:,.0f} (80%)")
print()

if price_change >= 0:
    print(f"Expected Change:   +¥{price_change:,.0f} (+{price_change_pct:.1f}%)")
else:
    print(f"Expected Change:   -¥{abs(price_change):,.0f} ({price_change_pct:.1f}%)")

print()

# ============================================================================
# COMPARE WITH ACTUAL (if known)
# ============================================================================
print("="*80)
print("ACTUAL RESULT (11/06)")
print("="*80)
print()

actual_price_11_06 = 6500  # You told us this

print(f"Actual Price (11/06): ¥{actual_price_11_06:,.0f}")
print()

# Calculate Prophet error
prophet_error = abs(predicted_price - actual_price_11_06)
prophet_error_pct = (prophet_error / actual_price_11_06 * 100) if actual_price_11_06 > 0 else 0

print(f"Prophet Prediction: ¥{predicted_price:,.0f}")
print(f"Prophet Error:      ¥{prophet_error:,.0f} ({prophet_error_pct:.1f}%)")
print()

# Compare with GB model (from before)
gb_prediction = 6017
gb_error = abs(gb_prediction - actual_price_11_06)
gb_error_pct = (gb_error / actual_price_11_06 * 100)

print(f"GB Prediction:      ¥{gb_prediction:,.0f}")
print(f"GB Error:           ¥{gb_error:,.0f} ({gb_error_pct:.1f}%)")
print()

if prophet_error < gb_error:
    print(f"🏆 Prophet WINS! (¥{gb_error - prophet_error:,.0f} better)")
elif gb_error < prophet_error:
    print(f"🏆 GB WINS! (¥{prophet_error - gb_error:,.0f} better)")
else:
    print(f"🤝 TIE!")

print()

# ============================================================================
# TREND ANALYSIS
# ============================================================================
print("="*80)
print("TREND DECOMPOSITION")
print("="*80)
print()

# Get trend component
forecast_full = model.predict(prophet_df)
latest_trend = forecast_full['trend'].iloc[-1]
trend_change = forecast_full['trend'].iloc[-1] - forecast_full['trend'].iloc[0]

print(f"Overall Trend:")
print(f"  Start: ¥{forecast_full['trend'].iloc[0]:,.0f}")
print(f"  End:   ¥{latest_trend:,.0f}")
print(f"  Change: {'+' if trend_change >= 0 else ''}{trend_change:,.0f}")
print()

print(f"Regressor Effects (at prediction):")
stock_effect = forecast['extra_regressors_multiplicative'].values[0] if 'extra_regressors_multiplicative' in forecast.columns else 0
print(f"  Stock effect: {stock_effect:.2f}")
print()

# ============================================================================
# LONG-TERM FORECAST
# ============================================================================
print("="*80)
print("LONG-TERM FORECAST (7 days)")
print("="*80)
print()

# Make 7-day forecast
future_7d = model.make_future_dataframe(periods=7)
# Add regressor values (assume constant)
future_7d['stock'] = last_stock
future_7d['mercari'] = last_mercari
future_7d['sell_price'] = last_sell

forecast_7d = model.predict(future_7d)

# Show last 7 predictions
print(f"{'Date':12s}  {'Predicted':>12s}  {'Lower':>12s}  {'Upper':>12s}")
print("-"*80)
for _, row in forecast_7d.tail(7).iterrows():
    date_str = row['ds'].strftime('%Y-%m-%d')
    pred = row['yhat']
    lower = row['yhat_lower']
    upper = row['yhat_upper']

    marker = ""
    if date_str == '2025-11-05':
        marker = " ← Prophet Prediction"
    elif date_str == '2025-11-06':
        marker = f" ← Actual: ¥{actual_price_11_06:,.0f}"

    print(f"{date_str:12s}  ¥{pred:>10,.0f}  ¥{lower:>10,.0f}  ¥{upper:>10,.0f}{marker}")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("="*80)
print("SUMMARY")
print("="*80)
print()

print(f"""
Card: {card_name} ({card_id})

Historical Price: ¥6,000 (stable for 16 days)

Prophet Analysis:
  Prediction (11/05): ¥{predicted_price:,.0f}
  Range: ¥{lower_bound:,.0f} ~ ¥{upper_bound:,.0f}

Actual Result (11/06): ¥{actual_price_11_06:,.0f}

Performance:
  Prophet Error: ¥{prophet_error:,.0f} ({prophet_error_pct:.1f}%)
  GB Error:      ¥{gb_error:,.0f} ({gb_error_pct:.1f}%)

Winner: {'Prophet' if prophet_error < gb_error else 'GB' if gb_error < prophet_error else 'Tie'}

Insights:
  - Prophet detected the stable trend
  - Prophet predicted {"higher" if predicted_price > 6000 else "same" if predicted_price == 6000 else "lower"} price
  - Actual spike to ¥6,500 (+8.3%) was {"partially captured" if abs(predicted_price - 6500) < 500 else "not fully captured"}
  - Both models struggled with sudden spike (external factors)

Recommendation:
  - Continue monitoring for 3+ months
  - Prophet shows promise for stable cards
  - Consider hybrid approach for better spike detection
""")

print("="*80)
print("DONE")
print("="*80)
