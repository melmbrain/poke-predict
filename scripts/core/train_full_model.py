#!/usr/bin/env python3
"""
Train Pokemon Card Price Prediction Model with ALL 235 Features
Complete training pipeline with model evaluation and saving
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
import sys
import io
warnings.filterwarnings('ignore')

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("="*80)
print("POKEMON CARD PRICE PREDICTION - FULL MODEL TRAINING")
print("="*80)
print(f"Training started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n" + "="*80)
print("STEP 1: LOADING DATA")
print("="*80)

try:
    train_df = pd.read_csv('train_data_enhanced.csv')
    val_df = pd.read_csv('val_data_enhanced.csv')
    test_df = pd.read_csv('test_data_enhanced.csv')

    print(f"✅ Loaded preprocessed data:")
    print(f"   Training:   {len(train_df):>6,} records")
    print(f"   Validation: {len(val_df):>6,} records")
    print(f"   Test:       {len(test_df):>6,} records")
    print(f"   Total:      {len(train_df) + len(val_df) + len(test_df):>6,} records")

except FileNotFoundError:
    print("⚠️  Preprocessed data not found. Running preprocessing...")
    import subprocess
    result = subprocess.run(['python3', 'data_preprocessing.py'],
                          capture_output=True, text=True)

    if result.returncode == 0:
        print("✅ Preprocessing complete!")
        train_df = pd.read_csv('train_data_enhanced.csv')
        val_df = pd.read_csv('val_data_enhanced.csv')
        test_df = pd.read_csv('test_data_enhanced.csv')
    else:
        print("❌ Preprocessing failed!")
        print(result.stderr)
        exit(1)

# ============================================================================
# 2. PREPARE FEATURES
# ============================================================================
print("\n" + "="*80)
print("STEP 2: PREPARING FEATURES")
print("="*80)

# Feature exclusion list
exclude_cols = ['日付', 'カードID', 'カード名', 'カテゴリ', '備考', 'target',
                'first_appearance', 'カードラッシュ買取', 'カードラッシュ販売',
                'カードラッシュ在庫', 'メルカリ平均', 'メルカリ販売数',
                'parsed_card_type', 'parsed_rarity', 'parsed_card_category',
                'parsed_pokemon_name', 'parsed_card_era', 'era_rarity_combo',
                'trainer_character', 'promo_type', 'art_variant',
                'foil_finish', 'evolution_stage', 'language_region',
                'card_type_detailed', 'stock_tier', 'card_avg_price',
                'is_out_of_stock',
                # Pack classification string columns
                'pack_code', 'rarity_code', 'pack_name', 'pack_name_en',
                'pack_release', 'rarity_name', 'pack_era', 'pack_top_rarity',
                'pack_era_detail', 'pack_release_date', 'pack_age_tier',
                # OLD LEAKY FEATURES - REMOVED
                'avg_price_lifetime', 'std_price_lifetime',
                'min_price_lifetime', 'max_price_lifetime']

feature_cols = [col for col in train_df.columns if col not in exclude_cols]

print(f"✅ Total features available: {len(feature_cols)}")

# Prepare train data
X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
y_train = train_df['target'].fillna(0)

# Prepare validation data
X_val = val_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
y_val = val_df['target'].fillna(0)

# Prepare test data
X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
y_test = test_df['target'].fillna(0)

print(f"✅ Feature matrix shapes:")
print(f"   X_train: {X_train.shape}")
print(f"   X_val:   {X_val.shape}")
print(f"   X_test:  {X_test.shape}")

# Show feature categories
print(f"\n📊 Feature breakdown by category:")

feature_categories = {
    'Era-Rarity': [col for col in feature_cols if 'era' in col.lower() or 'rarity' in col.lower()],
    'Female Trainers': [col for col in feature_cols if 'trainer' in col.lower() or 'female' in col.lower()],
    'Promo Types': [col for col in feature_cols if 'promo' in col.lower()],
    'Art Variants': [col for col in feature_cols if 'art' in col.lower()],
    'Stock Features': [col for col in feature_cols if 'stock' in col.lower()],
    'Time Series': [col for col in feature_cols if any(x in col.lower() for x in ['lag', 'ma', 'ema', 'trend', 'momentum'])],
    'Price Features': [col for col in feature_cols if 'price' in col.lower()],
    'Card Types': [col for col in feature_cols if 'type' in col.lower() or 'cardtype' in col.lower()],
    'Foil/Special': [col for col in feature_cols if 'foil' in col.lower() or 'error' in col.lower()],
    'Interaction': [col for col in feature_cols if '_x_' in col.lower()],
}

for category, cols in feature_categories.items():
    if cols:
        print(f"   {category:20s}: {len(cols):3d} features")

other_features = len(feature_cols) - sum(len(cols) for cols in feature_categories.values())
print(f"   {'Other':20s}: {other_features:3d} features")

# ============================================================================
# 3. TRAIN MODELS
# ============================================================================
print("\n" + "="*80)
print("STEP 3: TRAINING MODELS")
print("="*80)

models = {}

# ---------------------------------------------------------------------------
# Model 1: Random Forest
# ---------------------------------------------------------------------------
print("\n🌲 Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=25,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1,
    verbose=0
)

rf_model.fit(X_train, y_train)
models['Random Forest'] = rf_model
print("✅ Random Forest trained!")

# ---------------------------------------------------------------------------
# Model 2: Gradient Boosting
# ---------------------------------------------------------------------------
print("\n🚀 Training Gradient Boosting...")
gb_model = GradientBoostingRegressor(
    n_estimators=200,
    max_depth=7,
    learning_rate=0.1,
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42,
    verbose=0
)

gb_model.fit(X_train, y_train)
models['Gradient Boosting'] = gb_model
print("✅ Gradient Boosting trained!")

# ============================================================================
# 4. EVALUATE MODELS
# ============================================================================
print("\n" + "="*80)
print("STEP 4: MODEL EVALUATION")
print("="*80)

results = []

for model_name, model in models.items():
    print(f"\n📊 Evaluating {model_name}...")

    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # Metrics
    result = {
        'Model': model_name,
        'Train R²': r2_score(y_train, train_pred),
        'Train MAE': mean_absolute_error(y_train, train_pred),
        'Train RMSE': np.sqrt(mean_squared_error(y_train, train_pred)),
        'Val R²': r2_score(y_val, val_pred),
        'Val MAE': mean_absolute_error(y_val, val_pred),
        'Val RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
    }

    # Only compute test metrics if test set exists
    if len(X_test) > 0:
        test_pred = model.predict(X_test)
        result['Test R²'] = r2_score(y_test, test_pred)
        result['Test MAE'] = mean_absolute_error(y_test, test_pred)
        result['Test RMSE'] = np.sqrt(mean_squared_error(y_test, test_pred))
    else:
        result['Test R²'] = None
        result['Test MAE'] = None
        result['Test RMSE'] = None

    results.append(result)

    print(f"  Training   - R²: {result['Train R²']:.4f}  MAE: ¥{result['Train MAE']:>8,.0f}  RMSE: ¥{result['Train RMSE']:>8,.0f}")
    print(f"  Validation - R²: {result['Val R²']:.4f}  MAE: ¥{result['Val MAE']:>8,.0f}  RMSE: ¥{result['Val RMSE']:>8,.0f}")

    if len(X_test) > 0:
        print(f"  Test       - R²: {result['Test R²']:.4f}  MAE: ¥{result['Test MAE']:>8,.0f}  RMSE: ¥{result['Test RMSE']:>8,.0f}")
    else:
        print(f"  Test       - No test data available")

# Results table
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Select best model
best_model_name = results_df.loc[results_df['Val MAE'].idxmin(), 'Model']
best_model = models[best_model_name]

print(f"\n🏆 Best model: {best_model_name} (lowest validation MAE)")

# ============================================================================
# 5. FEATURE IMPORTANCE
# ============================================================================
print("\n" + "="*80)
print("STEP 5: FEATURE IMPORTANCE ANALYSIS")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔝 TOP 30 MOST IMPORTANT FEATURES:")
print("-"*80)
for i, row in feature_importance.head(30).iterrows():
    bar_length = int(row['importance'] * 100)
    bar = '█' * bar_length + '░' * (20 - bar_length)
    print(f"{row['feature']:45s} {bar} {row['importance']:.4f}")

# Save feature importance
feature_importance.to_csv('feature_importance.csv', index=False)
print(f"\n✅ Feature importance saved to: feature_importance.csv")

# ============================================================================
# 6. PREDICTION EXAMPLES
# ============================================================================
print("\n" + "="*80)
print("STEP 6: SAMPLE PREDICTIONS")
print("="*80)

# Get 20 random test samples
sample_indices = np.random.choice(len(test_df), min(20, len(test_df)), replace=False)
samples = test_df.iloc[sample_indices]

print("\n📋 Sample predictions on test set:")
print("-"*80)

for idx, row in samples.iterrows():
    X_sample = X_test.loc[idx:idx]
    actual = y_test.loc[idx]
    predicted = best_model.predict(X_sample)[0]

    error = abs(predicted - actual)
    error_pct = (error / actual * 100) if actual > 0 else 0

    card_name = test_df.loc[idx, 'カード名'] if 'カード名' in test_df.columns else 'Unknown'
    card_name = card_name[:50] if isinstance(card_name, str) else 'Unknown'

    status = '✅' if error_pct < 10 else '⚠️' if error_pct < 30 else '❌'

    print(f"{status} {card_name:50s}")
    print(f"   Actual: ¥{actual:>8,.0f}  |  Predicted: ¥{predicted:>8,.0f}  |  Error: {error_pct:>5.1f}%")

# ============================================================================
# 7. ERROR ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("STEP 7: ERROR ANALYSIS")
print("="*80)

if len(X_test) > 0:
    test_pred = best_model.predict(X_test)
    errors = np.abs(test_pred - y_test)
    error_pcts = (errors / (y_test + 1)) * 100

    print(f"\n📊 Error distribution:")
    print(f"   Mean Absolute Error: ¥{errors.mean():>8,.0f}")
    print(f"   Median Error:        ¥{np.median(errors):>8,.0f}")
    print(f"   90th Percentile:     ¥{np.percentile(errors, 90):>8,.0f}")
    print(f"   95th Percentile:     ¥{np.percentile(errors, 95):>8,.0f}")
    print(f"   Max Error:           ¥{errors.max():>8,.0f}")

    print(f"\n📊 Error percentage distribution:")
    print(f"   <5% error:   {(error_pcts < 5).sum():>6,} cards ({(error_pcts < 5).mean() * 100:>5.1f}%)")
    print(f"   <10% error:  {(error_pcts < 10).sum():>6,} cards ({(error_pcts < 10).mean() * 100:>5.1f}%)")
    print(f"   <20% error:  {(error_pcts < 20).sum():>6,} cards ({(error_pcts < 20).mean() * 100:>5.1f}%)")
    print(f"   <30% error:  {(error_pcts < 30).sum():>6,} cards ({(error_pcts < 30).mean() * 100:>5.1f}%)")
    print(f"   >30% error:  {(error_pcts >= 30).sum():>6,} cards ({(error_pcts >= 30).mean() * 100:>5.1f}%)")

    # Find worst predictions
    worst_idx = errors.argsort()[-10:]
    print(f"\n❌ Top 10 worst predictions:")
    print("-"*80)

    for i, idx in enumerate(worst_idx[::-1], 1):
        actual = y_test.iloc[idx]
        predicted = test_pred[idx]
        card_name = test_df.iloc[idx]['カード名'] if 'カード名' in test_df.columns else 'Unknown'
        card_name = card_name[:50] if isinstance(card_name, str) else 'Unknown'

        error = abs(predicted - actual)
        error_pct = (error / actual * 100) if actual > 0 else 0

        print(f"{i:2d}. {card_name:50s}")
        print(f"    Actual: ¥{actual:>8,.0f}  |  Predicted: ¥{predicted:>8,.0f}  |  Error: ¥{error:>8,.0f} ({error_pct:>6.1f}%)")
else:
    print("\n⚠️  No test data available - skipping error analysis")

# ============================================================================
# 8. SAVE MODEL
# ============================================================================
print("\n" + "="*80)
print("STEP 8: SAVING MODEL")
print("="*80)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# Save best model
model_filename = f'pokemon_price_model_{timestamp}.pkl'
joblib.dump(best_model, model_filename)
print(f"✅ Model saved: {model_filename}")

# Save model metadata
metadata = {
    'model_type': best_model_name,
    'n_features': len(feature_cols),
    'feature_names': feature_cols,
    'training_date': datetime.now().isoformat(),
    'train_size': len(train_df),
    'val_size': len(val_df),
    'test_size': len(test_df),
    'metrics': results_df.to_dict('records'),
    'best_model_metrics': {
        'Val R²': results_df[results_df['Model'] == best_model_name]['Val R²'].values[0],
        'Val MAE': results_df[results_df['Model'] == best_model_name]['Val MAE'].values[0],
        'Val RMSE': results_df[results_df['Model'] == best_model_name]['Val RMSE'].values[0],
        'Test R²': results_df[results_df['Model'] == best_model_name]['Test R²'].values[0],
        'Test MAE': results_df[results_df['Model'] == best_model_name]['Test MAE'].values[0],
        'Test RMSE': results_df[results_df['Model'] == best_model_name]['Test RMSE'].values[0],
    }
}

metadata_filename = f'model_metadata_{timestamp}.pkl'
joblib.dump(metadata, metadata_filename)
print(f"✅ Metadata saved: {metadata_filename}")

# Save feature list
with open('model_features.txt', 'w', encoding='utf-8') as f:
    f.write("Feature list for Pokemon Price Prediction Model\n")
    f.write(f"Total features: {len(feature_cols)}\n")
    f.write("="*80 + "\n\n")
    for i, feat in enumerate(feature_cols, 1):
        f.write(f"{i:3d}. {feat}\n")
print(f"✅ Feature list saved: model_features.txt")

# ============================================================================
# 9. SUMMARY
# ============================================================================
print("\n" + "="*80)
print("TRAINING COMPLETE - SUMMARY")
print("="*80)

summary = f"""
🎉 Model training completed successfully!

📊 Dataset:
   Training:   {len(train_df):,} records
   Validation: {len(val_df):,} records
   Test:       {len(test_df):,} records

🔧 Features:
   Total features used: {len(feature_cols)}

🏆 Best Model: {best_model_name}
"""

# Add test metrics if available
if metadata['best_model_metrics']['Test R²'] is not None:
    summary += f"""   Test R²:   {metadata['best_model_metrics']['Test R²']:.4f}
   Test MAE:  ¥{metadata['best_model_metrics']['Test MAE']:,.0f}
   Test RMSE: ¥{metadata['best_model_metrics']['Test RMSE']:,.0f}
"""
else:
    summary += f"""   Val R²:    {metadata['best_model_metrics']['Val R²']:.4f}
   Val MAE:   ¥{metadata['best_model_metrics']['Val MAE']:,.0f}
   Val RMSE:  ¥{metadata['best_model_metrics']['Val RMSE']:,.0f}
   (No test data available)
"""

summary += f"""
💾 Files saved:
   - {model_filename}
   - {metadata_filename}
   - feature_importance.csv
   - model_features.txt
"""

# Add prediction accuracy if error_pcts exists
if len(X_test) > 0:
    summary += f"""
📈 Prediction Accuracy:
   <10% error:  {(error_pcts < 10).mean() * 100:.1f}% of cards
   <20% error:  {(error_pcts < 20).mean() * 100:.1f}% of cards
"""

summary += f"""
⏰ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

print(summary)

print("="*80)
print("✅ ALL DONE! Model ready for predictions.")
print("="*80)
