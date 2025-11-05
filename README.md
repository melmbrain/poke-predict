# Pokemon Card Price Prediction

A comprehensive machine learning framework for predicting Pokemon card prices using historical data.

## Overview

This project implements and compares multiple models for predicting Pokemon card prices:
- **Baseline Models**: Persistence, Moving Average, Exponential Moving Average
- **Machine Learning**: LightGBM, XGBoost
- **Deep Learning**: LSTM (Long Short-Term Memory networks)
- **Ensemble**: Weighted combination of models

## Data

- **Time period**: 15 days (Oct 20 - Nov 3, 2025)
- **Records**: 123,114+ price observations
- **Unique cards**: 14,336+
- **Features**: Card buy/sell prices, stock levels, market trends

## Features

The pipeline automatically creates 40+ features including:
- Lag features (1, 2, 3, 7 days)
- Rolling statistics (moving averages, volatility)
- Price momentum and trends
- Market-level aggregates
- Card-specific statistics
- Time-based features

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run Complete Comparison

```bash
python compare_models.py
```

This will:
- Load and preprocess data
- Train all models
- Generate comparison metrics
- Create visualizations
- Save a detailed report

### 2. Use Individual Components

```python
from data_preprocessing import PokemonDataPreprocessor
from models import LightGBMModel

# Preprocess data
file_paths = [
    "pokemon_card_prices_2025-10 (1).xlsx",
    "pokemon_card_prices_2025-11.xlsx"
]

preprocessor = PokemonDataPreprocessor(file_paths)
train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline()

# Train a model
model = LightGBMModel()
model.train(train_df, feature_cols)

# Make predictions
predictions = model.predict(test_df, feature_cols)
```

## Project Structure

```
pokepoke/
├── data_preprocessing.py    # Data loading and feature engineering
├── models.py                 # All model implementations
├── compare_models.py         # Model comparison framework
├── requirements.txt          # Python dependencies
└── README.md                # This file

# Generated outputs:
├── train_data.csv           # Processed training data
├── val_data.csv             # Validation data
├── test_data.csv            # Test data
├── model_comparison.png     # Performance charts
├── predictions_sample.png   # Sample predictions visualization
├── feature_importance_*.png # Feature importance plots
└── model_comparison_report.txt  # Detailed results
```

## Models

### Baseline Models
- **Persistence**: Tomorrow's price = today's price
- **Moving Average**: Average of last N days
- **Exponential Moving Average**: Weighted average favoring recent prices

### Machine Learning
- **LightGBM**: Fast gradient boosting, handles missing data well
- **XGBoost**: Powerful gradient boosting with regularization

### Deep Learning
- **LSTM**: Recurrent neural network for sequential patterns
  - 2-layer LSTM with dropout
  - Attention to recent price movements
  - Early stopping to prevent overfitting

## Evaluation Metrics

- **MAE** (Mean Absolute Error): Average prediction error in yen
- **RMSE**: Root Mean Squared Error (penalizes large errors)
- **MAPE**: Mean Absolute Percentage Error (%)
- **R²**: Coefficient of determination
- **Directional Accuracy**: % of correct up/down predictions

## Validation Strategy

Uses time-based split (NOT random):
- **Train**: Oct 20-29 (10 days)
- **Validation**: Oct 30-31 (2 days)
- **Test**: Nov 1-3 (3 days)

This prevents data leakage and tests real-world prediction ability.

## Customization

### Adjust Train/Val/Test Split

```python
preprocessor.run_pipeline(
    train_end_date='2025-10-28',
    val_end_date='2025-10-30'
)
```

### Modify Model Parameters

```python
# LightGBM with custom parameters
model = LightGBMModel(params={
    'num_leaves': 50,
    'learning_rate': 0.1,
    'n_estimators': 1000
})

# LSTM with longer sequences
lstm = LSTMModel(
    sequence_length=10,
    epochs=100,
    batch_size=32
)
```

### Create Custom Ensemble

```python
from models import EnsembleModel

ensemble = EnsembleModel(
    models=[lgb_model, xgb_model, lstm_model],
    weights=[0.4, 0.4, 0.2]
)
```

## Tips for Best Results

1. **More data is better**: The models will improve with 30+ days of data
2. **Feature engineering**: Add domain-specific features (card rarity, set releases, etc.)
3. **Hyperparameter tuning**: Use grid search or Bayesian optimization
4. **Regular retraining**: Retrain daily as new data becomes available
5. **Monitor drift**: Track if model performance degrades over time

## Next Steps

- [ ] Collect more historical data (aim for 30-60 days)
- [ ] Add external features (Pokemon popularity, tournament results)
- [ ] Implement Prophet for seasonal patterns
- [ ] Try Transformer models (Temporal Fusion Transformer)
- [ ] Build production API for real-time predictions
- [ ] Add confidence intervals to predictions

## License

MIT
