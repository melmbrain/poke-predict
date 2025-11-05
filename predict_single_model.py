"""
Quick script to train and use a single model for predictions
"""
import pandas as pd
from data_preprocessing import PokemonDataPreprocessor
from models import LightGBMModel, XGBoostModel, MovingAverageModel


def train_and_predict(model_name='xgboost'):
    """Train a single model and make predictions"""

    # Load data
    file_paths = [
        "/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-10 (1).xlsx",
        "/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-11.xlsx"
    ]

    print("Loading and preprocessing data...")
    preprocessor = PokemonDataPreprocessor(file_paths)
    train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline()

    # Choose model
    if model_name.lower() == 'lightgbm':
        model = LightGBMModel()
    elif model_name.lower() == 'xgboost':
        model = XGBoostModel()
    elif model_name.lower() == 'ma':
        model = MovingAverageModel(window=3)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"\nTraining {model.name}...")
    model.train(train_df, feature_cols)

    # Make predictions
    print("Making predictions...")
    predictions = model.predict(test_df, feature_cols)

    # Evaluate
    y_true = test_df['target'].values
    metrics = model.evaluate(y_true, predictions)

    print(f"\nResults:")
    print(f"  MAE:  {metrics['MAE']:,.2f} yen")
    print(f"  RMSE: {metrics['RMSE']:,.2f} yen")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")
    print(f"  R²:   {metrics['R2']:.4f}")

    # Save predictions
    output_df = test_df[['日付', 'カードID', 'カード名', 'カードラッシュ買取', 'target']].copy()
    output_df['predicted_price'] = predictions
    output_df['error'] = output_df['predicted_price'] - output_df['target']
    output_df.to_csv(f'predictions_{model_name}.csv', index=False)

    print(f"\nPredictions saved to predictions_{model_name}.csv")

    # Show sample predictions
    print("\nSample predictions:")
    print(output_df[['日付', 'カード名', 'target', 'predicted_price', 'error']].head(10).to_string(index=False))

    return model, predictions, metrics


if __name__ == "__main__":
    import sys

    # Get model name from command line, default to xgboost
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'xgboost'

    print(f"Model: {model_name.upper()}")
    print("="*80)

    model, predictions, metrics = train_and_predict(model_name)

    print("\n" + "="*80)
    print("DONE!")
    print("="*80)
