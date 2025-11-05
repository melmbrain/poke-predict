"""
Compare Alternative Asset Pricing Models
Specialized models for collectibles based on academic research
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import PokemonDataPreprocessor
from models import MovingAverageModel, XGBoostModel
from alternative_asset_models import (
    HedonicRegressionModel,
    GARCHVolatilityModel,
    GradientBoostingQuantileModel,
    HybridAlternativeAssetModel
)
from compare_models import ModelComparison


def main():
    """Compare alternative asset pricing models"""
    print("="*80)
    print("POKEMON CARD PRICE PREDICTION")
    print("ALTERNATIVE ASSET PRICING MODELS COMPARISON")
    print("="*80)
    print("\nBased on research for collectibles, art, wine, and alternative investments:")
    print("  - Hedonic Regression (characteristic-based pricing)")
    print("  - GARCH Volatility Models (time-varying uncertainty)")
    print("  - Quantile Regression (heterogeneous pricing)")
    print("  - Hybrid Models (combining best practices)")
    print("="*80)

    # 1. Load and preprocess data
    file_paths = [
        "/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-10 (1).xlsx",
        "/mnt/c/Users/401-24/Desktop/pokepoke/pokemon_card_prices_2025-11.xlsx"
    ]

    preprocessor = PokemonDataPreprocessor(file_paths)
    train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline(
        train_end_date='2025-10-29',
        val_end_date='2025-10-31'
    )

    # 2. Initialize comparison framework
    comparison = ModelComparison(train_df, val_df, test_df, feature_cols)

    # 3. Add baseline for comparison
    print("\n" + "="*80)
    print("BASELINE MODELS")
    print("="*80)
    comparison.add_model(MovingAverageModel(window=3), dataset='validation')
    comparison.add_model(XGBoostModel(), dataset='validation')

    # 4. Add alternative asset models
    print("\n" + "="*80)
    print("ALTERNATIVE ASSET PRICING MODELS")
    print("="*80)

    print("\n[1/4] Hedonic Regression Model")
    print("-" * 80)
    print("Based on: Art pricing, wine valuation, collectibles research")
    print("Method: Decomposes cards into characteristics (rarity, scarcity, quality)")
    try:
        hedonic_model = HedonicRegressionModel(use_quantile=False)
        comparison.add_model(hedonic_model, dataset='validation')
    except Exception as e:
        print(f"Error: {e}")

    print("\n[2/4] Quantile Regression Model")
    print("-" * 80)
    print("Based on: Heterogeneous pricing in collectibles markets")
    print("Method: Models different price quantiles (handles outliers better)")
    try:
        quantile_model = GradientBoostingQuantileModel(quantiles=[0.1, 0.5, 0.9])
        comparison.add_model(quantile_model, dataset='validation')
    except Exception as e:
        print(f"Error: {e}")

    print("\n[3/4] GARCH Volatility Model")
    print("-" * 80)
    print("Based on: Financial asset pricing with time-varying volatility")
    print("Method: Models volatility clustering in card prices")
    try:
        garch_model = GARCHVolatilityModel()
        comparison.add_model(garch_model, dataset='validation')
    except Exception as e:
        print(f"Error: {e}")

    print("\n[4/4] Hybrid Alternative Asset Model")
    print("-" * 80)
    print("Based on: Combining best practices from multiple research areas")
    print("Method: Hedonic features + time series + volatility")
    try:
        hybrid_model = HybridAlternativeAssetModel()
        comparison.add_model(hybrid_model, dataset='validation')
    except Exception as e:
        print(f"Error: {e}")

    # 5. Generate comparison
    print("\n" + "="*80)
    print("FINAL RESULTS - ALTERNATIVE ASSET MODELS")
    print("="*80)

    comparison_df = comparison.compare_all()
    print("\n" + comparison_df.to_string(index=False))

    # Highlight best model
    best_model = comparison_df.iloc[0]
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    print(f"Model: {best_model['Model']}")
    print(f"  MAE:  {best_model['MAE']:,.2f} yen")
    print(f"  RMSE: {best_model['RMSE']:,.2f} yen")
    print(f"  MAPE: {best_model['MAPE']:.2f}%")
    print(f"  R²:   {best_model['R2']:.4f}")

    # 6. Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)

    try:
        comparison.plot_results('alternative_model_comparison.png')

        # Plot predictions for sample cards
        model_names = list(comparison.results.keys())
        comparison.plot_predictions_sample(
            model_names[:4],
            n_cards=3,
            save_path='alternative_predictions_sample.png'
        )

        # Feature importance for hybrid model
        if 'Hybrid Alternative Asset Model' in comparison.results:
            model = comparison.results['Hybrid Alternative Asset Model']['model']
            if hasattr(model, 'get_feature_importance'):
                importance_df = model.get_feature_importance(top_n=25)
                print("\nTop 25 Features (Hybrid Model):")
                print(importance_df.to_string(index=False))

                # Save feature importance
                comparison.plot_feature_importance(
                    'Hybrid Alternative Asset Model',
                    top_n=25,
                    save_path='alternative_feature_importance.png'
                )

    except Exception as e:
        print(f"Visualization error: {e}")

    # 7. Generate detailed report
    comparison.generate_report('alternative_model_report.txt')

    # 8. Analysis and recommendations
    print("\n" + "="*80)
    print("ANALYSIS & RECOMMENDATIONS")
    print("="*80)

    print("\nKey Findings:")
    print("  1. Alternative asset models incorporate collectible-specific features")
    print("     - Rarity tiers, scarcity indices, investment grade classification")
    print("     - Market liquidity and vintage scoring")
    print("     - Price percentiles within categories")
    print()
    print("  2. Hedonic regression captures characteristic-based pricing")
    print("     - Similar to how art markets value paintings by artist/period/size")
    print("     - Pokemon cards valued by rarity/category/market position")
    print()
    print("  3. Quantile regression handles price heterogeneity")
    print("     - Better for markets with wide price ranges (10 yen to 9M yen)")
    print("     - Provides prediction intervals, not just point estimates")
    print()
    print("  4. GARCH models capture volatility patterns")
    print("     - Identifies cards with stable vs volatile pricing")
    print("     - Useful for risk assessment")

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  - alternative_model_comparison.png")
    print("  - alternative_predictions_sample.png")
    print("  - alternative_feature_importance.png")
    print("  - alternative_model_report.txt")

    return comparison


if __name__ == "__main__":
    comparison = main()
