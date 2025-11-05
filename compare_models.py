"""
Pokemon Card Price Prediction - Model Comparison Framework
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import PokemonDataPreprocessor
from models import (
    PersistenceModel, MovingAverageModel, ExponentialMovingAverageModel,
    LightGBMModel, XGBoostModel, LSTMModel, EnsembleModel
)


class ModelComparison:
    """Framework for comparing multiple models"""

    def __init__(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                 test_df: pd.DataFrame, feature_cols: List[str]):
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.feature_cols = feature_cols
        self.results = {}

    def add_model(self, model, dataset: str = 'validation'):
        """Train and evaluate a model"""
        print(f"\n{'='*80}")
        print(f"Model: {model.name}")
        print(f"{'='*80}")

        # Train
        model.train(self.train_df, self.feature_cols)

        # Evaluate on validation or test set
        eval_df = self.val_df if dataset == 'validation' else self.test_df

        # Predict
        print(f"  Making predictions on {dataset} set...")
        y_pred = model.predict(eval_df, self.feature_cols)
        y_true = eval_df['target'].values

        # Evaluate
        metrics = model.evaluate(y_true, y_pred)

        # Store results
        self.results[model.name] = {
            'model': model,
            'predictions': y_pred,
            'true_values': y_true,
            'metrics': metrics,
            'dataset': dataset
        }

        # Print metrics
        print(f"\n  Results on {dataset} set:")
        print(f"    MAE:  {metrics['MAE']:,.2f} yen")
        print(f"    RMSE: {metrics['RMSE']:,.2f} yen")
        print(f"    MAPE: {metrics['MAPE']:.2f}%")
        print(f"    R²:   {metrics['R2']:.4f}")
        print(f"    Directional Accuracy: {metrics['Directional_Accuracy']:.2f}%")

        return metrics

    def compare_all(self) -> pd.DataFrame:
        """Create comparison table of all models"""
        comparison_data = []

        for model_name, result in self.results.items():
            row = {'Model': model_name}
            row.update(result['metrics'])
            row['Dataset'] = result['dataset']
            comparison_data.append(row)

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('MAE')

        return comparison_df

    def plot_results(self, save_path: str = 'model_comparison.png'):
        """Create visualization comparing models"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        comparison_df = self.compare_all()

        # 1. MAE comparison
        ax = axes[0, 0]
        comparison_df.plot(x='Model', y='MAE', kind='barh', ax=ax, color='steelblue', legend=False)
        ax.set_xlabel('Mean Absolute Error (yen)')
        ax.set_title('MAE Comparison (Lower is Better)')
        ax.invert_yaxis()

        # 2. RMSE comparison
        ax = axes[0, 1]
        comparison_df.plot(x='Model', y='RMSE', kind='barh', ax=ax, color='coral', legend=False)
        ax.set_xlabel('Root Mean Squared Error (yen)')
        ax.set_title('RMSE Comparison (Lower is Better)')
        ax.invert_yaxis()

        # 3. MAPE comparison
        ax = axes[1, 0]
        comparison_df.plot(x='Model', y='MAPE', kind='barh', ax=ax, color='lightgreen', legend=False)
        ax.set_xlabel('Mean Absolute Percentage Error (%)')
        ax.set_title('MAPE Comparison (Lower is Better)')
        ax.invert_yaxis()

        # 4. R² comparison
        ax = axes[1, 1]
        comparison_df.plot(x='Model', y='R2', kind='barh', ax=ax, color='purple', legend=False)
        ax.set_xlabel('R² Score')
        ax.set_title('R² Comparison (Higher is Better)')
        ax.invert_yaxis()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to {save_path}")

        return fig

    def plot_predictions_sample(self, model_names: List[str], n_cards: int = 3,
                               save_path: str = 'predictions_sample.png'):
        """Plot actual vs predicted prices for sample cards"""
        # Get sample cards from validation/test set
        eval_df = self.val_df if list(self.results.values())[0]['dataset'] == 'validation' else self.test_df

        # Find cards with most data points
        card_counts = eval_df['カードID'].value_counts().head(n_cards)
        sample_cards = card_counts.index.tolist()

        fig, axes = plt.subplots(n_cards, 1, figsize=(14, 4 * n_cards))
        if n_cards == 1:
            axes = [axes]

        for idx, card_id in enumerate(sample_cards):
            ax = axes[idx]
            card_data = eval_df[eval_df['カードID'] == card_id].sort_values('日付')

            # Plot actual prices
            ax.plot(card_data['日付'], card_data['target'],
                   marker='o', label='Actual', linewidth=2, markersize=8)

            # Plot predictions from each model
            for model_name in model_names:
                if model_name not in self.results:
                    continue

                predictions = self.results[model_name]['predictions']
                card_indices = eval_df[eval_df['カードID'] == card_id].index
                card_predictions = [predictions[eval_df.index.get_loc(i)] for i in card_indices]

                ax.plot(card_data['日付'], card_predictions,
                       marker='s', label=model_name, alpha=0.7, markersize=6)

            ax.set_title(f"Card: {card_data['カード名'].iloc[0]} (ID: {card_id})")
            ax.set_xlabel('Date')
            ax.set_ylabel('Buy Price (yen)')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions plot saved to {save_path}")

        return fig

    def get_feature_importance(self, model_name: str, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance for tree-based models"""
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not found")

        model = self.results[model_name]['model']

        if hasattr(model, 'get_feature_importance'):
            return model.get_feature_importance(self.feature_cols, top_n)
        else:
            print(f"Model {model_name} does not support feature importance")
            return None

    def plot_feature_importance(self, model_name: str, top_n: int = 20,
                               save_path: str = 'feature_importance.png'):
        """Plot feature importance"""
        importance_df = self.get_feature_importance(model_name, top_n)

        if importance_df is None:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))
        importance_df.plot(x='feature', y='importance', kind='barh', ax=ax, color='steelblue', legend=False)
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_n} Feature Importance - {model_name}')
        ax.invert_yaxis()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")

        return fig

    def generate_report(self, output_file: str = 'model_comparison_report.txt'):
        """Generate detailed text report"""
        comparison_df = self.compare_all()

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("POKEMON CARD PRICE PREDICTION - MODEL COMPARISON REPORT\n")
            f.write("="*80 + "\n\n")

            f.write(f"Dataset Information:\n")
            f.write(f"  Training samples: {len(self.train_df):,}\n")
            f.write(f"  Validation samples: {len(self.val_df):,}\n")
            f.write(f"  Test samples: {len(self.test_df):,}\n")
            f.write(f"  Number of features: {len(self.feature_cols)}\n\n")

            f.write("="*80 + "\n")
            f.write("MODEL PERFORMANCE COMPARISON\n")
            f.write("="*80 + "\n\n")

            f.write(comparison_df.to_string(index=False))
            f.write("\n\n")

            f.write("="*80 + "\n")
            f.write("INTERPRETATION\n")
            f.write("="*80 + "\n\n")

            best_model = comparison_df.iloc[0]['Model']
            best_mae = comparison_df.iloc[0]['MAE']

            f.write(f"Best Model: {best_model}\n")
            f.write(f"  MAE: {best_mae:,.2f} yen\n")
            f.write(f"  Interpretation: On average, predictions are off by {best_mae:,.0f} yen\n\n")

            # Comparison with baseline
            baseline_mae = comparison_df[comparison_df['Model'] == 'Persistence (Naive)']['MAE'].values
            if len(baseline_mae) > 0:
                improvement = ((baseline_mae[0] - best_mae) / baseline_mae[0]) * 100
                f.write(f"Improvement over baseline: {improvement:.2f}%\n\n")

            f.write("\nMetric Definitions:\n")
            f.write("  MAE:  Mean Absolute Error - Average prediction error in yen\n")
            f.write("  RMSE: Root Mean Squared Error - Penalizes large errors more\n")
            f.write("  MAPE: Mean Absolute Percentage Error - Average error as % of actual price\n")
            f.write("  R²:   Coefficient of Determination - How well model explains variance\n")
            f.write("  Directional Accuracy: % of correct up/down price movement predictions\n")

        print(f"\nReport saved to {output_file}")


def main():
    """Main execution function"""
    print("="*80)
    print("POKEMON CARD PRICE PREDICTION - COMPLETE MODEL COMPARISON")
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

    # 3. Train and evaluate baseline models
    print("\n" + "="*80)
    print("TRAINING BASELINE MODELS")
    print("="*80)

    comparison.add_model(PersistenceModel(), dataset='validation')
    comparison.add_model(MovingAverageModel(window=3), dataset='validation')
    comparison.add_model(ExponentialMovingAverageModel(), dataset='validation')

    # 4. Train and evaluate machine learning models
    print("\n" + "="*80)
    print("TRAINING MACHINE LEARNING MODELS")
    print("="*80)

    try:
        comparison.add_model(LightGBMModel(), dataset='validation')
    except ImportError as e:
        print(f"\nSkipping LightGBM: {e}")

    try:
        comparison.add_model(XGBoostModel(), dataset='validation')
    except ImportError as e:
        print(f"\nSkipping XGBoost: {e}")

    # 5. Train deep learning model (optional - can be slow)
    print("\n" + "="*80)
    print("TRAINING DEEP LEARNING MODELS (This may take a while...)")
    print("="*80)

    try:
        lstm_model = LSTMModel(sequence_length=5, epochs=30, batch_size=64)
        comparison.add_model(lstm_model, dataset='validation')
    except ImportError as e:
        print(f"\nSkipping LSTM: {e}")
    except Exception as e:
        print(f"\nLSTM training failed: {e}")

    # 6. Generate comparison
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)

    comparison_df = comparison.compare_all()
    print("\n" + comparison_df.to_string(index=False))

    # 7. Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)

    try:
        comparison.plot_results('model_comparison.png')

        # Plot predictions for sample cards
        model_names = list(comparison.results.keys())[:4]  # First 4 models
        comparison.plot_predictions_sample(model_names, n_cards=3, save_path='predictions_sample.png')

        # Feature importance for best tree-based model
        for model_name in ['LightGBM', 'XGBoost']:
            if model_name in comparison.results:
                comparison.plot_feature_importance(model_name, top_n=20,
                                                  save_path=f'feature_importance_{model_name}.png')
                break

    except Exception as e:
        print(f"Visualization error: {e}")

    # 8. Generate report
    comparison.generate_report('model_comparison_report.txt')

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  - train_data.csv, val_data.csv, test_data.csv")
    print("  - model_comparison.png")
    print("  - predictions_sample.png")
    print("  - feature_importance_*.png")
    print("  - model_comparison_report.txt")


if __name__ == "__main__":
    main()
