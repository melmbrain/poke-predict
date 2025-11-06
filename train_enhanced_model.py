"""
Pokemon Card Price Prediction - Enhanced Model Training
Trains LightGBM model with 83 features including parsed card name features
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class EnhancedModelTrainer:
    """Train and evaluate LightGBM with enhanced features"""

    def __init__(self):
        self.model = None
        self.feature_cols = None

    def load_data(self):
        """Load preprocessed enhanced datasets"""
        print("="*80)
        print("LOADING ENHANCED DATASETS")
        print("="*80)

        train_df = pd.read_csv('train_data_enhanced.csv')
        val_df = pd.read_csv('val_data_enhanced.csv')
        test_df = pd.read_csv('test_data_enhanced.csv')

        print(f"Training set:   {len(train_df):,} samples")
        print(f"Validation set: {len(val_df):,} samples")
        print(f"Test set:       {len(test_df):,} samples")

        return train_df, val_df, test_df

    def get_feature_columns(self, df):
        """Extract feature columns (exclude metadata and target)"""
        exclude_cols = [
            '日付', 'カードID', 'カード名', 'カテゴリ', '備考', 'target',
            'first_appearance', 'カードラッシュ買取', 'カードラッシュ販売',
            'カードラッシュ在庫', 'メルカリ平均', 'メルカリ販売数',
            'parsed_card_type', 'parsed_rarity', 'parsed_card_category',
            'parsed_pokemon_name', 'parsed_card_era'
        ]

        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols

    def prepare_data(self, train_df, val_df, test_df):
        """Prepare X and y for training"""
        self.feature_cols = self.get_feature_columns(train_df)

        print(f"\n{'='*80}")
        print(f"FEATURE ENGINEERING")
        print(f"{'='*80}")
        print(f"Total features: {len(self.feature_cols)}")

        # Handle missing values in features
        train_df[self.feature_cols] = train_df[self.feature_cols].fillna(0)
        val_df[self.feature_cols] = val_df[self.feature_cols].fillna(0)
        test_df[self.feature_cols] = test_df[self.feature_cols].fillna(0)

        # Replace infinite values
        train_df[self.feature_cols] = train_df[self.feature_cols].replace([np.inf, -np.inf], 0)
        val_df[self.feature_cols] = val_df[self.feature_cols].replace([np.inf, -np.inf], 0)
        test_df[self.feature_cols] = test_df[self.feature_cols].replace([np.inf, -np.inf], 0)

        X_train = train_df[self.feature_cols]
        y_train = train_df['target']
        X_val = val_df[self.feature_cols]
        y_val = val_df['target']
        X_test = test_df[self.feature_cols]
        y_test = test_df['target']

        print(f"Sample-to-feature ratio: {len(X_train) / len(self.feature_cols):.1f}:1")

        # Show feature categories
        parsed_features = [col for col in self.feature_cols if col.startswith('parsed_')]
        type_features = [col for col in self.feature_cols if col.startswith('type_')]
        rarity_features = [col for col in self.feature_cols if col.startswith('rarity_')]
        cat_features = [col for col in self.feature_cols if col.startswith('cat_')]
        time_features = [col for col in self.feature_cols if any(x in col for x in ['lag', 'ma', 'std', 'change', 'ema', 'trend', 'momentum'])]

        print(f"\nFeature breakdown:")
        print(f"  Parsed card features: {len(parsed_features)}")
        print(f"  Card type dummies: {len(type_features)}")
        print(f"  Rarity dummies: {len(rarity_features)}")
        print(f"  Category dummies: {len(cat_features)}")
        print(f"  Time-series features: {len(time_features)}")
        print(f"  Other features: {len(self.feature_cols) - len(parsed_features) - len(type_features) - len(rarity_features) - len(cat_features) - len(time_features)}")

        return X_train, y_train, X_val, y_val, X_test, y_test

    def train_model(self, X_train, y_train, X_val, y_val):
        """Train LightGBM with optimal hyperparameters"""
        print(f"\n{'='*80}")
        print("TRAINING LIGHTGBM MODEL")
        print(f"{'='*80}")

        # LightGBM parameters (optimized for small dataset)
        params = {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'max_depth': 6,
            'min_child_samples': 20,
            'lambda_l1': 0.1,
            'lambda_l2': 0.1,
            'verbose': -1,
            'random_state': 42
        }

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        print("Training with early stopping...")
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=True),
                lgb.log_evaluation(period=100)
            ]
        )

        print(f"\nBest iteration: {self.model.best_iteration}")
        print(f"Best score: {self.model.best_score['val']['l1']:.2f} yen")

        return self.model

    def evaluate(self, X, y, dataset_name="Dataset"):
        """Evaluate model performance"""
        predictions = self.model.predict(X, num_iteration=self.model.best_iteration)

        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)

        # Calculate MAPE (avoiding division by zero)
        mask = y > 0
        mape = np.mean(np.abs((y[mask] - predictions[mask]) / y[mask])) * 100 if mask.sum() > 0 else 0

        print(f"\n{dataset_name} Performance:")
        print(f"  MAE:  ¥{mae:,.2f}")
        print(f"  RMSE: ¥{rmse:,.2f}")
        print(f"  R²:   {r2:.4f}")
        print(f"  MAPE: {mape:.2f}%")

        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'predictions': predictions
        }

    def analyze_feature_importance(self, top_n=30):
        """Show feature importance"""
        print(f"\n{'='*80}")
        print(f"TOP {top_n} FEATURE IMPORTANCE")
        print(f"{'='*80}")

        importance_df = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)

        # Show top features
        for i, row in importance_df.head(top_n).iterrows():
            print(f"{row['feature']:40s} {row['importance']:>10,.0f}")

        # Categorize features
        parsed_importance = importance_df[importance_df['feature'].str.startswith('parsed_')]['importance'].sum()
        type_importance = importance_df[importance_df['feature'].str.startswith('type_')]['importance'].sum()
        rarity_importance = importance_df[importance_df['feature'].str.startswith('rarity_')]['importance'].sum()
        cat_importance = importance_df[importance_df['feature'].str.startswith('cat_')]['importance'].sum()
        time_importance = importance_df[importance_df['feature'].str.contains('lag|ma|std|change|ema|trend|momentum')]['importance'].sum()
        total_importance = importance_df['importance'].sum()

        print(f"\n{'='*80}")
        print("FEATURE CATEGORY IMPORTANCE")
        print(f"{'='*80}")
        print(f"Parsed card features:  {parsed_importance/total_importance*100:>5.1f}%")
        print(f"Card type dummies:     {type_importance/total_importance*100:>5.1f}%")
        print(f"Rarity dummies:        {rarity_importance/total_importance*100:>5.1f}%")
        print(f"Category dummies:      {cat_importance/total_importance*100:>5.1f}%")
        print(f"Time-series features:  {time_importance/total_importance*100:>5.1f}%")
        print(f"Other features:        {(total_importance - parsed_importance - type_importance - rarity_importance - cat_importance - time_importance)/total_importance*100:>5.1f}%")

        return importance_df

    def plot_feature_importance(self, importance_df, top_n=30):
        """Plot feature importance"""
        plt.figure(figsize=(12, 10))
        top_features = importance_df.head(top_n)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance (Gain)')
        plt.title(f'Top {top_n} Feature Importance - LightGBM Enhanced Model')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance_enhanced.png', dpi=150)
        print(f"\n✅ Saved feature importance plot: feature_importance_enhanced.png")

    def analyze_predictions(self, y_true, predictions, dataset_name="Dataset"):
        """Analyze prediction errors"""
        errors = predictions - y_true
        abs_errors = np.abs(errors)
        pct_errors = np.abs(errors / (y_true + 1)) * 100

        print(f"\n{'='*80}")
        print(f"PREDICTION ERROR ANALYSIS - {dataset_name}")
        print(f"{'='*80}")
        print(f"Error distribution:")
        print(f"  Mean error:     ¥{errors.mean():>10,.2f}")
        print(f"  Median error:   ¥{np.median(errors):>10,.2f}")
        print(f"  Std error:      ¥{errors.std():>10,.2f}")
        print(f"\nAbsolute error distribution:")
        print(f"  25th percentile: ¥{np.percentile(abs_errors, 25):>10,.2f}")
        print(f"  50th percentile: ¥{np.percentile(abs_errors, 50):>10,.2f}")
        print(f"  75th percentile: ¥{np.percentile(abs_errors, 75):>10,.2f}")
        print(f"  95th percentile: ¥{np.percentile(abs_errors, 95):>10,.2f}")
        print(f"\nPercentage error distribution:")
        print(f"  25th percentile: {np.percentile(pct_errors, 25):>6.1f}%")
        print(f"  50th percentile: {np.percentile(pct_errors, 50):>6.1f}%")
        print(f"  75th percentile: {np.percentile(pct_errors, 75):>6.1f}%")
        print(f"  95th percentile: {np.percentile(pct_errors, 95):>6.1f}%")

        # Accuracy within thresholds
        within_10pct = (pct_errors <= 10).sum() / len(pct_errors) * 100
        within_20pct = (pct_errors <= 20).sum() / len(pct_errors) * 100
        within_50pct = (pct_errors <= 50).sum() / len(pct_errors) * 100

        print(f"\nAccuracy within thresholds:")
        print(f"  Within 10%: {within_10pct:>5.1f}%")
        print(f"  Within 20%: {within_20pct:>5.1f}%")
        print(f"  Within 50%: {within_50pct:>5.1f}%")

    def plot_predictions(self, y_true, predictions, dataset_name="Dataset"):
        """Plot predicted vs actual"""
        plt.figure(figsize=(10, 10))
        plt.scatter(y_true, predictions, alpha=0.3, s=10)

        # Plot perfect prediction line
        max_val = max(y_true.max(), predictions.max())
        plt.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect prediction')

        plt.xlabel('Actual Price (¥)')
        plt.ylabel('Predicted Price (¥)')
        plt.title(f'Predicted vs Actual Prices - {dataset_name}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'predictions_{dataset_name.lower()}.png', dpi=150)
        print(f"✅ Saved predictions plot: predictions_{dataset_name.lower()}.png")

    def save_model(self):
        """Save trained model"""
        self.model.save_model('lightgbm_enhanced_model.txt')
        print(f"\n✅ Saved model: lightgbm_enhanced_model.txt")

    def run_full_training(self):
        """Complete training pipeline"""
        print("="*80)
        print("POKEMON CARD PRICE PREDICTION - ENHANCED MODEL TRAINING")
        print("="*80)
        print("Training with 83 features including parsed card name features")
        print("="*80)

        # Load data
        train_df, val_df, test_df = self.load_data()

        # Prepare features
        X_train, y_train, X_val, y_val, X_test, y_test = self.prepare_data(train_df, val_df, test_df)

        # Train model
        self.train_model(X_train, y_train, X_val, y_val)

        # Evaluate on all sets
        print(f"\n{'='*80}")
        print("MODEL EVALUATION")
        print(f"{'='*80}")

        train_results = self.evaluate(X_train, y_train, "Training")
        val_results = self.evaluate(X_val, y_val, "Validation")
        test_results = self.evaluate(X_test, y_test, "Test")

        # Feature importance
        importance_df = self.analyze_feature_importance(top_n=30)
        self.plot_feature_importance(importance_df, top_n=30)

        # Error analysis
        self.analyze_predictions(y_val.values, val_results['predictions'], "Validation")
        self.analyze_predictions(y_test.values, test_results['predictions'], "Test")

        # Plot predictions
        self.plot_predictions(y_val.values, val_results['predictions'], "Validation")
        self.plot_predictions(y_test.values, test_results['predictions'], "Test")

        # Save model
        self.save_model()

        print(f"\n{'='*80}")
        print("TRAINING COMPLETE! 🚀")
        print(f"{'='*80}")
        print(f"\nValidation MAE: ¥{val_results['mae']:,.2f}")
        print(f"Test MAE:       ¥{test_results['mae']:,.2f}")
        print(f"\nValidation R²:  {val_results['r2']:.4f}")
        print(f"Test R²:        {test_results['r2']:.4f}")
        print(f"\n{'='*80}")

        return {
            'model': self.model,
            'train_results': train_results,
            'val_results': val_results,
            'test_results': test_results,
            'feature_importance': importance_df
        }


if __name__ == "__main__":
    trainer = EnhancedModelTrainer()
    results = trainer.run_full_training()