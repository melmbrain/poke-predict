"""
Alternative Asset Pricing Models for Pokemon Cards
Based on academic research for collectibles pricing
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

from models import BaseModel


class HedonicRegressionModel(BaseModel):
    """
    Hedonic Pricing Model for collectibles

    Based on research for art, wine, and alternative assets:
    - Decomposes item into constituent characteristics
    - Estimates contributory value for each characteristic
    - Common in art market valuation, wine pricing, vintage collectibles

    References:
    - "The Right Price for Art Collectibles" (Journal of Alternative Investments)
    - "Evaluating collectibles as alternative investments" (Emerald Insight)
    """

    def __init__(self, use_quantile=False, quantile=0.5):
        super().__init__("Hedonic Regression")
        self.use_quantile = use_quantile
        self.quantile = quantile
        self.model = None

        if use_quantile:
            self.name = f"Hedonic Quantile Regression (q={quantile})"

    def engineer_hedonic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create hedonic features specific to collectibles:
        - Rarity indicators
        - Quality/condition proxies
        - Market desirability
        - Scarcity metrics
        """
        df = df.copy()

        # 1. Rarity tier (based on price percentiles)
        df['rarity_tier'] = pd.cut(
            df['avg_price_lifetime'],
            bins=[0, 100, 500, 2000, 10000, np.inf],
            labels=['common', 'uncommon', 'rare', 'very_rare', 'ultra_rare']
        )

        # 2. Market liquidity (how often card appears in data)
        card_frequency = df.groupby('カードID').size().reset_index(name='market_liquidity')
        df = df.merge(card_frequency, on='カードID', how='left')

        # 3. Price stability (low volatility = investment grade)
        df['investment_grade'] = (df['price_stability'] < df['price_stability'].median()).astype(int)

        # 4. Premium ratio (sell price vs buy price)
        df['premium_ratio'] = df['カードラッシュ販売'] / (df['カードラッシュ買取'] + 1)

        # 5. Scarcity index (relative to category)
        category_counts = df.groupby('カテゴリ').size().reset_index(name='category_size')
        df = df.merge(category_counts, on='カテゴリ', how='left')
        df['scarcity_index'] = 1 / np.log(df['category_size'] + 1)

        # 6. Market position (percentile within category)
        df['price_percentile_in_category'] = df.groupby('カテゴリ')['カードラッシュ買取'].rank(pct=True)

        # 7. Price momentum category
        df['momentum_category'] = pd.cut(
            df['price_momentum_3d'].fillna(0),
            bins=[-np.inf, -0.1, -0.01, 0.01, 0.1, np.inf],
            labels=['strong_decline', 'decline', 'stable', 'growth', 'strong_growth']
        )

        # 8. Age factor (older cards may be more valuable)
        df['vintage_score'] = df['days_since_first_appearance'] / (df['days_since_first_appearance'].max() + 1)

        return df

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train hedonic regression model"""
        from sklearn.preprocessing import LabelEncoder
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import QuantileRegressor

        # Add hedonic features
        train_df = self.engineer_hedonic_features(train_df)

        # Encode categorical features
        self.label_encoders = {}
        hedonic_features = feature_cols.copy()

        for col in ['rarity_tier', 'momentum_category']:
            if col in train_df.columns:
                le = LabelEncoder()
                train_df[col + '_encoded'] = le.fit_transform(train_df[col].astype(str))
                self.label_encoders[col] = le
                hedonic_features.append(col + '_encoded')

        # Add new hedonic features
        new_features = ['market_liquidity', 'investment_grade', 'premium_ratio',
                       'scarcity_index', 'price_percentile_in_category', 'vintage_score']
        hedonic_features.extend([f for f in new_features if f in train_df.columns])

        X_train = train_df[hedonic_features].fillna(0)
        y_train = train_df['target'].values

        print(f"  Training {self.name}...")
        print(f"    Total features: {len(hedonic_features)} (including {len(new_features)} hedonic)")
        print(f"    Training samples: {len(X_train):,}")

        if self.use_quantile:
            # Quantile regression (better for heterogeneous pricing)
            self.model = QuantileRegressor(quantile=self.quantile, alpha=0.1, solver='highs')
        else:
            # Gradient boosting (works well for hedonic pricing per research)
            self.model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                random_state=42
            )

        self.model.fit(X_train, y_train)
        self.feature_cols = hedonic_features

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions using hedonic model"""
        test_df = self.engineer_hedonic_features(test_df)

        # Apply same encodings
        for col, le in self.label_encoders.items():
            test_df[col + '_encoded'] = le.transform(test_df[col].astype(str))

        X_test = test_df[self.feature_cols].fillna(0)
        return self.model.predict(X_test)


class GARCHVolatilityModel(BaseModel):
    """
    GARCH Model for volatility forecasting + price prediction

    GARCH (Generalized Autoregressive Conditional Heteroskedasticity) models
    time-varying volatility - common in financial assets with:
    - Volatility clustering (high volatility periods cluster together)
    - Heteroskedasticity (variance changes over time)

    Applied to Pokemon cards to model:
    - Price uncertainty during market events
    - Volatility spillover effects
    """

    def __init__(self):
        super().__init__("GARCH + ML Hybrid")
        self.garch_models = {}
        self.ml_model = None

    def fit_garch_per_card(self, df: pd.DataFrame, card_id: str) -> Dict:
        """Fit GARCH(1,1) model for a single card's price volatility"""
        try:
            from arch import arch_model
        except ImportError:
            return {'volatility': 0, 'fitted': False}

        card_data = df[df['カードID'] == card_id].sort_values('日付')

        if len(card_data) < 10:
            return {'volatility': 0, 'fitted': False}

        # Calculate returns
        returns = card_data['カードラッシュ買取'].pct_change().dropna() * 100

        if len(returns) < 5 or returns.std() == 0:
            return {'volatility': 0, 'fitted': False}

        try:
            # Fit GARCH(1,1)
            model = arch_model(returns, vol='Garch', p=1, q=1, rescale=False)
            result = model.fit(disp='off', show_warning=False)

            # Get conditional volatility forecast
            forecast = result.forecast(horizon=1)
            volatility = np.sqrt(forecast.variance.values[-1, 0])

            return {
                'volatility': volatility,
                'omega': result.params.get('omega', 0),
                'alpha': result.params.get('alpha[1]', 0),
                'beta': result.params.get('beta[1]', 0),
                'fitted': True
            }
        except:
            return {'volatility': 0, 'fitted': False}

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train GARCH + ML hybrid model"""
        try:
            from arch import arch_model
        except ImportError:
            print("  Warning: arch package not installed. Install with: pip install arch")
            print("  Falling back to volatility estimation without GARCH")

        from sklearn.ensemble import GradientBoostingRegressor

        print(f"  Training {self.name}...")
        print(f"    Fitting GARCH models for individual cards...")

        # Fit GARCH for cards with sufficient data
        unique_cards = train_df['カードID'].unique()
        volatility_data = []

        for i, card_id in enumerate(unique_cards[:100]):  # Limit to avoid slow training
            garch_result = self.fit_garch_per_card(train_df, card_id)
            self.garch_models[card_id] = garch_result
            volatility_data.append({
                'カードID': card_id,
                'garch_volatility': garch_result['volatility']
            })

        volatility_df = pd.DataFrame(volatility_data)
        train_df = train_df.merge(volatility_df, on='カードID', how='left')
        train_df['garch_volatility'] = train_df['garch_volatility'].fillna(
            train_df['buy_price_std_7d']  # Fallback to rolling std
        )

        # Add volatility features
        enhanced_features = feature_cols + ['garch_volatility']

        X_train = train_df[enhanced_features].fillna(0)
        y_train = train_df['target'].values

        print(f"    Training ML model with volatility features...")
        print(f"    Features: {len(enhanced_features)}")
        print(f"    Samples: {len(X_train):,}")

        self.ml_model = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42
        )
        self.ml_model.fit(X_train, y_train)
        self.feature_cols = enhanced_features

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions with GARCH-informed features"""
        # Add GARCH volatility for known cards
        volatility_data = []
        for card_id in test_df['カードID'].unique():
            if card_id in self.garch_models:
                vol = self.garch_models[card_id]['volatility']
            else:
                vol = 0
            volatility_data.append({'カードID': card_id, 'garch_volatility': vol})

        volatility_df = pd.DataFrame(volatility_data)
        test_df = test_df.merge(volatility_df, on='カードID', how='left')
        test_df['garch_volatility'] = test_df['garch_volatility'].fillna(
            test_df['buy_price_std_7d']
        )

        X_test = test_df[self.feature_cols].fillna(0)
        return self.ml_model.predict(X_test)


class GradientBoostingQuantileModel(BaseModel):
    """
    Gradient Boosting Quantile Regression

    Based on recent research showing quantile regression outperforms
    standard regression for heterogeneous collectibles pricing.

    Provides:
    - Prediction intervals (not just point estimates)
    - Better handling of outliers (rare, expensive cards)
    - Asymmetric loss functions
    """

    def __init__(self, quantiles=[0.1, 0.5, 0.9], use_median=True):
        super().__init__("GB Quantile Regression")
        self.quantiles = quantiles
        self.use_median = use_median
        self.models = {}

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train quantile regression models"""
        from sklearn.ensemble import GradientBoostingRegressor

        X_train = train_df[feature_cols].fillna(0)
        y_train = train_df['target'].values

        print(f"  Training {self.name}...")
        print(f"    Quantiles: {self.quantiles}")
        print(f"    Features: {len(feature_cols)}")
        print(f"    Training samples: {len(X_train):,}")

        for q in self.quantiles:
            print(f"    Fitting quantile {q}...")
            model = GradientBoostingRegressor(
                loss='quantile',
                alpha=q,
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                random_state=42
            )
            model.fit(X_train, y_train)
            self.models[q] = model

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Predict using median quantile (or return all quantiles)"""
        X_test = test_df[feature_cols].fillna(0)

        if self.use_median:
            # Return median prediction (q=0.5)
            return self.models[0.5].predict(X_test)
        else:
            # Return mean of all quantiles
            predictions = np.array([model.predict(X_test) for model in self.models.values()])
            return predictions.mean(axis=0)

    def predict_interval(self, test_df: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return prediction intervals (lower, median, upper)"""
        X_test = test_df[feature_cols].fillna(0)

        lower = self.models[min(self.quantiles)].predict(X_test)
        median = self.models[0.5].predict(X_test) if 0.5 in self.models else None
        upper = self.models[max(self.quantiles)].predict(X_test)

        return lower, median, upper


class HybridAlternativeAssetModel(BaseModel):
    """
    Hybrid model combining best practices from alternative asset research:
    1. Hedonic features (characteristic-based pricing)
    2. Time series patterns (momentum, trends)
    3. Volatility modeling (uncertainty quantification)
    4. Quantile regression (heterogeneous pricing)
    """

    def __init__(self):
        super().__init__("Hybrid Alternative Asset Model")
        self.model = None

    def engineer_comprehensive_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Combine all alternative asset pricing features"""
        from sklearn.preprocessing import LabelEncoder

        df = df.copy()
        new_features = []

        # Hedonic features
        df['rarity_tier'] = pd.cut(
            df['avg_price_lifetime'],
            bins=[0, 100, 500, 2000, 10000, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(float)
        new_features.append('rarity_tier')

        card_frequency = df.groupby('カードID').size().reset_index(name='market_liquidity')
        df = df.merge(card_frequency, on='カードID', how='left')
        new_features.append('market_liquidity')

        df['investment_grade'] = (df['price_stability'] < df['price_stability'].median()).astype(int)
        new_features.append('investment_grade')

        df['premium_ratio'] = df['カードラッシュ販売'] / (df['カードラッシュ買取'] + 1)
        new_features.append('premium_ratio')

        # Scarcity
        category_counts = df.groupby('カテゴリ').size().reset_index(name='category_size')
        df = df.merge(category_counts, on='カテゴリ', how='left')
        df['scarcity_index'] = 1 / np.log(df['category_size'] + 1)
        new_features.extend(['category_size', 'scarcity_index'])

        # Market position
        df['price_percentile'] = df['カードラッシュ買取'].rank(pct=True)
        new_features.append('price_percentile')

        # Vintage/age
        df['vintage_score'] = df['days_since_first_appearance'] / (df['days_since_first_appearance'].max() + 1)
        new_features.append('vintage_score')

        # Volatility ratios
        df['volatility_ratio'] = df['buy_price_std_7d'] / (df['buy_price_ma_7d'] + 1)
        new_features.append('volatility_ratio')

        # Price acceleration
        df['price_acceleration'] = df['price_change_pct_1d'] - df.groupby('カードID')['price_change_pct_1d'].shift(1)
        new_features.append('price_acceleration')

        return df, new_features

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train hybrid model"""
        from sklearn.ensemble import RandomForestRegressor

        # Engineer features
        train_df, new_features = self.engineer_comprehensive_features(train_df)
        all_features = feature_cols + new_features

        X_train = train_df[all_features].fillna(0)
        y_train = train_df['target'].values

        print(f"  Training {self.name}...")
        print(f"    Base features: {len(feature_cols)}")
        print(f"    Alternative asset features: {len(new_features)}")
        print(f"    Total features: {len(all_features)}")
        print(f"    Training samples: {len(X_train):,}")

        # Random Forest (research shows it works well for collectibles)
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_train, y_train)
        self.feature_cols = all_features

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions"""
        test_df, _ = self.engineer_comprehensive_features(test_df)
        X_test = test_df[self.feature_cols].fillna(0)
        return self.model.predict(X_test)

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance"""
        importance_df = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        return importance_df
