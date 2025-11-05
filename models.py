"""
Pokemon Card Price Prediction - Model Implementations
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class BaseModel:
    """Base class for all models"""

    def __init__(self, name: str):
        self.name = name
        self.predictions = None

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train the model"""
        raise NotImplementedError

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions"""
        raise NotImplementedError

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics"""
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
        r2 = r2_score(y_true, y_pred)

        # Directional accuracy
        y_true_diff = np.diff(y_true)
        y_pred_diff = np.diff(y_pred)
        directional_acc = np.mean(np.sign(y_true_diff) == np.sign(y_pred_diff)) * 100

        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2,
            'Directional_Accuracy': directional_acc
        }


class PersistenceModel(BaseModel):
    """Baseline: Predict tomorrow's price = today's price"""

    def __init__(self):
        super().__init__("Persistence (Naive)")

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """No training needed for persistence model"""
        pass

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Predict using lag_1 (yesterday's price)"""
        return test_df['buy_price_lag_1d'].values


class MovingAverageModel(BaseModel):
    """Baseline: Predict using moving average"""

    def __init__(self, window: int = 3):
        super().__init__(f"Moving Average ({window}-day)")
        self.window = window

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """No training needed"""
        pass

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Predict using moving average"""
        return test_df[f'buy_price_ma_{self.window}d'].values


class ExponentialMovingAverageModel(BaseModel):
    """Baseline: Predict using exponential moving average"""

    def __init__(self):
        super().__init__("Exponential Moving Average")

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """No training needed"""
        pass

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Predict using EMA"""
        return test_df['buy_price_ema'].values


class LightGBMModel(BaseModel):
    """LightGBM gradient boosting model"""

    def __init__(self, params: Dict = None):
        super().__init__("LightGBM")
        self.params = params or {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'n_estimators': 500,
            'random_state': 42
        }
        self.model = None

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train LightGBM model"""
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("Please install lightgbm: pip install lightgbm")

        X_train = train_df[feature_cols].fillna(0)
        y_train = train_df['target'].values

        print(f"  Training {self.name}...")
        print(f"    Features: {len(feature_cols)}")
        print(f"    Training samples: {len(X_train):,}")

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X_train, y_train)

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions"""
        X_test = test_df[feature_cols].fillna(0)
        return self.model.predict(X_test)

    def get_feature_importance(self, feature_cols: List[str], top_n: int = 20) -> pd.DataFrame:
        """Get feature importance"""
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        return importance_df


class XGBoostModel(BaseModel):
    """XGBoost gradient boosting model"""

    def __init__(self, params: Dict = None):
        super().__init__("XGBoost")
        self.params = params or {
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbosity': 0
        }
        self.model = None

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train XGBoost model"""
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("Please install xgboost: pip install xgboost")

        X_train = train_df[feature_cols].fillna(0)
        y_train = train_df['target'].values

        print(f"  Training {self.name}...")
        print(f"    Features: {len(feature_cols)}")
        print(f"    Training samples: {len(X_train):,}")

        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X_train, y_train)

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions"""
        X_test = test_df[feature_cols].fillna(0)
        return self.model.predict(X_test)

    def get_feature_importance(self, feature_cols: List[str], top_n: int = 20) -> pd.DataFrame:
        """Get feature importance"""
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        return importance_df


class LSTMModel(BaseModel):
    """LSTM deep learning model for time series"""

    def __init__(self, sequence_length: int = 7, epochs: int = 50, batch_size: int = 32):
        super().__init__("LSTM")
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = None

    def create_sequences(self, data: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        sequences = []
        targets = []

        # Group by card to create sequences
        for card_id, group in data.groupby('カードID'):
            group = group.sort_values('日付')
            if len(group) < self.sequence_length + 1:
                continue

            features = group[feature_cols].fillna(0).values
            target_values = group['target'].values

            for i in range(len(group) - self.sequence_length):
                sequences.append(features[i:i + self.sequence_length])
                targets.append(target_values[i + self.sequence_length - 1])

        return np.array(sequences), np.array(targets)

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train LSTM model"""
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            raise ImportError("Please install tensorflow: pip install tensorflow")

        print(f"  Training {self.name}...")
        print(f"    Sequence length: {self.sequence_length} days")
        print(f"    Features: {len(feature_cols)}")

        # Create sequences
        X_train, y_train = self.create_sequences(train_df, feature_cols)

        if len(X_train) == 0:
            raise ValueError("Not enough data to create sequences")

        print(f"    Training sequences: {len(X_train):,}")
        print(f"    Sequence shape: {X_train.shape}")

        # Normalize features
        self.scaler = StandardScaler()
        X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
        X_train_scaled = self.scaler.fit_transform(X_train_reshaped)
        X_train = X_train_scaled.reshape(X_train.shape)

        # Build LSTM model
        self.model = keras.Sequential([
            layers.LSTM(64, activation='relu', return_sequences=True,
                       input_shape=(self.sequence_length, len(feature_cols))),
            layers.Dropout(0.2),
            layers.LSTM(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])

        self.model.compile(optimizer='adam', loss='mae', metrics=['mae'])

        # Train
        self.model.fit(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
            ]
        )

        print(f"    Training complete!")

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Make predictions"""
        predictions = []

        # Process each card separately
        for card_id, group in test_df.groupby('カードID'):
            group = group.sort_values('日付')

            if len(group) < self.sequence_length:
                # Fall back to lag_1 for cards with insufficient history
                predictions.extend(group['buy_price_lag_1d'].values)
                continue

            # Create sequences
            features = group[feature_cols].fillna(0).values

            for i in range(len(group)):
                if i < self.sequence_length - 1:
                    # Not enough history, use lag_1
                    predictions.append(group.iloc[i]['buy_price_lag_1d'])
                else:
                    # Create sequence
                    seq = features[max(0, i - self.sequence_length + 1):i + 1]

                    # Pad if necessary
                    if len(seq) < self.sequence_length:
                        padding = np.zeros((self.sequence_length - len(seq), len(feature_cols)))
                        seq = np.vstack([padding, seq])

                    # Normalize
                    seq_reshaped = seq.reshape(-1, seq.shape[-1])
                    seq_scaled = self.scaler.transform(seq_reshaped)
                    seq = seq_scaled.reshape(1, self.sequence_length, -1)

                    # Predict
                    pred = self.model.predict(seq, verbose=0)[0, 0]
                    predictions.append(pred)

        return np.array(predictions)


class EnsembleModel(BaseModel):
    """Ensemble of multiple models"""

    def __init__(self, models: List[BaseModel], weights: List[float] = None):
        super().__init__("Ensemble")
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)

    def train(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """Train all models in ensemble"""
        print(f"  Training {self.name} ({len(self.models)} models)...")
        for model in self.models:
            model.train(train_df, feature_cols)

    def predict(self, test_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Weighted average of predictions"""
        predictions = []
        for model, weight in zip(self.models, self.weights):
            pred = model.predict(test_df, feature_cols)
            predictions.append(pred * weight)

        return np.sum(predictions, axis=0)
