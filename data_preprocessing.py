"""
Pokemon Card Price Prediction - Data Preprocessing Pipeline
"""
import pandas as pd
import numpy as np
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')
from card_name_parser_pruned import PokemonCardParserPruned

class PokemonDataPreprocessor:
    """Handles data loading, cleaning, and feature engineering"""

    def __init__(self, file_paths: List[str]):
        self.file_paths = file_paths
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """Load all sheets from Excel files"""
        all_data = []

        for file_path in self.file_paths:
            excel_file = pd.ExcelFile(file_path)
            # Only load sheets that start with date format
            date_sheets = [s for s in excel_file.sheet_names if s.startswith('2025-')]

            print(f"Loading {file_path}...")
            for sheet in date_sheets:
                df = pd.read_excel(file_path, sheet_name=sheet)
                df['日付'] = pd.to_datetime(df['日付'])
                all_data.append(df)
                print(f"  Loaded {sheet}: {len(df)} records")

        self.df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal records loaded: {len(self.df):,}")
        print(f"Date range: {self.df['日付'].min()} to {self.df['日付'].max()}")
        return self.df

    def clean_data(self) -> pd.DataFrame:
        """Clean and prepare data"""
        print("\nCleaning data...")

        # Sort by card and date
        self.df = self.df.sort_values(['カードID', '日付']).reset_index(drop=True)

        # Remove cards with missing buy prices (our target)
        initial_count = len(self.df)
        self.df = self.df[self.df['カードラッシュ買取'].notna()].copy()
        print(f"  Removed {initial_count - len(self.df):,} records with missing buy prices")

        # Filter out cards that appear in fewer than 3 days (not enough for time series)
        card_counts = self.df.groupby('カードID')['日付'].nunique()
        valid_cards = card_counts[card_counts >= 3].index
        self.df = self.df[self.df['カードID'].isin(valid_cards)].copy()
        print(f"  Kept cards with 3+ days of data: {len(valid_cards):,} cards")

        # Fill missing values
        self.df['カードラッシュ販売'] = self.df['カードラッシュ販売'].fillna(0)
        self.df['カードラッシュ在庫'] = self.df['カードラッシュ在庫'].fillna(0)
        self.df['メルカリ平均'] = self.df['メルカリ平均'].fillna(0)
        self.df['メルカリ販売数'] = self.df['メルカリ販売数'].fillna(0)

        print(f"  Final dataset: {len(self.df):,} records, {self.df['カードID'].nunique():,} unique cards")
        return self.df

    def engineer_features(self) -> pd.DataFrame:
        """Create lag features, rolling statistics, and other predictive features"""
        print("\nEngineering features...")

        # ========== ADD THIS SECTION START ==========
        # Parse card names for categorical features
        print("  Parsing card names...")
        parser = PokemonCardParserPruned()
        self.df = parser.parse_dataframe(self.df)
        
        # One-hot encode card types
        card_type_dummies = pd.get_dummies(self.df['parsed_card_type'], prefix='type')
        self.df = pd.concat([self.df, card_type_dummies], axis=1)
        
        # One-hot encode rarities
        rarity_dummies = pd.get_dummies(self.df['parsed_rarity'], prefix='rarity')
        self.df = pd.concat([self.df, rarity_dummies], axis=1)
        
        # One-hot encode categories
        category_dummies = pd.get_dummies(self.df['parsed_card_category'], prefix='cat')
        self.df = pd.concat([self.df, category_dummies], axis=1)
        
        # Target encoding for Pokemon names (only frequent ones to avoid overfitting)
        pokemon_counts = self.df['parsed_pokemon_name'].value_counts()
        frequent_pokemon = pokemon_counts[pokemon_counts >= 10].index
        
        pokemon_avg_prices = {}
        for pokemon in frequent_pokemon:
            mask = self.df['parsed_pokemon_name'] == pokemon
            avg_price = self.df.loc[mask, 'カードラッシュ買取'].mean()
            pokemon_avg_prices[pokemon] = avg_price
        
        self.df['pokemon_avg_price'] = self.df['parsed_pokemon_name'].map(pokemon_avg_prices).fillna(0)
        
        print(f"    Added {len(card_type_dummies.columns)} card type features")
        print(f"    Added {len(rarity_dummies.columns)} rarity features")
        print(f"    Added {len(category_dummies.columns)} category features")
        print(f"    Added Pokemon average price encoding")
        # ========== ADD THIS SECTION END ==========


        # Target variable: next day buy price
        self.df['target'] = self.df.groupby('カードID')['カードラッシュ買取'].shift(-1)

        # Lag features (previous days prices)
        for lag in [1, 2, 3, 7]:
            self.df[f'buy_price_lag_{lag}d'] = self.df.groupby('カードID')['カードラッシュ買取'].shift(lag)
            self.df[f'sell_price_lag_{lag}d'] = self.df.groupby('カードID')['カードラッシュ販売'].shift(lag)

        # Rolling statistics (moving averages and volatility)
        for window in [3, 7]:
            self.df[f'buy_price_ma_{window}d'] = (
                self.df.groupby('カードID')['カードラッシュ買取']
                .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            )
            self.df[f'buy_price_std_{window}d'] = (
                self.df.groupby('カードID')['カードラッシュ買取']
                .transform(lambda x: x.rolling(window=window, min_periods=1).std())
            )

        # Price change features
        self.df['price_change_1d'] = self.df.groupby('カードID')['カードラッシュ買取'].diff(1)
        self.df['price_change_pct_1d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(1)
        self.df['price_change_pct_3d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(3)
        self.df['price_change_pct_7d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(7)

        # Replace inf values from pct_change
        self.df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Exponential moving average
        self.df['buy_price_ema'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.ewm(span=3, adjust=False).mean())
        )

        # Card-level aggregate features
        card_stats = self.df.groupby('カードID')['カードラッシュ買取'].agg([
            ('avg_price_lifetime', 'mean'),
            ('std_price_lifetime', 'std'),
            ('min_price_lifetime', 'min'),
            ('max_price_lifetime', 'max')
        ]).reset_index()
        self.df = self.df.merge(card_stats, on='カードID', how='left')

        # Price stability ratio
        self.df['price_stability'] = self.df['std_price_lifetime'] / (self.df['avg_price_lifetime'] + 1)

        # Price momentum
        self.df['price_momentum_3d'] = (
            (self.df['カードラッシュ買取'] - self.df['buy_price_lag_3d']) /
            (self.df['buy_price_lag_3d'] + 1)
        )

        # Trend features (linear regression slope over last 7 days)
        def calculate_trend(series):
            if len(series) < 2:
                return 0
            x = np.arange(len(series))
            if series.std() == 0:
                return 0
            return np.polyfit(x, series, 1)[0]

        self.df['price_trend_7d'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.rolling(window=7, min_periods=2).apply(calculate_trend, raw=False))
        )

        # Time-based features
        self.df['day_of_week'] = self.df['日付'].dt.dayofweek
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
        self.df['days_from_start'] = (self.df['日付'] - self.df['日付'].min()).dt.days

        # Card appearance features
        card_first_date = self.df.groupby('カードID')['日付'].min().reset_index()
        card_first_date.columns = ['カードID', 'first_appearance']
        self.df = self.df.merge(card_first_date, on='カードID', how='left')
        self.df['days_since_first_appearance'] = (self.df['日付'] - self.df['first_appearance']).dt.days

        # Market-level features (daily aggregates)
        daily_market = self.df.groupby('日付')['カードラッシュ買取'].agg([
            ('market_median_price', 'median'),
            ('market_mean_price', 'mean')
        ]).reset_index()
        self.df = self.df.merge(daily_market, on='日付', how='left')

        # Card price vs market ratio
        self.df['price_vs_market_ratio'] = self.df['カードラッシュ買取'] / (self.df['market_median_price'] + 1)

        # Category encoding (target encoding - average price per category)
        category_avg = self.df.groupby('カテゴリ')['カードラッシュ買取'].mean().reset_index()
        category_avg.columns = ['カテゴリ', 'category_avg_price']
        self.df = self.df.merge(category_avg, on='カテゴリ', how='left')

        # Spread (sell - buy price)
        self.df['price_spread'] = self.df['カードラッシュ販売'] - self.df['カードラッシュ買取']
        self.df['price_spread_pct'] = self.df['price_spread'] / (self.df['カードラッシュ買取'] + 1)

        print(f"  Created {len(self.df.columns)} total features")

        # Remove rows where target is missing (last day of each card)
        initial_count = len(self.df)
        self.df = self.df[self.df['target'].notna()].copy()
        print(f"  Removed {initial_count - len(self.df):,} records without target (last observation per card)")

        return self.df

    def prepare_train_test_split(self, train_end_date: str, val_end_date: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets based on dates"""
        train_df = self.df[self.df['日付'] <= train_end_date].copy()
        val_df = self.df[(self.df['日付'] > train_end_date) & (self.df['日付'] <= val_end_date)].copy()
        test_df = self.df[self.df['日付'] > val_end_date].copy()

        print(f"\nTrain/Val/Test Split:")
        print(f"  Train: {len(train_df):,} records ({train_df['日付'].min()} to {train_df['日付'].max()})")
        print(f"  Val:   {len(val_df):,} records ({val_df['日付'].min()} to {val_df['日付'].max()})")
        print(f"  Test:  {len(test_df):,} records ({test_df['日付'].min()} to {test_df['日付'].max()})")

        return train_df, val_df, test_df

    def get_feature_columns(self) -> List[str]:
        """Return list of feature columns for modeling"""
        exclude_cols = ['日付', 'カードID', 'カード名', 'カテゴリ', '備考', 'target',
                    'first_appearance', 'カードラッシュ買取', 'カードラッシュ販売',
                    'カードラッシュ在庫', 'メルカリ平均', 'メルカリ販売数',
                    'parsed_card_type', 'parsed_rarity', 'parsed_card_category',
                    'parsed_pokemon_name', 'parsed_card_era']  # Exclude raw categorical columns

        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        return feature_cols

    def run_pipeline(self, train_end_date='2025-11-02', val_end_date='2025-11-03'):
        """Run complete preprocessing pipeline"""
        print("="*80)
        print("POKEMON CARD PRICE PREDICTION - DATA PREPROCESSING PIPELINE")
        print("="*80)

        self.load_data()
        self.clean_data()
        self.engineer_features()

        train_df, val_df, test_df = self.prepare_train_test_split(train_end_date, val_end_date)
        feature_cols = self.get_feature_columns()

        print(f"\n{'='*80}")
        print(f"Feature columns ({len(feature_cols)}):")
        for i, col in enumerate(feature_cols, 1):
            print(f"  {i:2d}. {col}")

        print(f"\n{'='*80}")
        print("PREPROCESSING COMPLETE!")
        print(f"{'='*80}\n")

        return train_df, val_df, test_df, feature_cols


if __name__ == "__main__":
    # Example usage
    file_paths = [
        "pokemon_card_prices_2025-11-04.xlsx"  # Or whatever your latest file is named
    ]

    preprocessor = PokemonDataPreprocessor(file_paths)
    train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline()

    # Save processed data
    print("Saving processed data...")
    train_df.to_csv('train_data_enhanced.csv', index=False)  # Changed name
    val_df.to_csv('val_data_enhanced.csv', index=False)      # Changed name
    test_df.to_csv('test_data_enhanced.csv', index=False)    # Changed name
    print("Done! Saved train_data_enhanced.csv, val_data_enhanced.csv, test_data_enhanced.csv")
