"""
Pokemon Card Price Prediction - ENHANCED Data Preprocessing Pipeline
Added: Pokemon group features, Series group features, Stock analysis
"""
import pandas as pd
import numpy as np
import re
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')
from card_name_parser_pruned import PokemonCardParserPruned

class PokemonDataPreprocessorEnhanced:
    """Enhanced preprocessor with group features"""

    def __init__(self, file_paths: List[str] = None):
        self.file_paths = file_paths or ['all_data_complete.csv']
        self.df = None

    def extract_series(self, card_id):
        """Extract series from card ID"""
        if pd.isna(card_id):
            return 'Unknown'

        card_id = str(card_id)

        series_patterns = [
            (r'^(SV\d+[A-Z]?)', 'SV'),
            (r'^(BW-P)', 'BW-P'),
            (r'^(XY-P)', 'XY-P'),
            (r'^(SM-P)', 'SM-P'),
            (r'^(S-P)', 'S-P'),
            (r'^(SV-P)', 'SV-P'),
            (r'^(P \d+/BW-P)', 'BW-P'),
            (r'^(P \d+/XY-P)', 'XY-P'),
            (r'^(P \d+/SM-P)', 'SM-P'),
            (r'^(P \d+/S-P)', 'S-P'),
            (r'^(P \d+/SV-P)', 'SV-P'),
            (r'^(PROMO)', 'PROMO'),
            (r'^(XY\d+)', 'XY'),
            (r'^(sm\d+[a-z]?)', 'SM'),
            (r'^(S\d+[a-z]?)', 'S'),
            (r'^(PR)', 'PR'),
            (r'^(AR)', 'AR'),
            (r'^(SAR)', 'SAR'),
            (r'^(SR)', 'SR'),
        ]

        for pattern, series_name in series_patterns:
            if re.match(pattern, card_id):
                return series_name

        return 'Other'

    def load_data(self) -> pd.DataFrame:
        """Load data from CSV files"""
        all_data = []

        for file_path in self.file_paths:
            print(f"Loading {file_path}...")
            df = pd.read_csv(file_path)
            df['日付'] = pd.to_datetime(df['日付'])
            all_data.append(df)
            print(f"  Loaded {len(df):,} records")

        self.df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal records loaded: {len(self.df):,}")
        print(f"Date range: {self.df['日付'].min()} to {self.df['日付'].max()}")
        return self.df

    def clean_data(self) -> pd.DataFrame:
        """Clean and prepare data"""
        print("\nCleaning data...")

        self.df = self.df.sort_values(['カードID', '日付']).reset_index(drop=True)

        initial_count = len(self.df)
        self.df = self.df[self.df['カードラッシュ買取'].notna()].copy()
        print(f"  Removed {initial_count - len(self.df):,} records with missing buy prices")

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
        """Create ALL features including NEW group features"""
        print("\nEngineering features...")

        # Parse card names
        print("  Parsing card names...")
        parser = PokemonCardParserPruned()
        self.df = parser.parse_dataframe(self.df)

        # Extract series
        print("  Extracting series information...")
        self.df['series'] = self.df['カードID'].apply(self.extract_series)

        # ========== NEW: POKEMON GROUP FEATURES ==========
        print("  Creating Pokemon group features...")

        # 1. Pokemon group statistics (calculated per date)
        pokemon_group_stats = self.df.groupby(['日付', 'parsed_pokemon_name']).agg({
            'カードラッシュ買取': ['mean', 'median', 'std', 'count'],
            'カードラッシュ在庫': 'mean'
        }).reset_index()

        pokemon_group_stats.columns = ['日付', 'parsed_pokemon_name',
                                       'pokemon_group_avg_price', 'pokemon_group_median_price',
                                       'pokemon_group_std_price', 'pokemon_group_variant_count',
                                       'pokemon_group_avg_stock']

        self.df = self.df.merge(pokemon_group_stats,
                                on=['日付', 'parsed_pokemon_name'],
                                how='left')

        # 2. Pokemon group price momentum (7-day change)
        self.df['pokemon_group_momentum_7d'] = self.df.groupby('parsed_pokemon_name')['pokemon_group_avg_price'].pct_change(7)

        # 3. Price rank within Pokemon group
        self.df['price_rank_in_pokemon_group'] = self.df.groupby(['日付', 'parsed_pokemon_name'])['カードラッシュ買取'].rank(ascending=False)
        self.df['price_percentile_in_pokemon_group'] = self.df.groupby(['日付', 'parsed_pokemon_name'])['カードラッシュ買取'].rank(pct=True)

        # 4. Price vs Pokemon group average
        self.df['price_vs_pokemon_group_ratio'] = self.df['カードラッシュ買取'] / (self.df['pokemon_group_avg_price'] + 1)

        print(f"    Added 9 Pokemon group features")

        # ========== NEW: SERIES GROUP FEATURES ==========
        print("  Creating series group features...")

        # 1. Series group statistics (calculated per date)
        series_group_stats = self.df.groupby(['日付', 'series']).agg({
            'カードラッシュ買取': ['mean', 'median', 'std'],
            'カードラッシュ在庫': 'mean',
            'カードID': 'count'
        }).reset_index()

        series_group_stats.columns = ['日付', 'series',
                                      'series_avg_price', 'series_median_price',
                                      'series_std_price', 'series_avg_stock',
                                      'series_card_count']

        self.df = self.df.merge(series_group_stats,
                               on=['日付', 'series'],
                               how='left')

        # 2. Series group price momentum (7-day change)
        self.df['series_momentum_7d'] = self.df.groupby('series')['series_avg_price'].pct_change(7)

        # 3. Price rank within series
        self.df['price_rank_in_series'] = self.df.groupby(['日付', 'series'])['カードラッシュ買取'].rank(ascending=False)
        self.df['price_percentile_in_series'] = self.df.groupby(['日付', 'series'])['カードラッシュ買取'].rank(pct=True)

        # 4. Price vs series average
        self.df['price_vs_series_ratio'] = self.df['カードラッシュ買取'] / (self.df['series_avg_price'] + 1)

        print(f"    Added 10 series group features")

        # ========== ENHANCED: STOCK FEATURES ==========
        print("  Creating enhanced stock features...")

        # 1. Stock velocity (rate of stock decrease)
        self.df['stock_change_1d'] = self.df.groupby('カードID')['カードラッシュ在庫'].diff(1)
        self.df['stock_velocity_3d'] = self.df.groupby('カードID')['カードラッシュ在庫'].diff(3) / 3

        # 2. Stock vs Pokemon group average
        self.df['stock_vs_pokemon_group_ratio'] = self.df['カードラッシュ在庫'] / (self.df['pokemon_group_avg_stock'] + 1)

        # 3. Stock vs series average
        self.df['stock_vs_series_ratio'] = self.df['カードラッシュ在庫'] / (self.df['series_avg_stock'] + 1)

        # 4. Low stock indicator (less than 3)
        self.df['is_low_stock'] = (self.df['カードラッシュ在庫'] < 3).astype(int)

        print(f"    Added 5 enhanced stock features")

        # ========== ENHANCED: PRICE SPREAD FEATURES ==========
        print("  Creating enhanced price spread features...")

        # 1. Spread vs Pokemon group (already have basic spread)
        pokemon_spread_avg = self.df.groupby(['日付', 'parsed_pokemon_name'])['price_spread_pct'].mean().reset_index()
        pokemon_spread_avg.columns = ['日付', 'parsed_pokemon_name', 'pokemon_group_avg_spread']
        self.df = self.df.merge(pokemon_spread_avg, on=['日付', 'parsed_pokemon_name'], how='left')

        self.df['spread_vs_pokemon_group'] = self.df['price_spread_pct'] - self.df['pokemon_group_avg_spread']

        # 2. Spread vs series
        series_spread_avg = self.df.groupby(['日付', 'series'])['price_spread_pct'].mean().reset_index()
        series_spread_avg.columns = ['日付', 'series', 'series_avg_spread']
        self.df = self.df.merge(series_spread_avg, on=['日付', 'series'], how='left')

        self.df['spread_vs_series'] = self.df['price_spread_pct'] - self.df['series_avg_spread']

        # 3. Spread trend
        self.df['spread_trend_3d'] = self.df.groupby('カードID')['price_spread_pct'].diff(3)

        print(f"    Added 5 enhanced spread features")

        # ========== ENHANCED: MERCARI FEATURES ==========
        print("  Creating enhanced Mercari features...")

        # Already have basic mercari_premium, add more
        # 1. Mercari sales velocity (change in sales count)
        self.df['mercari_sales_velocity_1d'] = self.df.groupby('カードID')['メルカリ販売数'].diff(1)
        self.df['mercari_sales_velocity_3d'] = self.df.groupby('カードID')['メルカリ販売数'].diff(3) / 3

        # 2. Mercari availability strength
        self.df['has_active_mercari_sales'] = (self.df['mercari_sales_velocity_1d'] > 0).astype(int)

        # 3. Mercari premium vs Pokemon group
        pokemon_mercari_avg = self.df.groupby(['日付', 'parsed_pokemon_name'])['mercari_premium'].mean().reset_index()
        pokemon_mercari_avg.columns = ['日付', 'parsed_pokemon_name', 'pokemon_group_mercari_premium']
        self.df = self.df.merge(pokemon_mercari_avg, on=['日付', 'parsed_pokemon_name'], how='left')

        self.df['mercari_premium_vs_group'] = self.df['mercari_premium'] - self.df['pokemon_group_mercari_premium']

        print(f"    Added 5 enhanced Mercari features")

        # ========== ORIGINAL FEATURES (keep all existing) ==========
        print("  Creating original features...")

        # One-hot encodings
        card_type_dummies = pd.get_dummies(self.df['parsed_card_type'], prefix='type')
        self.df = pd.concat([self.df, card_type_dummies], axis=1)

        rarity_dummies = pd.get_dummies(self.df['parsed_rarity'], prefix='rarity')
        self.df = pd.concat([self.df, rarity_dummies], axis=1)

        category_dummies = pd.get_dummies(self.df['parsed_card_category'], prefix='cat')
        self.df = pd.concat([self.df, category_dummies], axis=1)

        era_rarity_dummies = pd.get_dummies(self.df['era_rarity_combo'], prefix='era_rarity')
        self.df = pd.concat([self.df, era_rarity_dummies], axis=1)

        era_dummies = pd.get_dummies(self.df['parsed_card_era'], prefix='era')
        self.df = pd.concat([self.df, era_dummies], axis=1)

        trainer_char_dummies = pd.get_dummies(self.df['trainer_character'], prefix='trainer')
        self.df = pd.concat([self.df, trainer_char_dummies], axis=1)

        promo_dummies = pd.get_dummies(self.df['promo_type'], prefix='promo')
        self.df = pd.concat([self.df, promo_dummies], axis=1)

        art_dummies = pd.get_dummies(self.df['art_variant'], prefix='art')
        self.df = pd.concat([self.df, art_dummies], axis=1)

        foil_dummies = pd.get_dummies(self.df['foil_finish'], prefix='foil')
        self.df = pd.concat([self.df, foil_dummies], axis=1)

        evolution_dummies = pd.get_dummies(self.df['evolution_stage'], prefix='evo')
        self.df = pd.concat([self.df, evolution_dummies], axis=1)

        language_dummies = pd.get_dummies(self.df['language_region'], prefix='lang')
        self.df = pd.concat([self.df, language_dummies], axis=1)

        card_type_detail_dummies = pd.get_dummies(self.df['card_type_detailed'], prefix='cardtype')
        self.df = pd.concat([self.df, card_type_detail_dummies], axis=1)

        def categorize_stock(stock):
            if pd.isna(stock) or stock == 0:
                return 'out_of_stock'
            elif stock <= 2:
                return 'ultra_rare'
            elif stock <= 5:
                return 'rare'
            elif stock <= 10:
                return 'limited'
            elif stock <= 50:
                return 'available'
            else:
                return 'common'

        self.df['stock_tier'] = self.df['カードラッシュ在庫'].apply(categorize_stock)
        stock_dummies = pd.get_dummies(self.df['stock_tier'], prefix='stock')
        self.df = pd.concat([self.df, stock_dummies], axis=1)

        # Target encoding
        pokemon_counts = self.df['parsed_pokemon_name'].value_counts()
        frequent_pokemon = pokemon_counts[pokemon_counts >= 10].index
        pokemon_avg_prices = {}
        for pokemon in frequent_pokemon:
            mask = self.df['parsed_pokemon_name'] == pokemon
            avg_price = self.df.loc[mask, 'カードラッシュ買取'].mean()
            pokemon_avg_prices[pokemon] = avg_price
        self.df['pokemon_avg_price'] = self.df['parsed_pokemon_name'].map(pokemon_avg_prices).fillna(0)

        trainer_avg_prices = self.df[self.df['is_female_trainer'] == True].groupby('trainer_character')['カードラッシュ買取'].mean().to_dict()
        self.df['trainer_avg_price'] = self.df['trainer_character'].map(trainer_avg_prices).fillna(0)

        promo_avg_prices = self.df.groupby('promo_type')['カードラッシュ買取'].mean().to_dict()
        self.df['promo_avg_price'] = self.df['promo_type'].map(promo_avg_prices).fillna(0)

        art_avg_prices = self.df.groupby('art_variant')['カードラッシュ買取'].mean().to_dict()
        self.df['art_avg_price'] = self.df['art_variant'].map(art_avg_prices).fillna(0)

        foil_avg_prices = self.df.groupby('foil_finish')['カードラッシュ買取'].mean().to_dict()
        self.df['foil_avg_price'] = self.df['foil_finish'].map(foil_avg_prices).fillna(0)

        stock_avg_prices = self.df.groupby('stock_tier')['カードラッシュ買取'].mean().to_dict()
        self.df['stock_avg_price'] = self.df['stock_tier'].map(stock_avg_prices).fillna(0)

        era_rarity_avg_prices = self.df.groupby('era_rarity_combo')['カードラッシュ買取'].mean().to_dict()
        self.df['era_rarity_avg_price'] = self.df['era_rarity_combo'].map(era_rarity_avg_prices).fillna(0)

        self.df['rarity_percentile_in_era'] = self.df.groupby('parsed_card_era')['era_rarity_tier'].rank(pct=True)

        # Interaction features
        self.df['female_trainer_x_rarity'] = (self.df['is_female_trainer'].fillna(False).astype(int) * self.df['era_rarity_tier'])
        self.df['is_promo'] = (self.df['promo_type'] != 'regular').astype(int)
        self.df['promo_x_rarity'] = self.df['is_promo'] * self.df['era_rarity_tier']
        self.df['popularity_x_rarity'] = ((6 - self.df['pokemon_popularity_tier']) * self.df['era_rarity_tier'])
        self.df['combo_x_rarity'] = self.df['is_combo_card'] * self.df['era_rarity_tier']
        self.df['error_x_rarity'] = self.df['is_error_card'] * self.df['era_rarity_tier']
        self.df['stock_scarcity_x_popularity'] = ((self.df['stock_tier'] == 'out_of_stock').astype(int) * (6 - self.df['pokemon_popularity_tier']))

        # Variant features
        pokemon_variant_counts = self.df.groupby('parsed_pokemon_name')['カードID'].nunique().to_dict()
        self.df['num_variants_exist'] = self.df['parsed_pokemon_name'].map(pokemon_variant_counts).fillna(1)

        pokemon_card_avg = self.df.groupby('カードID')['カードラッシュ買取'].mean().reset_index()
        pokemon_card_avg.columns = ['カードID', 'card_avg_price']
        self.df = self.df.merge(pokemon_card_avg, on='カードID', how='left')

        self.df['variant_rarity_rank'] = self.df.groupby('parsed_pokemon_name')['card_avg_price'].rank(method='dense', ascending=False).fillna(1)
        self.df['variant_rank_x_popularity'] = self.df['variant_rarity_rank'] * (6 - self.df['pokemon_popularity_tier'])

        # Seasonal
        self.df['month'] = pd.to_datetime(self.df['日付']).dt.month
        self.df['quarter'] = pd.to_datetime(self.df['日付']).dt.quarter
        self.df['is_holiday_season'] = self.df['month'].isin([11, 12, 1]).astype(int)
        self.df['is_tournament_season'] = self.df['month'].isin([3, 6, 9]).astype(int)

        # Mercari basic
        self.df['has_mercari_sales'] = (self.df['メルカリ販売数'] > 0).astype(int)
        self.df['mercari_premium'] = (self.df['メルカリ平均'] / (self.df['カードラッシュ買取'] + 1)).fillna(0).clip(0, 10)

        # Out of stock tracking
        self.df['is_out_of_stock'] = (self.df['カードラッシュ在庫'] == 0).astype(int)
        self.df['consecutive_days_out_of_stock'] = self.df.groupby('カードID')['is_out_of_stock'].transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumsum())

        # Target variable
        self.df['target'] = self.df.groupby('カードID')['カードラッシュ買取'].shift(-1)

        # Lag features
        for lag in [1, 2, 3, 7]:
            self.df[f'buy_price_lag_{lag}d'] = self.df.groupby('カードID')['カードラッシュ買取'].shift(lag)
            self.df[f'sell_price_lag_{lag}d'] = self.df.groupby('カードID')['カードラッシュ販売'].shift(lag)

        # Rolling statistics
        for window in [3, 7]:
            self.df[f'buy_price_ma_{window}d'] = self.df.groupby('カードID')['カードラッシュ買取'].transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            self.df[f'buy_price_std_{window}d'] = self.df.groupby('カードID')['カードラッシュ買取'].transform(lambda x: x.rolling(window=window, min_periods=1).std())

        # Price changes
        self.df['price_change_1d'] = self.df.groupby('カードID')['カードラッシュ買取'].diff(1)
        self.df['price_change_pct_1d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(1)
        self.df['price_change_pct_3d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(3)
        self.df['price_change_pct_7d'] = self.df.groupby('カードID')['カードラッシュ買取'].pct_change(7)

        self.df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # EMA
        self.df['buy_price_ema'] = self.df.groupby('カードID')['カードラッシュ買取'].transform(lambda x: x.ewm(span=3, adjust=False).mean())

        # Card-level stats
        card_stats = self.df.groupby('カードID')['カードラッシュ買取'].agg([
            ('avg_price_lifetime', 'mean'),
            ('std_price_lifetime', 'std'),
            ('min_price_lifetime', 'min'),
            ('max_price_lifetime', 'max')
        ]).reset_index()
        self.df = self.df.merge(card_stats, on='カードID', how='left')

        self.df['price_stability'] = self.df['std_price_lifetime'] / (self.df['avg_price_lifetime'] + 1)
        self.df['price_momentum_3d'] = (self.df['カードラッシュ買取'] - self.df['buy_price_lag_3d']) / (self.df['buy_price_lag_3d'] + 1)

        # Trend
        def calculate_trend(series):
            if len(series) < 2:
                return 0
            x = np.arange(len(series))
            if series.std() == 0:
                return 0
            return np.polyfit(x, series, 1)[0]

        self.df['price_trend_7d'] = self.df.groupby('カードID')['カードラッシュ買取'].transform(lambda x: x.rolling(window=7, min_periods=2).apply(calculate_trend, raw=False))

        # Time features
        self.df['day_of_week'] = self.df['日付'].dt.dayofweek
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
        self.df['days_from_start'] = (self.df['日付'] - self.df['日付'].min()).dt.days

        card_first_date = self.df.groupby('カードID')['日付'].min().reset_index()
        card_first_date.columns = ['カードID', 'first_appearance']
        self.df = self.df.merge(card_first_date, on='カードID', how='left')
        self.df['days_since_first_appearance'] = (self.df['日付'] - self.df['first_appearance']).dt.days

        # Market features
        daily_market = self.df.groupby('日付')['カードラッシュ買取'].agg([
            ('market_median_price', 'median'),
            ('market_mean_price', 'mean')
        ]).reset_index()
        self.df = self.df.merge(daily_market, on='日付', how='left')

        self.df['price_vs_market_ratio'] = self.df['カードラッシュ買取'] / (self.df['market_median_price'] + 1)

        # Category encoding
        category_avg = self.df.groupby('カテゴリ')['カードラッシュ買取'].mean().reset_index()
        category_avg.columns = ['カテゴリ', 'category_avg_price']
        self.df = self.df.merge(category_avg, on='カテゴリ', how='left')

        # Spread
        self.df['price_spread'] = self.df['カードラッシュ販売'] - self.df['カードラッシュ買取']
        self.df['price_spread_pct'] = self.df['price_spread'] / (self.df['カードラッシュ買取'] + 1)

        print(f"  Created {len(self.df.columns)} total features")

        # Remove rows without target
        initial_count = len(self.df)
        self.df = self.df[self.df['target'].notna()].copy()
        print(f"  Removed {initial_count - len(self.df):,} records without target")

        return self.df

    def prepare_train_test_split(self, train_end_date: str, val_end_date: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data"""
        train_df = self.df[self.df['日付'] <= train_end_date].copy()
        val_df = self.df[(self.df['日付'] > train_end_date) & (self.df['日付'] <= val_end_date)].copy()
        test_df = self.df[self.df['日付'] > val_end_date].copy()

        print(f"\nTrain/Val/Test Split:")
        print(f"  Train: {len(train_df):,} records")
        print(f"  Val:   {len(val_df):,} records")
        print(f"  Test:  {len(test_df):,} records")

        return train_df, val_df, test_df

    def get_feature_columns(self) -> List[str]:
        """Return feature columns"""
        exclude_cols = ['日付', 'カードID', 'カード名', 'カテゴリ', '備考', 'target',
                       'first_appearance', 'カードラッシュ買取', 'カードラッシュ販売',
                       'カードラッシュ在庫', 'メルカリ平均', 'メルカリ販売数',
                       'parsed_card_type', 'parsed_rarity', 'parsed_card_category',
                       'parsed_pokemon_name', 'parsed_card_era', 'era_rarity_combo',
                       'trainer_character', 'promo_type', 'art_variant',
                       'foil_finish', 'evolution_stage', 'language_region',
                       'card_type_detailed', 'stock_tier', 'card_avg_price',
                       'is_out_of_stock', 'series']

        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        return feature_cols

    def run_pipeline(self, train_end_date='2025-11-02', val_end_date='2025-11-03'):
        """Run complete pipeline"""
        print("="*80)
        print("POKEMON CARD PRICE PREDICTION - ENHANCED PREPROCESSING")
        print("="*80)

        self.load_data()
        self.clean_data()
        self.engineer_features()

        train_df, val_df, test_df = self.prepare_train_test_split(train_end_date, val_end_date)
        feature_cols = self.get_feature_columns()

        print(f"\n{'='*80}")
        print(f"TOTAL FEATURES: {len(feature_cols)}")
        print(f"{'='*80}\n")

        return train_df, val_df, test_df, feature_cols


if __name__ == "__main__":
    preprocessor = PokemonDataPreprocessorEnhanced()
    train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline()

    print("Saving enhanced data...")
    train_df.to_csv('train_data_enhanced_v2.csv', index=False)
    val_df.to_csv('val_data_enhanced_v2.csv', index=False)
    test_df.to_csv('test_data_enhanced_v2.csv', index=False)
    print("Done! Saved train/val/test_data_enhanced_v2.csv")
    print(f"\nNew features added: ~34 group/stock/spread/mercari features")
