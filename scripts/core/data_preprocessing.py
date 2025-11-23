"""
Pokemon Card Price Prediction - Data Preprocessing Pipeline
"""
import pandas as pd
import numpy as np
from typing import List, Tuple
import warnings
import sys
import io
warnings.filterwarnings('ignore')

# Fix Windows encoding (only if not already wrapped)
if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer') and not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from card_name_parser_pruned import PokemonCardParserPruned
from pack_classifier import PackClassifier

class PokemonDataPreprocessor:
    """Handles data loading, cleaning, and feature engineering"""

    def __init__(self, file_paths: List[str] = None):
        self.file_paths = file_paths or ['all_data_complete.csv']
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """Load data from CSV or Excel files"""
        all_data = []

        for file_path in self.file_paths:
            print(f"Loading {file_path}...")

            if file_path.endswith('.csv'):
                # Load CSV directly
                df = pd.read_csv(file_path)
                df['日付'] = pd.to_datetime(df['日付'])
                all_data.append(df)
                print(f"  Loaded {len(df):,} records")

            elif file_path.endswith('.xlsx'):
                # Load Excel (legacy support)
                excel_file = pd.ExcelFile(file_path)
                date_sheets = [s for s in excel_file.sheet_names if s.startswith('2025-')]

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
        
        # NOTE: Target encoding will be computed later in run_pipeline()
        # using ONLY training data to prevent data leakage
        # Placeholder column - will be filled with train-based values
        self.df['pokemon_avg_price'] = 0  # Will be updated after train/test split
        
        print(f"    Added {len(card_type_dummies.columns)} card type features")
        print(f"    Added {len(rarity_dummies.columns)} rarity features")
        print(f"    Added {len(category_dummies.columns)} category features")
        print(f"    Added Pokemon average price encoding")

        # ========== PACK CLASSIFICATION FEATURES START ==========
        print("  Classifying by pack/set...")
        pack_classifier = PackClassifier()
        self.df = pack_classifier.classify_pack(self.df)
        self.df = pack_classifier.create_pack_features(self.df)
        print(f"    Added pack/set classification features")
        print(f"    is_top_rarity: {self.df['is_top_rarity'].sum():,} cards are pack's top rarity")

        # ========== PACK RELEASE DATE FEATURES ==========
        print("  Creating pack release date features...")

        # Convert pack_release_date to datetime
        self.df['pack_release_datetime'] = pd.to_datetime(
            self.df['pack_release_date'], format='%Y-%m', errors='coerce'
        )

        # Calculate days since pack release
        self.df['days_since_pack_release'] = (
            self.df['日付'] - self.df['pack_release_datetime']
        ).dt.days

        # Fill NaN with a large value for unknown packs (treat as old)
        self.df['days_since_pack_release'] = self.df['days_since_pack_release'].fillna(3650)  # ~10 years

        # Pack age tier (categorical)
        def categorize_pack_age(days):
            if pd.isna(days) or days < 0:
                return 'unknown'
            elif days <= 30:
                return 'new_release'      # 신규 출시 (높은 변동성)
            elif days <= 90:
                return 'recent'           # 최신 (중간 변동)
            elif days <= 365:
                return 'stable'           # 안정기
            elif days <= 1095:
                return 'mature'           # 성숙기 (1-3년)
            else:
                return 'vintage'          # 빈티지 (3년+, 수집 가치)

        self.df['pack_age_tier'] = self.df['days_since_pack_release'].apply(categorize_pack_age)

        # One-hot encode pack age tiers
        pack_age_dummies = pd.get_dummies(self.df['pack_age_tier'], prefix='pack_age')
        self.df = pd.concat([self.df, pack_age_dummies], axis=1)

        # Binary flags for specific age ranges
        self.df['is_new_release'] = (self.df['days_since_pack_release'] <= 30).astype(int)
        self.df['is_recent_release'] = (self.df['days_since_pack_release'] <= 90).astype(int)
        self.df['is_vintage'] = (self.df['days_since_pack_release'] > 1095).astype(int)

        # Log transform of days (to handle wide range)
        self.df['log_days_since_release'] = np.log1p(self.df['days_since_pack_release'].clip(lower=0))

        # Interaction: new release × rarity (new high rarity = high volatility)
        self.df['new_release_x_rarity'] = self.df['is_new_release'] * self.df['era_rarity_tier']

        # Interaction: vintage × rarity (vintage high rarity = collector value)
        self.df['vintage_x_rarity'] = self.df['is_vintage'] * self.df['era_rarity_tier']

        print(f"    Added days_since_pack_release (mean: {self.df['days_since_pack_release'].mean():.0f} days)")
        print(f"    Added pack_age_tier: {self.df['pack_age_tier'].value_counts().to_dict()}")
        print(f"    Added {len(pack_age_dummies.columns)} pack age tier features")
        print(f"    Added is_new_release, is_recent_release, is_vintage flags")
        print(f"    Added new_release_x_rarity, vintage_x_rarity interactions")

        # Clean up temporary column
        self.df = self.df.drop(columns=['pack_release_datetime'])
        # ========== PACK CLASSIFICATION FEATURES END ==========

        # ========== ERA-RARITY INTERACTION FEATURES START ==========
        print("  Creating era-rarity interaction features...")

        # 1. One-hot encode era-rarity combinations
        # This allows the model to learn "XY_RR is different from SV_RR"
        era_rarity_dummies = pd.get_dummies(self.df['era_rarity_combo'], prefix='era_rarity')
        self.df = pd.concat([self.df, era_rarity_dummies], axis=1)
        print(f"    Added {len(era_rarity_dummies.columns)} era-rarity combination features")

        # 2. Use the era_rarity_tier directly as a numeric feature
        # This is already created by the parser
        print(f"    Added era_rarity_tier (numeric rarity ranking within era)")

        # 3. Target encoding placeholder - will be computed from train data only
        self.df['era_rarity_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added era_rarity_avg_price (placeholder - computed from train data)")

        # 4. Rarity percentile within era
        # Calculate what percentile this card is within its era
        self.df['rarity_percentile_in_era'] = self.df.groupby('parsed_card_era')['era_rarity_tier'].rank(pct=True)
        print(f"    Added rarity_percentile_in_era")

        # 5. One-hot encode eras
        era_dummies = pd.get_dummies(self.df['parsed_card_era'], prefix='era')
        self.df = pd.concat([self.df, era_dummies], axis=1)
        print(f"    Added {len(era_dummies.columns)} era features")

        # ========== ERA-RARITY INTERACTION FEATURES END ==========

        # ========== NEW PRICING FACTOR FEATURES START ==========
        print("  Creating pricing factor features...")

        # 1. Female trainer features (HUGE price impact!)
        # is_female_trainer is already boolean, keep as is
        print(f"    Added is_female_trainer (boolean)")

        # One-hot encode trainer characters
        trainer_char_dummies = pd.get_dummies(self.df['trainer_character'], prefix='trainer')
        self.df = pd.concat([self.df, trainer_char_dummies], axis=1)
        print(f"    Added {len(trainer_char_dummies.columns)} trainer character features")

        # Target encoding placeholder - will be computed from train data only
        self.df['trainer_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added trainer_avg_price (placeholder - computed from train data)")

        # 2. Promo type features (HIGH price impact!)
        promo_dummies = pd.get_dummies(self.df['promo_type'], prefix='promo')
        self.df = pd.concat([self.df, promo_dummies], axis=1)
        print(f"    Added {len(promo_dummies.columns)} promo type features")

        # Target encoding placeholder - will be computed from train data only
        self.df['promo_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added promo_avg_price (placeholder - computed from train data)")

        # 3. Art variant features (MEDIUM-HIGH price impact!)
        art_dummies = pd.get_dummies(self.df['art_variant'], prefix='art')
        self.df = pd.concat([self.df, art_dummies], axis=1)
        print(f"    Added {len(art_dummies.columns)} art variant features")

        # Target encoding placeholder - will be computed from train data only
        self.df['art_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added art_avg_price (placeholder - computed from train data)")

        # 4. Pokemon popularity tier (already numeric 1-5, keep as is)
        print(f"    Added pokemon_popularity_tier (1=ultra popular, 5=common)")

        # Interaction: female_trainer × rarity (female SR worth WAY more than male SR)
        self.df['female_trainer_x_rarity'] = (
            self.df['is_female_trainer'].fillna(False).astype(int) *
            self.df['era_rarity_tier']
        )
        print(f"    Added female_trainer_x_rarity (interaction feature)")

        # Interaction: promo × rarity (sealed SR worth more than regular SR)
        self.df['is_promo'] = (self.df['promo_type'] != 'regular').astype(int)
        self.df['promo_x_rarity'] = self.df['is_promo'] * self.df['era_rarity_tier']
        print(f"    Added promo_x_rarity (interaction feature)")

        # Interaction: popularity × rarity (Charizard SR >> random Pokemon SR)
        self.df['popularity_x_rarity'] = (
            (6 - self.df['pokemon_popularity_tier']) *  # Invert so higher = more popular
            self.df['era_rarity_tier']
        )
        print(f"    Added popularity_x_rarity (interaction feature)")

        # ========== NEW PRICING FACTOR FEATURES END ==========
        # ========== ADD THIS SECTION END ==========

        # ========== ADDITIONAL PRICING FACTORS START ==========
        print("  Creating additional pricing factor features...")

        # 1. Combo card features (10x impact!)
        self.df['is_combo_card'] = self.df['is_combo_card'].fillna(False).astype(int)
        self.df['num_cards_in_combo'] = self.df['num_cards_in_combo'].fillna(1)
        print(f"    Added combo card features (found {self.df['is_combo_card'].sum()} combo cards)")

        # 2. Foil finish one-hot encoding (20x impact!)
        foil_dummies = pd.get_dummies(self.df['foil_finish'], prefix='foil')
        self.df = pd.concat([self.df, foil_dummies], axis=1)
        self.df['foil_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added {len(foil_dummies.columns)} foil finish features")

        # 3. Error card indicator (1000x impact!!!)
        self.df['is_error_card'] = self.df['is_error_card'].fillna(False).astype(int)
        print(f"    Added error card feature (found {self.df['is_error_card'].sum()} error cards)")

        # 4. Name complexity (77x impact!)
        # Already numeric 1-4, just ensure no NaN
        self.df['name_complexity_tier'] = self.df['name_complexity_tier'].fillna(1)
        print(f"    Added name complexity feature")

        # 5. Evolution stage one-hot encoding (2x impact)
        evolution_dummies = pd.get_dummies(self.df['evolution_stage'], prefix='evo')
        self.df = pd.concat([self.df, evolution_dummies], axis=1)
        print(f"    Added {len(evolution_dummies.columns)} evolution stage features")

        # 6. Language/region one-hot encoding
        language_dummies = pd.get_dummies(self.df['language_region'], prefix='lang')
        self.df = pd.concat([self.df, language_dummies], axis=1)
        print(f"    Added {len(language_dummies.columns)} language region features")

        # 7. Card type detailed one-hot encoding
        card_type_detail_dummies = pd.get_dummies(self.df['card_type_detailed'], prefix='cardtype')
        self.df = pd.concat([self.df, card_type_detail_dummies], axis=1)
        print(f"    Added {len(card_type_detail_dummies.columns)} detailed card type features")

        # 8. Stock availability features (30x impact!)
        # Categorize stock levels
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
        self.df['stock_avg_price'] = 0  # Will be updated after train/test split
        print(f"    Added {len(stock_dummies.columns)} stock availability features")

        # Calculate consecutive days out of stock
        self.df['is_out_of_stock'] = (self.df['カードラッシュ在庫'] == 0).astype(int)
        self.df['consecutive_days_out_of_stock'] = (
            self.df.groupby('カードID')['is_out_of_stock']
            .transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumsum())
        )
        print(f"    Added consecutive days out of stock feature")

        # 9. Variant rarity ranking (500,000x range!)
        # Count number of variants per Pokemon
        pokemon_variant_counts = self.df.groupby('parsed_pokemon_name')['カードID'].nunique().to_dict()
        self.df['num_variants_exist'] = self.df['parsed_pokemon_name'].map(pokemon_variant_counts).fillna(1)

        # Calculate rarity rank within Pokemon variants (by average price)
        pokemon_card_avg = self.df.groupby('カードID')['カードラッシュ買取'].mean().reset_index()
        pokemon_card_avg.columns = ['カードID', 'card_avg_price']
        self.df = self.df.merge(pokemon_card_avg, on='カードID', how='left')

        self.df['variant_rarity_rank'] = (
            self.df.groupby('parsed_pokemon_name')['card_avg_price']
            .rank(method='dense', ascending=False)
            .fillna(1)
        )
        print(f"    Added variant rarity ranking features")

        # 10. Seasonal patterns
        self.df['month'] = pd.to_datetime(self.df['日付']).dt.month
        self.df['quarter'] = pd.to_datetime(self.df['日付']).dt.quarter
        self.df['is_holiday_season'] = self.df['month'].isin([11, 12, 1]).astype(int)  # Nov-Jan
        self.df['is_tournament_season'] = self.df['month'].isin([3, 6, 9]).astype(int)  # Mar, Jun, Sep
        print(f"    Added seasonal pattern features")

        # 11. Mercari market features
        self.df['has_mercari_sales'] = (self.df['メルカリ販売数'] > 0).astype(int)
        self.df['mercari_premium'] = (
            self.df['メルカリ平均'] / (self.df['カードラッシュ買取'] + 1)
        ).fillna(0)
        # Cap extreme values
        self.df['mercari_premium'] = self.df['mercari_premium'].clip(0, 10)
        print(f"    Added Mercari market features")

        # 12. Interaction features for new factors
        self.df['combo_x_rarity'] = self.df['is_combo_card'] * self.df['era_rarity_tier']
        self.df['error_x_rarity'] = self.df['is_error_card'] * self.df['era_rarity_tier']
        self.df['stock_scarcity_x_popularity'] = (
            (self.df['stock_tier'] == 'out_of_stock').astype(int) *
            (6 - self.df['pokemon_popularity_tier'])
        )
        self.df['variant_rank_x_popularity'] = (
            self.df['variant_rarity_rank'] *
            (6 - self.df['pokemon_popularity_tier'])
        )
        print(f"    Added 4 interaction features")

        print(f"  Added {len(foil_dummies.columns) + len(evolution_dummies.columns) + len(language_dummies.columns) + len(card_type_detail_dummies.columns) + len(stock_dummies.columns) + 17} additional features")
        # ========== ADDITIONAL PRICING FACTORS END ==========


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

        # ========== TIME-AWARE CARD STATISTICS (NO DATA LEAKAGE) ==========
        # Use expanding window with shift to only include PAST data, not current or future
        print("  Creating time-aware card statistics (no data leakage)...")

        # Sort by card and date to ensure correct temporal ordering
        self.df = self.df.sort_values(['カードID', '日付']).reset_index(drop=True)

        # Expanding mean - average of all PAST prices (shift to exclude current day)
        self.df['avg_price_so_far'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.expanding().mean().shift(1))
        )

        # Expanding std - std of all PAST prices
        self.df['std_price_so_far'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.expanding().std().shift(1))
        )

        # Expanding min - min of all PAST prices
        self.df['min_price_so_far'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.expanding().min().shift(1))
        )

        # Expanding max - max of all PAST prices
        self.df['max_price_so_far'] = (
            self.df.groupby('カードID')['カードラッシュ買取']
            .transform(lambda x: x.expanding().max().shift(1))
        )

        # Fill NaN for first day of each card with reasonable defaults
        # Use the previous day's price as initial estimate
        self.df['avg_price_so_far'] = self.df['avg_price_so_far'].fillna(
            self.df.groupby('カードID')['カードラッシュ買取'].shift(1)
        )
        self.df['std_price_so_far'] = self.df['std_price_so_far'].fillna(0)
        self.df['min_price_so_far'] = self.df['min_price_so_far'].fillna(
            self.df.groupby('カードID')['カードラッシュ買取'].shift(1)
        )
        self.df['max_price_so_far'] = self.df['max_price_so_far'].fillna(
            self.df.groupby('カードID')['カードラッシュ買取'].shift(1)
        )

        # Price spread so far (max - min of past prices)
        self.df['price_spread_so_far'] = self.df['max_price_so_far'] - self.df['min_price_so_far']
        self.df['price_spread_so_far'] = self.df['price_spread_so_far'].fillna(0)

        # Price spread percentage
        self.df['price_spread_pct_so_far'] = (
            self.df['price_spread_so_far'] / (self.df['avg_price_so_far'] + 1)
        )

        print(f"    Created time-aware statistics: avg/std/min/max_price_so_far")

        # Price stability ratio (using past data only)
        self.df['price_stability'] = self.df['std_price_so_far'] / (self.df['avg_price_so_far'] + 1)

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

        # Category encoding placeholder - will be computed from train data only
        self.df['category_avg_price'] = 0  # Will be updated after train/test split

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
                    'parsed_pokemon_name', 'parsed_card_era', 'era_rarity_combo',
                    'trainer_character', 'promo_type', 'art_variant',
                    'foil_finish', 'evolution_stage', 'language_region',
                    'card_type_detailed', 'stock_tier', 'card_avg_price',
                    'is_out_of_stock', 'pack_age_tier',
                    # OLD LEAKY FEATURES - REMOVED
                    'avg_price_lifetime', 'std_price_lifetime',
                    'min_price_lifetime', 'max_price_lifetime']

        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        return feature_cols

    def apply_target_encoding(self, train_df, val_df, test_df):
        """Apply target encoding using ONLY train data to prevent data leakage"""
        print("\n  Applying target encoding from train data only (NO DATA LEAKAGE)...")

        # Define all target encoding mappings to compute
        target_encodings = {
            'pokemon_avg_price': ('parsed_pokemon_name', None),
            'era_rarity_avg_price': ('era_rarity_combo', None),
            'trainer_avg_price': ('trainer_character', 'is_female_trainer'),
            'promo_avg_price': ('promo_type', None),
            'art_avg_price': ('art_variant', None),
            'foil_avg_price': ('foil_finish', None),
            'stock_avg_price': ('stock_tier', None),
            'category_avg_price': ('カテゴリ', None),
        }

        for feature_name, (group_col, filter_col) in target_encodings.items():
            # Compute mean from train data only
            if filter_col:
                # Filter train data first (e.g., only female trainers)
                filtered_train = train_df[train_df[filter_col] == True]
                avg_prices = filtered_train.groupby(group_col)['カードラッシュ買取'].mean().to_dict()
            else:
                avg_prices = train_df.groupby(group_col)['カードラッシュ買取'].mean().to_dict()

            # Apply to all datasets
            global_mean = train_df['カードラッシュ買取'].mean()
            train_df[feature_name] = train_df[group_col].map(avg_prices).fillna(global_mean)
            val_df[feature_name] = val_df[group_col].map(avg_prices).fillna(global_mean)
            test_df[feature_name] = test_df[group_col].map(avg_prices).fillna(global_mean)

            print(f"    {feature_name}: {len(avg_prices)} categories encoded")

        return train_df, val_df, test_df

    def run_pipeline(self, train_end_date='2025-11-09', val_end_date='2025-11-10'):
        """Run complete preprocessing pipeline"""
        print("="*80)
        print("POKEMON CARD PRICE PREDICTION - DATA PREPROCESSING PIPELINE")
        print("="*80)

        self.load_data()
        self.clean_data()
        self.engineer_features()

        train_df, val_df, test_df = self.prepare_train_test_split(train_end_date, val_end_date)

        # Apply target encoding using ONLY train data
        train_df, val_df, test_df = self.apply_target_encoding(train_df, val_df, test_df)

        feature_cols = self.get_feature_columns()

        print(f"\n{'='*80}")
        print(f"Total feature columns: {len(feature_cols)}")
        print(f"{'='*80}")
        print("PREPROCESSING COMPLETE!")
        print(f"{'='*80}\n")

        return train_df, val_df, test_df, feature_cols


if __name__ == "__main__":
    # Use the complete CSV file (default)
    preprocessor = PokemonDataPreprocessor()  # Loads 'all_data_complete.csv' by default
    train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline()

    # Save processed data
    print("Saving processed data...")
    train_df.to_csv('train_data_enhanced.csv', index=False)
    val_df.to_csv('val_data_enhanced.csv', index=False)
    test_df.to_csv('test_data_enhanced.csv', index=False)
    print("Done! Saved train_data_enhanced.csv, val_data_enhanced.csv, test_data_enhanced.csv")
