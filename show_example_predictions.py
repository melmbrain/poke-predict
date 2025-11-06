"""
Show example predictions from the enhanced model
Demonstrates model performance on specific Pokemon cards
"""
import pandas as pd
import numpy as np
import lightgbm as lgb


def load_model_and_data():
    """Load trained model and test data"""
    model = lgb.Booster(model_file='lightgbm_enhanced_model.txt')
    test_df = pd.read_csv('test_data_enhanced.csv')
    return model, test_df


def get_feature_columns(df):
    """Get feature columns used in training"""
    exclude_cols = [
        '日付', 'カードID', 'カード名', 'カテゴリ', '備考', 'target',
        'first_appearance', 'カードラッシュ買取', 'カードラッシュ販売',
        'カードラッシュ在庫', 'メルカリ平均', 'メルカリ販売数',
        'parsed_card_type', 'parsed_rarity', 'parsed_card_category',
        'parsed_pokemon_name', 'parsed_card_era'
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


def show_top_predictions(model, test_df, n=20):
    """Show top N most accurate and least accurate predictions"""
    print("="*100)
    print("EXAMPLE PREDICTIONS - Enhanced Model")
    print("="*100)

    feature_cols = get_feature_columns(test_df)

    # Handle missing values
    X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    y_test = test_df['target'].values

    # Predict
    predictions = model.predict(X_test)

    # Calculate errors
    errors = predictions - y_test
    abs_errors = np.abs(errors)
    pct_errors = np.abs(errors / (y_test + 1)) * 100

    # Add to dataframe
    results_df = test_df.copy()
    results_df['predicted'] = predictions
    results_df['error'] = errors
    results_df['abs_error'] = abs_errors
    results_df['pct_error'] = pct_errors

    # Show best predictions
    print(f"\n{'='*100}")
    print(f"TOP {n} MOST ACCURATE PREDICTIONS")
    print(f"{'='*100}")
    print(f"{'Card Name':<50} {'Actual':>10} {'Predicted':>10} {'Error':>10} {'Error %':>8}")
    print(f"{'-'*100}")

    best = results_df.nsmallest(n, 'abs_error')
    for _, row in best.iterrows():
        print(f"{row['カード名'][:48]:<50} ¥{row['target']:>9,.0f} ¥{row['predicted']:>9,.0f} ¥{row['error']:>9,.0f} {row['pct_error']:>7.1f}%")

    # Show worst predictions
    print(f"\n{'='*100}")
    print(f"TOP {n} LARGEST ERRORS (High-value cards are harder to predict)")
    print(f"{'='*100}")
    print(f"{'Card Name':<50} {'Actual':>10} {'Predicted':>10} {'Error':>10} {'Error %':>8}")
    print(f"{'-'*100}")

    worst = results_df.nlargest(n, 'abs_error')
    for _, row in worst.iterrows():
        print(f"{row['カード名'][:48]:<50} ¥{row['target']:>9,.0f} ¥{row['predicted']:>9,.0f} ¥{row['error']:>9,.0f} {row['pct_error']:>7.1f}%")

    # Show interesting cards
    print(f"\n{'='*100}")
    print(f"FAMOUS POKEMON PREDICTIONS")
    print(f"{'='*100}")

    famous = results_df[results_df['カード名'].str.contains('ピカチュウ|リザードン|ブラッキー|ミュウツー|ルギア', na=False)].head(20)

    if len(famous) > 0:
        print(f"{'Card Name':<50} {'Actual':>10} {'Predicted':>10} {'Error':>10} {'Error %':>8}")
        print(f"{'-'*100}")
        for _, row in famous.iterrows():
            print(f"{row['カード名'][:48]:<50} ¥{row['target']:>9,.0f} ¥{row['predicted']:>9,.0f} ¥{row['error']:>9,.0f} {row['pct_error']:>7.1f}%")
    else:
        print("No famous Pokemon found in test set")

    # Show rare cards
    print(f"\n{'='*100}")
    print(f"HIGH-RARITY CARD PREDICTIONS (SR, UR, SA)")
    print(f"{'='*100}")

    rare = results_df[results_df['カード名'].str.contains('SR|UR|SA', na=False)].head(20)

    if len(rare) > 0:
        print(f"{'Card Name':<50} {'Actual':>10} {'Predicted':>10} {'Error':>10} {'Error %':>8}")
        print(f"{'-'*100}")
        for _, row in rare.iterrows():
            print(f"{row['カード名'][:48]:<50} ¥{row['target']:>9,.0f} ¥{row['predicted']:>9,.0f} ¥{row['error']:>9,.0f} {row['pct_error']:>7.1f}%")
    else:
        print("No high-rarity cards found in test set")

    # Summary statistics by price range
    print(f"\n{'='*100}")
    print(f"ACCURACY BY PRICE RANGE")
    print(f"{'='*100}")

    price_ranges = [
        (0, 100, "¥0-100 (Bulk cards)"),
        (100, 1000, "¥100-1,000 (Common)"),
        (1000, 5000, "¥1,000-5,000 (Mid-tier)"),
        (5000, 10000, "¥5,000-10,000 (High-tier)"),
        (10000, 50000, "¥10,000-50,000 (Premium)"),
        (50000, 1e9, "¥50,000+ (Ultra-rare)")
    ]

    print(f"{'Price Range':<30} {'Count':>8} {'Avg Error':>12} {'Avg Error %':>12} {'Within 10%':>12}")
    print(f"{'-'*100}")

    for min_price, max_price, label in price_ranges:
        mask = (results_df['target'] >= min_price) & (results_df['target'] < max_price)
        subset = results_df[mask]

        if len(subset) > 0:
            avg_error = subset['abs_error'].mean()
            avg_pct_error = subset['pct_error'].mean()
            within_10pct = (subset['pct_error'] <= 10).sum() / len(subset) * 100
            print(f"{label:<30} {len(subset):>8,} ¥{avg_error:>10,.0f} {avg_pct_error:>11.1f}% {within_10pct:>11.1f}%")

    print(f"\n{'='*100}")


def show_card_details(model, test_df, card_name):
    """Show detailed prediction for a specific card"""
    feature_cols = get_feature_columns(test_df)

    # Find cards matching the name
    matches = test_df[test_df['カード名'].str.contains(card_name, na=False)]

    if len(matches) == 0:
        print(f"No cards found matching: {card_name}")
        return

    print(f"\n{'='*100}")
    print(f"DETAILED PREDICTIONS FOR: {card_name}")
    print(f"{'='*100}")

    for idx, row in matches.head(5).iterrows():
        X = row[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values.reshape(1, -1)
        prediction = model.predict(X)[0]
        error = prediction - row['target']
        pct_error = abs(error / (row['target'] + 1)) * 100

        print(f"\nCard: {row['カード名']}")
        print(f"  Date: {row['日付']}")
        print(f"  Actual price: ¥{row['target']:,.0f}")
        print(f"  Predicted price: ¥{prediction:,.0f}")
        print(f"  Error: ¥{error:,.0f} ({pct_error:.1f}%)")
        print(f"  Parsed features:")
        if 'parsed_rarity_level' in row:
            print(f"    - Rarity level: {row['parsed_rarity_level']}")
        if 'parsed_is_famous_pokemon' in row:
            print(f"    - Famous Pokemon: {'Yes' if row['parsed_is_famous_pokemon'] == 1 else 'No'}")
        if 'parsed_name_length' in row:
            print(f"    - Name length: {row['parsed_name_length']}")


if __name__ == "__main__":
    model, test_df = load_model_and_data()

    # Show general predictions
    show_top_predictions(model, test_df, n=15)

    # Show specific card examples
    print(f"\n{'='*100}")
    print("SPECIFIC CARD EXAMPLES")
    print(f"{'='*100}")

    for card_name in ['ピカチュウ', 'リザードン', 'ブラッキー']:
        show_card_details(model, test_df, card_name)

    print(f"\n{'='*100}")
    print("DONE!")
    print(f"{'='*100}\n")