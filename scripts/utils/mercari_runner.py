#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mercari Scraper Runner
Generates card list from existing data and runs scraper

Usage:
    python scripts/utils/mercari_runner.py --test      # Test with 3 cards
    python scripts/utils/mercari_runner.py --full      # Full scrape (overnight)
    python scripts/utils/mercari_runner.py --high-value # High value cards only
"""

import pandas as pd
import argparse
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.mercari_scraper import MercariScraper


def get_card_list_from_data(csv_path='all_data_complete.csv', min_price=1000):
    """
    Extract unique card names from existing data

    Args:
        csv_path: Path to main data file
        min_price: Minimum price to include

    Returns:
        List of card names
    """
    print(f"Loading card list from {csv_path}...")

    df = pd.read_csv(csv_path)

    # Filter by minimum price
    df_filtered = df[df['カードラッシュ買取'] >= min_price]

    # Get unique card names
    cards = df_filtered['カード名'].unique().tolist()

    print(f"Found {len(cards)} unique cards with price >= {min_price}")

    return cards


def get_high_value_cards(csv_path='all_data_complete.csv', min_price=10000):
    """Get only high-value cards"""
    return get_card_list_from_data(csv_path, min_price=min_price)


def merge_mercari_data(mercari_csv, main_csv='all_data_complete.csv'):
    """
    Merge Mercari data with main dataset

    Creates features:
    - mercari_avg_price: Average Mercari price
    - mercari_min_price: Minimum Mercari price
    - mercari_max_price: Maximum Mercari price
    - mercari_listing_count: Number of listings
    - mercari_sold_count: Number sold
    """
    print(f"\nMerging Mercari data...")

    # Load data
    mercari_df = pd.read_csv(mercari_csv)
    main_df = pd.read_csv(main_csv)

    # Calculate statistics per card
    mercari_stats = mercari_df.groupby('search_term').agg({
        'price': ['mean', 'min', 'max', 'count', 'std'],
        'is_sold': 'sum'
    }).reset_index()

    # Flatten column names
    mercari_stats.columns = [
        'カード名',
        'mercari_avg_price',
        'mercari_min_price',
        'mercari_max_price',
        'mercari_listing_count',
        'mercari_price_std',
        'mercari_sold_count'
    ]

    # Merge with main data
    merged = main_df.merge(mercari_stats, on='カード名', how='left')

    # Calculate additional features
    merged['mercari_cardrush_ratio'] = (
        merged['mercari_avg_price'] / merged['カードラッシュ買取']
    ).fillna(0)

    merged['mercari_price_spread'] = (
        merged['mercari_max_price'] - merged['mercari_min_price']
    ).fillna(0)

    # Save merged data
    output_path = main_csv.replace('.csv', '_with_mercari.csv')
    merged.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"Saved merged data to {output_path}")
    print(f"Cards with Mercari data: {merged['mercari_avg_price'].notna().sum()}")

    return merged


def main():
    parser = argparse.ArgumentParser(description='Mercari Scraper Runner')
    parser.add_argument('--test', action='store_true', help='Test with 3 cards')
    parser.add_argument('--full', action='store_true', help='Full scrape')
    parser.add_argument('--high-value', action='store_true', help='High value cards only')
    parser.add_argument('--merge', type=str, help='Merge Mercari CSV with main data')

    args = parser.parse_args()

    # Change to project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(project_root)

    if args.merge:
        merge_mercari_data(args.merge)
        return

    # Initialize scraper
    scraper = MercariScraper()

    # Get card list
    if args.test:
        cards = [
            'リザードン SAR',
            'ピカチュウ AR',
            'サナ SAR',
        ]
        print("Test mode: 3 cards")
    elif args.high_value:
        cards = get_high_value_cards(min_price=10000)
        print(f"High-value mode: {len(cards)} cards (>= 10,000)")
    elif args.full:
        cards = get_card_list_from_data(min_price=1000)
        print(f"Full mode: {len(cards)} cards (>= 1,000)")
    else:
        print("Usage:")
        print("  --test       Test with 3 cards")
        print("  --full       Full scrape (overnight)")
        print("  --high-value High value cards only")
        print("  --merge CSV  Merge Mercari data with main data")
        return

    # Run scraper
    print(f"\nStarting scrape of {len(cards)} cards...")
    print("This will take a while due to rate limiting.")
    print("Press Ctrl+C to stop.\n")

    try:
        df = scraper.scrape_cards(cards, status='sold_out')

        if not df.empty:
            print(f"\n{'='*50}")
            print("Scraping complete!")
            print(f"Total items: {len(df)}")
            print(f"Requests made: {scraper.request_count}")

            # Show statistics
            stats = scraper.get_card_stats(df)
            print("\nStatistics by card:")
            print(stats)

    except KeyboardInterrupt:
        print("\n\nScraping interrupted by user.")
        print(f"Requests made: {scraper.request_count}")


if __name__ == '__main__':
    main()
