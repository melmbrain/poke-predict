#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mercari API Scraper using mercapi library
Pokemon card price data collection from Mercari Japan

Uses mercapi library which wraps Mercari's internal API
"""

import pandas as pd
import numpy as np
import time
import random
import os
import sys
import asyncio
import re
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mercapi import Mercapi
    from mercapi.requests import SearchRequestData
    MERCAPI_AVAILABLE = True
except ImportError:
    MERCAPI_AVAILABLE = False
    print("Warning: mercapi not installed. Install with: pip install mercapi")


class MercariAPIScraper:
    """Mercari scraper using mercapi library"""

    def __init__(self, output_dir='data/mercari'):
        if not MERCAPI_AVAILABLE:
            raise ImportError("mercapi library required. Install with: pip install mercapi")

        self.mercapi = Mercapi()
        self.output_dir = output_dir
        self.request_count = 0

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Rate limiting settings (be respectful to the server)
        self.min_delay = 3
        self.max_delay = 6
        self.long_rest_interval = 20
        self.long_rest_min = 30
        self.long_rest_max = 60
        self.daily_limit = 3000  # Increased for bulk scraping

        # Grading company keywords to filter out (graded cards have inflated prices)
        self.grading_keywords = [
            'PSA', 'CGC', 'BGS', 'ARS', 'ACE',
            'psa', 'cgc', 'bgs', 'ars', 'ace',
            '鑑定', '鑑定品', 'グレーディング',
            'PSA10', 'PSA9', 'CGC10', 'CGC9', 'BGS10', 'BGS9',
        ]

        # Set/bundle keywords to filter out (not single card prices)
        self.bundle_keywords = [
            'セット', 'まとめ', '枚セット', '枚まとめ',
            'まとめ売り', '引退', 'コレクション',
            '大量', 'パック', '未開封',
            'BOX', 'ボックス', 'box',
            # 팩 무게 판매 관련
            '重量', '重さ', 'g以上', 'グラム',
            '確定パック', '重い', '当たりパック',
            'アド確', '秤', '計量',
        ]

    def _is_graded_card(self, name):
        """Check if item name contains grading company keywords"""
        if not name:
            return False
        return any(keyword in name for keyword in self.grading_keywords)

    def _is_bundle_sale(self, name):
        """Check if item is a bundle/set sale (not single card)"""
        if not name:
            return False
        return any(keyword in name for keyword in self.bundle_keywords)

    def _extract_card_number(self, text):
        """Extract card number pattern like '134/108' from text"""
        if not text:
            return None
        # Match patterns like 134/108, 221/184, etc.
        match = re.search(r'(\d{1,3})/(\d{2,3})', text)
        if match:
            return match.group(0)
        return None

    def _validate_card_number(self, item_name, expected_number):
        """
        Validate if item contains expected card number

        Args:
            item_name: Product name from Mercari
            expected_number: Expected card number (e.g., '134/108')

        Returns:
            True if matches or no expected number, False otherwise
        """
        if not expected_number:
            return True

        found_number = self._extract_card_number(item_name)
        if not found_number:
            # No number in item name - could be valid
            return True

        # Check if numbers match
        return found_number == expected_number

    def _build_exclude_query(self, base_query):
        """
        Build search query with exclusion keywords

        Args:
            base_query: Base search term

        Returns:
            Query string with exclusions (if supported by API)
        """
        # Mercari search supports negative keywords with '-'
        exclude_terms = [
            'パック', 'セット', 'まとめ', 'BOX',
            '未開封', '確定', '重量', 'PSA', 'CGC', 'BGS'
        ]

        # Build query with exclusions
        exclusions = ' '.join([f'-{term}' for term in exclude_terms])
        return f'{base_query} {exclusions}'

    async def search_card(self, card_name, max_items=50, sold_only=True, condition_filter=True):
        """
        Search for a card on Mercari

        Args:
            card_name: Card name to search (Japanese)
            max_items: Maximum items to retrieve
            sold_only: If True, only return sold items
            condition_filter: If True, filter by good condition (1,2,3)

        Returns:
            List of item dictionaries
        """
        if self.request_count >= self.daily_limit:
            print(f"Daily limit reached ({self.daily_limit} requests)")
            return []

        print(f"\nSearching: {card_name}")

        try:
            # Set status filter
            if sold_only:
                status = [SearchRequestData.Status.STATUS_SOLD_OUT]
            else:
                status = []

            # Set item condition filter (good condition only)
            # 1: 新品、未使用
            # 2: 未使用に近い
            # 3: 目立った傷や汚れなし
            if condition_filter:
                item_conditions = [1, 2, 3]
            else:
                item_conditions = []

            # Search using mercapi with filters
            # Note: Category filter causes 0 results, so we skip it
            results = await self.mercapi.search(
                card_name,
                status=status,
                item_conditions=item_conditions,
            )

            items = []
            if results and hasattr(results, 'items'):
                for item in results.items[:max_items]:
                    # Extract item data
                    item_data = {
                        'item_id': getattr(item, 'id', ''),
                        'name': getattr(item, 'name', ''),
                        'price': getattr(item, 'price', 0),
                        'status': str(getattr(item, 'status', '')),
                        'search_term': card_name,
                        'scraped_at': datetime.now().isoformat()
                    }

                    # Check if sold
                    status_str = item_data['status'].lower()
                    item_data['is_sold'] = 'sold' in status_str or 'trading' in status_str

                    items.append(item_data)

            self.request_count += 1
            print(f"  Found {len(items)} items")

            return items

        except Exception as e:
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return []

    async def search_card_with_dates(self, card_name, max_items=50, sold_only=True, condition_filter=True, expected_card_number=None, min_price=None):
        """
        Search for a card and get detailed info including sold dates

        This makes additional API calls for each item to get the 'updated' date
        which represents the sold date for sold_out items.

        Args:
            card_name: Card name to search (Japanese)
            max_items: Maximum items to retrieve
            sold_only: If True, only return sold items
            condition_filter: If True, filter by good condition (1,2,3)
            expected_card_number: Expected card number for validation (e.g., '134/108')
            min_price: Minimum price filter (e.g., 50% of card rush price)

        Returns:
            List of item dictionaries with date info
        """
        if self.request_count >= self.daily_limit:
            print(f"Daily limit reached ({self.daily_limit} requests)")
            return []

        # Extract card number from search term if present
        if not expected_card_number:
            expected_card_number = self._extract_card_number(card_name)

        # Remove card number from search query (keep it for validation only)
        # Card numbers in search terms reduce results too much
        search_query = re.sub(r'\s*\d{1,3}/\d{2,3}\s*', ' ', card_name).strip()
        print(f"\nSearching (with dates): {search_query}")
        if expected_card_number:
            print(f"  Validating card number: {expected_card_number}")

        try:
            # Set status filter
            if sold_only:
                status = [SearchRequestData.Status.STATUS_SOLD_OUT]
            else:
                status = []

            # Set item condition filter
            if condition_filter:
                item_conditions = [1, 2, 3]
            else:
                item_conditions = []

            # Search with exclusion keywords
            results = await self.mercapi.search(
                search_query,
                status=status,
                item_conditions=item_conditions,
            )

            items = []
            if results and hasattr(results, 'items'):
                search_items = results.items[:max_items]
                print(f"  Found {len(search_items)} items, fetching details...")

                for i, item in enumerate(search_items):
                    item_id = getattr(item, 'id_', '')

                    # Get item detail for dates
                    detail = await self.mercapi.item(item_id)

                    if detail:
                        # Only include actually sold items
                        if detail.status == 'sold_out':
                            # Skip graded cards (PSA, CGC, BGS, etc.)
                            if self._is_graded_card(detail.name):
                                continue

                            # Skip bundle/set sales
                            if self._is_bundle_sale(detail.name):
                                continue

                            # Validate card number if expected
                            if expected_card_number and not self._validate_card_number(detail.name, expected_card_number):
                                continue

                            # Filter by minimum price (card rush price * 0.5)
                            if min_price and detail.price < min_price:
                                continue

                            item_data = {
                                'item_id': item_id,
                                'name': detail.name,
                                'price': detail.price,
                                'status': detail.status,
                                'created_at': detail.created.isoformat() if detail.created else None,
                                'sold_at': detail.updated.isoformat() if detail.updated else None,
                                'condition': detail.item_condition.name if detail.item_condition else None,
                                'search_term': card_name,
                                'scraped_at': datetime.now().isoformat(),
                                'is_sold': True
                            }
                            items.append(item_data)

                    self.request_count += 1

                    # Progress indicator
                    if (i + 1) % 10 == 0:
                        print(f"    Processed {i+1}/{len(search_items)} items...")

                    # Small delay between detail requests
                    await asyncio.sleep(0.3)

            print(f"  Collected {len(items)} sold items with dates")
            return items

        except Exception as e:
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return []

    def _random_delay(self):
        """Apply random delay between requests"""
        delay = random.uniform(self.min_delay, self.max_delay)
        time.sleep(delay)

    def _long_rest(self):
        """Take a longer rest"""
        rest_time = random.uniform(self.long_rest_min, self.long_rest_max)
        print(f"\n  Taking rest: {rest_time:.0f}s...")
        time.sleep(rest_time)

    async def scrape_cards(self, card_list, sold_only=True):
        """
        Scrape multiple cards

        Args:
            card_list: List of card names to search
            sold_only: If True, only get sold items from API

        Returns:
            DataFrame with all results
        """
        all_results = []

        print(f"\n{'='*50}")
        print(f"Starting Mercari API scrape")
        print(f"Cards to scrape: {len(card_list)}")
        print(f"Sold items only: {sold_only}")
        print(f"{'='*50}\n")

        for i, card_name in enumerate(card_list):
            print(f"\n[{i+1}/{len(card_list)}] {card_name}")

            if self.request_count >= self.daily_limit:
                print(f"\nDaily limit reached. Stopping.")
                break

            items = await self.search_card(card_name, sold_only=sold_only)

            all_results.extend(items)

            # Rate limiting
            self._random_delay()

            if self.request_count % self.long_rest_interval == 0:
                self._long_rest()

        # Convert to DataFrame
        df = pd.DataFrame(all_results)

        # Save results
        if not df.empty:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(self.output_dir, f'mercari_api_{timestamp}.csv')
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"\nSaved {len(df)} items to {output_file}")

        return df

    def get_card_stats(self, df, remove_outliers=True):
        """
        Calculate statistics for scraped cards with outlier removal
        """
        if df.empty:
            return pd.DataFrame()

        def calculate_robust_stats(group):
            """Calculate robust statistics with outlier removal"""
            prices = group['price'].values

            if len(prices) < 3:
                return pd.Series({
                    'count': len(prices),
                    'mean': prices.mean() if len(prices) > 0 else 0,
                    'median': np.median(prices) if len(prices) > 0 else 0,
                    'min': prices.min() if len(prices) > 0 else 0,
                    'max': prices.max() if len(prices) > 0 else 0,
                    'std': prices.std() if len(prices) > 1 else 0,
                    'outliers_removed': 0,
                    'recommended_price': np.median(prices) if len(prices) > 0 else 0
                })

            if remove_outliers:
                # IQR method for outlier removal
                q1 = np.percentile(prices, 25)
                q3 = np.percentile(prices, 75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                mask = (prices >= lower_bound) & (prices <= upper_bound)
                clean_prices = prices[mask]
                outliers_removed = len(prices) - len(clean_prices)

                if len(clean_prices) == 0:
                    clean_prices = prices
                    outliers_removed = 0
            else:
                clean_prices = prices
                outliers_removed = 0

            # Trimmed mean for recommended price
            if len(clean_prices) >= 5:
                trim_count = max(1, int(len(clean_prices) * 0.1))
                sorted_prices = np.sort(clean_prices)
                trimmed = sorted_prices[trim_count:-trim_count]
                recommended = trimmed.mean() if len(trimmed) > 0 else clean_prices.mean()
            else:
                recommended = np.median(clean_prices)

            return pd.Series({
                'count': len(prices),
                'clean_count': len(clean_prices),
                'mean': clean_prices.mean(),
                'median': np.median(clean_prices),
                'min': clean_prices.min(),
                'max': clean_prices.max(),
                'std': clean_prices.std() if len(clean_prices) > 1 else 0,
                'outliers_removed': outliers_removed,
                'recommended_price': round(recommended, 0)
            })

        stats = df.groupby('search_term').apply(calculate_robust_stats)
        return stats.round(0)


async def main():
    """Main function for testing"""
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    print("=" * 60)
    print("Mercari API Scraper Test")
    print("=" * 60)

    scraper = MercariAPIScraper()

    # Test cards
    test_cards = [
        'リザードン MUR',
        'レシラム BWR',
    ]

    print(f"\nTesting with {len(test_cards)} cards...")

    df = await scraper.scrape_cards(test_cards, filter_sold=False)

    if not df.empty:
        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)

        stats = scraper.get_card_stats(df)
        print("\nStatistics by card:")
        print(stats)
    else:
        print("\nNo results found")


if __name__ == '__main__':
    asyncio.run(main())
