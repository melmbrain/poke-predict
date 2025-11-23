#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mercari Scraper - Non-login, Safe Speed
Pokemon card price data collection from Mercari Japan

WARNING: Use at your own risk. Respect rate limits and server load.
This script uses slow, randomized requests to minimize server impact.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import time
import random
import json
import os
import sys
from datetime import datetime
from urllib.parse import quote
import re

# Selenium imports
try:
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    # Try undetected-chromedriver first (best anti-detection)
    try:
        import undetected_chromedriver as uc
        UNDETECTED_AVAILABLE = True
    except ImportError:
        UNDETECTED_AVAILABLE = False
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager

    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False
    UNDETECTED_AVAILABLE = False
    print("Warning: Selenium not installed. Install with: pip install selenium undetected-chromedriver")

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MercariScraper:
    """Safe Mercari scraper with anti-bot measures"""

    def __init__(self, output_dir='data/mercari', use_selenium=True, headless=False):
        self.base_url = "https://jp.mercari.com/search"
        self.output_dir = output_dir
        self.session = requests.Session()
        self.request_count = 0
        self.use_selenium = use_selenium and SELENIUM_AVAILABLE
        self.driver = None
        self.headless = headless

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # User agents for rotation
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15',
        ]

        # Rate limiting settings
        self.min_delay = 5      # Minimum delay between requests (seconds)
        self.max_delay = 10     # Maximum delay between requests (seconds)
        self.long_rest_interval = 20  # Take long rest every N requests
        self.long_rest_min = 60       # Minimum long rest (seconds)
        self.long_rest_max = 120      # Maximum long rest (seconds)
        self.daily_limit = 200        # Maximum requests per day

        # Initialize Selenium if needed
        if self.use_selenium:
            self._init_selenium()

    def _init_selenium(self):
        """Initialize Selenium WebDriver with undetected-chromedriver"""
        if not SELENIUM_AVAILABLE:
            print("Selenium not available")
            return

        try:
            if UNDETECTED_AVAILABLE:
                # Use undetected-chromedriver (best anti-detection)
                options = uc.ChromeOptions()
                if self.headless:
                    options.add_argument('--headless=new')
                options.add_argument('--lang=ja-JP,ja;q=0.9')
                options.add_argument('--window-size=1920,1080')

                # Initialize undetected Chrome
                self.driver = uc.Chrome(
                    options=options,
                    use_subprocess=True,
                    version_main=None  # Auto-detect Chrome version
                )
                print(f"Undetected ChromeDriver initialized (headless={self.headless})")

            else:
                # Fallback to regular Selenium with stealth measures
                options = Options()
                if self.headless:
                    options.add_argument('--headless=new')
                options.add_argument('--no-sandbox')
                options.add_argument('--disable-dev-shm-usage')
                options.add_argument('--disable-gpu')
                options.add_argument('--disable-blink-features=AutomationControlled')
                options.add_experimental_option('excludeSwitches', ['enable-automation', 'enable-logging'])
                options.add_experimental_option('useAutomationExtension', False)
                options.add_argument(f'user-agent={random.choice(self.user_agents)}')
                options.add_argument('--lang=ja-JP,ja;q=0.9')
                options.add_argument('--window-size=1920,1080')

                # Preferences
                prefs = {
                    'credentials_enable_service': False,
                    'profile.password_manager_enabled': False,
                    'profile.default_content_setting_values.notifications': 2,
                }
                options.add_experimental_option('prefs', prefs)

                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=options)

                # Anti-detection script for regular Selenium
                stealth_script = '''
                    Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
                    window.chrome = {runtime: {}};
                '''
                self.driver.execute_cdp_cmd('Page.addScriptToEvaluateOnNewDocument', {
                    'source': stealth_script
                })

                print(f"Selenium WebDriver initialized (headless={self.headless})")

        except Exception as e:
            print(f"Failed to initialize Selenium: {e}")
            import traceback
            traceback.print_exc()
            self.use_selenium = False

    def __del__(self):
        """Cleanup Selenium driver"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass

    def _get_headers(self):
        """Get randomized headers"""
        return {
            'User-Agent': random.choice(self.user_agents),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'ja,en-US;q=0.7,en;q=0.3',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Sec-Fetch-User': '?1',
            'Cache-Control': 'max-age=0',
        }

    def _random_delay(self):
        """Apply random delay between requests"""
        delay = random.uniform(self.min_delay, self.max_delay)
        # Add extra jitter
        jitter = random.uniform(0, 2)
        total_delay = delay + jitter
        print(f"  Waiting {total_delay:.1f}s...")
        time.sleep(total_delay)

    def _long_rest(self):
        """Take a longer rest to avoid detection"""
        rest_time = random.uniform(self.long_rest_min, self.long_rest_max)
        print(f"\n  Taking long rest: {rest_time:.0f}s...")
        time.sleep(rest_time)

    def search_card(self, card_name, status='sold_out', max_items=50, condition_filter=True):
        """
        Search for a card on Mercari

        Args:
            card_name: Card name to search (Japanese)
            status: 'sold_out' for completed sales, 'on_sale' for active listings
            max_items: Maximum items to retrieve
            condition_filter: Filter by good condition (新品/未使用/目立った傷や汚れなし)

        Returns:
            List of item dictionaries
        """
        # Check daily limit
        if self.request_count >= self.daily_limit:
            print(f"Daily limit reached ({self.daily_limit} requests)")
            return []

        # Build search URL
        params = {
            'keyword': card_name,
            'category_id': '1300',  # Trading cards category
        }

        # Add status filter
        if status == 'sold_out':
            params['status'] = 'sold_out'
        elif status == 'on_sale':
            params['status'] = 'on_sale'

        # Add condition filter (good condition only)
        # Mercari condition IDs:
        # 1: 新品、未使用
        # 2: 未使用に近い
        # 3: 目立った傷や汚れなし
        if condition_filter:
            params['item_condition_id'] = '1,2,3'  # 신품, 미사용, 눈에 보이는 흠집없음

        # Construct URL
        query_string = '&'.join([f"{k}={quote(str(v))}" for k, v in params.items()])
        url = f"{self.base_url}?{query_string}"

        print(f"\nSearching: {card_name}")
        print(f"URL: {url}")

        try:
            # Use Selenium if available (Mercari uses JavaScript rendering)
            if self.use_selenium and self.driver:
                items = self._search_with_selenium(url, max_items)
            else:
                # Fallback to requests (may not work due to JS rendering)
                response = self.session.get(
                    url,
                    headers=self._get_headers(),
                    timeout=30
                )

                # Check response
                if response.status_code == 429:
                    print("  ERROR: Rate limited (429). Taking extended rest...")
                    time.sleep(300)  # 5 minutes
                    return []
                elif response.status_code == 403:
                    print("  ERROR: Forbidden (403). Possibly blocked.")
                    return []
                elif response.status_code != 200:
                    print(f"  ERROR: Status code {response.status_code}")
                    return []

                # Parse HTML
                items = self._parse_search_results(response.text, max_items)

            self.request_count += 1
            print(f"  Found {len(items)} items")

            # Apply delay
            self._random_delay()

            # Long rest if needed
            if self.request_count % self.long_rest_interval == 0:
                self._long_rest()

            return items

        except Exception as e:
            print(f"  ERROR: {str(e)}")
            return []

    def _search_with_selenium(self, url, max_items):
        """Search using Selenium WebDriver"""
        try:
            self.driver.get(url)

            # Wait longer for JavaScript to render (Mercari uses heavy JS)
            time.sleep(5)

            # Handle cookie consent if present
            try:
                cookie_btn = self.driver.find_element(By.XPATH, "//button[contains(text(), '同意')]")
                cookie_btn.click()
                time.sleep(1)
            except:
                pass

            # Try different selectors for items
            selectors = [
                '[data-testid="item-cell"]',
                '[data-testid="merListItem"]',
                'a[href*="/item/m"]',  # Item links start with /item/m
                '[class*="ItemGrid"]',
                '[class*="item"]',
            ]

            found = False
            for selector in selectors:
                try:
                    WebDriverWait(self.driver, 8).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                    )
                    found = True
                    print(f"  Found items with selector: {selector}")
                    break
                except:
                    continue

            if not found:
                # Wait longer and try
                print("  No items found with standard selectors, waiting...")
                time.sleep(5)

            # Scroll to trigger lazy loading
            for i in range(5):
                self.driver.execute_script(f"window.scrollTo(0, {(i+1) * 500});")
                time.sleep(0.5)

            # Final scroll to bottom
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(2)

            # Get page source
            html = self.driver.page_source

            # Try to parse item links directly
            items = self._parse_item_links(html, max_items)

            if not items:
                items = self._parse_search_results(html, max_items)

            if not items:
                items = self._parse_search_results_alt(html, max_items)

            return items

        except Exception as e:
            print(f"  Selenium error: {e}")
            import traceback
            traceback.print_exc()
            try:
                html = self.driver.page_source
                return self._parse_item_links(html, max_items)
            except:
                return []

    def _parse_item_links(self, html, max_items):
        """Parse items by finding item links and extracting prices"""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, 'html.parser')
        items = []

        # Find all links to item pages
        item_links = soup.find_all('a', href=re.compile(r'/item/m[a-zA-Z0-9]+'))

        print(f"  Found {len(item_links)} item links")

        seen_ids = set()
        for link in item_links:
            if len(items) >= max_items:
                break

            href = link.get('href', '')
            item_id = href.split('/')[-1] if '/' in href else ''

            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)

            # Find price in this link's container
            parent = link.parent
            for _ in range(5):  # Go up to 5 levels
                if parent is None:
                    break
                text = parent.get_text()
                price_match = re.search(r'¥([\d,]+)', text)
                if price_match:
                    price = int(price_match.group(1).replace(',', ''))
                    if price >= 100:  # Min price filter
                        items.append({
                            'price': price,
                            'item_id': item_id,
                            'url': f"https://jp.mercari.com{href}",
                            'is_sold': 'sold' in text.lower() or 'SOLD' in text,
                            'scraped_at': datetime.now().isoformat()
                        })
                    break
                parent = parent.parent

        return items

    def _parse_search_results_alt(self, html, max_items):
        """Alternative parsing method for Mercari"""
        soup = BeautifulSoup(html, 'html.parser')
        items = []

        # Find all price elements
        price_pattern = re.compile(r'¥([\d,]+)')

        # Look for item containers with various selectors
        for container in soup.find_all(['div', 'li', 'a'], limit=200):
            text = container.get_text()
            price_match = price_pattern.search(text)

            if price_match and 'SOLD' in text.upper():
                price = int(price_match.group(1).replace(',', ''))

                # Skip if price is too low (likely not a card)
                if price < 100:
                    continue

                item = {
                    'price': price,
                    'is_sold': True,
                    'scraped_at': datetime.now().isoformat()
                }

                # Try to find item name
                for child in container.find_all(['span', 'p', 'div']):
                    child_text = child.get_text(strip=True)
                    if len(child_text) > 10 and '¥' not in child_text and 'SOLD' not in child_text.upper():
                        item['name'] = child_text[:100]
                        break

                items.append(item)

                if len(items) >= max_items:
                    break

        return items

    def _parse_search_results(self, html, max_items):
        """Parse search results HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        items = []

        # Find item containers (Mercari uses various class names)
        # This may need adjustment based on current Mercari HTML structure
        item_elements = soup.find_all('div', {'data-testid': 'item-cell'})

        if not item_elements:
            # Try alternative selectors
            item_elements = soup.find_all('li', class_=re.compile(r'sc-'))

        for elem in item_elements[:max_items]:
            try:
                item = self._parse_item_element(elem)
                if item:
                    items.append(item)
            except Exception as e:
                continue

        return items

    def _parse_item_element(self, elem):
        """Parse individual item element"""
        item = {}

        # Try to find price
        price_elem = elem.find('span', string=re.compile(r'¥[\d,]+'))
        if price_elem:
            price_text = price_elem.get_text()
            price_match = re.search(r'¥([\d,]+)', price_text)
            if price_match:
                item['price'] = int(price_match.group(1).replace(',', ''))

        # Try to find item name
        name_elem = elem.find('span', {'aria-label': True})
        if name_elem:
            item['name'] = name_elem.get_text(strip=True)
        else:
            # Alternative: find any text that looks like item name
            for span in elem.find_all('span'):
                text = span.get_text(strip=True)
                if len(text) > 10 and '¥' not in text:
                    item['name'] = text
                    break

        # Try to find sold status
        sold_elem = elem.find(string=re.compile(r'SOLD|売り切れ'))
        item['is_sold'] = sold_elem is not None

        # Try to find item URL
        link_elem = elem.find('a', href=True)
        if link_elem:
            href = link_elem['href']
            if href.startswith('/item/'):
                item['url'] = f"https://jp.mercari.com{href}"
                item['item_id'] = href.split('/')[-1]

        # Only return if we got at least price
        if 'price' in item:
            item['scraped_at'] = datetime.now().isoformat()
            return item

        return None

    def scrape_cards(self, card_list, status='sold_out'):
        """
        Scrape multiple cards

        Args:
            card_list: List of card names to search
            status: 'sold_out' or 'on_sale'

        Returns:
            DataFrame with all results
        """
        all_results = []

        print(f"\n{'='*50}")
        print(f"Starting Mercari scrape")
        print(f"Cards to scrape: {len(card_list)}")
        print(f"Status filter: {status}")
        print(f"Daily limit: {self.daily_limit}")
        print(f"{'='*50}\n")

        for i, card_name in enumerate(card_list):
            print(f"\n[{i+1}/{len(card_list)}] {card_name}")

            # Check daily limit
            if self.request_count >= self.daily_limit:
                print(f"\nDaily limit reached. Stopping.")
                break

            items = self.search_card(card_name, status=status)

            for item in items:
                item['search_term'] = card_name
                all_results.append(item)

        # Convert to DataFrame
        df = pd.DataFrame(all_results)

        # Save results
        if not df.empty:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(self.output_dir, f'mercari_data_{timestamp}.csv')
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"\nSaved {len(df)} items to {output_file}")

        return df

    def get_card_stats(self, df, remove_outliers=True):
        """
        Calculate statistics for scraped cards with outlier removal

        Uses IQR method to remove outliers and calculates robust statistics
        """
        if df.empty:
            return {}

        def calculate_robust_stats(group):
            """Calculate robust statistics with outlier removal"""
            prices = group['price'].values

            if len(prices) < 3:
                # Not enough data for outlier removal
                return pd.Series({
                    'count': len(prices),
                    'mean': prices.mean() if len(prices) > 0 else 0,
                    'median': np.median(prices) if len(prices) > 0 else 0,
                    'min': prices.min() if len(prices) > 0 else 0,
                    'max': prices.max() if len(prices) > 0 else 0,
                    'std': prices.std() if len(prices) > 1 else 0,
                    'sold_count': group['is_sold'].sum(),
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

                # Filter outliers
                mask = (prices >= lower_bound) & (prices <= upper_bound)
                clean_prices = prices[mask]
                outliers_removed = len(prices) - len(clean_prices)

                if len(clean_prices) == 0:
                    clean_prices = prices  # Fall back to all prices
                    outliers_removed = 0
            else:
                clean_prices = prices
                outliers_removed = 0

            # Calculate recommended price (trimmed mean)
            if len(clean_prices) >= 5:
                # Trimmed mean: remove top and bottom 10%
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
                'sold_count': group['is_sold'].sum(),
                'outliers_removed': outliers_removed,
                'recommended_price': round(recommended, 0)  # 추천 가격 (이상치 제거 후)
            })

        stats = df.groupby('search_term').apply(calculate_robust_stats)

        return stats.round(0)

    def get_market_price(self, df):
        """
        Get the most reliable market price estimate for each card

        Returns median of clean data (outliers removed) as the market price
        """
        stats = self.get_card_stats(df, remove_outliers=True)

        if stats.empty:
            return {}

        # Use recommended_price as the market price
        market_prices = stats['recommended_price'].to_dict()

        return market_prices


def main():
    """Main function for testing"""
    scraper = MercariScraper()

    # Test with a few cards
    test_cards = [
        'リザードン SAR',
        'ピカチュウ AR',
        'サナ SAR',
    ]

    print("Testing Mercari scraper with sample cards...")
    print("Note: This uses slow requests to avoid detection.")
    print("Full scraping should be done overnight.\n")

    # Only scrape 1 card for testing
    df = scraper.scrape_cards(test_cards[:1], status='sold_out')

    if not df.empty:
        print("\nSample results:")
        print(df.head())

        stats = scraper.get_card_stats(df)
        print("\nStatistics:")
        print(stats)
    else:
        print("\nNo results found. Mercari may have changed their HTML structure.")
        print("Check the search URL manually and update _parse_search_results().")


if __name__ == '__main__':
    main()
