#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mercari Playwright Scraper
Web scraping for more data and older transactions
"""

import asyncio
import pandas as pd
import re
import os
import sys
from datetime import datetime
from playwright.async_api import async_playwright

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MercariPlaywrightScraper:
    """Mercari scraper using Playwright for web scraping"""

    def __init__(self, output_dir='data/mercari'):
        self.output_dir = output_dir
        self.request_count = 0
        os.makedirs(output_dir, exist_ok=True)

        # Filtering keywords
        self.grading_keywords = [
            'PSA', 'CGC', 'BGS', 'ARS', 'ACE',
            'psa', 'cgc', 'bgs', 'ars', 'ace',
            '鑑定', '鑑定品', 'グレーディング',
        ]

        self.bundle_keywords = [
            'セット', 'まとめ', '枚セット', '枚まとめ',
            'まとめ売り', '引退', 'コレクション',
            '大量', 'パック', '未開封',
            'BOX', 'ボックス', 'box',
            '重量', '重さ', 'g以上', 'グラム',
        ]

    def _is_graded_card(self, name):
        """Check if item name contains grading company keywords"""
        if not name:
            return False
        return any(keyword in name for keyword in self.grading_keywords)

    def _is_bundle_sale(self, name):
        """Check if item is a bundle/set sale"""
        if not name:
            return False
        return any(keyword in name for keyword in self.bundle_keywords)

    def _extract_card_number(self, text):
        """Extract card number pattern like '134/108' from text"""
        if not text:
            return None
        match = re.search(r'(\d{1,3})/(\d{2,3})', text)
        if match:
            return match.group(0)
        return None

    async def scrape_sold_items(self, keyword, max_pages=10, min_price=None, max_price=None):
        """
        Scrape sold items from Mercari using Playwright

        Args:
            keyword: Search keyword
            max_pages: Maximum pages to scrape (each page ~120 items)
            min_price: Minimum price filter
            max_price: Maximum price filter

        Returns:
            List of item dictionaries
        """
        items = []
        seen_ids = set()  # Track seen item IDs to avoid duplicates

        async with async_playwright() as p:
            # Launch browser
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                locale='ja-JP'
            )
            page = await context.new_page()

            # Build search URL
            # Mercari sold items URL format
            base_url = 'https://jp.mercari.com/search'

            # URL encode the keyword
            from urllib.parse import quote
            encoded_keyword = quote(keyword)

            # Build URL manually for better control
            url_parts = [
                f'keyword={encoded_keyword}',
                'status=sold_out',
                'category_id=1289',  # Pokemon cards
                'item_condition_id%5B%5D=1',
                'item_condition_id%5B%5D=2',
                'item_condition_id%5B%5D=3',
            ]

            if min_price:
                url_parts.append(f'price_min={min_price}')
            if max_price:
                url_parts.append(f'price_max={max_price}')

            param_str = '&'.join(url_parts)
            url = f'{base_url}?{param_str}'

            print(f"\nAccessing: {url[:100]}...")

            try:
                # Navigate to search page with longer timeout
                await page.goto(url, wait_until='domcontentloaded', timeout=60000)
                await asyncio.sleep(3)

                # Scroll to trigger lazy loading
                await page.evaluate('window.scrollTo(0, 500)')
                await asyncio.sleep(2)

                for page_num in range(max_pages):
                    print(f"  Scraping page {page_num + 1}...")

                    # Wait for items to load
                    await page.wait_for_selector('[data-testid="item-cell"]', timeout=10000)

                    # Get all item elements
                    item_elements = await page.query_selector_all('[data-testid="item-cell"]')

                    if not item_elements:
                        print(f"  No items found on page {page_num + 1}")
                        break

                    print(f"  Found {len(item_elements)} items")

                    for element in item_elements:
                        try:
                            # Extract item data - try multiple selectors
                            link = await element.query_selector('a')
                            if not link:
                                # Try getting link from parent
                                link = element
                                href = await element.get_attribute('href')
                            else:
                                href = await link.get_attribute('href')

                            item_id = href.split('/')[-1].split('?')[0] if href else ''

                            # Get item name - try multiple selectors
                            name = ''
                            name_selectors = [
                                '[data-testid="thumbnail-item-name"]',
                                'span[class*="itemName"]',
                                'p[class*="itemName"]',
                                'div[class*="itemName"]',
                            ]
                            for sel in name_selectors:
                                name_el = await element.query_selector(sel)
                                if name_el:
                                    name = await name_el.inner_text()
                                    break

                            if not name:
                                # Try getting all text
                                all_text = await element.inner_text()
                                lines = all_text.split('\n')
                                name = lines[0] if lines else ''

                            # Get price from aria-label which contains JPY price
                            # Format: "商品名の画像 売り切れ XX,XXX円 KRWYYY,YYY"
                            price = 0

                            # First try to get from thumbnail div's aria-label
                            thumbnail_div = await element.query_selector('div.merItemThumbnail')
                            if thumbnail_div:
                                aria_label = await thumbnail_div.get_attribute('aria-label')
                                if aria_label:
                                    # Extract JPY price (format: "70,999円")
                                    price_match = re.search(r'([\d,]+)円', aria_label)
                                    if price_match:
                                        price = int(price_match.group(1).replace(',', ''))

                            # Fallback: try to extract from text directly
                            if price == 0:
                                all_text = await element.inner_text()
                                # Get all span texts and find the JPY one
                                spans = await element.query_selector_all('span')
                                for span in spans:
                                    text = await span.inner_text()
                                    # Look for pattern without KRW
                                    if text and not 'KRW' in text:
                                        price_match = re.search(r'([\d,]+)', text)
                                        if price_match:
                                            potential_price = int(price_match.group(1).replace(',', ''))
                                            # Sanity check: price should be reasonable
                                            if 1000 <= potential_price <= 10000000:
                                                price = potential_price
                                                break

                            # Filter by min_price
                            if min_price and price < min_price:
                                continue

                            # Filter graded and bundle
                            if self._is_graded_card(name):
                                continue
                            if self._is_bundle_sale(name):
                                continue

                            # Skip if already seen
                            if item_id in seen_ids:
                                continue
                            seen_ids.add(item_id)

                            item_data = {
                                'item_id': item_id,
                                'name': name,
                                'price': price,
                                'status': 'sold_out',
                                'search_term': keyword,
                                'scraped_at': datetime.now().isoformat(),
                                'is_sold': True
                            }

                            items.append(item_data)

                        except Exception as e:
                            continue

                    self.request_count += 1

                    # Track items collected on this page
                    items_before = len(items)
                    print(f"    Collected {len(items) - items_before + len([e for e in item_elements if True])} new items on this page")

                    # Try to go to next page
                    next_button = await page.query_selector('[data-testid="pagination-next-button"]')
                    if next_button:
                        is_disabled = await next_button.get_attribute('disabled')
                        if is_disabled:
                            print("  Reached last page")
                            break

                        await next_button.click()
                        await asyncio.sleep(2)
                    else:
                        # Try infinite scroll - scroll multiple times to load more
                        prev_item_count = len(item_elements)

                        for scroll_attempt in range(3):  # Try scrolling multiple times
                            await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
                            await asyncio.sleep(1.5)

                        # Check if more items loaded
                        new_items = await page.query_selector_all('[data-testid="item-cell"]')
                        if len(new_items) <= prev_item_count:
                            print("  No more items to load")
                            break

                        print(f"    Scrolled and loaded {len(new_items)} items total")

            except Exception as e:
                print(f"  Error: {str(e)}")

            finally:
                await browser.close()

        print(f"  Total items collected: {len(items)}")
        return items

    async def scrape_with_dates(self, keyword, max_pages=5, min_price=None):
        """
        Scrape items and get individual item details for sold dates

        This is slower but gets exact sold dates
        """
        # First get item list
        items = await self.scrape_sold_items(keyword, max_pages, min_price)

        if not items:
            return []

        print(f"\n  Getting details for {len(items)} items...")

        detailed_items = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                locale='ja-JP'
            )
            page = await context.new_page()

            for i, item in enumerate(items):
                try:
                    item_url = f"https://jp.mercari.com/item/{item['item_id']}"
                    await page.goto(item_url, wait_until='networkidle', timeout=15000)

                    # Try to get sold date from page
                    # This varies by Mercari's page structure
                    date_text = None

                    # Look for date in various places
                    date_selectors = [
                        '[data-testid="item-sold-date"]',
                        '.merText.primary.small',
                        'time',
                    ]

                    for selector in date_selectors:
                        el = await page.query_selector(selector)
                        if el:
                            date_text = await el.inner_text()
                            if date_text and ('/' in date_text or '-' in date_text):
                                break

                    if date_text:
                        # Parse date (format varies)
                        item['sold_at'] = date_text
                    else:
                        item['sold_at'] = None

                    detailed_items.append(item)

                    if (i + 1) % 10 == 0:
                        print(f"    Processed {i + 1}/{len(items)} items")

                    await asyncio.sleep(0.5)

                except Exception as e:
                    detailed_items.append(item)
                    continue

            await browser.close()

        return detailed_items


async def main():
    """Test the Playwright scraper"""
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    print("=" * 60)
    print("Mercari Playwright Scraper Test")
    print("=" * 60)

    scraper = MercariPlaywrightScraper()

    # Test with Victini BWR
    keyword = 'ビクティニ BWR プロモ'
    min_price = 50000  # Higher to match 買取 price better

    print(f"\nSearching: {keyword}")
    print(f"Min price: ¥{min_price:,}")

    items = await scraper.scrape_sold_items(keyword, max_pages=3, min_price=min_price)

    if items:
        df = pd.DataFrame(items)

        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)

        print(f"\nTotal items: {len(df)}")
        print(f"Price range: ¥{df['price'].min():,} ~ ¥{df['price'].max():,}")
        print(f"Mean price: ¥{int(df['price'].mean()):,}")
        print(f"Median price: ¥{int(df['price'].median()):,}")

        # Save
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'data/mercari/playwright_test_{timestamp}.csv'
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\nSaved to {output_file}")
    else:
        print("\nNo results found")


if __name__ == '__main__':
    asyncio.run(main())
