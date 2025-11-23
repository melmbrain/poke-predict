#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge new data (11/12) into all_data_complete.csv
"""
import pandas as pd
import numpy as np
import sys
import io

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("="*80)
print("MERGING NEW DATA INTO all_data_complete.csv")
print("="*80)
print()

# ============================================================================
# 1. LOAD EXISTING DATA
# ============================================================================
print("1. Loading existing data...")
existing_df = pd.read_csv('all_data_complete.csv', low_memory=False)
existing_df['日付'] = pd.to_datetime(existing_df['日付'])

print(f"   Existing records: {len(existing_df):,}")
print(f"   Date range: {existing_df['日付'].min()} to {existing_df['日付'].max()}")
print(f"   Unique cards: {existing_df['カードID'].nunique():,}")
print()

# ============================================================================
# 2. LOAD NEW DATA (11/12)
# ============================================================================
print("2. Loading new data (11/12)...")
new_file = 'pokemon_card_prices_2025-11-12.xlsx'

try:
    excel_file = pd.ExcelFile(new_file)
    print(f"   Found {len(excel_file.sheet_names)} sheets")

    # Load all date sheets
    new_data_list = []
    date_sheets = [s for s in excel_file.sheet_names if s.startswith('2025-')]

    print(f"   Processing {len(date_sheets)} date sheets...")

    for sheet in date_sheets:
        df = pd.read_excel(new_file, sheet_name=sheet)
        df['日付'] = pd.to_datetime(df['日付'])
        new_data_list.append(df)
        print(f"     {sheet}: {len(df):,} records")

    new_df = pd.concat(new_data_list, ignore_index=True)
    print(f"\n   New data loaded: {len(new_df):,} records")
    print(f"   Date range: {new_df['日付'].min()} to {new_df['日付'].max()}")
    print(f"   Unique cards: {new_df['カードID'].nunique():,}")
    print()

except Exception as e:
    print(f"   Error loading new data: {e}")
    sys.exit(1)

# ============================================================================
# 3. MERGE DATA
# ============================================================================
print("3. Merging data...")

# Combine all data
combined_df = pd.concat([existing_df, new_df], ignore_index=True)
print(f"   Combined records: {len(combined_df):,}")

# Remove duplicates (same card ID + date)
print("   Removing duplicates...")
initial_count = len(combined_df)
combined_df = combined_df.drop_duplicates(subset=['カードID', '日付'], keep='last')
duplicates_removed = initial_count - len(combined_df)
print(f"   Removed {duplicates_removed:,} duplicate records")

# Sort by date and card ID
combined_df = combined_df.sort_values(['日付', 'カードID']).reset_index(drop=True)

print()

# ============================================================================
# 4. VERIFY MERGED DATA
# ============================================================================
print("4. Verifying merged data...")
print(f"   Total records: {len(combined_df):,}")
print(f"   Date range: {combined_df['日付'].min()} to {combined_df['日付'].max()}")
print(f"   Unique cards: {combined_df['カードID'].nunique():,}")
print(f"   Unique dates: {combined_df['日付'].nunique()}")
print()

# Show date distribution
print("   Date distribution:")
date_counts = combined_df['日付'].value_counts().sort_index()
for date, count in date_counts.items():
    date_str = pd.to_datetime(date).strftime('%Y-%m-%d')
    is_new = "← NEW" if pd.to_datetime(date) > existing_df['日付'].max() else ""
    print(f"     {date_str}: {count:>6,} records {is_new}")
print()

# ============================================================================
# 5. SAVE UPDATED DATA
# ============================================================================
print("5. Saving updated data...")

# Backup existing file
import shutil
backup_file = 'all_data_complete_backup.csv'
print(f"   Creating backup: {backup_file}")
shutil.copy('all_data_complete.csv', backup_file)

# Save new merged data
output_file = 'all_data_complete.csv'
combined_df.to_csv(output_file, index=False)
print(f"   Saved to: {output_file}")
print()

# ============================================================================
# 6. SUMMARY
# ============================================================================
print("="*80)
print("MERGE COMPLETE!")
print("="*80)
print()
print(f"Before: {len(existing_df):,} records ({existing_df['日付'].min()} to {existing_df['日付'].max()})")
print(f"After:  {len(combined_df):,} records ({combined_df['日付'].min()} to {combined_df['日付'].max()})")
print(f"Added:  {len(combined_df) - len(existing_df):,} new records")
print()
print(f"Date range extended by {(combined_df['日付'].max() - existing_df['日付'].max()).days} days")
print()
print("Next steps:")
print("  1. Run: python train_full_model.py  (to retrain with new data)")
print("  2. Run: python predict_single_card.py  (to make predictions)")
print()
print("="*80)
