#!/usr/bin/env python3
"""
Add new daily data from your friend to the complete dataset

Usage:
    python3 add_new_data.py <new_data_file.xlsx>

Example:
    python3 add_new_data.py pokemon_card_prices_2025-11-07.xlsx
"""

import pandas as pd
import sys
import os
from datetime import datetime

print("="*80)
print("ADD NEW DAILY DATA TO COMPLETE DATASET")
print("="*80)
print()

# ============================================================================
# CHECK ARGUMENTS
# ============================================================================
if len(sys.argv) < 2:
    print("❌ Error: No file specified")
    print()
    print("Usage:")
    print("  python3 add_new_data.py <new_data_file.xlsx>")
    print()
    print("Example:")
    print("  python3 add_new_data.py pokemon_card_prices_2025-11-07.xlsx")
    print()
    sys.exit(1)

new_file = sys.argv[1]

if not os.path.exists(new_file):
    print(f"❌ Error: File not found: {new_file}")
    sys.exit(1)

print(f"📦 New data file: {new_file}")
print()

# ============================================================================
# LOAD NEW DATA
# ============================================================================
print("📊 Loading new data...")

# Determine file type
if new_file.endswith('.xlsx'):
    # Excel file - might have multiple sheets
    xl = pd.ExcelFile(new_file)

    if len(xl.sheet_names) == 1:
        # Single sheet
        new_df = pd.read_excel(new_file, sheet_name=0)
        print(f"✅ Loaded 1 sheet: {len(new_df):,} records")
    else:
        # Multiple sheets - combine them
        print(f"   Found {len(xl.sheet_names)} sheets")
        all_sheets = []
        for sheet in xl.sheet_names:
            if sheet.startswith('2025'):  # Date sheets
                df = pd.read_excel(new_file, sheet_name=sheet)
                all_sheets.append(df)
                print(f"     {sheet}: {len(df):,} records")

        new_df = pd.concat(all_sheets, ignore_index=True)
        print(f"✅ Combined {len(new_df):,} total records")
elif new_file.endswith('.csv'):
    new_df = pd.read_csv(new_file)
    print(f"✅ Loaded {len(new_df):,} records")
else:
    print(f"❌ Error: Unsupported file type (need .xlsx or .csv)")
    sys.exit(1)

print()

# ============================================================================
# VALIDATE NEW DATA
# ============================================================================
print("🔍 Validating new data...")

# Check required columns
required_cols = ['日付', 'カードID', 'カード名', 'カードラッシュ買取']
missing_cols = [col for col in required_cols if col not in new_df.columns]

if missing_cols:
    print(f"❌ Error: Missing required columns: {missing_cols}")
    print(f"   Available columns: {list(new_df.columns)}")
    sys.exit(1)

print(f"✅ All required columns present")
print()

# Show new data info
print(f"📊 New data info:")
print(f"   Records: {len(new_df):,}")
print(f"   Unique cards: {new_df['カードID'].nunique():,}")
print(f"   Date range: {new_df['日付'].min()} to {new_df['日付'].max()}")
print(f"   Dates: {sorted(new_df['日付'].unique())}")
print()

# ============================================================================
# LOAD EXISTING DATA
# ============================================================================
print("📦 Loading existing data...")

existing_file = 'all_data_complete.csv'

if not os.path.exists(existing_file):
    print(f"⚠️  Warning: {existing_file} not found")
    print(f"   Creating new dataset from scratch")
    existing_df = pd.DataFrame()
else:
    existing_df = pd.read_csv(existing_file)
    print(f"✅ Loaded existing data: {len(existing_df):,} records")
    print(f"   Date range: {existing_df['日付'].min()} to {existing_df['日付'].max()}")
    print()

# ============================================================================
# CHECK FOR DUPLICATES
# ============================================================================
if len(existing_df) > 0:
    print("🔍 Checking for duplicates...")

    # Check if any dates overlap
    new_dates = set(new_df['日付'].unique())
    existing_dates = set(existing_df['日付'].unique())
    overlap_dates = new_dates & existing_dates

    if overlap_dates:
        print(f"⚠️  Warning: {len(overlap_dates)} dates overlap:")
        for date in sorted(overlap_dates):
            existing_count = len(existing_df[existing_df['日付'] == date])
            new_count = len(new_df[new_df['日付'] == date])
            print(f"     {date}: existing={existing_count:,}, new={new_count:,}")

        print()
        print("   Options:")
        print("   1. Skip overlapping dates (keep existing)")
        print("   2. Replace overlapping dates (use new data)")
        print("   3. Keep both (may have duplicates)")
        print()

        choice = input("   Choose [1/2/3] (default=1): ").strip() or "1"

        if choice == "1":
            # Remove overlapping dates from new data
            new_df = new_df[~new_df['日付'].isin(overlap_dates)]
            print(f"   ✅ Skipped {len(overlap_dates)} overlapping dates")
        elif choice == "2":
            # Remove overlapping dates from existing data
            existing_df = existing_df[~existing_df['日付'].isin(overlap_dates)]
            print(f"   ✅ Replaced {len(overlap_dates)} overlapping dates")
        else:
            print(f"   ⚠️  Keeping both (may create duplicates)")

        print()

# ============================================================================
# COMBINE DATA
# ============================================================================
print("🔄 Combining data...")

# Ensure same columns
if len(existing_df) > 0:
    # Use only common columns
    common_cols = list(set(existing_df.columns) & set(new_df.columns))
    existing_df = existing_df[common_cols]
    new_df = new_df[common_cols]
    print(f"   Using {len(common_cols)} common columns")

combined_df = pd.concat([existing_df, new_df], ignore_index=True)

# Sort by date
combined_df = combined_df.sort_values(['日付', 'カードID'])

print(f"✅ Combined {len(combined_df):,} total records")
print()

# ============================================================================
# VALIDATE COMBINED DATA
# ============================================================================
print("🔍 Validating combined data...")

print(f"   Total records: {len(combined_df):,}")
print(f"   Unique cards: {combined_df['カードID'].nunique():,}")
print(f"   Date range: {combined_df['日付'].min()} to {combined_df['日付'].max()}")
print(f"   Days covered: {combined_df['日付'].nunique()}")
print()

# Show last 5 dates
print("   Last 5 dates:")
last_dates = combined_df.groupby('日付').size().sort_index().tail(5)
for date, count in last_dates.items():
    marker = "🆕" if date in new_df['日付'].unique() else "  "
    print(f"     {marker} {date}: {count:>6,} records")
print()

# ============================================================================
# BACKUP OLD FILE
# ============================================================================
if len(existing_df) > 0:
    backup_file = f'all_data_complete.backup.csv'
    print(f"💾 Creating backup: {backup_file}")
    existing_df_full = pd.read_csv(existing_file)
    existing_df_full.to_csv(backup_file, index=False, encoding='utf-8')
    print(f"✅ Backup saved")
    print()

# ============================================================================
# SAVE UPDATED DATA
# ============================================================================
output_file = 'all_data_complete.csv'

print(f"💾 Saving updated data to {output_file}...")
combined_df.to_csv(output_file, index=False, encoding='utf-8')

file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
print(f"✅ Saved: {output_file} ({file_size_mb:.2f} MB)")
print()

# ============================================================================
# UPDATE OCTOBER/NOVEMBER SPLITS (optional)
# ============================================================================
print("📊 Updating split files...")

# Update october_2025_complete.csv if needed
october_data = combined_df[combined_df['日付'].str.startswith('2025-10')]
if len(october_data) > 0:
    october_data.to_csv('october_2025_complete.csv', index=False, encoding='utf-8')
    print(f"✅ Updated october_2025_complete.csv ({len(october_data):,} records)")

# Update november data
november_data = combined_df[combined_df['日付'].str.startswith('2025-11')]
if len(november_data) > 0:
    november_file = 'november_2025_basic.csv'
    november_data.to_csv(november_file, index=False, encoding='utf-8')
    print(f"✅ Updated {november_file} ({len(november_data):,} records)")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("="*80)
print("✅ UPDATE COMPLETE")
print("="*80)
print()

print(f"""
📊 Summary:

Before:
   {len(existing_df):,} records ({existing_df['日付'].min() if len(existing_df) > 0 else 'N/A'} to {existing_df['日付'].max() if len(existing_df) > 0 else 'N/A'})

After:
   {len(combined_df):,} records ({combined_df['日付'].min()} to {combined_df['日付'].max()})

Added:
   {len(new_df):,} new records ({new_df['日付'].min()} to {new_df['日付'].max()})

Files updated:
   ✅ all_data_complete.csv
   ✅ october_2025_complete.csv (if applicable)
   ✅ november_2025_basic.csv (if applicable)

Backup created:
   📦 all_data_complete.backup.csv

Next steps:
   1. Verify the data looks correct
   2. Re-run preprocessing if you need enhanced features:
      python3 data_preprocessing.py

   3. Re-train model with new data:
      python3 train_full_model.py
""")

print("="*80)
