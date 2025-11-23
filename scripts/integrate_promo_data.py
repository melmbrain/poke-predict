"""
프로모 카드 데이터를 기존 all_data_complete.csv 형식으로 변환하고 통합하는 스크립트

입력:
- data/interpolated/promo_daily/all_promo_cards_daily.csv (281 high-value promos)
- data/interpolated/mid_price_daily/all_mid_price_promo_daily.csv (108 mid-price promos)

출력:
- all_data_with_promos.csv (통합된 데이터)
"""

import pandas as pd
import sys
import os
from datetime import datetime

# Windows 인코딩 설정
sys.stdout.reconfigure(encoding='utf-8')

def load_promo_data():
    """프로모 카드 및 고등급 카드 daily 데이터 로드"""

    # High-value promos (50k+)
    high_value_path = 'data/interpolated/promo_daily/all_promo_cards_daily.csv'
    high_value_master = 'data/mercari/high_value_promo_cards_list.csv'
    # Mid-price promos (10k-50k)
    mid_price_path = 'data/interpolated/mid_price_daily/all_mid_price_promo_daily.csv'
    mid_price_master = 'data/mercari/mid_price_promo_cards_list.csv'
    # High-rarity cards (SR/HR/SAR/UR etc.)
    high_rarity_path = 'data/interpolated/high_rarity_daily/all_high_rarity_daily.csv'
    high_rarity_master = 'data/mercari/high_rarity_valuable_cards_list.csv'

    dfs = []

    # Load high-value promos with card_id mapping
    if os.path.exists(high_value_path):
        df_high = pd.read_csv(high_value_path)
        df_high['price_tier'] = 'high_value'

        # Load master list for card_id mapping
        if os.path.exists(high_value_master):
            master_high = pd.read_csv(high_value_master, encoding='utf-8-sig')
            if 'card_id' in master_high.columns:
                card_id_map = dict(zip(master_high['card_name'], master_high['card_id']))
                df_high['real_card_id'] = df_high['card_name'].map(card_id_map)
                print(f"High-value: mapped {df_high['real_card_id'].notna().sum()} card IDs")

        dfs.append(df_high)
        print(f"High-value promos loaded: {len(df_high):,} rows")

    # Load mid-price promos with card_id mapping
    if os.path.exists(mid_price_path):
        df_mid = pd.read_csv(mid_price_path)
        df_mid['price_tier'] = 'mid_price'

        # Load master list for card_id mapping
        if os.path.exists(mid_price_master):
            master_mid = pd.read_csv(mid_price_master, encoding='utf-8-sig')
            if 'card_id' in master_mid.columns:
                card_id_map = dict(zip(master_mid['card_name'], master_mid['card_id']))
                df_mid['real_card_id'] = df_mid['card_name'].map(card_id_map)
                print(f"Mid-price: mapped {df_mid['real_card_id'].notna().sum()} card IDs")

        dfs.append(df_mid)
        print(f"Mid-price promos loaded: {len(df_mid):,} rows")

    # Load high-rarity cards with card_id mapping
    if os.path.exists(high_rarity_path):
        df_rarity = pd.read_csv(high_rarity_path)
        df_rarity['price_tier'] = 'high_rarity'

        # Load master list for card_id mapping
        if os.path.exists(high_rarity_master):
            master_rarity = pd.read_csv(high_rarity_master, encoding='utf-8-sig')
            if 'card_id' in master_rarity.columns:
                card_id_map = dict(zip(master_rarity['card_name'], master_rarity['card_id']))
                df_rarity['real_card_id'] = df_rarity['card_name'].map(card_id_map)
                print(f"High-rarity: mapped {df_rarity['real_card_id'].notna().sum()} card IDs")

        dfs.append(df_rarity)
        print(f"High-rarity cards loaded: {len(df_rarity):,} rows")

    if not dfs:
        raise FileNotFoundError("No promo/rarity data files found!")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal data: {len(combined):,} rows")
    print(f"Unique cards: {combined['card_name'].nunique()}")

    return combined

def convert_to_existing_format(promo_df):
    """프로모 데이터를 기존 all_data_complete.csv 형식으로 변환"""

    # 날짜 형식 통일 (다양한 형식 지원)
    promo_df['日付'] = pd.to_datetime(promo_df['date'], format='mixed').dt.strftime('%Y-%m-%d')

    # 카드 ID 사용 (마스터 리스트에서 매핑된 실제 ID 사용)
    # real_card_id가 있으면 사용, 없으면 card_name 기반 ID 생성
    promo_df['カードID'] = promo_df.apply(
        lambda row: row['real_card_id'] if pd.notna(row.get('real_card_id')) else f"PROMO/{row['card_name']}",
        axis=1
    )

    # 카드명 (원본 유지)
    promo_df['カード名'] = promo_df['card_name']

    # 카테고리 설정 (고등급 카드는 '高レア'로 구분)
    promo_df['カテゴリ'] = promo_df['price_tier'].apply(
        lambda x: '高レア' if x == 'high_rarity' else 'プロモ'
    )

    # 가격 정보 매핑
    # avg_price를 カードラッシュ買取으로 사용 (프로모 데이터의 기준 가격)
    promo_df['カードラッシュ買取'] = promo_df['avg_price']

    # 빈 컬럼들 (기존 형식과 맞추기 위해)
    promo_df['カードラッシュ販売'] = None
    promo_df['カードラッシュ在庫'] = None
    promo_df['メルカリ平均'] = None
    promo_df['メルカリ販売数'] = None
    promo_df['メルカリ取引数_スクレイプ'] = None
    promo_df['メルカリ最安値_スクレイプ'] = None
    promo_df['メルカリ最高値_スクレイプ'] = None
    promo_df['メルカリ中央値_スクレイプ'] = None
    promo_df['メルカリ平均値_スクレイプ'] = None
    promo_df['スクレイプ開始日'] = None
    promo_df['スクレイプ終了日'] = None
    promo_df['スクレイプ実行日'] = None
    promo_df['スクレイプ方法'] = None
    promo_df['価格トレンド'] = None
    promo_df['価格変動率'] = None

    # 비고에 데이터 소스 정보 추가
    promo_df['備考'] = promo_df.apply(
        lambda row: f"source:{row['source']},tier:{row['price_tier']},interpolated:{row.get('is_interpolated', False)}",
        axis=1
    )

    # 최종 컬럼 선택 (기존 형식과 동일)
    columns = [
        '日付', 'カードID', 'カード名', 'カテゴリ',
        'カードラッシュ買取', 'カードラッシュ販売', 'カードラッシュ在庫',
        'メルカリ平均', 'メルカリ販売数',
        'メルカリ取引数_スクレイプ', 'メルカリ最安値_スクレイプ',
        'メルカリ最高値_スクレイプ', 'メルカリ中央値_スクレイプ', 'メルカリ平均値_スクレイプ',
        'スクレイプ開始日', 'スクレイプ終了日', 'スクレイプ実行日', 'スクレイプ方法',
        '価格トレンド', '価格変動率', '備考'
    ]

    result = promo_df[columns].copy()

    return result

def merge_with_existing(promo_converted, existing_path='all_data_complete.csv'):
    """기존 데이터와 병합"""

    # 기존 데이터 로드
    if os.path.exists(existing_path):
        existing_df = pd.read_csv(existing_path, encoding='utf-8-sig')
        print(f"\nExisting data loaded: {len(existing_df):,} rows")
        print(f"Existing unique cards: {existing_df['カード名'].nunique()}")

        # 중복 제거 (카드ID 기준)
        # 기존 데이터에 있는 카드ID는 제외 (날짜+카드ID 조합)
        existing_keys = set(zip(existing_df['日付'].astype(str), existing_df['カードID']))

        # 새 데이터의 키 생성
        promo_converted['_key'] = list(zip(
            promo_converted['日付'].astype(str),
            promo_converted['カードID']
        ))

        # 중복 확인
        promo_converted['_is_dup'] = promo_converted['_key'].isin(existing_keys)
        dup_count = promo_converted['_is_dup'].sum()

        if dup_count > 0:
            print(f"\nRemoving {dup_count:,} duplicate date-card combinations")
            promo_converted = promo_converted[~promo_converted['_is_dup']]

        # 임시 컬럼 제거
        promo_converted = promo_converted.drop(columns=['_key', '_is_dup'])
        print(f"After removing overlaps: {len(promo_converted):,} rows")

        # 병합
        merged = pd.concat([existing_df, promo_converted], ignore_index=True)
    else:
        print(f"\nWarning: {existing_path} not found, using only promo data")
        merged = promo_converted

    # 날짜순 정렬
    merged['日付'] = pd.to_datetime(merged['日付'])
    merged = merged.sort_values(['日付', 'カード名'])
    merged['日付'] = merged['日付'].dt.strftime('%Y-%m-%d')

    return merged

def main():
    print("=" * 60)
    print("프로모 카드 데이터 통합 스크립트")
    print("=" * 60)

    # 1. 프로모 데이터 로드
    print("\n[1] Loading promo data...")
    promo_df = load_promo_data()

    # 2. 형식 변환
    print("\n[2] Converting to existing format...")
    promo_converted = convert_to_existing_format(promo_df)
    print(f"Converted rows: {len(promo_converted):,}")

    # 3. 기존 데이터와 병합
    print("\n[3] Merging with existing data...")
    merged = merge_with_existing(promo_converted)

    # 4. 저장
    output_path = 'all_data_with_promos.csv'
    merged.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[4] Saved to: {output_path}")
    print(f"Total rows: {len(merged):,}")
    print(f"Total unique cards: {merged['カード名'].nunique()}")

    # 5. 요약 통계
    print("\n" + "=" * 60)
    print("통합 완료 요약")
    print("=" * 60)

    # 날짜 범위
    date_min = merged['日付'].min()
    date_max = merged['日付'].max()
    print(f"Date range: {date_min} to {date_max}")

    # 카테고리별 통계
    if 'カテゴリ' in merged.columns:
        print("\nBy category:")
        for cat, group in merged.groupby('カテゴリ'):
            print(f"  {cat}: {len(group):,} rows, {group['カード名'].nunique()} cards")

    # 가격 범위
    buy_prices = merged['カードラッシュ買取'].dropna()
    if len(buy_prices) > 0:
        print(f"\nPrice range (カードラッシュ買取):")
        print(f"  Min: {buy_prices.min():,.0f}")
        print(f"  Max: {buy_prices.max():,.0f}")
        print(f"  Mean: {buy_prices.mean():,.0f}")

    print("\n" + "=" * 60)
    print("통합 완료! 이제 전처리 파이프라인을 실행할 수 있습니다.")
    print("=" * 60)

    return merged

if __name__ == '__main__':
    main()
