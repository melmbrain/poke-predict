"""
프로모 카드가 통합된 데이터로 전처리 및 모델 학습 실행

이 스크립트는:
1. all_data_with_promos.csv를 사용하여 전처리 실행
2. train/val/test 데이터 생성
3. 모델 학습 실행
"""

import sys
import os

# 현재 디렉토리 설정
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# core 모듈 경로 추가
sys.path.insert(0, 'scripts/core')

from data_preprocessing import PokemonDataPreprocessor

print("="*80)
print("프로모 카드 통합 데이터 전처리 파이프라인")
print("="*80)

# 통합된 데이터 파일 사용
input_file = 'all_data_with_promos.csv'

if not os.path.exists(input_file):
    print(f"Error: {input_file} not found!")
    print("Please run integrate_promo_data.py first.")
    sys.exit(1)

print(f"\nUsing input file: {input_file}")
print(f"File size: {os.path.getsize(input_file) / (1024*1024):.2f} MB")

# 전처리 실행
preprocessor = PokemonDataPreprocessor([input_file])

# 날짜 범위 조정 (프로모 데이터는 2018-2025년 데이터가 많음)
train_df, val_df, test_df, feature_cols = preprocessor.run_pipeline(
    train_end_date='2025-11-15',  # 학습 데이터 종료일
    val_end_date='2025-11-20'     # 검증 데이터 종료일
)

# 저장
print("\n" + "="*80)
print("Saving processed data...")
print("="*80)

train_df.to_csv('train_data_enhanced.csv', index=False)
val_df.to_csv('val_data_enhanced.csv', index=False)
test_df.to_csv('test_data_enhanced.csv', index=False)

print(f"Saved train_data_enhanced.csv: {len(train_df):,} rows")
print(f"Saved val_data_enhanced.csv: {len(val_df):,} rows")
print(f"Saved test_data_enhanced.csv: {len(test_df):,} rows")

# 요약 통계
print("\n" + "="*80)
print("데이터 요약")
print("="*80)

print(f"Total features: {len(feature_cols)}")
print(f"Total samples: {len(train_df) + len(val_df) + len(test_df):,}")

# 카테고리별 분포
if 'カテゴリ' in train_df.columns:
    print("\nCategory distribution (train):")
    for cat, count in train_df['カテゴリ'].value_counts().items():
        print(f"  {cat}: {count:,}")

print("\n" + "="*80)
print("전처리 완료! 이제 train_full_model.py를 실행할 수 있습니다.")
print("="*80)
