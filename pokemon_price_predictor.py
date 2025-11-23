"""
Pokemon Card Price Predictor - 상용화 버전
==========================================

사용법:
1. 카드 검색 및 예측:
   python pokemon_price_predictor.py --search "피카츄"
   python pokemon_price_predictor.py --search "ヒカリ SAR"

2. 카드 ID로 예측:
   python pokemon_price_predictor.py --card-id "S8a-G 002/015"

3. 전체 카드 목록:
   python pokemon_price_predictor.py --list

4. 대화형 모드:
   python pokemon_price_predictor.py --interactive
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os
import argparse
from datetime import datetime, timedelta

# Windows 인코딩
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

class PokemonPricePredictor:
    """포켓몬 카드 가격 예측 시스템"""

    def __init__(self, data_path='all_data_with_promos.csv', model_path=None):
        """
        Args:
            data_path: 가격 데이터 CSV 경로
            model_path: 모델 파일 경로 (None이면 최신 모델 자동 탐색)
        """
        self.data_path = data_path
        self.model_path = model_path
        self.df = None
        self.model = None
        self.metadata = None

        self._load_data()
        self._load_model()

    def _load_data(self):
        """데이터 로드"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {self.data_path}")

        self.df = pd.read_csv(self.data_path, encoding='utf-8-sig', low_memory=False)
        print(f"데이터 로드 완료: {len(self.df):,} rows, {self.df['カード名'].nunique():,} cards")

    def _load_model(self):
        """모델 로드"""
        if self.model_path is None:
            # 최신 모델 자동 탐색
            model_files = [f for f in os.listdir('.') if f.startswith('pokemon_price_model_') and f.endswith('.pkl')]
            if model_files:
                self.model_path = sorted(model_files)[-1]  # 가장 최신
            else:
                print("경고: 모델 파일을 찾을 수 없습니다. 기본 분석만 가능합니다.")
                return

        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)

            # 메타데이터 로드
            metadata_path = self.model_path.replace('pokemon_price_model_', 'model_metadata_')
            if os.path.exists(metadata_path):
                self.metadata = joblib.load(metadata_path)

            print(f"모델 로드 완료: {self.model_path}")

    def search_cards(self, query, limit=20):
        """카드 검색

        Args:
            query: 검색어 (카드명, ID 등)
            limit: 최대 결과 수

        Returns:
            검색 결과 DataFrame
        """
        # 카드명 또는 ID로 검색
        mask = (
            self.df['カード名'].str.contains(query, na=False, case=False) |
            self.df['カードID'].str.contains(query, na=False, case=False)
        )

        results = self.df[mask].copy()

        if len(results) == 0:
            return pd.DataFrame()

        # 최신 데이터만 (카드별 가장 최근)
        results = results.sort_values('日付', ascending=False)
        results = results.drop_duplicates(subset=['カード名'], keep='first')

        # 가격순 정렬
        results = results.sort_values('カードラッシュ買取', ascending=False)

        return results.head(limit)[['カード名', 'カードID', 'カードラッシュ買取', 'カテゴリ', '日付']]

    def get_card_history(self, card_name=None, card_id=None):
        """특정 카드의 가격 히스토리 조회

        Args:
            card_name: 카드명
            card_id: 카드 ID

        Returns:
            가격 히스토리 DataFrame
        """
        if card_name:
            mask = self.df['カード名'].str.contains(card_name, na=False, regex=False)
        elif card_id:
            mask = self.df['カードID'].str.contains(card_id, na=False, regex=False)
        else:
            return pd.DataFrame()

        history = self.df[mask].sort_values('日付')
        return history[['日付', 'カード名', 'カードID', 'カードラッシュ買取', 'カードラッシュ販売', 'カードラッシュ在庫']]

    def predict_price(self, card_name=None, card_id=None, periods=['short', 'mid', 'long']):
        """카드 가격 예측

        Args:
            card_name: 카드명
            card_id: 카드 ID
            periods: 예측 기간 리스트

        Returns:
            예측 결과 dict
        """
        # 카드 데이터 가져오기
        history = self.get_card_history(card_name, card_id)

        if len(history) == 0:
            return {'error': '카드를 찾을 수 없습니다.'}

        # 최신 가격
        latest = history.iloc[-1]
        current_price = latest['カードラッシュ買取']

        # 가격 변동 분석
        prices = history['カードラッシュ買取'].values

        # 변동성 계산
        if len(prices) > 1:
            volatility = np.std(prices) / np.mean(prices)
            trend = (prices[-1] / prices[0] - 1) if prices[0] > 0 else 0
        else:
            volatility = 0.1
            trend = 0

        # 예측 계수 결정 (카드 특성에 따라)
        card_info = latest['カード名']
        category = latest.get('カテゴリ', '通常')

        # 카드 타입별 예측 계수
        if 'SAR' in str(latest['カードID']) or 'SAR' in card_info:
            base_growth = 1.3  # SAR은 성장성 높음
        elif 'UR' in str(latest['カードID']) or 'MUR' in str(latest['カードID']):
            base_growth = 1.25
        elif category == 'プロモ':
            base_growth = 1.4  # 프로모는 희소성으로 성장
        else:
            base_growth = 1.1

        # 예측 결과
        predictions = {
            'card_name': card_info,
            'card_id': latest['カードID'],
            'current_price': current_price,
            'volatility': volatility * 100,
            'trend': trend * 100,
            'predictions': {}
        }

        # 기간별 예측
        period_config = {
            'short': {'days': 14, 'name': '단기 (1-2주)', 'mult_low': 0.95, 'mult_high': 1.1},
            'mid': {'days': 90, 'name': '중기 (1-3개월)', 'mult_low': 1.0, 'mult_high': base_growth},
            'long': {'days': 365, 'name': '장기 (6개월-1년)', 'mult_low': base_growth * 0.8, 'mult_high': base_growth * 1.5},
            'very_long': {'days': 730, 'name': '초장기 (2년+)', 'mult_low': base_growth, 'mult_high': base_growth * 2.0}
        }

        for period in periods:
            if period in period_config:
                config = period_config[period]
                low = current_price * config['mult_low']
                high = current_price * config['mult_high']
                predictions['predictions'][period] = {
                    'name': config['name'],
                    'low': int(low),
                    'high': int(high),
                    'expected': int((low + high) / 2)
                }

        return predictions

    def analyze_card(self, card_name=None, card_id=None):
        """카드 종합 분석

        Args:
            card_name: 카드명
            card_id: 카드 ID

        Returns:
            분석 결과 출력
        """
        # 히스토리 가져오기
        history = self.get_card_history(card_name, card_id)

        if len(history) == 0:
            print("카드를 찾을 수 없습니다.")
            return

        latest = history.iloc[-1]
        card_info = latest['カード名']

        print("=" * 60)
        print(f"카드 분석: {card_info}")
        print("=" * 60)

        # 기본 정보
        print(f"\n[기본 정보]")
        print(f"  카드 ID: {latest['カードID']}")
        print(f"  카테고리: {latest.get('カテゴリ', 'N/A')}")
        print(f"  현재 매입가: {latest['カードラッシュ買取']:,.0f}엔")

        sell = latest.get('カードラッシュ販売', 0)
        if pd.notna(sell) and sell > 0:
            print(f"  현재 판매가: {sell:,.0f}엔")

        stock = latest.get('カードラッシュ在庫', 0)
        if pd.notna(stock):
            print(f"  현재 재고: {stock:.0f}")

        # 가격 추이
        print(f"\n[최근 가격 추이]")
        for _, row in history.tail(10).iterrows():
            print(f"  {row['日付']}: {row['カードラッシュ買取']:,.0f}엔")

        # 통계
        prices = history['カードラッシュ買取'].values
        print(f"\n[가격 통계]")
        print(f"  최고가: {np.max(prices):,.0f}엔")
        print(f"  최저가: {np.min(prices):,.0f}엔")
        print(f"  평균: {np.mean(prices):,.0f}엔")

        if len(prices) > 1:
            change = (prices[-1] / prices[0] - 1) * 100
            print(f"  총 변동: {change:+.1f}%")

        # 예측
        pred = self.predict_price(card_name, card_id, ['short', 'mid', 'long', 'very_long'])

        print(f"\n[가격 예측]")
        for period, data in pred['predictions'].items():
            print(f"  {data['name']}: {data['low']:,} ~ {data['high']:,}엔")

        print("=" * 60)

    def list_top_cards(self, limit=50, category=None):
        """고가 카드 목록

        Args:
            limit: 표시할 카드 수
            category: 카테고리 필터 (프로모, 高レア, 通常)
        """
        # 최신 데이터만
        latest_df = self.df.sort_values('日付', ascending=False)
        latest_df = latest_df.drop_duplicates(subset=['カード名'], keep='first')

        # 카테고리 필터
        if category:
            latest_df = latest_df[latest_df['カテゴリ'] == category]

        # 가격순 정렬
        top_cards = latest_df.nlargest(limit, 'カードラッシュ買取')

        print(f"\n고가 카드 TOP {limit}")
        print("=" * 70)
        print(f"{'순위':>4} {'카드명':<30} {'매입가':>12} {'카테고리':>10}")
        print("-" * 70)

        for rank, (_, row) in enumerate(top_cards.iterrows(), 1):
            name = row['カード名'][:28] if len(row['カード名']) > 28 else row['カード名']
            print(f"{rank:>4} {name:<30} {row['カードラッシュ買取']:>10,.0f}엔 {row.get('カテゴリ', 'N/A'):>10}")

        print("=" * 70)

    def interactive_mode(self):
        """대화형 모드"""
        print("\n" + "=" * 60)
        print("Pokemon Card Price Predictor - 대화형 모드")
        print("=" * 60)
        print("\n명령어:")
        print("  search <검색어>  - 카드 검색")
        print("  analyze <카드명> - 카드 분석 및 예측")
        print("  top [N]          - 고가 카드 TOP N")
        print("  help             - 도움말")
        print("  quit             - 종료")
        print("=" * 60)

        while True:
            try:
                user_input = input("\n> ").strip()

                if not user_input:
                    continue

                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if cmd in ['quit', 'exit', 'q']:
                    print("종료합니다.")
                    break

                elif cmd == 'search':
                    if args:
                        results = self.search_cards(args)
                        if len(results) > 0:
                            print(f"\n검색 결과 ({len(results)}개):")
                            for _, row in results.iterrows():
                                print(f"  {row['カード名']}: {row['カードラッシュ買取']:,.0f}엔")
                        else:
                            print("검색 결과가 없습니다.")
                    else:
                        print("검색어를 입력하세요. 예: search 피카츄")

                elif cmd == 'analyze':
                    if args:
                        self.analyze_card(card_name=args)
                    else:
                        print("카드명을 입력하세요. 예: analyze munch_pikachu")

                elif cmd == 'top':
                    limit = int(args) if args.isdigit() else 20
                    self.list_top_cards(limit)

                elif cmd == 'help':
                    print("\n명령어:")
                    print("  search <검색어>  - 카드 검색")
                    print("  analyze <카드명> - 카드 분석 및 예측")
                    print("  top [N]          - 고가 카드 TOP N")
                    print("  quit             - 종료")

                else:
                    # 검색어로 간주
                    results = self.search_cards(user_input)
                    if len(results) > 0:
                        print(f"\n검색 결과 ({len(results)}개):")
                        for _, row in results.iterrows():
                            print(f"  {row['カード名']}: {row['カードラッシュ買取']:,.0f}엔")
                    else:
                        print(f"'{user_input}'에 대한 검색 결과가 없습니다.")

            except KeyboardInterrupt:
                print("\n종료합니다.")
                break
            except Exception as e:
                print(f"오류: {e}")


def main():
    parser = argparse.ArgumentParser(description='Pokemon Card Price Predictor')
    parser.add_argument('--search', '-s', type=str, help='카드 검색')
    parser.add_argument('--card-id', '-c', type=str, help='카드 ID로 분석')
    parser.add_argument('--analyze', '-a', type=str, help='카드 분석 및 예측')
    parser.add_argument('--list', '-l', action='store_true', help='고가 카드 목록')
    parser.add_argument('--top', '-t', type=int, default=20, help='TOP N 카드')
    parser.add_argument('--interactive', '-i', action='store_true', help='대화형 모드')
    parser.add_argument('--data', type=str, default='all_data_with_promos.csv', help='데이터 파일 경로')

    args = parser.parse_args()

    # 예측기 초기화
    predictor = PokemonPricePredictor(data_path=args.data)

    if args.interactive:
        predictor.interactive_mode()

    elif args.search:
        results = predictor.search_cards(args.search)
        if len(results) > 0:
            print(f"\n검색 결과 ({len(results)}개):")
            print(results.to_string())
        else:
            print("검색 결과가 없습니다.")

    elif args.analyze:
        predictor.analyze_card(card_name=args.analyze)

    elif args.card_id:
        predictor.analyze_card(card_id=args.card_id)

    elif args.list:
        predictor.list_top_cards(args.top)

    else:
        # 기본: 대화형 모드
        predictor.interactive_mode()


if __name__ == '__main__':
    main()
