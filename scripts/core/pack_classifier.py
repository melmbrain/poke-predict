#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pokemon Card Pack/Set Classifier
Adds pack information as features for price prediction
"""
import pandas as pd
import numpy as np
import re
import sys
import io

# Only set encoding if not already wrapped
if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer') and not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# PACK DEFINITIONS
# ============================================================================

# 스칼렛 바이올렛 시리즈
SV_PACKS = {
    # 확장팩
    'SV1a': {'name': 'トリプレットビート', 'name_en': 'Triplet Beat', 'release': '2023-03'},
    'SV1S': {'name': 'スカーレットex', 'name_en': 'Scarlet ex', 'release': '2023-01'},
    'SV1V': {'name': 'バイオレットex', 'name_en': 'Violet ex', 'release': '2023-01'},
    'SV2a': {'name': 'ポケモンカード151', 'name_en': 'Pokemon 151', 'release': '2023-06'},
    'SV2D': {'name': 'クレイバースト', 'name_en': 'Clay Burst', 'release': '2023-04'},
    'SV2P': {'name': 'スノーハザード', 'name_en': 'Snow Hazard', 'release': '2023-04'},
    'SV3': {'name': '黒炎の支配者', 'name_en': 'Ruler of the Black Flame', 'release': '2023-07'},
    'SV3a': {'name': 'レイジングサーフ', 'name_en': 'Raging Surf', 'release': '2023-09'},
    'SV4': {'name': '古代の咆哮', 'name_en': 'Ancient Roar', 'release': '2023-10'},
    'SV4K': {'name': '未来の一閃', 'name_en': 'Future Flash', 'release': '2023-10'},
    'SV4a': {'name': 'シャイニートレジャーex', 'name_en': 'Shiny Treasure ex', 'release': '2023-12'},
    'SV5K': {'name': 'ワイルドフォース', 'name_en': 'Wild Force', 'release': '2024-01'},
    'SV5M': {'name': 'サイバージャッジ', 'name_en': 'Cyber Judge', 'release': '2024-01'},
    'SV6': {'name': '変幻の仮面', 'name_en': 'Mask of Change', 'release': '2024-04'},
    'SV6a': {'name': 'ナイトワンダラー', 'name_en': 'Night Wanderer', 'release': '2024-06'},
    'SV7': {'name': 'ステラミラクル', 'name_en': 'Stellar Miracle', 'release': '2024-07'},

    # メガシリーズ (MUR導入)
    'M1L': {'name': 'メガシンフォニア ルカリオ', 'name_en': 'Mega Symphonia Lucario', 'release': '2025-08', 'has_mur': True},
    'M1S': {'name': 'メガブレイブ サナ', 'name_en': 'Mega Brave Gardevoir', 'release': '2025-08', 'has_mur': True},
    'M2': {'name': 'インフェルノX', 'name_en': 'Inferno X', 'release': '2025-09', 'has_mur': True},
    'M3': {'name': 'MEGAドリームex', 'name_en': 'MEGA Dream ex', 'release': '2025-11', 'has_mur': True, 'is_high_class': True},

    # スターターデッキ・プロモ
    'SVG': {'name': 'スタートデッキ', 'name_en': 'Starter Deck', 'release': '2023-01'},
    'SVJL': {'name': 'ジャンボカード', 'name_en': 'Jumbo Card', 'release': '2023-01'},
}

# ソード＆シールド シリーズ
SWSH_PACKS = {
    'S': {'name': 'ソード', 'name_en': 'Sword', 'release': '2019-12'},
    'SH': {'name': 'シールド', 'name_en': 'Shield', 'release': '2019-12'},
    'SA': {'name': '反逆クラッシュ', 'name_en': 'Rebellion Crash', 'release': '2020-03'},
    'SB': {'name': '爆炎ウォーカー', 'name_en': 'Explosive Walker', 'release': '2020-04'},
    # ... more SWSH packs
}

# サン＆ムーン シリーズ
SM_PACKS = {
    'SM': {'name': 'コレクション サン', 'name_en': 'Collection Sun', 'release': '2016-12'},
    'SMH': {'name': 'コレクション ムーン', 'name_en': 'Collection Moon', 'release': '2016-12'},
    # ... more SM packs
}

# XY シリーズ
XY_PACKS = {
    'XY': {'name': 'コレクションX', 'name_en': 'Collection X', 'release': '2013-11'},
    # ... more XY packs
}

# BW シリーズ
BW_PACKS = {
    'BW': {'name': 'ブラックコレクション', 'name_en': 'Black Collection', 'release': '2010-09'},
    # ... more BW packs
}

# Classic/Old series
CLASSIC_PACKS = {
    'DP': {'name': 'ダイヤモンド・パール', 'name_en': 'Diamond & Pearl', 'release': '2006-09'},
    'Pt': {'name': 'プラチナ', 'name_en': 'Platinum', 'release': '2008-10'},
    'HGSS': {'name': 'ハートゴールド・ソウルシルバー', 'name_en': 'HeartGold SoulSilver', 'release': '2009-10'},
}

# All packs combined
ALL_PACKS = {**SV_PACKS, **SWSH_PACKS, **SM_PACKS, **XY_PACKS, **BW_PACKS, **CLASSIC_PACKS}

# ============================================================================
# RARITY DEFINITIONS
# ============================================================================

RARITIES = {
    'MUR': {'name': 'Mega Ultra Rare', 'tier': 1, 'is_new': True},
    'MA': {'name': 'Mega Attack Rare', 'tier': 1, 'is_new': True},  # MEGA Dream ex 신규 레어리티
    'BWR': {'name': 'Black & White Rare', 'tier': 1},  # 화이트플레임/블랙볼트 최고 등급
    'UR': {'name': 'Ultra Rare', 'tier': 2},
    'SAR': {'name': 'Special Art Rare', 'tier': 2},
    'SR': {'name': 'Super Rare', 'tier': 3},
    'SSR': {'name': 'Shiny Super Rare', 'tier': 3},
    'HR': {'name': 'Hyper Rare', 'tier': 3},
    'CHR': {'name': 'Character Rare', 'tier': 3},
    'CSR': {'name': 'Character Super Rare', 'tier': 3},
    'AR': {'name': 'Art Rare', 'tier': 4},
    'RRR': {'name': 'Triple Rare', 'tier': 4},
    'K': {'name': 'Kagayaku (Radiant)', 'tier': 4},
    'RR': {'name': 'Double Rare', 'tier': 5},
    'R': {'name': 'Rare', 'tier': 6},
    'U': {'name': 'Uncommon', 'tier': 7},
    'C': {'name': 'Common', 'tier': 8},
}

# ============================================================================
# PACK TOP RARITY - 팩별 최고 등급 정의
# 시대별로 최고 등급이 다름:
# - MUR: 메가 시리즈 (2025~)
# - BWR: 화이트플레임/블랙볼트 (2025)
# - SAR: 스칼렛 바이올렛 일반 (2023~)
# - UR: 하이클래스팩 (샤이니 시리즈)
# - HR: 썬문/소드실드 (2016~2022) - 2023년 폐지
# - SR: BW/XY (2010~2016)
# - Lv.X: DP/Pt (2006~2009)
# - LEGEND: HGSS (2009~2010)
# ============================================================================

PACK_TOP_RARITY = {
    # =========================================================================
    # 메가 시리즈 (MUR) - 2025년~
    # =========================================================================
    'M1L': 'MUR',   # メガシンフォニア ルカリオ
    'M1S': 'MUR',   # メガブレイブ サナ
    'M2': 'MUR',    # インフェルノX

    # =========================================================================
    # 화이트플레임/블랙볼트 (BWR) - 2025년
    # =========================================================================
    'SV11W': 'BWR',  # ホワイトフレア
    'SV11B': 'BWR',  # ブラックボルト

    # =========================================================================
    # 스칼렛 바이올렛 시리즈 - 2023년~
    # =========================================================================
    # 일반 확장팩 (SAR)
    'SV1S': 'SAR',   # スカーレットex
    'SV1V': 'SAR',   # バイオレットex
    'SV1a': 'SAR',   # トリプレットビート
    'SV2a': 'SAR',   # ポケモンカード151
    'SV2D': 'SAR',   # クレイバースト
    'SV2P': 'SAR',   # スノーハザード
    'SV3': 'SAR',    # 黒炎の支配者
    'SV3a': 'SAR',   # レイジングサーフ
    'SV4K': 'SAR',   # 未来の一閃
    'SV4M': 'SAR',   # 古代の咆哮
    'SV5K': 'SAR',   # ワイルドフォース
    'SV5M': 'SAR',   # サイバージャッジ
    'SV5a': 'SAR',   # クリムゾンヘイズ
    'SV6': 'SAR',    # 変幻の仮面
    'SV6a': 'SAR',   # ナイトワンダラー
    'SV7': 'SAR',    # ステラミラクル
    'SV7a': 'SAR',   # パラダイムトリガー
    'SV8': 'SAR',    # 超電ブレイカー
    'SV9': 'SAR',    # バトルパートナーズ
    'SV9a': 'SAR',
    'SV10': 'SAR',

    # 하이클래스팩 (UR - SSR 포함)
    'SV4a': 'UR',    # シャイニートレジャーex
    'SV8a': 'UR',    # テラスタルフェスex

    # 스타터/프로모 (SR)
    'SVG': 'SR',
    'SVD': 'SR',
    'SVF': 'SR',
    'SVI': 'SR',
    'SVK': 'SR',
    'SVM': 'SR',
    'SVN': 'SR',
    'SVP': 'SR',
    'SVC': 'SR',
    'SVB': 'SR',
    'SVAL': 'SR',
    'SVAM': 'SR',
    'SVAW': 'SR',
    'SVEL': 'SR',
    'SVEM': 'SR',
    'SVHK': 'SR',
    'SVHM': 'SR',
    'SVJL': 'SR',
    'SVJP': 'SR',
    'SVLN': 'SR',
    'SVLS': 'SR',
    'SVOD': 'SR',
    'SVOM': 'SR',
    'SVP1': 'SR',
    'SVPEN': 'SR',

    # =========================================================================
    # 소드실드 시리즈 (HR/UR) - 2019년~2022년
    # =========================================================================
    # 일반 확장팩 (HR)
    's1H': 'HR',     # シールド
    's1W': 'HR',     # ソード
    's1a': 'HR',     # VMAXライジング
    's3': 'HR',      # ムゲンゾーン
    's3a': 'HR',     # 伝説の鼓動
    's4': 'HR',      # 仰天のボルテッカー
    'S2': 'HR',
    'S2a': 'HR',
    'S5I': 'HR',
    'S5R': 'HR',
    'S5a': 'HR',
    'S6H': 'HR',
    'S6K': 'HR',
    'S6a': 'HR',
    'S7D': 'HR',
    'S7R': 'HR',
    'S8': 'HR',
    'S8a': 'HR',
    'S9': 'HR',
    'S9a': 'HR',
    'S10D': 'HR',
    'S10P': 'HR',
    'S10a': 'HR',
    'S10b': 'HR',
    'S11': 'HR',
    'S11a': 'HR',
    'S12': 'HR',

    # 하이클래스팩 (UR)
    's4a': 'UR',     # シャイニースターV
    'S8b': 'UR',     # VMAXクライマックス
    'S12a': 'UR',    # VSTARユニバース

    # 스타터/프로모
    'sA': 'SR',
    'sB': 'SR',
    'sC': 'SR',
    'sD': 'SR',
    'SC': 'SR',
    'SC2': 'SR',
    'SEF': 'SR',
    'SEK': 'SR',
    'SF': 'SR',
    'SGG': 'SR',
    'SGI': 'SR',
    'SH': 'SR',
    'SI': 'SR',
    'SJ': 'SR',
    'SK': 'SR',
    'SLD': 'SR',
    'SLL': 'SR',
    'SN': 'SR',
    'SNP': 'SR',
    'SO': 'SR',
    'SP1': 'SR',
    'SP2': 'SR',
    'SP3': 'SR',
    'SP4': 'SR',
    'SP5': 'SR',
    'SP6': 'SR',
    'SPD': 'SR',
    'SPZ': 'SR',

    # =========================================================================
    # 썬문 시리즈 (HR) - 2016년~2019년
    # =========================================================================
    'SM': 'HR',
    'SMH': 'HR',
    'SMK': 'HR',
    'SML': 'HR',
    'SMN': 'HR',
    'sm1M': 'HR',
    'sm1S': 'HR',
    'sm2K': 'HR',
    'sm2L': 'HR',
    'sm3H': 'HR',
    'sm3N': 'HR',
    'sm4A': 'HR',
    'sm4S': 'HR',
    'sm5m': 'HR',
    'sm5s': 'HR',
    'sm6': 'HR',
    'sm6a': 'HR',
    'sm6b': 'HR',
    'sm7': 'HR',
    'sm7a': 'HR',
    'sm7b': 'HR',
    'sm8': 'HR',
    'sm8a': 'HR',
    'sm9': 'HR',
    'SM9a': 'HR',
    'SM9b': 'HR',
    'sm10': 'HR',
    'sm10a': 'HR',
    'sm10b': 'HR',
    'sm11': 'HR',
    'sm11a': 'HR',
    'sm11b': 'HR',
    'sm12': 'HR',

    # 하이클래스팩 (UR)
    'sm8b': 'UR',    # GXウルトラシャイニー
    'sm12a': 'UR',   # タッグオールスターズ

    # 스타터/프로모
    'smA': 'SR',
    'smB': 'SR',
    'smC': 'SR',
    'smD': 'SR',
    'smE': 'SR',
    'smF': 'SR',
    'smG': 'SR',
    'smH': 'SR',
    'smI': 'SR',
    'smJ': 'SR',
    'smM': 'SR',
    'smP1': 'SR',
    'smP2': 'SR',
    'SM6': 'SR',

    # =========================================================================
    # XY 시리즈 (UR/SR) - 2013년~2016년
    # =========================================================================
    'XY': 'UR',
    'XY1': 'UR',
    'XY2': 'UR',
    'XY3': 'UR',
    'XY4': 'UR',
    'XY5': 'UR',
    'XY6': 'UR',
    'XY7': 'UR',
    'XY8': 'UR',
    'XY9': 'UR',
    'XY10': 'UR',
    'XY11': 'UR',
    'XYa': 'UR',
    'XYB': 'UR',
    'XYc': 'UR',
    'XYe': 'UR',
    'XYf': 'UR',
    'XYg': 'UR',
    'XYh': 'UR',
    'XYF': 'UR',
    'XYH': 'UR',

    # 컬렉션팩/스페셜 (SR)
    'CP1': 'SR',
    'CP2': 'SR',
    'CP3': 'SR',
    'CP4': 'SR',
    'CP5': 'SR',
    'CP6': 'SR',

    # =========================================================================
    # BW 시리즈 (SR/UR) - 2010년~2013년
    # BW가 SR/UR의 시초 (UR은 황금 피카츄 등 히든 레어)
    # =========================================================================
    'BW1': 'SR',
    'BW2': 'SR',
    'BW3': 'SR',
    'BW4': 'SR',
    'BW5': 'SR',
    'BW6': 'SR',
    'BW7': 'SR',
    'BW8': 'SR',
    'BW9': 'SR',
    'EBB': 'SR',     # エクストラバトルブースト

    # =========================================================================
    # DP/Pt 시리즈 (Lv.X) - 2006년~2009년
    # =========================================================================
    'DP': 'Lv.X',
    'DP3': 'Lv.X',
    'DPs': 'Lv.X',
    'DPt1': 'Lv.X',
    'DPt4': 'Lv.X',
    'Pt': 'Lv.X',
    'Pt2': 'Lv.X',
    'Pt4': 'Lv.X',
    'PtM': 'Lv.X',

    # =========================================================================
    # LEGEND 시리즈 (LEGEND) - 2009년~2010년
    # =========================================================================
    'L1': 'LEGEND',
    'L2': 'LEGEND',
    'L3': 'LEGEND',

    # =========================================================================
    # 구시리즈/기타
    # =========================================================================
    'e': 'Holo',      # e시리즈
    'e1': 'Holo',
    'e5': 'Holo',
    'DS': 'Holo',     # デルタスピーシーズ
    'HS': 'Holo',
    'PCG2': 'Holo',
    'PCG3': 'Holo',
    'PCG8': 'Holo',

    # ADV 시리즈
    'ADV2': 'Holo',
    'AD1': 'Holo',
    'AD2': 'Holo',
    'AD3': 'Holo',
    'AD4': 'Holo',
    'ADEX': 'Holo',

    # 프로모/스페셜
    'PROMO': 'SR',
    'P': 'SR',
    'PR': 'SR',

    # 클래식 콜렉션
    'CLF': 'SR',
    'CLK': 'SR',
    'CLL': 'SR',

    # 월드챔피언십
    'WCS23': 'SR',
    'WCP': 'SR',
    'PWCP': 'SR',

    # 기타
    '20th': 'UR',    # 20주년 특별판
    'EXB01': 'SR',
    'MA': 'SR',
    'MBD': 'SR',
    'MBG': 'SR',
    'MDB': 'SR',
    'MMB': 'SR',
    'MRP09': 'SR',
}

# 기본값 (팩 정보가 없는 경우)
DEFAULT_TOP_RARITY = 'SR'

# 레어리티 동등급 그룹 (같은 티어로 취급)
RARITY_EQUIVALENTS = {
    'MUR': ['MUR'],
    'BWR': ['BWR'],
    'UR': ['UR', 'HR'],  # HR과 UR은 같은 등급으로 취급
    'SAR': ['SAR', 'SA'],  # SA는 SAR의 이전 명칭
    'SR': ['SR', 'SSR', 'CSR', 'CHR'],
    'Lv.X': ['Lv.X'],
    'LEGEND': ['LEGEND'],
    'Holo': ['Holo', 'H'],
}

# ============================================================================
# PACK TOTAL CARD COUNTS - 팩별 총 카드 수
# 번호로 팩을 유추하기 위한 데이터베이스
# ============================================================================

PACK_TOTAL_CARDS = {
    # SV 시리즈 (2023~)
    'SV1S': 78,    # スカーレットex
    'SV1V': 78,    # バイオレットex
    'SV1a': 74,    # トリプレットビート
    'SV2P': 71,    # スノーハザード
    'SV2D': 71,    # クレイバースト
    'SV2a': 165,   # ポケモンカード151
    'SV3': 108,    # 黒炎の支配者
    'SV3a': 62,    # レイジングサーフ
    'SV4K': 66,    # 古代の咆哮
    'SV4M': 66,    # 未来の一閃
    'SV4a': 190,   # シャイニートレジャーex
    'SV5K': 71,    # ワイルドフォース
    'SV5M': 71,    # サイバージャッジ
    'SV5a': 66,    # クリムゾンヘイズ
    'SV6': 101,    # 変幻の仮面
    'SV6a': 64,    # ナイトワンダラー
    'SV7': 102,    # ステラミラクル
    'SV7a': 64,    # 楽園ドラゴーナ
    'SV8': 95,     # 超電ブレイカー
    'SV8a': 190,   # テラスタルフェスex
    'SV9': 86,     # バトルパートナーズ
    'SV10': 86,
    'SV11W': 86,   # ホワイトフレア
    'SV11B': 86,   # ブラックボルト

    # Mega 시리즈 (2025~)
    'M1L': 63,     # メガシンフォニア ルカリオ
    'M1S': 63,     # メガブレイブ サナ
    'M2': 80,      # インフェルノX

    # SM 시리즈 (2016~2019) - 대표 팩
    'sm1M': 60,    # コレクションサン
    'sm1S': 60,    # コレクションムーン
    'sm2K': 50,    # アローラの月光
    'sm2L': 50,    # キミを待つ島々
    'sm3H': 51,    # 闘う虹を見たか
    'sm3N': 51,    # 光を喰らう闘
    'sm4A': 49,    # 超次元の暴獣
    'sm4S': 49,    # 覚醒の勇者
    'sm5m': 66,    # ウルトラサン
    'sm5s': 66,    # ウルトラムーン
    'sm6': 94,     # 禁断の光
    'sm6a': 53,    # ドラゴンストーム
    'sm6b': 66,    # チャンピオンロード
    'sm7': 96,     # 裂空のカリスマ
    'sm7a': 60,    # 迅雷スパーク
    'sm7b': 54,    # フェアリーライズ
    'sm8': 95,     # 超爆インパクト
    'sm8a': 54,    # ダークオーダー
    'sm8b': 172,   # GXウルトラシャイニー (하이클래스)
    'sm9': 95,     # タッグボルト
    'sm9a': 69,    # ナイトユニゾン
    'sm9b': 54,    # フルメタルウォール
    'sm10': 95,    # ダブルブレイズ
    'sm10a': 54,   # ジージーエンド
    'sm10b': 54,   # スカイレジェンド
    'sm11': 94,    # ミラクルツイン
    'sm11a': 64,   # リミックスバウト
    'sm11b': 49,   # ドリームリーグ
    'sm12': 95,    # オルタージェネシス
    'sm12a': 173,  # タッグオールスターズ (하이클래스)

    # SWSH 시리즈 (2019~2022) - 대표 팩
    's1H': 60,     # シールド
    's1W': 60,     # ソード
    's1a': 70,     # VMAXライジング
    's3': 100,     # ムゲンゾーン
    's3a': 76,     # 伝説の鼓動
    's4': 100,     # 仰天のボルテッカー
    's4a': 190,    # シャイニースターV (하이클래스)
    'S5I': 70,     # 一撃マスター
    'S5R': 70,     # 連撃マスター
    'S5a': 70,     # 双璧のファイター
    'S6H': 70,     # 白銀のランス
    'S6K': 70,     # 漆黒のガイスト
    'S6a': 69,     # イーブイヒーローズ
    'S7D': 67,     # 摩天パーフェクト
    'S7R': 67,     # 蒼空ストリーム
    'S8': 100,     # フュージョンアーツ
    'S8a': 71,     # 25th アニバーサリー
    'S8b': 184,    # VMAXクライマックス (하이클래스)
    'S9': 100,     # スターバース
    'S9a': 71,     # バトルリージョン
    'S10D': 67,    # タイムゲイザー
    'S10P': 67,    # スペースジャグラー
    'S10a': 88,    # ダークファンタズマ
    'S10b': 71,    # ポケモンGO
    'S11': 100,    # ロストアビス
    'S11a': 71,    # インセンスアビス
    'S12': 98,     # パラダイムトリガー
    'S12a': 172,   # VSTARユニバース (하이클래스)

    # XY 시리즈 (2013~2016)
    'XY1': 60,     # コレクションX/Y
    'XY2': 80,     # ワイルドブレイズ
    'XY3': 96,     # ライジングフィスト
    'XY4': 88,     # ファントムゲート
    'XY5': 70,     # ガイアボルケーノ/タイダルストーム
    'XY6': 78,     # エメラルドブレイク
    'XY7': 81,     # バンデットリング
    'XY8': 59,     # 青い衝撃/赤い閃光
    'XY9': 78,     # 破天の怒り
    'XY10': 78,    # めざめる超王
    'XY11': 54,    # 爆熱の闘士/冷酷の反逆者
    'CP6': 171,    # THE BEST OF XY (하이클래스)

    # BW 시리즈 (2010~2013)
    'BW1': 53,     # ブラックコレクション/ホワイトコレクション
    'BW2': 57,     # レッドコレクション
    'BW3': 52,     # サイコドライブ/ヘイルブリザード
    'BW4': 70,     # ダークラッシュ
    'BW5': 50,     # リューズブラスト/リューズブレード
    'BW6': 59,     # フリーズボルト/コールドフレア
    'BW7': 76,     # プラズマゲイル
    'BW8': 51,     # ラセンフォース/ライデンナックル
    'BW9': 62,     # メガロキャノン
    'EBB': 93,     # EXバトルブースト

    # DP/Pt 시리즈 (2006~2009)
    'DP': 102,     # ダイヤモンド&パール
    'Pt': 100,     # プラチナ

    # LEGEND 시리즈 (2009~2010)
    'L1': 70,      # ハートゴールドコレクション/ソウルシルバーコレクション
    'L2': 80,      # よみがえる伝説
    'L3': 80,      # 頂上大激突
}

# 프로모션 패턴 - 분모가 작거나 특수 문자가 있는 경우
PROMO_PATTERNS = [
    'PLAY',   # /PLAY
    'M-P',    # /M-P
    'P',      # 프로모 코드
    'PR',     # 프로모
    'PROMO',
]

# 프로모로 간주되는 최대 분모 (이하면 프로모 가능성 높음)
PROMO_MAX_DENOMINATOR = 20

# ============================================================================
# HIGH_VALUE_PROMOS - 주목할만한 고가 프로모 카드 레퍼런스
# 가격 예측 모델의 피처로 활용 가능
# ============================================================================

HIGH_VALUE_PROMOS = {
    # Diamond & Pearl LV.X Promos (2006-2009)
    'DP-P': {
        '004': {'name': 'Lucario LV.X', 'source': 'Official Visual Book'},
        '058': {'name': 'Garchomp LV.X', 'source': 'Official Visual Book'},
        '071': {'name': 'Infernape LV.X', 'source': 'Winter Challenge Prize'},
        '075': {'name': 'Porygon-Z LV.X', 'source': 'Official Visual Book'},
        '076': {'name': 'Torterra LV.X', 'source': 'Secret of the Lakes Pack'},
        '078': {'name': 'Empoleon LV.X', 'source': 'Shining Darkness Pack'},
        '092': {'name': 'Heatran LV.X', 'source': 'Official Visual Book'},
        '105': {'name': 'Palkia LV.X', 'source': 'Special Pack'},
        '107': {'name': 'Dialga LV.X', 'source': 'Special Pack'},
        '127': {'name': 'Snorlax LV.X', 'source': "Domino's Pizza"},
    },

    # XY-P EX/Mega Promos (2013-2017)
    'XY-P': {
        '122': {'name': 'Rayquaza-EX', 'source': 'Promo'},
        '123': {'name': 'Rayquaza-EX', 'source': 'Promo variant'},
        '158': {'name': 'Rayquaza-EX', 'source': 'Promo variant'},
        '001': {'name': 'M Rayquaza-EX', 'source': 'Promo'},
        '002': {'name': 'Charizard-EX', 'source': 'Promo'},
        '003': {'name': 'Diancie-EX', 'source': 'Promo'},
    },

    # BW-P Notable Promos (2010-2013)
    'BW-P': {
        # Note: 025-031 cancelled due to 2011 Tohoku earthquake - never issued
        '001': {'name': 'Rayquaza-EX', 'source': 'Promo'},
        '002': {'name': 'Reshiram-EX', 'source': 'Promo'},
        '003': {'name': 'Zekrom-EX', 'source': 'Promo'},
        '004': {'name': 'N', 'source': 'Supporter'},
        '005': {'name': 'Rare Candy', 'source': 'Item'},
    },

    # ADV-P Notable Promos (2003-2004)
    'ADV-P': {
        '001': {'name': 'Kyogre ex', 'source': 'Promo'},
        '002': {'name': 'Groudon ex', 'source': 'Promo'},
        '011': {'name': 'Kyogre ex', 'source': 'Variant'},
        '012': {'name': 'Groudon ex', 'source': 'Variant'},
        '025': {'name': 'Jirachi', 'source': '7-Eleven Secret Card'},
    },

    # SM-P GX Promos (2016-2019)
    'SM-P': {
        # World Championship, 7-Eleven, special releases
        '001': {'name': 'Pikachu', 'source': 'First SM promo'},
    },
}

# ============================================================================
# PACK_CARD_RANGES - 역방향 매핑을 위한 완전한 카드 범위 데이터베이스
# 각 팩의 정규 카드 범위와 시크릿 레어 범위를 정의
# 이를 통해 팩 코드가 없는 오래된 카드도 정확하게 팩을 식별 가능
# ============================================================================

PACK_CARD_RANGES = {
    # =========================================================================
    # MEGA 시리즈 (2025년~)
    # =========================================================================
    # M3: MEGA Dream ex (하이클래스팩) - 2025-11-28 출시
    # 193장+, 10장/팩, 1팩당 포켓몬ex 또는 메가진화 포켓몬ex 1장 확정
    # 새 레어리티 "MA" (Mega Attack Rare) 도입
    # 주요 카드: Mega Charizard X ex, Mega Dragonite ex, Mega Lucario ex, Mega Gardevoir ex
    'M3': {'min': 1, 'max': 120, 'secrets': range(121, 194), 'total': 193, 'era': 'MEGA', 'release': '2025-11',
           'is_high_class': True, 'has_ma': True,
           'notes': 'MEGA Dream ex - High Class Pack with Mega Attack Rare (MA) cards, Pokemon Legends Z-A content'},
    'M2': {'min': 1, 'max': 80, 'secrets': range(81, 117), 'total': 116, 'era': 'MEGA', 'release': '2025-09'},
    'M1L': {'min': 1, 'max': 63, 'secrets': range(64, 93), 'total': 92, 'era': 'MEGA', 'release': '2025-08'},
    'M1S': {'min': 1, 'max': 63, 'secrets': range(64, 93), 'total': 92, 'era': 'MEGA', 'release': '2025-08'},

    # =========================================================================
    # Scarlet & Violet 시리즈 (2023년~2025년)
    # =========================================================================
    # 2025
    'SV11W': {'min': 1, 'max': 86, 'secrets': range(87, 175), 'total': 174, 'era': 'SV', 'release': '2025-06'},
    'SV11B': {'min': 1, 'max': 86, 'secrets': range(87, 175), 'total': 174, 'era': 'SV', 'release': '2025-06'},
    'SV10': {'min': 1, 'max': 98, 'secrets': range(99, 133), 'total': 132, 'era': 'SV', 'release': '2025-04'},
    'SV9': {'min': 1, 'max': 100, 'secrets': range(101, 133), 'total': 132, 'era': 'SV', 'release': '2025-01'},

    # 2024
    'SV8a': {'min': 1, 'max': 187, 'secrets': range(188, 238), 'total': 237, 'era': 'SV', 'release': '2024-12'},  # Terastal Fest ex
    'SV8': {'min': 1, 'max': 106, 'secrets': range(107, 139), 'total': 138, 'era': 'SV', 'release': '2024-10'},
    'SV7a': {'min': 1, 'max': 64, 'secrets': range(65, 102), 'total': 101, 'era': 'SV', 'release': '2024-09'},
    'SV7': {'min': 1, 'max': 102, 'secrets': range(103, 136), 'total': 135, 'era': 'SV', 'release': '2024-07'},
    'SV6a': {'min': 1, 'max': 64, 'secrets': range(65, 101), 'total': 100, 'era': 'SV', 'release': '2024-06'},
    'SV6': {'min': 1, 'max': 101, 'secrets': range(102, 134), 'total': 133, 'era': 'SV', 'release': '2024-04'},
    'SV5a': {'min': 1, 'max': 66, 'secrets': range(67, 100), 'total': 99, 'era': 'SV', 'release': '2024-03'},
    'SV5K': {'min': 1, 'max': 71, 'secrets': range(72, 101), 'total': 100, 'era': 'SV', 'release': '2024-01'},
    'SV5M': {'min': 1, 'max': 71, 'secrets': range(72, 101), 'total': 100, 'era': 'SV', 'release': '2024-01'},

    # 2023
    'SV4a': {'min': 1, 'max': 190, 'secrets': range(191, 361), 'total': 360, 'era': 'SV', 'release': '2023-12'},  # Shiny Treasure ex
    'SV4K': {'min': 1, 'max': 66, 'secrets': range(67, 96), 'total': 95, 'era': 'SV', 'release': '2023-10'},
    'SV4M': {'min': 1, 'max': 66, 'secrets': range(67, 96), 'total': 95, 'era': 'SV', 'release': '2023-10'},
    'SV3a': {'min': 1, 'max': 62, 'secrets': range(63, 97), 'total': 96, 'era': 'SV', 'release': '2023-09'},
    'SV3': {'min': 1, 'max': 108, 'secrets': range(109, 142), 'total': 141, 'era': 'SV', 'release': '2023-07'},
    'SV2a': {'min': 1, 'max': 165, 'secrets': range(166, 211), 'total': 210, 'era': 'SV', 'release': '2023-06'},  # Pokemon 151
    'SV2D': {'min': 1, 'max': 71, 'secrets': range(72, 100), 'total': 99, 'era': 'SV', 'release': '2023-04'},
    'SV2P': {'min': 1, 'max': 71, 'secrets': range(72, 100), 'total': 99, 'era': 'SV', 'release': '2023-04'},
    'SV1a': {'min': 1, 'max': 74, 'secrets': range(75, 106), 'total': 105, 'era': 'SV', 'release': '2023-03'},
    'SV1S': {'min': 1, 'max': 78, 'secrets': range(79, 109), 'total': 108, 'era': 'SV', 'release': '2023-01'},
    'SV1V': {'min': 1, 'max': 78, 'secrets': range(79, 109), 'total': 108, 'era': 'SV', 'release': '2023-01'},

    # =========================================================================
    # Sword & Shield 시리즈 (2019년~2022년)
    # =========================================================================
    # 2022
    'S12a': {'min': 1, 'max': 172, 'secrets': range(173, 263), 'total': 262, 'era': 'SWSH', 'release': '2022-12'},  # VSTAR Universe
    'S12': {'min': 1, 'max': 98, 'secrets': range(99, 126), 'total': 125, 'era': 'SWSH', 'release': '2022-10'},
    'S11a': {'min': 1, 'max': 71, 'secrets': range(72, 96), 'total': 95, 'era': 'SWSH', 'release': '2022-09'},
    'S11': {'min': 1, 'max': 100, 'secrets': range(101, 128), 'total': 127, 'era': 'SWSH', 'release': '2022-07'},
    'S10b': {'min': 1, 'max': 71, 'secrets': range(72, 89), 'total': 88, 'era': 'SWSH', 'release': '2022-06'},
    'S10a': {'min': 1, 'max': 88, 'secrets': range(89, 111), 'total': 110, 'era': 'SWSH', 'release': '2022-05'},
    'S10P': {'min': 1, 'max': 67, 'secrets': range(68, 89), 'total': 88, 'era': 'SWSH', 'release': '2022-04'},
    'S10D': {'min': 1, 'max': 67, 'secrets': range(68, 89), 'total': 88, 'era': 'SWSH', 'release': '2022-04'},
    'S9a': {'min': 1, 'max': 71, 'secrets': range(72, 92), 'total': 91, 'era': 'SWSH', 'release': '2022-02'},
    'S9': {'min': 1, 'max': 100, 'secrets': range(101, 128), 'total': 127, 'era': 'SWSH', 'release': '2022-01'},

    # 2021
    'S8b': {'min': 1, 'max': 184, 'secrets': range(185, 294), 'total': 293, 'era': 'SWSH', 'release': '2021-12'},  # VMAX Climax
    'S8a': {'min': 1, 'max': 71, 'secrets': range(72, 99), 'total': 98, 'era': 'SWSH', 'release': '2021-10'},
    'S8': {'min': 1, 'max': 100, 'secrets': range(101, 130), 'total': 129, 'era': 'SWSH', 'release': '2021-09'},
    'S7R': {'min': 1, 'max': 67, 'secrets': range(68, 91), 'total': 90, 'era': 'SWSH', 'release': '2021-07'},
    'S7D': {'min': 1, 'max': 67, 'secrets': range(68, 91), 'total': 90, 'era': 'SWSH', 'release': '2021-07'},
    'S6a': {'min': 1, 'max': 69, 'secrets': range(70, 91), 'total': 90, 'era': 'SWSH', 'release': '2021-05'},  # Eevee Heroes
    'S6K': {'min': 1, 'max': 70, 'secrets': range(71, 96), 'total': 95, 'era': 'SWSH', 'release': '2021-04'},
    'S6H': {'min': 1, 'max': 70, 'secrets': range(71, 96), 'total': 95, 'era': 'SWSH', 'release': '2021-04'},
    'S5a': {'min': 1, 'max': 70, 'secrets': range(71, 92), 'total': 91, 'era': 'SWSH', 'release': '2021-03'},
    'S5R': {'min': 1, 'max': 70, 'secrets': range(71, 92), 'total': 91, 'era': 'SWSH', 'release': '2021-01'},
    'S5I': {'min': 1, 'max': 70, 'secrets': range(71, 92), 'total': 91, 'era': 'SWSH', 'release': '2021-01'},

    # 2020
    's4a': {'min': 1, 'max': 190, 'secrets': range(191, 331), 'total': 330, 'era': 'SWSH', 'release': '2020-11'},  # Shiny Star V
    's4': {'min': 1, 'max': 100, 'secrets': range(101, 122), 'total': 121, 'era': 'SWSH', 'release': '2020-09'},
    's3a': {'min': 1, 'max': 76, 'secrets': range(77, 97), 'total': 96, 'era': 'SWSH', 'release': '2020-07'},
    's3': {'min': 1, 'max': 100, 'secrets': range(101, 120), 'total': 119, 'era': 'SWSH', 'release': '2020-06'},
    'S2a': {'min': 1, 'max': 70, 'secrets': range(71, 89), 'total': 88, 'era': 'SWSH', 'release': '2020-04'},
    'S2': {'min': 1, 'max': 96, 'secrets': range(97, 116), 'total': 115, 'era': 'SWSH', 'release': '2020-03'},
    's1a': {'min': 1, 'max': 70, 'secrets': range(71, 87), 'total': 86, 'era': 'SWSH', 'release': '2020-01'},
    's1H': {'min': 1, 'max': 60, 'secrets': range(61, 76), 'total': 75, 'era': 'SWSH', 'release': '2019-12'},
    's1W': {'min': 1, 'max': 60, 'secrets': range(61, 76), 'total': 75, 'era': 'SWSH', 'release': '2019-12'},

    # =========================================================================
    # Sun & Moon 시리즈 (2016년~2019년)
    # =========================================================================
    # 2019
    'sm12a': {'min': 1, 'max': 173, 'secrets': range(174, 227), 'total': 226, 'era': 'SM', 'release': '2019-10'},  # Tag All Stars
    'sm12': {'min': 1, 'max': 95, 'secrets': range(96, 118), 'total': 117, 'era': 'SM', 'release': '2019-09'},
    'sm11b': {'min': 1, 'max': 49, 'secrets': range(50, 76), 'total': 75, 'era': 'SM', 'release': '2019-08'},  # Dream League
    'sm11a': {'min': 1, 'max': 64, 'secrets': range(65, 87), 'total': 86, 'era': 'SM', 'release': '2019-07'},
    'sm11': {'min': 1, 'max': 94, 'secrets': range(95, 116), 'total': 115, 'era': 'SM', 'release': '2019-05'},
    'sm10b': {'min': 1, 'max': 54, 'secrets': range(55, 69), 'total': 68, 'era': 'SM', 'release': '2019-04'},
    'sm10a': {'min': 1, 'max': 54, 'secrets': range(55, 69), 'total': 68, 'era': 'SM', 'release': '2019-04'},
    'sm10': {'min': 1, 'max': 95, 'secrets': range(96, 117), 'total': 116, 'era': 'SM', 'release': '2019-03'},

    # 2018
    'sm9b': {'min': 1, 'max': 54, 'secrets': range(55, 67), 'total': 66, 'era': 'SM', 'release': '2019-02'},
    'sm9a': {'min': 1, 'max': 69, 'secrets': range(70, 85), 'total': 84, 'era': 'SM', 'release': '2019-01'},
    'sm9': {'min': 1, 'max': 95, 'secrets': range(96, 119), 'total': 118, 'era': 'SM', 'release': '2018-12'},
    'sm8b': {'min': 1, 'max': 150, 'secrets': range(151, 253), 'total': 252, 'era': 'SM', 'release': '2018-11'},  # GX Ultra Shiny
    'sm8a': {'min': 1, 'max': 54, 'secrets': range(55, 66), 'total': 65, 'era': 'SM', 'release': '2018-10'},
    'sm8': {'min': 1, 'max': 95, 'secrets': range(96, 112), 'total': 111, 'era': 'SM', 'release': '2018-09'},
    'sm7b': {'min': 1, 'max': 54, 'secrets': range(55, 66), 'total': 65, 'era': 'SM', 'release': '2018-08'},
    'sm7a': {'min': 1, 'max': 60, 'secrets': range(61, 72), 'total': 71, 'era': 'SM', 'release': '2018-07'},
    'sm7': {'min': 1, 'max': 96, 'secrets': range(97, 113), 'total': 112, 'era': 'SM', 'release': '2018-06'},
    'sm6b': {'min': 1, 'max': 66, 'secrets': range(67, 81), 'total': 80, 'era': 'SM', 'release': '2018-05'},
    'sm6a': {'min': 1, 'max': 53, 'secrets': range(54, 66), 'total': 65, 'era': 'SM', 'release': '2018-04'},
    'sm6': {'min': 1, 'max': 94, 'secrets': range(95, 111), 'total': 110, 'era': 'SM', 'release': '2018-03'},

    # 2017
    'sm5s': {'min': 1, 'max': 66, 'secrets': range(67, 79), 'total': 78, 'era': 'SM', 'release': '2017-12'},
    'sm5m': {'min': 1, 'max': 66, 'secrets': range(67, 79), 'total': 78, 'era': 'SM', 'release': '2017-12'},
    'sm4S': {'min': 1, 'max': 49, 'secrets': range(50, 62), 'total': 61, 'era': 'SM', 'release': '2017-09'},
    'sm4A': {'min': 1, 'max': 49, 'secrets': range(50, 62), 'total': 61, 'era': 'SM', 'release': '2017-09'},
    'sm3N': {'min': 1, 'max': 51, 'secrets': range(52, 65), 'total': 64, 'era': 'SM', 'release': '2017-06'},
    'sm3H': {'min': 1, 'max': 51, 'secrets': range(52, 65), 'total': 64, 'era': 'SM', 'release': '2017-06'},
    'sm2L': {'min': 1, 'max': 50, 'secrets': range(51, 63), 'total': 62, 'era': 'SM', 'release': '2017-03'},
    'sm2K': {'min': 1, 'max': 50, 'secrets': range(51, 63), 'total': 62, 'era': 'SM', 'release': '2017-03'},

    # 2016
    'sm1S': {'min': 1, 'max': 60, 'secrets': range(61, 74), 'total': 73, 'era': 'SM', 'release': '2016-12'},
    'sm1M': {'min': 1, 'max': 60, 'secrets': range(61, 74), 'total': 73, 'era': 'SM', 'release': '2016-12'},

    # =========================================================================
    # XY BREAK 시리즈 (2015년~2016년)
    # =========================================================================
    'XY11': {'min': 1, 'max': 54, 'secrets': range(55, 60), 'total': 59, 'era': 'XY', 'release': '2016-06'},
    'XY10': {'min': 1, 'max': 78, 'secrets': range(79, 89), 'total': 88, 'era': 'XY', 'release': '2016-03'},
    'XY9': {'min': 1, 'max': 80, 'secrets': range(81, 90), 'total': 89, 'era': 'XY', 'release': '2015-12'},
    'XY8': {'min': 1, 'max': 59, 'secrets': range(60, 66), 'total': 65, 'era': 'XY', 'release': '2015-09'},

    # =========================================================================
    # XY 시리즈 (2013년~2015년)
    # =========================================================================
    'XY7': {'min': 1, 'max': 81, 'secrets': range(82, 98), 'total': 97, 'era': 'XY', 'release': '2015-06'},
    'XY6': {'min': 1, 'max': 78, 'secrets': range(79, 92), 'total': 91, 'era': 'XY', 'release': '2015-03'},
    'XY5': {'min': 1, 'max': 70, 'secrets': range(71, 81), 'total': 80, 'era': 'XY', 'release': '2014-12'},
    'XY4': {'min': 1, 'max': 88, 'secrets': range(89, 98), 'total': 97, 'era': 'XY', 'release': '2014-09'},
    'XY3': {'min': 1, 'max': 96, 'secrets': range(97, 106), 'total': 105, 'era': 'XY', 'release': '2014-06'},
    'XY2': {'min': 1, 'max': 80, 'secrets': range(81, 91), 'total': 90, 'era': 'XY', 'release': '2014-03'},
    'XY1': {'min': 1, 'max': 60, 'secrets': range(61, 64), 'total': 63, 'era': 'XY', 'release': '2013-12'},

    # Collection Pack
    'CP6': {'min': 1, 'max': 171, 'secrets': range(172, 189), 'total': 188, 'era': 'XY', 'release': '2017-04'},  # THE BEST OF XY

    # =========================================================================
    # BW 시리즈 (2010년~2013년)
    # =========================================================================
    'BW9': {'min': 1, 'max': 76, 'secrets': range(77, 87), 'total': 86, 'era': 'BW', 'release': '2013-03'},
    'BW8': {'min': 1, 'max': 51, 'secrets': range(52, 59), 'total': 58, 'era': 'BW', 'release': '2012-12'},
    'BW7': {'min': 1, 'max': 70, 'secrets': range(71, 80), 'total': 79, 'era': 'BW', 'release': '2012-09'},
    'BW6': {'min': 1, 'max': 59, 'secrets': range(60, 66), 'total': 65, 'era': 'BW', 'release': '2012-07'},
    'BW5': {'min': 1, 'max': 50, 'secrets': range(51, 56), 'total': 55, 'era': 'BW', 'release': '2012-03'},
    'BW4': {'min': 1, 'max': 69, 'secrets': range(70, 77), 'total': 76, 'era': 'BW', 'release': '2011-12'},
    'BW3': {'min': 1, 'max': 52, 'secrets': range(53, 58), 'total': 57, 'era': 'BW', 'release': '2011-09'},
    'BW2': {'min': 1, 'max': 66, 'secrets': range(67, 73), 'total': 72, 'era': 'BW', 'release': '2011-07'},
    'BW1': {'min': 1, 'max': 53, 'secrets': range(54, 57), 'total': 56, 'era': 'BW', 'release': '2010-12'},

    # =========================================================================
    # HGSS LEGEND 시리즈 (2009년~2010년)
    # =========================================================================
    'L3': {'min': 1, 'max': 80, 'secrets': range(81, 82), 'total': 81, 'era': 'HGSS', 'release': '2010-07'},
    'L2': {'min': 1, 'max': 80, 'secrets': range(81, 82), 'total': 81, 'era': 'HGSS', 'release': '2010-02'},
    'L1': {'min': 1, 'max': 70, 'secrets': range(71, 72), 'total': 71, 'era': 'HGSS', 'release': '2009-10'},

    # =========================================================================
    # Platinum 시리즈 (2008년~2009년)
    # =========================================================================
    'DPt4': {'min': 1, 'max': 90, 'secrets': range(91, 91), 'total': 90, 'era': 'Pt', 'release': '2009-07'},
    'DPt3': {'min': 1, 'max': 100, 'secrets': range(101, 101), 'total': 100, 'era': 'Pt', 'release': '2009-03'},
    'DPt2': {'min': 1, 'max': 90, 'secrets': range(91, 91), 'total': 90, 'era': 'Pt', 'release': '2008-12'},
    'DPt1': {'min': 1, 'max': 96, 'secrets': range(97, 97), 'total': 96, 'era': 'Pt', 'release': '2008-10'},

    # =========================================================================
    # Diamond & Pearl 시리즈 (2006년~2008년)
    # =========================================================================
    'DP6': {'min': 1, 'max': 92, 'secrets': range(93, 93), 'total': 92, 'era': 'DP', 'release': '2008-07'},
    'DP5': {'min': 1, 'max': 65, 'secrets': range(66, 66), 'total': 65, 'era': 'DP', 'release': '2008-03'},
    'DP4': {'min': 1, 'max': 70, 'secrets': range(71, 71), 'total': 70, 'era': 'DP', 'release': '2007-10'},
    'DP3': {'min': 1, 'max': 119, 'secrets': range(120, 120), 'total': 119, 'era': 'DP', 'release': '2007-07'},
    'DP2': {'min': 1, 'max': 123, 'secrets': range(124, 124), 'total': 123, 'era': 'DP', 'release': '2007-03'},
    'DP1': {'min': 1, 'max': 117, 'secrets': range(118, 118), 'total': 117, 'era': 'DP', 'release': '2006-11'},

    # =========================================================================
    # e-Card 시리즈 (2001년~2002년)
    # =========================================================================
    'E5': {'min': 1, 'max': 88, 'secrets': range(89, 92), 'total': 91, 'era': 'eCard', 'release': '2002-10'},
    'E4': {'min': 1, 'max': 88, 'secrets': range(89, 92), 'total': 91, 'era': 'eCard', 'release': '2002-08'},
    'E3': {'min': 1, 'max': 87, 'secrets': range(88, 91), 'total': 90, 'era': 'eCard', 'release': '2002-05'},
    'E2': {'min': 1, 'max': 92, 'secrets': range(93, 93), 'total': 92, 'era': 'eCard', 'release': '2002-03'},
    'E1': {'min': 1, 'max': 128, 'secrets': range(129, 129), 'total': 128, 'era': 'eCard', 'release': '2001-12'},

    # =========================================================================
    # ADV 시리즈 (2003년~2004년)
    # =========================================================================
    'ADV4': {'min': 1, 'max': 83, 'secrets': range(84, 84), 'total': 83, 'era': 'ADV', 'release': '2004-01'},
    'ADV3': {'min': 1, 'max': 54, 'secrets': range(55, 55), 'total': 54, 'era': 'ADV', 'release': '2003-06'},
    'ADV2': {'min': 1, 'max': 53, 'secrets': range(54, 54), 'total': 53, 'era': 'ADV', 'release': '2003-04'},
    'ADV1': {'min': 1, 'max': 55, 'secrets': range(56, 56), 'total': 55, 'era': 'ADV', 'release': '2003-01'},

    # =========================================================================
    # PCG (Play Pokémon Card Game) 시리즈 (2004년~2007년)
    # =========================================================================
    'PCG1': {'min': 1, 'max': 82, 'secrets': range(83, 83), 'total': 82, 'era': 'PCG', 'release': '2004-04'},
    'PCG2': {'min': 1, 'max': 82, 'secrets': range(83, 83), 'total': 82, 'era': 'PCG', 'release': '2004-07'},
    'PCG3': {'min': 1, 'max': 84, 'secrets': range(85, 86), 'total': 85, 'era': 'PCG', 'release': '2004-10'},
    'PCG4': {'min': 1, 'max': 106, 'secrets': range(107, 107), 'total': 106, 'era': 'PCG', 'release': '2005-04'},
    'PCG5': {'min': 1, 'max': 86, 'secrets': range(87, 87), 'total': 86, 'era': 'PCG', 'release': '2005-06'},
    'PCG6': {'min': 1, 'max': 86, 'secrets': range(87, 87), 'total': 86, 'era': 'PCG', 'release': '2005-10'},
    'PCG7': {'min': 1, 'max': 52, 'secrets': range(53, 53), 'total': 52, 'era': 'PCG', 'release': '2006-01'},
    'PCG8': {'min': 1, 'max': 75, 'secrets': range(76, 76), 'total': 75, 'era': 'PCG', 'release': '2006-03'},
    'PCG9': {'min': 1, 'max': 68, 'secrets': range(69, 69), 'total': 68, 'era': 'PCG', 'release': '2006-06'},

    # =========================================================================
    # 오리지널 시리즈 (1996년~1999년)
    # =========================================================================
    'Original6': {'min': 1, 'max': 98, 'secrets': range(99, 99), 'total': 98, 'era': 'Original', 'release': '1999-06'},
    'Original5': {'min': 1, 'max': 96, 'secrets': range(97, 97), 'total': 96, 'era': 'Original', 'release': '1998-10'},
    'Original4': {'min': 1, 'max': 65, 'secrets': range(66, 66), 'total': 65, 'era': 'Original', 'release': '1997-11'},
    'Original3': {'min': 1, 'max': 48, 'secrets': range(49, 49), 'total': 48, 'era': 'Original', 'release': '1997-06'},
    'Original2': {'min': 1, 'max': 48, 'secrets': range(49, 49), 'total': 48, 'era': 'Original', 'release': '1997-03'},
    'Original1': {'min': 1, 'max': 102, 'secrets': range(103, 103), 'total': 102, 'era': 'Original', 'release': '1996-10'},

    # =========================================================================
    # 프로모 카드 시리즈 - 매우 중요! (토너먼트, 이벤트, 한정판 등)
    # Bulbapedia verified data (2025-11-20)
    # =========================================================================

    # MEGA 시리즈 프로모 (2025년~)
    'M-P': {
        'min': 1, 'max': 50, 'secrets': range(51, 51), 'total': 50,
        'era': 'MEGA_PROMO', 'release': '2025-08', 'is_promo': True,
        'notes': 'Mega series promos, ongoing'
    },

    # Scarlet & Violet 프로모 (2022년~, 진행중)
    # 198+ cards as of Oct 2024, ongoing series
    'SV-P': {
        'min': 1, 'max': 350, 'secrets': range(351, 351), 'total': 350,
        'era': 'SV_PROMO', 'release': '2022-11', 'is_promo': True,
        'notes': 'Ongoing series. Notable: Tournament promos, special art variants'
    },

    # Sword & Shield 프로모 (2019년~2023년)
    # Bulbapedia: 191 cards (001/S-P to 191/S-P)
    'S-P': {
        'min': 1, 'max': 191, 'secrets': range(192, 192), 'total': 191,
        'era': 'SWSH_PROMO', 'release': '2019-11', 'is_promo': True,
        'notes': 'Nov 2019 - Jan 2023. Notable: VMAX/V variants, Champions League promos'
    },

    # Sun & Moon 프로모 (2016년~2019년)
    # Bulbapedia: 437 cards (001/SM-P to 437/SM-P)
    'SM-P': {
        'min': 1, 'max': 437, 'secrets': range(438, 438), 'total': 437,
        'era': 'SM_PROMO', 'release': '2016-11', 'is_promo': True,
        'notes': 'Nov 2016 - Nov 2019. Notable: GX variants, World Championship promos, 7-Eleven exclusives'
    },

    # XY 프로모 (2013년~2017년)
    # Bulbapedia: 453 cards (001/XY-P to 453/XY-P)
    'XY-P': {
        'min': 1, 'max': 453, 'secrets': range(454, 454), 'total': 453,
        'era': 'XY_PROMO', 'release': '2013-08', 'is_promo': True,
        'notes': 'Aug 2013 - Feb 2017. Notable: EX/Mega variants - Rayquaza-EX (122,123,158), M Rayquaza-EX, Charizard-EX, Diancie-EX'
    },

    # BW 프로모 (2010년~2013년)
    # Bulbapedia: 229 cards (001/BW-P to 229/BW-P)
    # Note: 025-031/BW-P were cancelled due to 2011 Tohoku earthquake
    'BW-P': {
        'min': 1, 'max': 229, 'secrets': range(230, 230), 'total': 229,
        'era': 'BW_PROMO', 'release': '2010-12', 'is_promo': True,
        'notes': 'Dec 2010 - Mar 2013. Cancelled: 025-031 (2011 earthquake). Notable: Rayquaza-EX, Reshiram-EX, Zekrom-EX, N, Rare Candy'
    },

    # LEGEND 프로모 (2009년~2010년)
    # Bulbapedia: 79 cards (001/L-P to 079/L-P)
    'L-P': {
        'min': 1, 'max': 79, 'secrets': range(80, 80), 'total': 79,
        'era': 'HGSS_PROMO', 'release': '2009-09', 'is_promo': True,
        'notes': 'Sep 2009 - Aug 2010. Notable: LEGEND cards, Prime variants'
    },

    # Platinum 프로모 (2008년~2009년)
    # Bulbapedia: 51 cards (001/DPt-P to 051/DPt-P)
    'DPt-P': {
        'min': 1, 'max': 51, 'secrets': range(52, 52), 'total': 51,
        'era': 'Pt_PROMO', 'release': '2008-10', 'is_promo': True,
        'notes': 'Oct 2008 - Aug 2009. Notable: SP Pokemon, Victory Medal'
    },

    # Diamond & Pearl 프로모 (2006년~2009년)
    # Bulbapedia: 127 cards (001/DP-P to 127/DP-P)
    'DP-P': {
        'min': 1, 'max': 127, 'secrets': range(128, 128), 'total': 127,
        'era': 'DP_PROMO', 'release': '2006-12', 'is_promo': True,
        'notes': 'Dec 2006 - Jan 2009. Notable LV.X cards: Lucario (004), Garchomp (058), Infernape (071), Porygon-Z (075), Torterra (076), Empoleon (078), Heatran (092), Dialga (107), Palkia (105), Snorlax (127-Dominos Pizza)'
    },

    # PCG 프로모 (2004년~2007년)
    'PCG-P': {
        'min': 1, 'max': 154, 'secrets': range(155, 155), 'total': 154,
        'era': 'PCG_PROMO', 'release': '2004-02', 'is_promo': True,
        'notes': 'Feb 2004 - Oct 2007. Notable: ex variants, World Championship promos'
    },

    # ADV 프로모 (2003년~2004년)
    # Bulbapedia: 63 cards (001/ADV-P to 063/ADV-P)
    'ADV-P': {
        'min': 1, 'max': 63, 'secrets': range(64, 64), 'total': 63,
        'era': 'ADV_PROMO', 'release': '2003-01', 'is_promo': True,
        'notes': 'Jan 2003 - Feb 2004. Notable: Kyogre ex (001,011), Groudon ex (002,012), Jirachi secret (025-7-Eleven). Distribution: McDonalds, 7-Eleven, Shogakukan magazines'
    },

    # =========================================================================
    # 특별 프로모 세트
    # =========================================================================
    'T-P': {
        'min': 1, 'max': 24, 'secrets': range(25, 25), 'total': 24,
        'era': 'T_PROMO', 'release': '2002-01', 'is_promo': True,
        'notes': 'Tournament promos'
    },
    'P-P': {
        'min': 1, 'max': 47, 'secrets': range(48, 48), 'total': 47,
        'era': 'P_PROMO', 'release': '2001-07', 'is_promo': True,
        'notes': 'Pokemon Player promos'
    },

    # 맥도날드 프로모
    'McD': {
        'min': 1, 'max': 30, 'secrets': range(31, 31), 'total': 30,
        'era': 'McD_PROMO', 'release': '2002-01', 'is_promo': True,
        'notes': 'McDonalds Japan exclusive'
    },

    # 25주년 기념 프로모
    '25th': {'min': 1, 'max': 25, 'secrets': range(26, 26), 'total': 25, 'era': '25th_PROMO', 'release': '2021-10', 'is_promo': True},

    # 영화 기념 프로모
    'Movie10': {'min': 1, 'max': 11, 'secrets': range(12, 12), 'total': 11, 'era': 'MOVIE_PROMO', 'release': '2007-07', 'is_promo': True},
    'Movie11': {'min': 1, 'max': 9, 'secrets': range(10, 10), 'total': 9, 'era': 'MOVIE_PROMO', 'release': '2008-07', 'is_promo': True},

    # 월드 콜렉션
    'WC': {'min': 1, 'max': 10, 'secrets': range(11, 11), 'total': 10, 'era': 'WORLD_PROMO', 'release': '2010-07', 'is_promo': True},

    # 자판기 시리즈 (빈티지)
    'Vending1': {'min': 1, 'max': 36, 'secrets': range(37, 37), 'total': 36, 'era': 'VENDING', 'release': '1998-03', 'is_promo': True},
    'Vending2': {'min': 1, 'max': 36, 'secrets': range(37, 37), 'total': 36, 'era': 'VENDING', 'release': '1998-06', 'is_promo': True},
    'Vending3': {'min': 1, 'max': 53, 'secrets': range(54, 54), 'total': 53, 'era': 'VENDING', 'release': '1998-11', 'is_promo': True},

    # 사우던 아일랜드 (프리미엄 세트)
    'SI': {'min': 1, 'max': 18, 'secrets': range(19, 19), 'total': 18, 'era': 'SOUTHERN_ISLANDS', 'release': '1999-07', 'is_promo': True},
}


class PackClassifier:
    """Classifies cards by pack/set and adds related features"""

    def __init__(self):
        self.pack_stats = {}

    def is_promo_card(self, card_id: str) -> bool:
        """Check if card is a promo card based on ID pattern"""
        if pd.isna(card_id):
            return False

        card_id = str(card_id).strip()

        # Check for promo patterns in denominator
        for pattern in PROMO_PATTERNS:
            if f'/{pattern}' in card_id or card_id.startswith(f'{pattern} '):
                return True

        # Check denominator size
        match = re.search(r'/(\d+)', card_id)
        if match:
            denominator = int(match.group(1))
            if denominator <= PROMO_MAX_DENOMINATOR:
                return True

        # Check if no denominator at all (like "025/PLAY")
        if '/' in card_id:
            parts_after_slash = card_id.split('/')[-1].split()
            if parts_after_slash:
                after_slash = parts_after_slash[0]
                if after_slash and not after_slash.isdigit():
                    return True

        return False

    def get_denominator(self, card_id: str) -> int:
        """Extract denominator (total cards in set) from card ID"""
        if pd.isna(card_id):
            return 0

        match = re.search(r'/(\d+)', str(card_id))
        if match:
            return int(match.group(1))
        return 0

    def infer_pack_from_denominator(self, card_id: str) -> str:
        """Infer pack code from card denominator (for old cards without pack code)

        Uses PACK_CARD_RANGES to find the best matching pack based on:
        1. Denominator matching pack's max card number
        2. Card number within expected range

        This is the reverse lookup approach - using card number patterns to identify packs.
        """
        if pd.isna(card_id):
            return 'Unknown'

        card_id = str(card_id).strip()

        # Extract numerator and denominator
        match = re.search(r'(\d+)/(\d+)', card_id)
        if not match:
            return 'Unknown'

        numerator = int(match.group(1))
        denominator = int(match.group(2))

        if denominator == 0:
            return 'Unknown'

        # Find matching packs using PACK_CARD_RANGES
        matching_packs = []

        for pack_code, pack_info in PACK_CARD_RANGES.items():
            pack_max = pack_info['max']
            pack_total = pack_info.get('total', pack_max)
            secrets = pack_info.get('secrets', range(0, 0))

            # Check if denominator matches the pack's max card number
            if denominator == pack_max:
                # Regular card (numerator <= denominator)
                if numerator <= pack_max:
                    matching_packs.append((pack_code, pack_info, 'regular'))
                # Secret rare (numerator > denominator)
                elif numerator in secrets or numerator <= pack_total:
                    matching_packs.append((pack_code, pack_info, 'secret'))

        # If no exact match, try approximate matching
        if not matching_packs:
            # Find packs with closest max value
            for pack_code, pack_info in PACK_CARD_RANGES.items():
                pack_max = pack_info['max']
                # Allow small variance (within 5 cards)
                if abs(denominator - pack_max) <= 5:
                    matching_packs.append((pack_code, pack_info, 'approximate'))

        if len(matching_packs) == 0:
            return 'Unknown'
        elif len(matching_packs) == 1:
            return matching_packs[0][0]
        else:
            # Multiple matches - prioritize by:
            # 1. Exact matches over approximate
            # 2. More recent releases (newer packs first)
            exact_matches = [m for m in matching_packs if m[2] in ['regular', 'secret']]
            if exact_matches:
                # Sort by release date (newest first)
                exact_matches.sort(key=lambda x: x[1].get('release', '1990-01'), reverse=True)
                return exact_matches[0][0]
            else:
                # Approximate matches - sort by release date
                matching_packs.sort(key=lambda x: x[1].get('release', '1990-01'), reverse=True)
                return matching_packs[0][0]

    def extract_pack_code(self, card_id: str) -> str:
        """Extract pack code from card ID

        Uses multiple strategies:
        1. Direct pack code extraction from card ID prefix
        2. Reverse lookup using card number and denominator

        This ensures both modern cards (with explicit pack codes) and
        old cards (without pack codes) can be properly classified.
        """
        if pd.isna(card_id):
            return 'Unknown'

        card_id = str(card_id).strip()
        parts = card_id.split(' ')

        # Pattern 1: "SV2a SAR 201/165" -> "SV2a"
        # Pattern 2: "M2 MUR 116/080" -> "M2"
        if len(parts) >= 2:
            first_part = parts[0]

            # Skip if first part is just a rarity code
            if first_part in RARITIES:
                # Try reverse lookup for cards like "SAR 201/165"
                return self.infer_pack_from_denominator(card_id)

            # Check if it's a known pack code
            if first_part in ALL_PACKS or first_part in PACK_TOP_RARITY or first_part in PACK_CARD_RANGES:
                return first_part

            # Check if it matches known pack patterns
            # Match pack prefixes in order of length (longest first)
            all_known_packs = set(list(ALL_PACKS.keys()) + list(PACK_TOP_RARITY.keys()) + list(PACK_CARD_RANGES.keys()))
            pack_codes = sorted(all_known_packs, key=len, reverse=True)
            for pack_code in pack_codes:
                if first_part == pack_code or first_part.startswith(pack_code):
                    return pack_code

        # Pattern 3: "sm12a 100/095" style (starts with pack code)
        if len(parts) >= 1:
            first_part = parts[0]

            # Skip pure numbers like "001/016" - use reverse lookup
            if re.match(r'^\d+/', first_part):
                # This is an old card without pack code - use reverse lookup!
                inferred = self.infer_pack_from_denominator(card_id)
                if inferred != 'Unknown':
                    return inferred
                return 'Unknown'

            # Check known pack codes
            all_known_packs = set(list(ALL_PACKS.keys()) + list(PACK_TOP_RARITY.keys()) + list(PACK_CARD_RANGES.keys()))
            pack_codes = sorted(all_known_packs, key=len, reverse=True)
            for pack_code in pack_codes:
                if first_part.startswith(pack_code):
                    return pack_code

        # Pattern 4: Card ID starts with pack code directly
        # e.g., "XY 001/060" or "BW1 001/053"
        all_known_packs = set(list(ALL_PACKS.keys()) + list(PACK_TOP_RARITY.keys()) + list(PACK_CARD_RANGES.keys()))
        pack_codes = sorted(all_known_packs, key=len, reverse=True)
        for pack_code in pack_codes:
            if card_id.startswith(pack_code + ' ') or card_id.startswith(pack_code + '-'):
                return pack_code

        # Final fallback: try reverse lookup
        inferred = self.infer_pack_from_denominator(card_id)
        if inferred != 'Unknown':
            return inferred

        return 'Unknown'

    def extract_rarity(self, card_id: str) -> str:
        """Extract rarity from card ID"""
        if pd.isna(card_id):
            return 'Unknown'

        card_id_upper = str(card_id).upper()

        # Check for each rarity (prioritize longer matches first)
        rarity_codes = sorted(RARITIES.keys(), key=len, reverse=True)
        for rarity_code in rarity_codes:
            if rarity_code in card_id_upper:
                return rarity_code

        return 'Regular'

    def is_top_rarity_for_pack(self, pack_code: str, rarity_code: str) -> bool:
        """Check if the rarity is the top rarity for the pack"""
        if pack_code == 'Unknown' or rarity_code in ['Unknown', 'Regular']:
            return False

        # Get the pack's top rarity
        pack_top = PACK_TOP_RARITY.get(pack_code, DEFAULT_TOP_RARITY)

        # Direct match
        if rarity_code == pack_top:
            return True

        # Check equivalents (e.g., SA = SAR, HR = UR for some comparisons)
        equivalent_rarities = RARITY_EQUIVALENTS.get(pack_top, [pack_top])
        if rarity_code in equivalent_rarities:
            return True

        return False

    def classify_pack(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add pack classification features to dataframe"""
        print("Classifying cards by pack...")

        # Extract pack codes
        df['pack_code'] = df['カードID'].apply(self.extract_pack_code)
        df['rarity_code'] = df['カードID'].apply(self.extract_rarity)

        # Add pack metadata
        df['pack_name'] = df['pack_code'].map(
            lambda x: ALL_PACKS.get(x, {}).get('name', 'Unknown')
        )
        df['pack_name_en'] = df['pack_code'].map(
            lambda x: ALL_PACKS.get(x, {}).get('name_en', 'Unknown')
        )
        df['pack_release'] = df['pack_code'].map(
            lambda x: ALL_PACKS.get(x, {}).get('release', 'Unknown')
        )
        df['pack_has_mur'] = df['pack_code'].map(
            lambda x: ALL_PACKS.get(x, {}).get('has_mur', False)
        )

        # Add rarity metadata
        df['rarity_name'] = df['rarity_code'].map(
            lambda x: RARITIES.get(x, {}).get('name', 'Regular')
        )
        df['rarity_tier'] = df['rarity_code'].map(
            lambda x: RARITIES.get(x, {}).get('tier', 7)
        )
        df['is_new_rarity'] = df['rarity_code'].map(
            lambda x: RARITIES.get(x, {}).get('is_new', False)
        )

        # Era classification
        df['pack_era'] = df['pack_code'].apply(self._classify_era)

        # Is MUR card
        df['is_mur'] = df['rarity_code'] == 'MUR'

        # Promo detection - combine pattern-based and database-based
        df['is_promo_pattern'] = df['カードID'].apply(self.is_promo_card)

        # Check if pack is a promo set from PACK_CARD_RANGES
        df['is_promo_set'] = df['pack_code'].map(
            lambda x: PACK_CARD_RANGES.get(x, {}).get('is_promo', False)
        )

        # Combined promo detection
        df['is_promo_card'] = df['is_promo_pattern'] | df['is_promo_set']

        # Denominator (total cards in set)
        df['card_denominator'] = df['カードID'].apply(self.get_denominator)

        # Is secret rare (numerator > denominator)
        def is_secret_rare(card_id):
            if pd.isna(card_id):
                return False
            match = re.search(r'(\d+)/(\d+)', str(card_id))
            if match:
                numerator = int(match.group(1))
                denominator = int(match.group(2))
                return numerator > denominator
            return False

        df['is_secret_rare'] = df['カードID'].apply(is_secret_rare)

        # Is top rarity for the pack (most important feature!)
        df['is_top_rarity'] = df.apply(
            lambda row: self.is_top_rarity_for_pack(row['pack_code'], row['rarity_code']),
            axis=1
        )

        # Get pack's expected top rarity
        df['pack_top_rarity'] = df['pack_code'].map(
            lambda x: PACK_TOP_RARITY.get(x, DEFAULT_TOP_RARITY)
        )

        # Pack total cards (for reference) - prefer PACK_CARD_RANGES as it's more complete
        df['pack_total_cards'] = df['pack_code'].map(
            lambda x: PACK_CARD_RANGES.get(x, {}).get('max', PACK_TOTAL_CARDS.get(x, 0))
        )

        # Pack era from PACK_CARD_RANGES (more accurate)
        df['pack_era_detail'] = df['pack_code'].map(
            lambda x: PACK_CARD_RANGES.get(x, {}).get('era', 'Unknown')
        )

        # Pack release date from PACK_CARD_RANGES
        df['pack_release_date'] = df['pack_code'].map(
            lambda x: PACK_CARD_RANGES.get(x, {}).get('release', 'Unknown')
        )

        # Calculate pack statistics
        self._calculate_pack_stats(df)

        # Add pack-based features
        df['pack_avg_price'] = df['pack_code'].map(
            lambda x: self.pack_stats.get(x, {}).get('avg_price', 0)
        )
        df['pack_card_count'] = df['pack_code'].map(
            lambda x: self.pack_stats.get(x, {}).get('card_count', 0)
        )

        # Count unknown packs
        unknown_count = (df['pack_code'] == 'Unknown').sum()
        known_count = len(df) - unknown_count
        known_pct = known_count / len(df) * 100 if len(df) > 0 else 0

        print(f"  Found {df['pack_code'].nunique()} unique packs")
        print(f"  Found {df['rarity_code'].nunique()} unique rarities")
        print(f"  Pack classification: {known_count:,} known ({known_pct:.1f}%), {unknown_count:,} unknown")
        print(f"  MUR cards: {df['is_mur'].sum()}")
        print(f"  Top rarity cards: {df['is_top_rarity'].sum()}")
        print(f"  Promo cards: {df['is_promo_card'].sum()}")
        print(f"  Secret rare cards: {df['is_secret_rare'].sum()}")

        return df

    def _classify_era(self, pack_code: str) -> str:
        """Classify pack into era"""
        if pack_code.startswith('SV') or pack_code.startswith('M'):
            return 'Scarlet_Violet'
        elif pack_code.startswith('S'):
            return 'Sword_Shield'
        elif pack_code.startswith('SM'):
            return 'Sun_Moon'
        elif pack_code.startswith('XY'):
            return 'XY'
        elif pack_code.startswith('BW'):
            return 'BW'
        else:
            return 'Classic'

    def _calculate_pack_stats(self, df: pd.DataFrame):
        """Calculate statistics per pack"""
        for pack_code in df['pack_code'].unique():
            pack_data = df[df['pack_code'] == pack_code]
            self.pack_stats[pack_code] = {
                'avg_price': pack_data['カードラッシュ買取'].mean(),
                'card_count': pack_data['カードID'].nunique(),
                'min_price': pack_data['カードラッシュ買取'].min(),
                'max_price': pack_data['カードラッシュ買取'].max(),
            }

    def create_pack_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create one-hot encoded features for packs"""
        # Top packs (by average price or card count)
        top_packs = ['SV2a', 'SV3', 'SV4a', 'M1L', 'M1S', 'M2']

        for pack in top_packs:
            df[f'pack_{pack}'] = (df['pack_code'] == pack).astype(int)

        # Era dummies
        era_dummies = pd.get_dummies(df['pack_era'], prefix='era')
        df = pd.concat([df, era_dummies], axis=1)

        # Rarity dummies (for important rarities)
        important_rarities = ['MUR', 'UR', 'SAR', 'SR', 'HR']
        for rarity in important_rarities:
            df[f'rarity_{rarity}'] = (df['rarity_code'] == rarity).astype(int)

        return df


def main():
    """Test the pack classifier"""
    print("="*80)
    print("PACK CLASSIFIER TEST")
    print("="*80)
    print()

    # Load data
    df = pd.read_csv('all_data_complete.csv', low_memory=False)
    print(f"Loaded {len(df):,} records")
    print()

    # Classify
    classifier = PackClassifier()
    df = classifier.classify_pack(df)
    df = classifier.create_pack_features(df)

    # Show results
    print()
    print("="*80)
    print("PACK DISTRIBUTION")
    print("="*80)
    print()

    # Top packs by average price
    pack_summary = df.groupby('pack_code').agg({
        'カードラッシュ買取': ['mean', 'count'],
        'カードID': 'nunique'
    }).reset_index()
    pack_summary.columns = ['pack_code', 'avg_price', 'records', 'unique_cards']
    pack_summary = pack_summary.sort_values('avg_price', ascending=False)

    print("Top 20 Packs by Average Price:")
    print("-"*60)
    for _, row in pack_summary.head(20).iterrows():
        pack_name = ALL_PACKS.get(row['pack_code'], {}).get('name', 'Unknown')
        print(f"  {row['pack_code']:10s} | {pack_name:25s} | ¥{row['avg_price']:>8,.0f} | {row['unique_cards']:>4} cards")

    print()
    print("="*80)
    print("MUR CARDS BY PACK")
    print("="*80)
    print()

    mur_cards = df[df['is_mur']]
    for card_id in mur_cards['カードID'].unique():
        card_data = mur_cards[mur_cards['カードID'] == card_id]
        card_name = card_data.iloc[0]['カード名']
        pack_code = card_data.iloc[0]['pack_code']
        pack_name = card_data.iloc[0]['pack_name']
        avg_price = card_data['カードラッシュ買取'].mean()

        print(f"{pack_code:6s} | {pack_name:20s} | {card_name:25s} | ¥{avg_price:>8,.0f}")

    print()
    print("="*80)
    print("TOP RARITY CARDS BY PACK")
    print("="*80)
    print()

    top_rarity_cards = df[df['is_top_rarity']]
    print(f"Total top rarity cards: {len(top_rarity_cards):,}")
    print(f"Unique top rarity cards: {top_rarity_cards['カードID'].nunique():,}")
    print()

    # Show by era
    era_summary = top_rarity_cards.groupby('pack_era').agg({
        'カードID': 'nunique',
        'カードラッシュ買取': 'mean'
    }).reset_index()
    era_summary.columns = ['era', 'unique_cards', 'avg_price']
    era_summary = era_summary.sort_values('avg_price', ascending=False)

    print("Top Rarity Cards by Era:")
    print("-"*60)
    for _, row in era_summary.iterrows():
        print(f"  {row['era']:20s} | {row['unique_cards']:>4} cards | Avg: ¥{row['avg_price']:>8,.0f}")

    print()

    # Show top 10 most expensive top-rarity cards
    print("Top 10 Most Expensive Top-Rarity Cards:")
    print("-"*80)
    top_expensive = top_rarity_cards.groupby('カードID').agg({
        'カード名': 'first',
        'pack_code': 'first',
        'rarity_code': 'first',
        'pack_top_rarity': 'first',
        'カードラッシュ買取': 'mean'
    }).reset_index()
    top_expensive = top_expensive.sort_values('カードラッシュ買取', ascending=False)

    for _, row in top_expensive.head(10).iterrows():
        card_name = str(row['カード名'])[:30]
        print(f"{row['pack_code']:6s} | {row['rarity_code']:4s} | {card_name:30s} | ¥{row['カードラッシュ買取']:>10,.0f}")

    print()
    print("="*80)
    print("NEW FEATURES ADDED")
    print("="*80)
    print()

    new_cols = [col for col in df.columns if col.startswith('pack_') or
                col.startswith('rarity_') or col in ['is_mur', 'pack_era', 'is_top_rarity']]
    print(f"Added {len(new_cols)} new features:")
    for col in sorted(new_cols)[:25]:
        print(f"  - {col}")
    if len(new_cols) > 25:
        print(f"  ... and {len(new_cols) - 25} more")


if __name__ == "__main__":
    main()
