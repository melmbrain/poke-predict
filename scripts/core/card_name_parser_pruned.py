"""
Pokemon Card Name Parser - Pruned Version
Extracts card type, rarity, era, and other features from card names
"""
import pandas as pd
import numpy as np
import re
from typing import Dict, Tuple


class PokemonCardParserPruned:
    """
    Parses Pokemon card names to extract:
    - Card era/generation
    - Rarity level
    - Card type
    - Pokemon name
    - Card category
    """

    def __init__(self):
        # Define era patterns with priority order (more specific first)
        self.era_patterns = {
            # Modern Eras
            'Scarlet_Violet': [r'ex仕様', r'ex\('],  # Lowercase ex for SV
            'Sword_Shield': [r'VMAX', r'VSTAR', r'V仕様', r'CSR', r'CHR'],
            'Sun_Moon': [r'GX', r'TAG TEAM'],
            'XY': [r'^M[ァ-ヴー]+EX', r'BREAK'],  # Mega EX starts with M
            'BW': [r'EX(?!tra)', r'ACE SPEC'],  # EX but not Extra, Mega, or part of other word

            # Classic Eras
            'HGSS': [r'LEGEND', r'Prime'],
            'Platinum': [r'LV\.X', r'SP'],
            'Diamond_Pearl': [r'LV\.'],
            'EX_Era': [r'ex(?!仕様)', r'δ', r'デルタ種', r'☆'],  # Lowercase ex (old), delta, star

            # Special
            'Promo': [r'PROMO', r'プロモ'],
            'Anniversary': [r'25th', r'20th', r'10th'],
        }

        # Define rarity patterns (more specific first)
        self.rarity_patterns = {
            # Modern rarities (Scarlet/Violet, Sword/Shield)
            'MUR': [r'MUR仕様', r'MUR'],  # Master Ultra Rare
            'SAR': [r'SAR仕様', r'SAR'],  # Special Art Rare
            'CSR': [r'CSR仕様', r'CSR'],  # Character Super Rare
            'CHR': [r'CHR仕様', r'CHR'],  # Character Rare
            'UR': [r'UR仕様', r'UR(?!仕様)'],  # Ultra Rare
            'SR': [r'SR仕様', r'SR(?!仕様)'],  # Secret Rare
            'HR': [r'HR仕様', r'HR(?!仕様)'],  # Hyper Rare
            'RRR': [r'RRR仕様', r'RRR'],  # Triple Rare
            'RR': [r'RR仕様', r'RR(?!R)'],  # Double Rare (not RRR)
            'R': [r'R仕様', r'(?<![A-Z])R(?![A-Z])'],  # Rare

            # Classic rarities
            'Star': [r'☆', r'スター'],  # Gold Star
            'Shiny': [r'色違い', r'シャイニー'],
            'Prism': [r'◇', r'プリズムスター'],

            # Special
            'Holo': [r'ホロ'],
            'Reverse': [r'リバース'],
        }

        # Define card types (Pokemon types)
        self.type_patterns = {
            'Fire': [r'炎', r'ほのお'],
            'Water': [r'水', r'みず'],
            'Grass': [r'草', r'くさ'],
            'Lightning': [r'雷', r'電気'],
            'Psychic': [r'超', r'エスパー'],
            'Fighting': [r'闘', r'かくとう'],
            'Darkness': [r'悪', r'あく'],
            'Metal': [r'鋼', r'はがね'],
            'Fairy': [r'フェアリー'],
            'Dragon': [r'ドラゴン'],
            'Colorless': [r'無色'],
        }

        # Female trainer names (HUGE price impact!)
        self.female_trainer_names = [
            # Ultra popular (¥500K-1.5M)
            'リーリエ', 'アセロラ', 'ルチア', 'マリィ',

            # Very popular (¥50K-200K)
            'フウロ', 'ユウリ', 'ルリナ', 'サイトウ', 'かんこうきゃく',
            'アイリス', 'カミツレ', 'メイ', 'トウコ', 'スイレン',
            'マオ', 'リーリア', 'がんばリーリエ',

            # Popular (¥10K-50K)
            'コルニ', 'カヒリ', 'マツリカ', 'ライチ', 'スズナ',
            'モミ', 'シロナ', 'カトレア', 'ヒカリ', 'ハルカ',
            'セレナ', 'サナ', 'フレア', 'ビオラ', 'ザクロ',
        ]

        # Male trainer names (for comparison - much lower prices)
        self.male_trainer_names = [
            'オーキド博士', 'プラターヌ博士', 'アララギ博士', 'ククイ博士',
            'マグノリア博士', 'ウィロー博士', 'ロイヤルマスク', 'グズマ',
            'サカキ', 'ダンデ', 'キバナ', 'ネズ', 'ビート',
        ]

        # Popular Pokemon (10x price multiplier)
        self.pokemon_popularity = {
            # Tier 1: Ultra popular (10-50x multiplier)
            'tier_1': [
                'ピカチュウ', 'リザードン', 'ミュウツー', 'ルギア',
                'レックウザ', 'ミュウ', 'イーブイ', 'ブラッキー',
            ],

            # Tier 2: Very popular (5-10x multiplier)
            'tier_2': [
                'ゲンガー', 'カメックス', 'フシギバナ', 'リザード',
                'ライチュウ', 'サーナイト', 'ボーマンダ', 'メタグロス',
                'ガブリアス', 'ゲッコウガ', 'エースバーン', 'インテレオン',
            ],

            # Tier 3: Popular starters/legendaries (2-5x multiplier)
            'tier_3': [
                'ジュカイン', 'バシャーモ', 'ラグラージ', 'エンペルト',
                'ゴウカザル', 'ドダイトス', 'カイオーガ', 'グラードン',
                'ディアルガ', 'パルキア', 'ギラティナ', 'ゼクロム',
                'レシラム', 'キュレム', 'ゼルネアス', 'イベルタル',
            ],
        }

        # Era-specific rarity hierarchies (1 = common, higher = rarer)
        self.era_rarity_tiers = {
            # Scarlet/Violet (2022-present)
            'Scarlet_Violet_MUR': 7,
            'Scarlet_Violet_SAR': 6,
            'Scarlet_Violet_UR': 5,
            'Scarlet_Violet_SR': 4,
            'Scarlet_Violet_RRR': 3,
            'Scarlet_Violet_RR': 2,
            'Scarlet_Violet_R': 1,

            # Sword/Shield (2019-2022)
            'Sword_Shield_CSR': 6,
            'Sword_Shield_CHR': 5,
            'Sword_Shield_UR': 5,
            'Sword_Shield_SR': 4,
            'Sword_Shield_HR': 4,
            'Sword_Shield_RRR': 3,
            'Sword_Shield_RR': 2,
            'Sword_Shield_R': 1,

            # Sun/Moon (2016-2019)
            'Sun_Moon_UR': 5,
            'Sun_Moon_SR': 4,
            'Sun_Moon_HR': 4,
            'Sun_Moon_RR': 3,
            'Sun_Moon_R': 1,

            # XY (2013-2016)
            'XY_UR': 5,
            'XY_SR': 4,
            'XY_RR': 3,  # RR was rare in XY era!
            'XY_R': 1,

            # BW (2010-2013)
            'BW_UR': 5,
            'BW_SR': 4,
            'BW_RR': 3,
            'BW_R': 1,

            # HGSS (2009-2011)
            'HGSS_LEGEND': 5,
            'HGSS_Prime': 4,
            'HGSS_Holo': 2,

            # Diamond/Pearl/Platinum (2006-2009)
            'Platinum_Star': 6,
            'Diamond_Pearl_Star': 6,

            # EX Era (2003-2007)
            'EX_Era_Star': 6,  # Gold Star cards
            'EX_Era_Shiny': 5,
        }

    def parse_card_name(self, card_name: str) -> Dict[str, str]:
        """
        Parse a single card name and extract features

        Returns:
            dict with keys: era, rarity, card_type, pokemon_name, category
        """
        if pd.isna(card_name) or not isinstance(card_name, str):
            return {
                'parsed_card_era': 'Unknown',
                'parsed_rarity': 'Unknown',
                'parsed_card_type': 'Unknown',
                'parsed_pokemon_name': 'Unknown',
                'parsed_card_category': 'Unknown',
            }

        # Extract era
        era = self._extract_era(card_name)

        # Extract rarity
        rarity = self._extract_rarity(card_name)

        # Extract card type
        card_type = self._extract_type(card_name)

        # Extract Pokemon name (basic extraction - first word before special characters)
        pokemon_name = self._extract_pokemon_name(card_name)

        # Category is based on era + rarity combination
        category = self._determine_category(card_name, era, rarity)

        # NEW FEATURES: Extract pricing factors
        is_female_trainer, trainer_character = self._extract_trainer_info(card_name)
        promo_type = self._extract_promo_type(card_name)
        art_variant = self._extract_art_variant(card_name)
        pokemon_popularity_tier = self._get_pokemon_popularity(pokemon_name)

        # ADDITIONAL FEATURES: Extract all other factors
        is_combo, num_cards_in_combo = self._detect_combo_card(card_name)
        foil_finish = self._detect_foil_finish(card_name)
        is_error_card = self._is_error_card(card_name)
        name_complexity_tier = self._get_name_complexity(card_name)
        evolution_stage = self._get_evolution_stage(pokemon_name, card_name)
        language_region = self._detect_language_region(card_name)
        card_type_detailed = self._get_card_type_detailed(card_name)

        return {
            'parsed_card_era': era,
            'parsed_rarity': rarity,
            'parsed_card_type': card_type,
            'parsed_pokemon_name': pokemon_name,
            'parsed_card_category': category,
            # MAIN PRICING FACTORS
            'is_female_trainer': is_female_trainer,
            'trainer_character': trainer_character,
            'promo_type': promo_type,
            'art_variant': art_variant,
            'pokemon_popularity_tier': pokemon_popularity_tier,
            # ADDITIONAL PRICING FACTORS
            'is_combo_card': is_combo,
            'num_cards_in_combo': num_cards_in_combo,
            'foil_finish': foil_finish,
            'is_error_card': is_error_card,
            'name_complexity_tier': name_complexity_tier,
            'evolution_stage': evolution_stage,
            'language_region': language_region,
            'card_type_detailed': card_type_detailed,
        }

    def _extract_era(self, card_name: str) -> str:
        """Extract card era from name"""
        for era, patterns in self.era_patterns.items():
            for pattern in patterns:
                if re.search(pattern, card_name):
                    return era
        return 'Classic'  # Default for older/unknown cards

    def _extract_rarity(self, card_name: str) -> str:
        """Extract rarity from name"""
        # Check patterns in order of specificity
        for rarity, patterns in self.rarity_patterns.items():
            for pattern in patterns:
                if re.search(pattern, card_name):
                    return rarity
        return 'Common'  # Default

    def _extract_type(self, card_name: str) -> str:
        """Extract Pokemon type from name"""
        for poke_type, patterns in self.type_patterns.items():
            for pattern in patterns:
                if re.search(pattern, card_name):
                    return poke_type
        return 'Unknown'

    def _extract_pokemon_name(self, card_name: str) -> str:
        """
        Extract Pokemon name (simplified version)
        Removes special characters, rarity markers, etc.
        """
        # Remove common suffixes and markers
        name = re.sub(r'(EX|GX|VMAX|VSTAR|LV\.X|Prime|LEGEND|BREAK|δ|デルタ種)', '', card_name)
        name = re.sub(r'\([^)]+\)', '', name)  # Remove parentheses content
        name = re.sub(r'(仕様|プロモ)', '', name)

        # Take first word (usually the Pokemon name)
        name = name.strip()
        words = name.split()
        if words:
            return words[0]
        return 'Unknown'

    def _determine_category(self, card_name: str, era: str, rarity: str) -> str:
        """Determine card category based on era and mechanics"""
        # Check for trainer cards
        if any(keyword in card_name for keyword in ['エネルギー', 'サポート', 'グッズ', 'スタジアム', 'ポケパーク']):
            return 'Trainer'

        # Check for special mechanics
        if 'δ' in card_name or 'デルタ種' in card_name:
            return 'Delta_Species'
        if 'Prime' in card_name:
            return 'Prime'
        if 'LEGEND' in card_name:
            return 'LEGEND'
        if 'BREAK' in card_name:
            return 'BREAK'
        if 'GX' in card_name:
            return 'GX'
        if 'VMAX' in card_name:
            return 'VMAX'
        if 'VSTAR' in card_name:
            return 'VSTAR'
        if 'ex' in card_name.lower():
            return 'ex'

        return 'Regular'

    def _extract_trainer_info(self, card_name: str) -> Tuple[bool, str]:
        """
        Extract trainer information (HUGE price impact!)

        Returns:
            (is_female_trainer, trainer_character_name)

        FIXED: Only detect trainer cards where the trainer IS the card,
        not Pokemon cards that happen to have trainer names in them.
        """
        # IMPORTANT: Exclude Pokemon cards first!
        # If it's a Pokemon VMAX, V, GX, EX, etc., it's NOT a trainer card
        pokemon_indicators = ['VMAX', 'VSTAR', 'V-UNION', 'TAG TEAM',
                             'GX', 'EX', 'ex', 'BREAK', 'Prime', 'Legend',
                             'δ-デルタ種', '☆', 'Lv.X']

        # Also check for Pokemon type indicators
        if any(indicator in card_name for indicator in pokemon_indicators):
            # This is a Pokemon card, not a trainer card
            return (False, 'None')

        # Check if it has Pokemon name patterns (katakana Pokemon names)
        # Common Pokemon that might be confused:
        pokemon_names = ['ピカチュウ', 'リザードン', 'ミュウツー', 'ミュウ',
                        'エーフィ', 'ブラッキー', 'レックウザ', 'ルギア',
                        'サナギラス', 'ギャラドス', 'ライチュウ']

        if any(pokemon in card_name for pokemon in pokemon_names):
            # This is a Pokemon card, not a trainer card
            return (False, 'None')

        # Check female trainers (only if it's NOT a Pokemon card)
        for name in self.female_trainer_names:
            # Trainer name should be at the start or after common prefixes
            # Examples: "リーリエ", "リーリエの決心", "リーリエ(SR仕様)"
            if card_name.startswith(name) or f'の{name}' in card_name or f'({name}' in card_name:
                return (True, name)
            # Also check if trainer name is the main subject (before の or ()
            if name in card_name:
                # Make sure it's not part of a longer Pokemon name
                before_name = card_name.split(name)[0]
                after_name = card_name.split(name)[1] if len(card_name.split(name)) > 1 else ''

                # If followed by の (no/의) or ( or space, likely a trainer card
                if len(before_name) == 0 or before_name[-1] in ['(', '（']:
                    if len(after_name) == 0 or after_name[0] in ['の', '(', '（', 'SR', 'HR']:
                        return (True, name)

        # Check male trainers (same logic)
        for name in self.male_trainer_names:
            if card_name.startswith(name) or f'の{name}' in card_name or f'({name}' in card_name:
                return (False, name)
            if name in card_name:
                before_name = card_name.split(name)[0]
                after_name = card_name.split(name)[1] if len(card_name.split(name)) > 1 else ''

                if len(before_name) == 0 or before_name[-1] in ['(', '（']:
                    if len(after_name) == 0 or after_name[0] in ['の', '(', '（', 'SR', 'HR']:
                        return (False, name)

        # Check for generic supporter keywords
        if 'サポート' in card_name or 'Supporter' in card_name:
            return (False, 'Generic_Supporter')

        return (False, 'None')

    def _extract_promo_type(self, card_name: str) -> str:
        """
        Extract promo/special edition type (HIGH price impact!)

        Returns:
            Promo type: sealed, tournament_winner, lottery_winner,
            anniversary, promo_general, or regular
        """
        # Check for sealed/unopened
        if '未開封' in card_name:
            return 'sealed'

        # Check for tournament winners
        if '優勝' in card_name or '大会' in card_name or 'Championship' in card_name:
            return 'tournament_winner'

        # Check for lottery winners
        if '当選' in card_name or 'winner' in card_name.lower():
            return 'lottery_winner'

        # Check for special events
        if 'ナイトバトル' in card_name or 'Battle' in card_name:
            return 'special_event'

        # Check for anniversary editions
        if '25th' in card_name or '20th' in card_name or '10th' in card_name:
            return 'anniversary'

        # Check for general promos
        if 'プロモ' in card_name or 'PROMO' in card_name:
            return 'promo_general'

        # Check for limited editions
        if 'リミテッド' in card_name or 'Limited' in card_name:
            return 'limited_edition'

        # Check for pre-release
        if 'プレリリース' in card_name or 'Pre-release' in card_name:
            return 'pre_release'

        return 'regular'

    def _extract_art_variant(self, card_name: str) -> str:
        """
        Extract art variant type (MEDIUM-HIGH price impact!)

        Returns:
            Art variant: full_art, alternate_art, special_art,
            special_rare_art, or regular_art
        """
        # Check for special art (SA)
        if '(SA' in card_name or '/SA' in card_name or 'SA仕様' in card_name:
            return 'special_art'

        # Check for full art
        if 'フルアート' in card_name or 'full art' in card_name.lower():
            return 'full_art'

        # Check for alternate art
        if 'イラスト違い' in card_name or 'alternate' in card_name.lower():
            return 'alternate_art'

        # Check for HR/SR/UR (special rare art versions)
        if 'HR仕様' in card_name:
            return 'hyper_rare_art'
        if 'SR仕様' in card_name:
            return 'secret_rare_art'
        if 'UR仕様' in card_name:
            return 'ultra_rare_art'

        # Check for rainbow rare
        if 'レインボー' in card_name or 'Rainbow' in card_name:
            return 'rainbow_rare'

        # Check for gold/shiny
        if '金' in card_name or 'Gold' in card_name or '色違い' in card_name:
            return 'gold_shiny'

        return 'regular_art'

    def _get_pokemon_popularity(self, pokemon_name: str) -> int:
        """
        Get Pokemon popularity tier (HIGH price impact!)

        Returns:
            Popularity tier: 1 (ultra popular), 2 (very popular),
            3 (popular), 4 (normal), 5 (common)
        """
        # Check tier 1 (ultra popular)
        for name in self.pokemon_popularity['tier_1']:
            if name in pokemon_name:
                return 1

        # Check tier 2 (very popular)
        for name in self.pokemon_popularity['tier_2']:
            if name in pokemon_name:
                return 2

        # Check tier 3 (popular)
        for name in self.pokemon_popularity['tier_3']:
            if name in pokemon_name:
                return 3

        # Default tiers
        # Tier 4 = normal (non-starter, non-legendary)
        # Tier 5 = common (energy, trainer items)
        if 'エネルギー' in pokemon_name or 'Energy' in pokemon_name:
            return 5

        return 4  # Normal Pokemon

    def _detect_combo_card(self, card_name: str) -> Tuple[bool, int]:
        """
        Detect combo/set cards (HIGH price impact!)

        Returns:
            (is_combo, num_cards_in_combo)
        """
        is_combo = False
        num_cards = 1

        # Check for combo indicators
        if '+' in card_name or '＋' in card_name:
            is_combo = True
            num_cards = card_name.count('+') + card_name.count('＋') + 1

        if 'セット' in card_name or 'set' in card_name.lower():
            is_combo = True

        if 'V-UNION' in card_name:
            is_combo = True
            num_cards = 4  # V-UNION always 4 pieces

        # Extract number of pieces (e.g., "4枚セット")
        import re
        match = re.search(r'(\d+)枚', card_name)
        if match:
            is_combo = True
            num_cards = int(match.group(1))

        return (is_combo, num_cards)

    def _detect_foil_finish(self, card_name: str) -> str:
        """
        Detect foil/finish type (MEDIUM-HIGH price impact!)

        Returns:
            Foil type: kira, holo, mirror, reverse, non_foil
        """
        # Priority order (most specific first)
        if 'キラ' in card_name:
            return 'kira'
        if 'ホロ' in card_name or 'Holo' in card_name:
            return 'holo'
        if 'ミラー' in card_name or 'Mirror' in card_name:
            return 'mirror'
        if 'リバース' in card_name or 'Reverse' in card_name:
            return 'reverse'

        return 'non_foil'

    def _is_error_card(self, card_name: str) -> bool:
        """
        Detect error/misprint cards (VERY HIGH price impact!)

        Returns:
            True if error card
        """
        error_patterns = ['エラー', 'ミス', '訂正', 'Error', 'Misprint']
        return any(pattern in card_name for pattern in error_patterns)

    def _get_name_complexity(self, card_name: str) -> int:
        """
        Calculate name complexity (correlates with special editions)

        Returns:
            Complexity tier: 1 (simple), 2 (medium), 3 (long), 4 (very long)
        """
        length = len(card_name)

        if length <= 10:
            return 1  # Simple
        elif length <= 20:
            return 2  # Medium
        elif length <= 30:
            return 3  # Long
        else:
            return 4  # Very long (special editions!)

    def _get_evolution_stage(self, pokemon_name: str, card_name: str) -> str:
        """
        Determine Pokemon evolution stage (MEDIUM price impact!)

        Returns:
            Evolution stage: basic, stage1, stage2, legendary, trainer, energy
        """
        # Check if it's a trainer or energy card
        if 'サポート' in card_name or '博士' in card_name or any(name in card_name for name in self.female_trainer_names + self.male_trainer_names):
            return 'trainer'

        if 'エネルギー' in card_name or 'Energy' in card_name:
            return 'energy'

        # Legendary Pokemon database
        legendary_pokemon = [
            'ミュウツー', 'ミュウ', 'ルギア', 'ホウオウ', 'レックウザ',
            'カイオーガ', 'グラードン', 'ディアルガ', 'パルキア', 'ギラティナ',
            'ゼクロム', 'レシラム', 'キュレム', 'ゼルネアス', 'イベルタル',
            'ジガルデ', 'ソルガレオ', 'ルナアーラ', 'ネクロズマ', 'ザシアン',
            'ザマゼンタ', 'ムゲンダイナ', 'コライドン', 'ミライドン',
        ]

        # Stage 2 evolution Pokemon
        stage2_pokemon = [
            'リザードン', 'カメックス', 'フシギバナ', 'ゲンガー',
            'フーディン', 'カイリキー', 'バンギラス', 'メタグロス',
            'ボーマンダ', 'ガブリアス', 'ジュカイン', 'バシャーモ',
            'ラグラージ', 'ゴウカザル', 'エンペルト', 'ドダイトス',
        ]

        # Stage 1 evolution Pokemon
        stage1_pokemon = [
            'ライチュウ', 'リザード', 'カメール', 'フシギソウ',
            'ゴルダック', 'ニョロボン', 'ユンゲラー', 'ゴローン',
            'ゴースト', 'サナギラス', 'コモルー', 'ガバイト',
        ]

        # Check legendary first
        for legendary in legendary_pokemon:
            if legendary in pokemon_name:
                return 'legendary'

        # Check stage 2
        for stage2 in stage2_pokemon:
            if stage2 in pokemon_name:
                return 'stage2'

        # Check stage 1
        for stage1 in stage1_pokemon:
            if stage1 in pokemon_name:
                return 'stage1'

        # Default to basic
        return 'basic'

    def _detect_language_region(self, card_name: str) -> str:
        """
        Detect language/region markers

        Returns:
            Language: japanese, english, mixed
        """
        import re

        # Check for English words (3+ consecutive capital letters)
        english_pattern = r'[A-Z]{3,}'
        if re.search(english_pattern, card_name):
            return 'mixed'  # Has English text

        # Check for specific English patterns
        english_words = ['BREAK', 'LEGEND', 'VMAX', 'VSTAR', 'GX', 'EX', 'V-UNION']
        if any(word in card_name for word in english_words):
            return 'mixed'

        return 'japanese'

    def _get_card_type_detailed(self, card_name: str) -> str:
        """
        Get detailed card type (Pokemon/Trainer/Energy + subtype)

        Returns:
            Detailed type: pokemon_basic, pokemon_evolution, pokemon_mega,
                          trainer_supporter, trainer_item, energy_basic, energy_special
        """
        # Energy cards
        if 'エネルギー' in card_name or 'Energy' in card_name:
            if '基本' in card_name or 'Basic' in card_name:
                return 'energy_basic'
            return 'energy_special'

        # Trainer cards
        if 'サポート' in card_name or 'Supporter' in card_name:
            return 'trainer_supporter'
        if 'スタジアム' in card_name or 'Stadium' in card_name:
            return 'trainer_stadium'
        if 'グッズ' in card_name or 'Item' in card_name:
            return 'trainer_item'
        if any(name in card_name for name in self.female_trainer_names + self.male_trainer_names):
            return 'trainer_supporter'

        # Pokemon cards - special types
        if 'MEGA' in card_name or card_name.startswith('M') and 'EX' in card_name:
            return 'pokemon_mega'
        if 'VMAX' in card_name:
            return 'pokemon_vmax'
        if 'VSTAR' in card_name:
            return 'pokemon_vstar'
        if 'GX' in card_name:
            return 'pokemon_gx'
        if 'ex' in card_name.lower() and '仕様' not in card_name:
            return 'pokemon_ex'

        # Regular Pokemon
        return 'pokemon_basic'

    def get_era_rarity_tier(self, era: str, rarity: str) -> int:
        """
        Get the rarity tier for a specific era-rarity combination
        Higher number = rarer card within that era
        """
        key = f'{era}_{rarity}'
        return self.era_rarity_tiers.get(key, 0)

    def parse_dataframe(self, df: pd.DataFrame, card_name_col: str = 'カード名') -> pd.DataFrame:
        """
        Parse all card names in a DataFrame

        Args:
            df: DataFrame with card names
            card_name_col: Column name containing card names

        Returns:
            DataFrame with added parsed columns
        """
        df = df.copy()

        print(f"  Parsing {len(df)} card names...")

        # Parse each card name
        parsed_data = df[card_name_col].apply(self.parse_card_name)

        # Convert to DataFrame
        parsed_df = pd.DataFrame(parsed_data.tolist())

        # Add to original DataFrame
        for col in parsed_df.columns:
            df[col] = parsed_df[col]

        # Add era-rarity tier
        df['era_rarity_tier'] = df.apply(
            lambda row: self.get_era_rarity_tier(row['parsed_card_era'], row['parsed_rarity']),
            axis=1
        )

        # Add era-rarity combination string
        df['era_rarity_combo'] = df['parsed_card_era'] + '_' + df['parsed_rarity']

        print(f"    Found {df['parsed_card_era'].nunique()} unique eras")
        print(f"    Found {df['parsed_rarity'].nunique()} unique rarities")
        print(f"    Found {df['era_rarity_combo'].nunique()} unique era-rarity combinations")

        # Print new pricing factor stats
        female_trainers = df[df['is_female_trainer'] == True]
        print(f"    Found {len(female_trainers)} female trainer cards ({len(female_trainers['trainer_character'].unique())} unique characters)")

        promo_cards = df[df['promo_type'] != 'regular']
        print(f"    Found {len(promo_cards)} promo/special edition cards ({df['promo_type'].nunique()} types)")

        special_art = df[df['art_variant'] != 'regular_art']
        print(f"    Found {len(special_art)} special art cards ({df['art_variant'].nunique()} variants)")

        popular_pokemon = df[df['pokemon_popularity_tier'] <= 2]
        print(f"    Found {len(popular_pokemon)} ultra/very popular Pokemon cards")

        # Print additional factor stats
        combo_cards = df[df['is_combo_card'] == True]
        print(f"    Found {len(combo_cards.drop_duplicates('カード名' if 'カード名' in df.columns else df.columns[0]))} combo/set cards")

        error_cards = df[df['is_error_card'] == True]
        if len(error_cards) > 0:
            print(f"    Found {len(error_cards.drop_duplicates('カード名' if 'カード名' in df.columns else df.columns[0]))} error/misprint cards!")

        foil_cards = df[df['foil_finish'] != 'non_foil']
        print(f"    Found {len(foil_cards.drop_duplicates('カード名' if 'カード名' in df.columns else df.columns[0]))} foil finish cards ({df['foil_finish'].nunique()} types)")

        legendary_cards = df[df['evolution_stage'] == 'legendary']
        print(f"    Found {len(legendary_cards.drop_duplicates('カード名' if 'カード名' in df.columns else df.columns[0]))} legendary Pokemon cards")

        return df


if __name__ == "__main__":
    # Test the parser
    parser = PokemonCardParserPruned()

    test_cards = [
        'MリザードンEX(RR仕様)',  # XY era, RR = rare
        'リザードンVMAX(RRR仕様)',  # SWSH era, RRR = mid-tier
        'ピカチュウex(SAR仕様)',  # SV era, SAR = very rare
        'ギラティナ(SR仕様)',  # SR
        'グライガーδ-デルタ種',  # EX era, Delta Species
        'シェイミLV.X',  # Diamond/Pearl era
        'ミュウツーGX(RR仕様)',  # Sun/Moon era
    ]

    print("PARSER TEST:")
    print("="*80)

    for card in test_cards:
        result = parser.parse_card_name(card)
        tier = parser.get_era_rarity_tier(result['parsed_card_era'], result['parsed_rarity'])
        print(f"\nCard: {card}")
        print(f"  Era: {result['parsed_card_era']}")
        print(f"  Rarity: {result['parsed_rarity']}")
        print(f"  Tier in era: {tier} (higher = rarer)")
        print(f"  Type: {result['parsed_card_type']}")
        print(f"  Pokemon: {result['parsed_pokemon_name']}")
        print(f"  Category: {result['parsed_card_category']}")
