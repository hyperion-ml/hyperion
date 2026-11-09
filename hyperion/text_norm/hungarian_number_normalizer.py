"""Hungarian cardinal integers and compound spelling.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_HU.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_hu.py
https://www.helyesiras.mta.hu/helyesiras/default/akh12 (rule 291/a)

Supports ungrouped nonnegative cardinal integers through 99,999,999,999,999,999,999.
Scientific notation follows the Hungarian ``normálalak`` reading ``szor tíz a
<signed ordinal> hatványon``. Educational examples include ``hat egész hét
tizedszer tíz a hetediken`` and negative exponents (``tíz a mínusz
hetediken``):
https://zanza.tv/matematika/szamtan-algebra/szamok-normalalakja
https://hu.khanacademy.org/math/az-algebra-alapjai/x17cf222d75f5bcf0%3Amuveletek-hatvanyokkal/x17cf222d75f5bcf0%3Anegativ-egesz-kitevoju-hatvanyok/v/negative-exponent-intuition
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class HungarianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Hungarian cardinal integers and selected numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 99_999_999_999_999_999_999
    _ones = ("", "egy", "kettő", "három", "négy", "öt", "hat", "hét", "nyolc", "kilenc")
    _teens = (
        "tíz",
        "tizenegy",
        "tizenkettő",
        "tizenhárom",
        "tizennégy",
        "tizenöt",
        "tizenhat",
        "tizenhét",
        "tizennyolc",
        "tizenkilenc",
    )
    _twenties = (
        "húsz",
        "huszonegy",
        "huszonkettő",
        "huszonhárom",
        "huszonnégy",
        "huszonöt",
        "huszonhat",
        "huszonhét",
        "huszonnyolc",
        "huszonkilenc",
    )
    _tens = (
        "",
        "",
        "húsz",
        "harminc",
        "negyven",
        "ötven",
        "hatvan",
        "hetven",
        "nyolcvan",
        "kilencven",
    )
    _scales = (
        (10**18, "trillió"),
        (10**15, "billiárd"),
        (10**12, "billió"),
        (10**9, "milliárd"),
        (10**6, "millió"),
    )

    _grouped_integer = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
    _numeric_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−\p{{Sc}}])"
        rf"(?P<sign>[+\-−]?)(?P<integer>{_grouped_integer})"
        r"(?:,(?P<fraction>\d{1,2}))?(?P<percent>[%％])?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−\p{Sc}]|[.,]\d)"
    )
    _currency_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:HUF|Ft))\s*"
        rf"(?P<prefix_number>{_grouped_integer}(?:,\d{{1,2}})?)|"
        rf"(?P<suffix_number>{_grouped_integer}(?:,\d{{1,2}})?)\s*"
        r"(?P<suffix>(?i:HUF|Ft)|forint(?:s)?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _regional_currency_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:EUR|RON|RSD|UAH|CZK|PLN|MDL)|€|₴|Kč|zł)\s*"
        rf"(?P<prefix_number>{_grouped_integer}(?:,\d{{1,2}})?)|"
        rf"(?P<suffix_number>{_grouped_integer}(?:,\d{{1,2}})?)\s*"
        r"(?P<suffix>(?i:EUR|RON|RSD|UAH|CZK|PLN|MDL)|€|₴|Kč|zł))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _regional_currency_names = {
        "EUR": "euró",
        "€": "euró",
        "RON": "román lej",
        "RSD": "szerb dinár",
        "UAH": "ukrán hryvna",
        "₴": "ukrán hryvna",
        "CZK": "cseh korona",
        "Kč": "cseh korona",
        "PLN": "lengyel zloty",
        "zł": "lengyel zloty",
        "MDL": "moldovai lej",
    }
    _ordinal_under_twenty = (
        "nulladik",
        "első",
        "második",
        "harmadik",
        "negyedik",
        "ötödik",
        "hatodik",
        "hetedik",
        "nyolcadik",
        "kilencedik",
        "tizedik",
        "tizenegyedik",
        "tizenkettedik",
        "tizenharmadik",
        "tizennegyedik",
        "tizenötödik",
        "tizenhatodik",
        "tizenhetedik",
        "tizennyolcadik",
        "tizenkilencedik",
    )
    _ordinal_tens = {
        20: "huszadik",
        30: "harmincadik",
        40: "negyvenedik",
        50: "ötvenedik",
        60: "hatvanadik",
        70: "hetvenedik",
        80: "nyolcvanadik",
        90: "kilencvenedik",
    }
    _ordinal_unit_suffix = {
        1: "egyedik",
        2: "kettedik",
        3: "harmadik",
        4: "negyedik",
        5: "ötödik",
        6: "hatodik",
        7: "hetedik",
        8: "nyolcadik",
        9: "kilencedik",
    }
    _times_unit = {
        1: "egyszer",
        2: "kétszer",
        3: "háromszor",
        4: "négyszer",
        5: "ötször",
        6: "hatszor",
        7: "hétszer",
        8: "nyolcszor",
        9: "kilencszer",
    }

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in Hungarian.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._regional_currency_pattern.sub(
            self._replace_regional_currency, text
        )
        text = self._currency_pattern.sub(self._replace_currency, text)
        text = self._numeric_pattern.sub(self._replace_numeric, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        if cls._scientific_components(token) is not None:
            return True
        regional_currency = cls._regional_currency_pattern.fullmatch(token)
        if regional_currency is not None:
            marker = regional_currency.group("prefix") or regional_currency.group(
                "suffix"
            )
            amount = regional_currency.group(
                "prefix_number"
            ) or regional_currency.group("suffix_number")
            fraction = amount.partition(",")[2]
            if marker.upper() not in {"EUR", "€"} and fraction:
                return False
            integer = amount.partition(",")[0]
            return (
                cls._parse_literal((regional_currency.group("sign") or "") + integer)
                is not None
            )
        currency = cls._currency_pattern.fullmatch(token)
        if currency is not None:
            number = currency.group("prefix_number") or currency.group("suffix_number")
            return cls._parse_literal(number) is not None
        return (
            cls._numeric_pattern.fullmatch(token) is not None
            and cls._parse_literal(token) is not None
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric forms while allowing validated Hungarian forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=cls._is_supported_expression
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse normalized Hungarian scientific literals with exponents 0–99."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is None:
            return None
        sign, integer, fraction, exponent_sign, exponent = parts
        if (
            len(integer) != 1
            or integer == "0"
            or len(fraction) > 3
            or len(exponent) > 1
            and exponent.startswith("0")
            or int(exponent) > 99
        ):
            return None
        return sign, integer, fraction, exponent_sign, exponent

    @classmethod
    def _ordinal_adessive(cls, value: int) -> str | None:
        """Render a sourced Hungarian ordinal exponent in the adessive case."""
        if not 0 <= value <= 99:
            return None
        if value < 20:
            ordinal = cls._ordinal_under_twenty[value]
        elif value in cls._ordinal_tens:
            ordinal = cls._ordinal_tens[value]
        else:
            tens, unit = divmod(value, 10)
            if tens == 2:
                cardinal_tens = cls._twenties[unit]
                unit_cardinal = cls._ones[unit] if unit != 2 else "kettő"
                prefix = cardinal_tens[: -len(unit_cardinal)]
            else:
                prefix = cls._tens[tens]
            ordinal = prefix + cls._ordinal_unit_suffix[unit]

        if ordinal.endswith("első"):
            return ordinal + "n"
        last_vowel = next(
            (char for char in reversed(ordinal) if char in "aáeéiíoóöőuúüű"), "e"
        )
        case = (
            "ön" if last_vowel in "öőüű" else "on" if last_vowel in "aáoóuú" else "en"
        )
        return ordinal + case

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Hungarian scientific notation without evaluating its power."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        value = int(integer)
        mantissa = self._spell(value)
        if fraction:
            denominator = {1: "tized", 2: "század", 3: "ezred"}[len(fraction)]
            fraction_value = int(fraction)
            mantissa += f" egész {self._spell(fraction_value)} {denominator}"
            last_vowel = next(
                char for char in reversed(denominator) if char in "aáeéiíoóöőuúüű"
            )
            multiplier_suffix = (
                "ször"
                if last_vowel in "öőüű"
                else "szor" if last_vowel in "aáoóuú" else "szer"
            )
            mantissa += multiplier_suffix
        else:
            mantissa = self._times_unit[value]

        if sign in {"-", "−"}:
            mantissa = "mínusz " + mantissa
        elif sign == "+":
            mantissa = "plusz " + mantissa

        ordinal = self._ordinal_adessive(int(exponent))
        if ordinal is None:
            return match.group()
        exponent_words = (
            "mínusz "
            if exponent_sign in {"-", "−"}
            else "plusz " if exponent_sign == "+" else ""
        ) + ordinal
        article = "az" if exponent_words.startswith(("első", "ötödik")) else "a"
        return f"{mantissa} tíz {article} {exponent_words}"

    @classmethod
    def _parse_literal(cls, text: str) -> tuple[int, str | None, str, str] | None:
        match = cls._numeric_pattern.fullmatch(text)
        if match is None:
            # Currency tokens pass only their numeric substring here.
            match = regex.fullmatch(
                rf"(?P<sign>[+\-−]?)(?P<integer>{cls._grouped_integer})"
                r"(?:,(?P<fraction>\d{1,2}))?",
                text,
            )
        if match is None:
            return None
        integer_text = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        try:
            integer_text = "".join(
                str(unicodedata.decimal(char)) for char in integer_text
            )
            value = int(integer_text)
        except (ValueError, TypeError):
            return None
        if value > cls.max_value or (
            len(integer_text) > 1 and integer_text.startswith("0")
        ):
            return None
        return (
            value,
            match.group("fraction"),
            match.group("sign"),
            match.groupdict().get("percent") or "",
        )

    def _render_value(
        self, integer: int, fraction: str | None, sign: str, percent: str = ""
    ) -> str:
        words = self._spell(integer)
        if fraction is not None:
            fraction_value = int(
                "".join(str(unicodedata.decimal(char)) for char in fraction)
            )
            denominator = "tized" if len(fraction) == 1 else "század"
            words += f" egész {self._spell(fraction_value)} {denominator}"
        if percent:
            words += " százalék"
        if sign in {"-", "−"}:
            words = "mínusz " + words
        elif sign == "+":
            words = "plusz " + words
        return words

    def _replace_numeric(self, match: regex.Match[str]) -> str:
        parsed = self._parse_literal(match.group())
        if parsed is None:
            return match.group()
        return self._render_value(*parsed)

    def _replace_currency(self, match: regex.Match[str]) -> str:
        number = match.group("prefix_number") or match.group("suffix_number")
        parsed = self._parse_literal((match.group("sign") or "") + number)
        if parsed is None:
            return match.group()
        integer, fraction, sign, percent = parsed
        words = self._render_value(integer, fraction, sign, percent)
        if integer == 2 and fraction is None and sign not in {"-", "−", "+"}:
            words = "két"
        return words + " forint"

    def _replace_regional_currency(self, match: regex.Match[str]) -> str:
        """Render explicit EUR, RON, RSD, or UAH amounts in Hungarian."""
        marker = match.group("prefix") or match.group("suffix")
        amount = match.group("prefix_number") or match.group("suffix_number")
        integer_text, separator, fraction = amount.partition(",")
        parsed = self._parse_literal((match.group("sign") or "") + integer_text)
        if parsed is None:
            return match.group()
        value, _, sign, _ = parsed
        number = "két" if value == 2 else self._spell(value)
        currency_name = self._regional_currency_names[
            marker.upper() if marker.isascii() else marker
        ]
        words = f"{number} {currency_name}"
        if marker.upper() in {"EUR", "€"} and separator:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                # Hungarian uses invariant currency nouns after numerals.
                words += f" {self._spell(cents)} cent"
        if sign in {"-", "−"}:
            words = "mínusz " + words
        elif sign == "+":
            words = "plusz " + words
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, two_as_ket: bool = False) -> str:
        if value == 0:
            return ""
        if value == 2 and two_as_ket:
            return "két"
        hundreds, remainder = divmod(value, 100)
        words = ""
        if hundreds:
            if hundreds == 1:
                words = "száz"
            else:
                prefix = "két" if hundreds == 2 else self._ones[hundreds]
                words = prefix + "száz"
        if remainder < 20:
            suffix = (
                self._ones[remainder] if remainder < 10 else self._teens[remainder - 10]
            )
        elif remainder < 30:
            suffix = self._twenties[remainder - 20]
        else:
            tens, ones = divmod(remainder, 10)
            suffix = self._tens[tens] + self._ones[ones]
        return words + suffix

    def _under_million(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        thousands, remainder = divmod(value, 1000)
        prefix = (
            "ezer"
            if thousands == 1
            else self._under_thousand(thousands, two_as_ket=True) + "ezer"
        )
        suffix = self._under_thousand(remainder, two_as_ket=True)
        if not suffix:
            return prefix
        return prefix + ("" if value <= 2000 else "-") + suffix

    def _spell(self, value: int) -> str:
        if value == 0:
            return "nulla"
        parts = []
        for divisor, scale in self._scales:
            group, value = divmod(value, divisor)
            if group:
                parts.append(self._under_thousand(group, two_as_ket=True) + scale)
        if value:
            parts.append(self._under_million(value))
        return "-".join(parts)


class HungarianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Hungarian cardinal compounds with an explicit grammar.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
        max_value: Largest cardinal integer accepted by the explicit parser.
    """

    digits_to_words_normalizer_class = HungarianDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["nulla"])
    max_value = HungarianDigitsToWordsNumberNormalizer.max_value
    _unsupported_number_context_stems = frozenset(
        {
            # Signs and arithmetic operators.
            "mínusz",
            "plusz",
            "negatív",
            "pozitív",
            "szor",
            "osztva",
            # Decimals and fractions.
            "egész",
            "tized",
            "század",
            "ezred",
            "fél",
            "negyed",
            "háromnegyed",
            "harmad",
            # Percent, money, and measurement phrases.
            "százalék",
            "forint",
            "ft",
            "huf",
            "euró",
            "dollár",
            "font",
            "cent",
            "fillér",
            # Common spoken clock readings and calendar month names.
            "óra",
            "perc",
            "másodperc",
            "január",
            "február",
            "március",
            "április",
            "május",
            "június",
            "július",
            "augusztus",
            "szeptember",
            "október",
            "november",
            "december",
        }
    )

    _small = {
        "nulla": 0,
        "egy": 1,
        "kettő": 2,
        "három": 3,
        "négy": 4,
        "öt": 5,
        "hat": 6,
        "hét": 7,
        "nyolc": 8,
        "kilenc": 9,
        "tíz": 10,
        "tizenegy": 11,
        "tizenkettő": 12,
        "tizenhárom": 13,
        "tizennégy": 14,
        "tizenöt": 15,
        "tizenhat": 16,
        "tizenhét": 17,
        "tizennyolc": 18,
        "tizenkilenc": 19,
        "húsz": 20,
        "huszonegy": 21,
        "huszonkettő": 22,
        "huszonhárom": 23,
        "huszonnégy": 24,
        "huszonöt": 25,
        "huszonhat": 26,
        "huszonhét": 27,
        "huszonnyolc": 28,
        "huszonkilenc": 29,
        "két": 2,
    }
    _tens = {
        "harminc": 30,
        "negyven": 40,
        "ötven": 50,
        "hatvan": 60,
        "hetven": 70,
        "nyolcvan": 80,
        "kilencven": 90,
    }
    _hundreds = {
        "száz": 100,
        "kétszáz": 200,
        "háromszáz": 300,
        "négyszáz": 400,
        "ötszáz": 500,
        "hatszáz": 600,
        "hétszáz": 700,
        "nyolcszáz": 800,
        "kilencszáz": 900,
    }
    _scale_values = {
        "trillió": 10**18,
        "billiárd": 10**15,
        "billió": 10**12,
        "milliárd": 10**9,
        "millió": 10**6,
        "ezer": 1000,
    }

    @classmethod
    def _under_thousand(cls, word: str) -> int | None:
        """Parse a compositional Hungarian numeral below one thousand.

        Args:
            word: NFC-normalized compact numeral word.

        Returns:
            Its integer value, or ``None`` when the spelling is not supported.
        """
        if word in cls._small:
            return cls._small[word]
        for prefix, value in sorted(
            cls._hundreds.items(), key=lambda item: -len(item[0])
        ):
            if word.startswith(prefix):
                suffix = word[len(prefix) :]
                remainder = cls._under_thousand(suffix) if suffix else 0
                return (
                    value + remainder
                    if remainder is not None
                    and remainder < 100
                    and (not suffix or remainder > 0)
                    else None
                )
        for prefix, value in sorted(cls._tens.items(), key=lambda item: -len(item[0])):
            if word.startswith(prefix):
                suffix = word[len(prefix) :]
                unit = cls._small.get(suffix, 0) if suffix else 0
                return value + unit if not suffix or unit in range(1, 10) else None
        return None

    @classmethod
    def _parse_group(cls, word: str) -> tuple[int, int] | None:
        """Parse one compact numeral group as ``(value, multiplier)``.

        Args:
            word: One written word between whitespace or hyphen boundaries.

        Returns:
            The group's value and scale, or ``None`` for an invalid group.
        """
        if word.startswith("ezer"):
            # ``ezerkilencszáz...`` is the standard compact form through
            # 2,000; parse the remainder as a sub-thousand compound.
            remainder = cls._under_thousand(word[4:]) if word[4:] else 0
            return (
                (1000 + remainder, 1000)
                if remainder is not None and (not word[4:] or remainder > 0)
                else None
            )
        for scale_word, scale in sorted(
            cls._scale_values.items(), key=lambda item: -len(item[0])
        ):
            if not word.endswith(scale_word):
                continue
            prefix = word[: -len(scale_word)]
            coefficient = cls._under_thousand(prefix) if prefix else None
            if coefficient is not None and 1 <= coefficient <= 999:
                return coefficient * scale, scale
        value = cls._under_thousand(word)
        return (value, 1) if value is not None else None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return cls._parse_group(word) is not None

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (gap.isspace() or gap in {"-", "‐", "‑"})

    @classmethod
    def _is_valid_number_span(cls, text, matches, start, end) -> bool:
        return all(
            (gap := text[matches[i - 1].end() : matches[i].start()]).isspace()
            or gap in {"-", "‐", "‑"}
            for i in range(start + 1, end)
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve unsupported signed, decimal, and quantity expressions."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        preceding = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        return not any(
            word is not None
            and any(
                word.startswith(stem) for stem in cls._unsupported_number_context_stems
            )
            for word in (preceding, following)
        )

    @classmethod
    def _parse_number_words(cls, words: list[str], start: int):
        """Parse one consecutive sequence of Hungarian number-word groups.

        Args:
            words: Normalized words in the current punctuation-bounded span.
            start: Index of the first candidate number word.

        Returns:
            The value and exclusive end index, or ``None`` if composition is
            invalid or ambiguous.
        """
        groups = []
        index = start
        while index < len(words):
            group = cls._parse_group(words[index])
            if group is None:
                break
            groups.append(group)
            index += 1
        if not groups:
            return None
        # ``egy`` is also the indefinite article. A bare occurrence, including
        # one before a nonnumeric word, is not enough context to normalize it.
        if len(groups) == 1 and groups[0] == (1, 1):
            return None

        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        saw_remainder = False
        for value, scale in groups:
            if scale == 1:
                if saw_remainder:
                    return None
                if len(groups) > 1 and not saw_scale:
                    return None
                if value >= 1000:
                    return None
                total += value
                saw_remainder = True
                continue
            if saw_remainder:
                return None
            if scale >= previous_scale or value >= scale * 1000:
                return None
            total += value
            previous_scale = scale
            saw_scale = True
        if total > cls.max_value:
            return None
        return total, index
