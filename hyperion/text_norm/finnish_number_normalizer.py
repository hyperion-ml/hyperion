"""Finnish cardinal integers based on documented Finnish number forms.

References:
https://users.jyu.fi/~pamakine/kieli/suomi/numeraalit/numeroten.html
https://uusikielemme.fi/finnish-vocabulary/vocabulary-lists/the-numbers-in-finnish-numerot
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_FI.py
https://www.livelingua.com/fsi/Fsi-ConversationalFinnish-Textbook.pdf
https://kielikello.fi/luvut-ja-tekstin-hahmotettavuus/
https://literature.hpcalc.org/official/hp10biiplus-ug-fi.pdf
https://jkorpela.fi/SI/all.html
https://kielitoimistonohjepankki.fi/ohje/plusmerkki-ja-miinusmerkki/
https://www.riksbank.se/globalassets/media/riksbanken/lagar-regler--policy/the-sveriges-riksbank-act-2022_1568.pdf
https://kotus.fi/kolumni/euro-ja-ayri/
https://treaties.un.org/doc/Publication/UNTS/Volume%20833/v833.pdf

Parses nominative cardinals up to 1,000,000,000,000, comma decimals,
percentages, signed values, explicitly identified EUR amounts with up to two
fractional digits, explicitly identified SEK amounts with up to two fractional
digits, and scientific notation. The cited
Finnish grammar examples independently illustrate cardinal forms through one
million.
Case-inflected numbers and ambiguous numeric forms remain unchanged.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class FinnishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Finnish nominative cardinal integers.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 1_000_000_000_000
    _SEK_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>SEK)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>SEK))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SCALED_EURO_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<coefficient>\p{Nd}{1,3}(?:,\p{Nd}{1,18})?)\s+"
        r"(?P<scale>miljoona(?:a)?|miljardi(?:a)?)\s+"
        r"(?P<currency>euroa?|EUR|€)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _units = (
        "nolla",
        "yksi",
        "kaksi",
        "kolme",
        "neljä",
        "viisi",
        "kuusi",
        "seitsemän",
        "kahdeksan",
        "yhdeksän",
    )
    _scales = (
        (1_000_000_000_000, "biljoona", "biljoonaa"),
        (1_000_000_000, "miljardi", "miljardia"),
        (1_000_000, "miljoona", "miljoonaa"),
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*[+\-−]?\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN

    def __call__(self, text: str) -> str:
        """Convert supported Finnish numeric expressions in text.

        Args:
            text: Text containing Finnish numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Finnish.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"EUR|€|euro", scale_pattern=r"miljoonaa?|miljardia?"
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._ARITHMETIC_PATTERN.pattern}|"
                rf"{self._SCALED_EURO_CANDIDATE.pattern})",
                flags=self._ARITHMETIC_PATTERN.flags
                | self._SCALED_EURO_CANDIDATE.flags,
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._SCALED_EURO_CANDIDATE.sub(self._replace_scaled_euro_amount, text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_sek_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="pilkku",
            negative_word="miinus",
            percent_words=" prosenttia",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
            positive_word="plus",
        )
        return self.restore_protected_numbers(text, protected)

    @staticmethod
    def _is_supported_numeric_expression(token: str) -> bool:
        """Return whether a complete token has validated Finnish syntax."""
        scaled_euro = (
            FinnishDigitsToWordsNumberNormalizer._SCALED_EURO_CANDIDATE.fullmatch(token)
        )
        if scaled_euro is not None:
            return FinnishDigitsToWordsNumberNormalizer._is_supported_scaled_euro(token)
        scientific = FinnishDigitsToWordsNumberNormalizer._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        scientific_percent = (
            FinnishDigitsToWordsNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN.fullmatch(
                token
            )
        )
        if scientific_percent is not None:
            components = FinnishDigitsToWordsNumberNormalizer._scientific_components(
                scientific_percent.group("number")
            )
            if components is None:
                return False
            _, integer_digits, _, _, _ = components
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        return (
            BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=FinnishDigitsToWordsNumberNormalizer.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                allow_positive_sign=True,
            )
            or FinnishDigitsToWordsNumberNormalizer._is_supported_sek_amount(token)
            or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=FinnishDigitsToWordsNumberNormalizer.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
                allow_positive_sign=True,
            )
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific percentages without evaluating their exponent."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_numeric_expression,
            self._render_scientific_token,
            " prosenttia",
        )

    @staticmethod
    def _is_supported_scaled_euro(token: str) -> bool:
        """Check complete Finnish euro amounts with million/billion scales."""
        match = FinnishDigitsToWordsNumberNormalizer._SCALED_EURO_CANDIDATE.fullmatch(
            token
        )
        if match is None:
            return False
        coefficient = match.group("coefficient")
        integer, comma, fraction = coefficient.partition(",")
        integer_value = int("".join(str(int(char)) for char in integer))
        scale = match.group("scale").lower()
        singular = integer_value == 1 and not comma
        expected_scale = "miljoona" if scale.startswith("miljoona") else "miljardi"
        if not singular:
            expected_scale += "a"
        return (
            not (len(integer) > 1 and integer.startswith("0"))
            and integer_value <= 999
            and (not comma or bool(fraction))
            and scale == expected_scale
        )

    def _replace_scaled_euro_amount(self, match: regex.Match[str]) -> str:
        """Render Finnish euro amounts stated in millions or billions."""
        if not self._is_supported_scaled_euro(match.group()):
            return match.group()
        coefficient = match.group("coefficient")
        integer, comma, fraction = coefficient.partition(",")
        integer = "".join(str(int(char)) for char in integer)
        words = self._spell(int(integer))
        if comma:
            digits = " ".join(
                self._units[int(char)]
                for char in "".join(str(int(char)) for char in fraction)
            )
            words += " pilkku " + digits
        scale = match.group("scale").lower()
        scale_word = "miljoona" if scale.startswith("miljoona") else "miljardi"
        if comma or int(integer) != 1:
            scale_word += "a"
        words += f" {scale_word} euroa"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"miinus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    @classmethod
    def _parse_sek_amount(
        cls, match: regex.Match[str]
    ) -> tuple[int, str | None, str] | None:
        """Parse Swedish-krona amounts and comma decimals marked with SEK."""
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after:
            return None
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = BaseNumberNormalizer._parse_euro_amount(
            amount,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        if parsed is None:
            return None
        return parsed[0], parsed[1], sign_before or sign_after

    @classmethod
    def _is_supported_sek_amount(cls, token: str) -> bool:
        """Check complete explicit SEK amounts with up to two minor digits."""
        match = cls._SEK_AMOUNT_PATTERN.fullmatch(token)
        return match is not None and cls._parse_sek_amount(match) is not None

    def _replace_sek_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_sek_amount(match)
            if parsed is None:
                return match.group()
            value, fraction, sign = parsed
            if value == 1:
                amount_words = "yksi Ruotsin kruunu"
            else:
                amount_words = f"{self._spell(value)} Ruotsin kruunua"
            if fraction is not None:
                minor_value = int(fraction.ljust(2, "0"))
                if minor_value:
                    minor_words = (
                        "yksi äyri"
                        if minor_value == 1
                        else f"{self._spell(minor_value)} äyriä"
                    )
                    amount_words = (
                        f"{amount_words} {minor_words}" if value else minor_words
                    )
            if sign in {"-", "−"}:
                return f"miinus {amount_words}"
            if sign == "+":
                return f"plus {amount_words}"
            return amount_words

        return self._SEK_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Finnish scientific notation using comma decimals."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Finnish scientific notation without evaluating its power."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render one Finnish scientific token without its percent suffix."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return token
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " pilkku " + " ".join(
                self._units[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "miinus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "miinus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} kertaa kymmenen potenssiin {exponent}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicit euro amount with Finnish partitive currency nouns."""
        euro_word = "euro" if value == 1 else "euroa"
        words = f"{self._spell(value)} {euro_word}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cent_word = "sentti" if cents == 1 else "senttiä"
                cents_words = f"{self._spell(cents)} {cent_word}"
                words = f"{words} {cents_words}" if value else cents_words
        return f"miinus {words}" if negative else words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Allow validated Finnish numeric expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=(
                FinnishDigitsToWordsNumberNormalizer._is_supported_numeric_expression
            ),
            additional_pattern=regex.compile(
                rf"(?:{FinnishDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.pattern}"
                rf"|{FinnishDigitsToWordsNumberNormalizer._SCALED_EURO_CANDIDATE.pattern})",
                flags=FinnishDigitsToWordsNumberNormalizer._ARITHMETIC_PATTERN.flags
                | FinnishDigitsToWordsNumberNormalizer._SCALED_EURO_CANDIDATE.flags,
            ),
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "kymmenen"
        if value < 20:
            return self._units[value - 10] + "toista"
        tens, units = divmod(value, 10)
        prefix = self._units[tens] + "kymmentä"
        return prefix if not units else prefix + self._units[units]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "sata" if hundreds == 1 else self._units[hundreds] + "sataa"
        return prefix if not remainder else prefix + self._under_hundred(remainder)

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "tuhat"
                if thousands == 1
                else self._under_thousand(thousands) + "tuhatta"
            )
            return prefix if not remainder else prefix + self._under_thousand(remainder)
        for scale, singular, plural in self._scales:
            if value < scale:
                continue
            count, remainder = divmod(value, scale)
            prefix = singular if count == 1 else f"{self._spell(count)} {plural}"
            if count == 1 and scale == 1_000_000:
                prefix = "miljoona"
            if count == 1 and scale == 1_000_000_000:
                prefix = "miljardi"
            if count == 1 and scale == 1_000_000_000_000:
                prefix = "biljoona"
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        return str(value)


class FinnishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Finnish nominative cardinal compounds and scale groups.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = FinnishDigitsToWordsNumberNormalizer
    max_value = FinnishDigitsToWordsNumberNormalizer.max_value

    _units = {
        "nolla": 0,
        "yksi": 1,
        "kaksi": 2,
        "kolme": 3,
        "neljä": 4,
        "viisi": 5,
        "kuusi": 6,
        "seitsemän": 7,
        "kahdeksan": 8,
        "yhdeksän": 9,
    }
    _unit_values = {value: word for word, value in _units.items()}
    _scales = {
        "miljoona": (1_000_000, True),
        "miljoonaa": (1_000_000, False),
        "miljardi": (1_000_000_000, True),
        "miljardia": (1_000_000_000, False),
        "biljoona": (1_000_000_000_000, True),
        "biljoonaa": (1_000_000_000_000, False),
    }
    _number_words = (
        set(_units)
        | set(_scales)
        | {
            "kymmenen",
            "toista",
            "kymmentä",
            "sata",
            "sataa",
            "tuhat",
            "tuhatta",
        }
    )
    _unsupported_context = {
        "miinus",
        "plus",
        "pilkku",
        "pilkun",
        "prosentti",
        "prosenttia",
        "euro",
        "euroa",
        "euron",
        "dollari",
        "dollaria",
        "dollarin",
        "punti",
        "puntaa",
        "sentti",
        "senttiä",
        "kello",
        "tunti",
        "tuntia",
        "minuutti",
        "minuuttia",
        "sekunti",
        "sekuntia",
        "vuosi",
        "vuonna",
        "vuoden",
        "vuotta",
        "päivä",
        "päivänä",
        "kuukausi",
        "kuukauden",
        "tammikuu",
        "tammikuuta",
        "helmikuu",
        "helmikuuta",
        "maaliskuu",
        "maaliskuuta",
        "huhtikuu",
        "huhtikuuta",
        "toukokuu",
        "toukokuuta",
        "kesäkuu",
        "kesäkuuta",
        "heinäkuu",
        "heinäkuuta",
        "elokuu",
        "elokuuta",
        "syyskuu",
        "syyskuuta",
        "lokakuu",
        "lokakuuta",
        "marraskuu",
        "marraskuuta",
        "joulukuu",
        "joulukuuta",
        "puoli",
        "puolitoista",
        "ensimmäinen",
        "ensimmäistä",
        "toinen",
        "toista",
        "kolmas",
        "kolmatta",
        "neljäs",
        "neljättä",
        "viides",
        "viidettä",
        "kuudes",
        "kuudetta",
        "seitsemäs",
        "seitsemättä",
        "kahdeksas",
        "kahdeksatta",
        "yhdeksäs",
        "yhdeksättä",
        "kymmenes",
        "kymmenettä",
        "yhdestoista",
        "kahdestoista",
    }

    @classmethod
    def _parse_under_hundred(cls, text: str) -> int | None:
        """Parse Finnish units, teens, tens, and unit-before-tens compounds."""
        if text in cls._units:
            return cls._units[text]
        if text == "kymmenen":
            return 10
        for unit, value in cls._units.items():
            if value == 0:
                continue
            if text == f"{unit}toista":
                return 10 + value
        for tens in range(2, 10):
            tens_prefix = f"{cls._unit_values[tens]}kymmentä"
            if text == tens_prefix:
                return tens * 10
            if text.startswith(tens_prefix):
                remainder = cls._units.get(text[len(tens_prefix) :])
                if remainder is not None and remainder > 0:
                    return tens * 10 + remainder
        return None

    @classmethod
    def _parse_under_thousand(cls, text: str) -> int | None:
        """Parse fused Finnish hundreds and the remaining under-hundred form."""
        for hundreds in range(9, 0, -1):
            prefix = "sata" if hundreds == 1 else f"{cls._unit_values[hundreds]}sataa"
            if text == prefix:
                return hundreds * 100
            if text.startswith(prefix):
                remainder = cls._parse_under_hundred(text[len(prefix) :])
                if remainder is not None and remainder > 0:
                    return hundreds * 100 + remainder
        return cls._parse_under_hundred(text)

    @classmethod
    def _parse_below_million(cls, text: str) -> int | None:
        """Parse Finnish fused thousand groups and optional lower remainder."""
        if text.startswith("tuhat"):
            remainder = cls._parse_under_thousand(text[len("tuhat") :])
            if not text[len("tuhat") :]:
                return 1_000
            return None if remainder is None else 1_000 + remainder

        marker = text.find("tuhatta")
        if marker >= 0:
            coefficient = cls._parse_under_thousand(text[:marker])
            remainder_text = text[marker + len("tuhatta") :]
            remainder = (
                cls._parse_under_thousand(remainder_text) if remainder_text else 0
            )
            if coefficient is None or coefficient < 2 or remainder is None:
                return None
            return coefficient * 1_000 + remainder
        return cls._parse_under_thousand(text)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Finnish cardinal."""
        return (
            word in cls._number_words
            or cls._parse_under_hundred(word) is not None
            or cls._parse_below_million(word) is not None
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Finnish cardinal with descending million scales."""
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] in cls._scales:
                scale_word = words[index]
                scale, singular = cls._scales[scale_word]
                group, end = 1, index + 1
            elif index + 1 < len(words) and words[index + 1] in cls._scales:
                parsed_group = cls._parse_below_million(words[index])
                if parsed_group is None:
                    break
                scale_word = words[index + 1]
                scale, singular = cls._scales[scale_word]
                group, end = parsed_group, index + 2
            else:
                remainder = cls._parse_below_million(words[index])
                if remainder is None:
                    break
                if saw_scale:
                    if remainder == 0 or remainder >= previous_scale:
                        return None
                    total += remainder
                    index += 1
                elif index == start:
                    return remainder, index + 1
                else:
                    return None
                break

            if group <= 0 or scale >= previous_scale or (group == 1) != singular:
                return None
            total += group * scale
            previous_scale = scale
            saw_scale = True
            index = end
            if index < len(words) and cls._is_number_word(words[index]):
                continue
            break

        if index == start or total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Preserve Finnish cardinal-like forms in unsupported contexts."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        context = []
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous is not None:
            context.append(previous)
        if following is not None:
            context.append(following)
        return not any(word in cls._unsupported_context for word in context)
