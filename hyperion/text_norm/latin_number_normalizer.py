"""Conservative Classical Latin numeral normalization.

Cardinal conventions follow Allen and Greenough §§133–135 and the Dickinson
College Commentaries cardinal table. Output is lowercase, unmacronized,
masculine nominative where applicable, and omits optional ``et``. Compositional
values above 999,999 remain unchanged; two larger reckoning constructions
explicitly attested in §138 are supported as exact exceptions.

References:
https://www.hhhh.org/perseant/libellus/aides/allgre/allgre.133.html
https://www.hhhh.org/perseant/libellus/aides/allgre/allgre.134.html
https://dcc.dickinson.edu/grammar/latin/cardinal-and-ordinal-numbers
https://www.omniglot.com/language/numbers/latin.htm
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

_LATIN_LARGE_CARDINAL_WORDS = {
    # A&G §138 states that numeral adverbs combine with mille for larger
    # values. Decies (10) × centena milia (100,000) gives one million.
    1_000_000: "decies centena milia",
    3_300_000: "ter triciens centena milia",
    2_700_000_000: "vicies septies milies centena milia",
}
_LATIN_LARGE_CARDINAL_ALIASES = {
    ("decies", "centena", "milia"): 1_000_000,
    ("ter", "et", "triciens", "centena", "milia"): 3_300_000,
    ("ter", "triciens", "centena", "milia"): 3_300_000,
    ("vicies", "ac", "septies", "milies", "centena", "milia"): 2_700_000_000,
    ("vicies", "septies", "milies", "centena", "milia"): 2_700_000_000,
}


class LatinDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Normalize confidently identified Latin numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
        max_ordinal_value: Largest supported ordinal integer.
        ordinal: Whether integer tokens are expanded as ordinals.
        roman_numerals: Whether unambiguous uppercase Roman numerals are read.
    """

    max_value = 999_999
    max_ordinal_value = 1000
    # Allen and Greenough §138 gives these two exact reckoning constructions.
    # They are explicit exceptions, not a general extension of the compositional
    # cardinal range.
    _large_cardinal_words = _LATIN_LARGE_CARDINAL_WORDS
    _large_cardinal_aliases = _LATIN_LARGE_CARDINAL_ALIASES
    _small = (
        "nihil",
        "unus",
        "duo",
        "tres",
        "quattuor",
        "quinque",
        "sex",
        "septem",
        "octo",
        "novem",
        "decem",
        "undecim",
        "duodecim",
        "tredecim",
        "quattuordecim",
        "quindecim",
        "sedecim",
        "septendecim",
        "duodeviginti",
        "undeviginti",
    )
    _tens = {
        20: "viginti",
        30: "triginta",
        40: "quadraginta",
        50: "quinquaginta",
        60: "sexaginta",
        70: "septuaginta",
        80: "octoginta",
        90: "nonaginta",
    }
    _hundreds = {
        100: "centum",
        200: "ducenti",
        300: "trecenti",
        400: "quadringenti",
        500: "quingenti",
        600: "sescenti",
        700: "septingenti",
        800: "octingenti",
        900: "nongenti",
    }
    _ordinals = {
        1: "primus",
        2: "secundus",
        3: "tertius",
        4: "quartus",
        5: "quintus",
        6: "sextus",
        7: "septimus",
        8: "octavus",
        9: "nonus",
        10: "decimus",
        11: "undecimus",
        12: "duodecimus",
        13: "tertius decimus",
        14: "quartus decimus",
        15: "quintus decimus",
        16: "sextus decimus",
        17: "septimus decimus",
        18: "duodevicesimus",
        19: "undevicesimus",
        20: "vicesimus",
        30: "tricesimus",
        40: "quadragesimus",
        50: "quinquagesimus",
        60: "sexagesimus",
        70: "septuagesimus",
        80: "octogesimus",
        90: "nonagesimus",
        100: "centesimus",
        200: "ducentesimus",
        300: "trecentesimus",
        400: "quadringentesimus",
        500: "quingentesimus",
        600: "sescentesimus",
        700: "septingentesimus",
        800: "octingentesimus",
        900: "nongentesimus",
        1000: "millesimus",
    }
    _roman_values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    _roman_re = re.compile(
        r"(?<![A-Za-z])(?=[MDCLXVI]{2})"
        r"(?:IIII|M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})"
        r"(?:IX|IV|V?I{0,3}))(?![A-Za-z])"
    )
    _word_re = re.compile(r"[A-Za-z]+")
    _word_values = {
        **{word: value for value, word in enumerate(_small)},
        **{word: value for value, word in _tens.items()},
        **{word: value for value, word in _hundreds.items()},
        "una": 1,
        "unum": 1,
        "unius": 1,
        "unam": 1,
        "uno": 1,
        "uni": 1,
        "unae": 1,
        "unorum": 1,
        "unarum": 1,
        "unis": 1,
        "duae": 2,
        "duos": 2,
        "duorum": 2,
        "duabus": 2,
        "duobus": 2,
        "duarum": 2,
        "tria": 3,
        "trium": 3,
        "tribus": 3,
        "ducentae": 200,
        "ducenta": 200,
        "ducentorum": 200,
        "ducentarum": 200,
        "ducentos": 200,
        "ducentas": 200,
        "ducentis": 200,
        "trecentorum": 300,
        "trecentarum": 300,
        "trecentos": 300,
        "trecentas": 300,
        "trecentis": 300,
        "quadringentorum": 400,
        "quadringentarum": 400,
        "quadringentos": 400,
        "quadringentas": 400,
        "quadringentis": 400,
        "quingentorum": 500,
        "quingentarum": 500,
        "quingentos": 500,
        "quingentas": 500,
        "quingentis": 500,
        "sescentorum": 600,
        "sescentarum": 600,
        "sescentos": 600,
        "sescentas": 600,
        "sescentis": 600,
        "septingentorum": 700,
        "septingentarum": 700,
        "septingentos": 700,
        "septingentas": 700,
        "septingentis": 700,
        "octingentorum": 800,
        "octingentarum": 800,
        "octingentos": 800,
        "octingentas": 800,
        "octingentis": 800,
        "nongentorum": 900,
        "nongentarum": 900,
        "nongentos": 900,
        "nongentas": 900,
        "nongentis": 900,
        "trecentae": 300,
        "trecenta": 300,
        "quadringentae": 400,
        "quadringenta": 400,
        "quingentae": 500,
        "quingenta": 500,
        "sescentae": 600,
        "sescenta": 600,
        "septingentae": 700,
        "septingenta": 700,
        "octingentae": 800,
        "octingenta": 800,
        "nongentae": 900,
        "nongenta": 900,
    }
    _scale_words = {"mille", "milia", "milium", "milibus"}
    _signed_integer_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}./:+\-−])"
        r"(?P<sign>[+\-−])(?P<number>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}/:+\-−]|\.\p{Nd})"
    )
    _percent_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}./:+\-−])"
        r"(?P<sign>[+\-−]?)(?P<number>\p{Nd}+)\s*[%％]"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％]|[.,:/+\-−]\p{Nd})"
    )
    _decimal_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,/:+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)\.(?P<fraction>\p{Nd}{1,3})"
        r"(?P<percent>[%％]?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％]|[.,:/+\-−]\p{Nd})"
    )
    _arithmetic_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"\s*[+\-−*/=]\s*\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(self, ordinal: bool = False, roman_numerals: bool = True) -> None:
        """Initialize the normalizer.

        Args:
            ordinal: Expand integer tokens as masculine nominative ordinals.
            roman_numerals: Also recognize uppercase Roman numeral tokens.
        """
        self.ordinal = ordinal
        self.roman_numerals = roman_numerals

    def __call__(self, text: str) -> str:
        """Expand supported integer tokens, leaving other numeric forms intact.

        Args:
            text: Text containing numeric expressions.

        Returns:
            Text with supported numbers written in Latin.
        """
        text, protected = self.protect_unsupported_numbers(text)
        if not self.ordinal:
            text = self._normalize_spelled_numbers(text)
        text = self._decimal_pattern.sub(self._replace_decimal, text)
        text = self._percent_pattern.sub(self._replace_percent, text)
        if not self.ordinal:
            text = self._signed_integer_pattern.sub(self._replace_signed_integer, text)
        text = self._unicode_sub(
            r"(?<![\w,/:+-])(?<!\d\.)\d+(?![\w,/:+-]|\.\d)",
            self._replace_digits,
            text,
        )
        if self.roman_numerals and not self.ordinal:
            text = self._roman_re.sub(self._replace_roman, text)
        return self.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(
        self,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ) -> tuple[str, list[str]]:
        """Preserve unsupported Latin number expressions while allowing signs and percentages."""
        if additional_pattern is None:
            additional_pattern = regex.compile(
                rf"(?:{self._signed_integer_pattern.pattern}|{self._percent_pattern.pattern}|"
                rf"{self._decimal_pattern.pattern}|"
                rf"{self._arithmetic_candidate_pattern.pattern})",
                flags=(
                    self._signed_integer_pattern.flags
                    | self._percent_pattern.flags
                    | self._decimal_pattern.flags
                    | self._arithmetic_candidate_pattern.flags
                ),
            )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_expression,
            additional_pattern=additional_pattern,
        )

    def _is_supported_expression(self, token: str) -> bool:
        """Return whether a complete signed integer or percentage is renderable."""
        decimal = self._decimal_pattern.fullmatch(token)
        if decimal is not None:
            integer = self._ascii_digits(decimal.group("integer"))
            fraction = self._ascii_digits(decimal.group("fraction"))
            if (
                (len(integer) > 1 and integer.startswith("0"))
                or (
                    len(fraction) == 3
                    and 1 <= len(integer) <= 3
                    and not integer.startswith("0")
                )
                or int(fraction) == 0
            ):
                return False
            return int(integer) <= self.max_value
        percent = self._percent_pattern.fullmatch(token)
        if percent is not None:
            digits = self._ascii_digits(percent.group("number"))
            return self._valid_integer_digits(digits) and int(digits) <= self.max_value
        signed = self._signed_integer_pattern.fullmatch(token)
        if signed is not None and not self.ordinal:
            digits = self._ascii_digits(signed.group("number"))
            return self._valid_integer_digits(digits)
        return False

    @staticmethod
    def _ascii_digits(digits: str) -> str:
        return "".join(str(unicodedata.decimal(char)) for char in digits)

    @classmethod
    def _valid_integer_digits(cls, digits: str) -> bool:
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return value <= cls.max_value or value in cls._large_cardinal_words

    def _replace_percent(self, match: regex.Match[str]) -> str:
        """Render integer percentages with the established Latin ``per centum`` phrase."""
        digits = self._ascii_digits(match.group("number"))
        if not self._valid_integer_digits(digits):
            return match.group()
        words = f"{self._spell(int(digits))} per centum"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    def _fraction_words(self, numerator: int, places: int) -> str:
        """Render a Latin decimal fraction using the sourced feminine ordinal denominator."""
        if places == 1:
            denominator, singular, plural = "decima", "decima", "decimae"
        elif places == 2:
            denominator, singular, plural = "centesima", "centesima", "centesimae"
        else:
            denominator, singular, plural = "millesima", "millesima", "millesimae"
        if numerator == 1:
            return f"{singular} pars"
        numerator_words = self._spell(numerator)
        if numerator_words.endswith(" unus"):
            numerator_words = numerator_words[: -len("unus")] + "una"
        elif numerator_words == "unus":
            numerator_words = "una"
        if numerator_words.endswith(" duo"):
            numerator_words = numerator_words[: -len("duo")] + "duae"
        elif numerator_words == "duo":
            numerator_words = "duae"
        return f"{numerator_words} {plural}"

    def _replace_decimal(self, match: regex.Match[str]) -> str:
        """Render supported period decimals as exact Classical Latin fractions."""
        integer_text = self._ascii_digits(match.group("integer"))
        fraction_text = self._ascii_digits(match.group("fraction"))
        if not self._is_supported_expression(match.group()):
            return match.group()
        integer = int(integer_text)
        fraction = int(fraction_text)
        if len(fraction_text) == 1 and fraction == 5:
            fraction_words = "dimidia pars"
        else:
            fraction_words = self._fraction_words(fraction, len(fraction_text))
        words = fraction_words
        if integer:
            words = f"{self._spell(integer)} et {fraction_words}"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        if match.group("percent"):
            words += " per centum"
        return words

    def _replace_signed_integer(self, match: regex.Match[str]) -> str:
        """Render an explicitly signed integer without parsing ranges or arithmetic."""
        prefix = match.string[: match.start()]
        suffix = match.string[match.end() :]
        if re.search(r"\d\s+$", prefix) or regex.match(r",\p{Nd}", suffix):
            return match.group()
        digits = self._ascii_digits(match.group("number"))
        if not self._valid_integer_digits(digits):
            return match.group()
        sign_word = "plus" if match.group("sign") == "+" else "minus"
        return f"{sign_word} {self._spell(int(digits))}"

    def _normalize_spelled_numbers(self, text: str) -> str:
        matches = list(self._word_re.finditer(text))
        replacements = []
        index = 0
        while index < len(matches):
            best = None
            for end in range(index + 1, min(index + 13, len(matches) + 1)):
                words = [m.group().lower() for m in matches[index:end]]
                gaps = [
                    text[matches[position - 1].end() : matches[position].start()]
                    for position in range(index + 1, end)
                ]
                if any(not re.fullmatch(r"\s+", gap) for gap in gaps):
                    break
                value = self._parse_word_number(words)
                if value is not None:
                    best = (end, value)
            if best is None:
                index += 1
                continue
            end, value = best
            replacements.append(
                (matches[index].start(), matches[end - 1].end(), self._spell(value))
            )
            index = end
        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        return text

    def _parse_word_number(self, words: list[str]) -> int | None:
        if not words or len(words) > 12:
            return None
        exact_value = self._large_cardinal_aliases.get(tuple(words))
        if exact_value is not None:
            return exact_value
        if (
            any(word == "et" for word in words[::2])
            or words[0] == "et"
            or words[-1] == "et"
        ):
            return None
        terms = [word for word in words if word != "et"]
        if not terms:
            return None
        if any(
            word not in self._word_values and word not in self._scale_words
            for word in terms
        ):
            return None
        if len(terms) == 1 and terms[0] not in self._scale_words:
            return None

        total = 0
        group = 0
        previous = 1000
        for word in terms:
            if word in self._scale_words:
                if word in {"mille", "milia", "milium", "milibus"}:
                    multiplier = group or 1
                    if multiplier > 999:
                        return None
                    total += multiplier * 1000
                    group = 0
                    previous = 1000
                    continue
            value = self._word_values[word]
            if (
                previous < 20
                and value < 20
                and not (previous == 10 and value in (8, 9))
            ):
                return None
            if value > previous:
                # Latin also attests additive 10 + 8/9 and unit + tens orders.
                if not (
                    (previous == 10 and value in (8, 9))
                    or (previous < 10 and 20 <= value < 100)
                ):
                    return None
            group += value
            previous = value
        value = total + group
        return value if value <= self.max_value else None

    def _replace_digits(self, match: re.Match[str]) -> str:
        digits = self._ascii_digits(match.group())
        if len(digits) > 1 and digits.startswith("0"):
            return match.group()
        value = int(digits)
        if self.ordinal:
            if value == 0 or value > self.max_ordinal_value:
                return match.group()
        elif value > self.max_value and value not in self._large_cardinal_words:
            return match.group()
        return self._spell_ordinal(value) if self.ordinal else self._spell(value)

    def _replace_roman(self, match: re.Match[str]) -> str:
        token = match.group()
        # Single-letter Roman forms are too common as prose or abbreviations.
        if len(token) == 1:
            return token
        value = self._roman_to_int(token)
        if value is None or value > self.max_value:
            return token
        return self._spell(value)

    @classmethod
    def _roman_to_int(cls, token: str) -> int | None:
        total = 0
        previous = 0
        for char in reversed(token):
            value = cls._roman_values[char]
            total += -value if value < previous else value
            previous = max(previous, value)
        return total

    def _under_thousand(self, value: int) -> str:
        parts = []
        hundreds, remainder = divmod(value, 100)
        if hundreds:
            parts.append(self._hundreds[hundreds * 100])
        tens, units = divmod(remainder, 10)
        if remainder >= 20:
            parts.append(self._tens[tens * 10])
            if units:
                parts.append(self._small[units])
        elif remainder:
            parts.append(self._small[remainder])
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value in self._large_cardinal_words:
            return self._large_cardinal_words[value]
        if value < 20:
            return self._small[value]
        if value < 1000:
            return self._under_thousand(value)
        thousands, remainder = divmod(value, 1000)
        prefix = "mille" if thousands == 1 else self._spell(thousands) + " milia"
        return prefix + (" " + self._under_thousand(remainder) if remainder else "")

    def _spell_ordinal(self, value: int) -> str:
        if value in self._ordinals:
            return self._ordinals[value].strip()
        if value < 100:
            tens, units = divmod(value, 10)
            return self._ordinals[tens * 10] + " " + self._ordinals[units]
        if value < 1000:
            hundreds, remainder = divmod(value, 100)
            prefix = self._ordinals[hundreds * 100]
            return (
                prefix
                if remainder == 0
                else prefix + " " + self._spell_ordinal(remainder)
            )
        thousands, remainder = divmod(value, 1000)
        prefix = (
            "millesimus" if thousands == 1 else self._spell(thousands) + " millesimus"
        )
        return (
            prefix if remainder == 0 else prefix + " " + self._spell_ordinal(remainder)
        )


class LatinWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse supported Classical Latin cardinal expressions into digits.

    The parser follows the sourced canonical vocabulary and accepts documented
    additive and inflected alternatives only inside a complete numeric phrase.
    Potentially ambiguous isolated forms of ``unus``, ``duo``, ``tres``, and
    ``nihil`` are preserved.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words normalizer.
        digits_to_words_normalizer: Configured paired normalizer retained for API
            compatibility; the explicit parser does not inspect its tables.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = LatinDigitsToWordsNumberNormalizer
    max_value = 2_700_000_000

    _small = {
        "nihil": 0,
        "unus": 1,
        "una": 1,
        "unum": 1,
        "unius": 1,
        "unam": 1,
        "uno": 1,
        "uni": 1,
        "unae": 1,
        "unorum": 1,
        "unarum": 1,
        "unis": 1,
        "duo": 2,
        "duae": 2,
        "duos": 2,
        "duorum": 2,
        "duarum": 2,
        "duobus": 2,
        "duabus": 2,
        "tres": 3,
        "tria": 3,
        "trium": 3,
        "tribus": 3,
        "quattuor": 4,
        "quinque": 5,
        "sex": 6,
        "septem": 7,
        "octo": 8,
        "novem": 9,
        "decem": 10,
        "undecim": 11,
        "duodecim": 12,
        "tredecim": 13,
        "quattuordecim": 14,
        "quindecim": 15,
        "sedecim": 16,
        "septendecim": 17,
        "duodeviginti": 18,
        "octodecim": 18,
        "undeviginti": 19,
        "novendecim": 19,
    }
    _tens = {
        "viginti": 20,
        "triginta": 30,
        "quadraginta": 40,
        "quinquaginta": 50,
        "sexaginta": 60,
        "septuaginta": 70,
        "octoginta": 80,
        "nonaginta": 90,
    }
    _hundreds = {
        "centum": 100,
        "ducenti": 200,
        "ducentae": 200,
        "ducenta": 200,
        "trecenti": 300,
        "trecentae": 300,
        "trecenta": 300,
        "quadringenti": 400,
        "quadringentae": 400,
        "quadringenta": 400,
        "quingenti": 500,
        "quingentae": 500,
        "quingenta": 500,
        "sescenti": 600,
        "sescentae": 600,
        "sescenta": 600,
        "septingenti": 700,
        "septingentae": 700,
        "septingenta": 700,
        "octingenti": 800,
        "octingentae": 800,
        "octingenta": 800,
        "nongenti": 900,
        "nongentae": 900,
        "nongenta": 900,
    }
    _hundred_inflections = {
        "ducentorum": 200,
        "ducentarum": 200,
        "ducentos": 200,
        "ducentas": 200,
        "ducentis": 200,
        "trecentorum": 300,
        "trecentarum": 300,
        "trecentos": 300,
        "trecentas": 300,
        "trecentis": 300,
        "quadringentorum": 400,
        "quadringentarum": 400,
        "quadringentos": 400,
        "quadringentas": 400,
        "quadringentis": 400,
        "quingentorum": 500,
        "quingentarum": 500,
        "quingentos": 500,
        "quingentas": 500,
        "quingentis": 500,
        "sescentorum": 600,
        "sescentarum": 600,
        "sescentos": 600,
        "sescentas": 600,
        "sescentis": 600,
        "septingentorum": 700,
        "septingentarum": 700,
        "septingentos": 700,
        "septingentas": 700,
        "septingentis": 700,
        "octingentorum": 800,
        "octingentarum": 800,
        "octingentos": 800,
        "octingentas": 800,
        "octingentis": 800,
        "nongentorum": 900,
        "nongentarum": 900,
        "nongentos": 900,
        "nongentas": 900,
        "nongentis": 900,
    }
    _ordinal_words = {
        "primus",
        "secundus",
        "tertius",
        "quartus",
        "quintus",
        "sextus",
        "septimus",
        "octavus",
        "nonus",
        "decimus",
        "undecimus",
        "duodecimus",
        "duodevicesimus",
        "undevicesimus",
        "vicesimus",
        "tricesimus",
        "quadragesimus",
        "quinquagesimus",
        "sexagesimus",
        "septuagesimus",
        "octogesimus",
        "nonagesimus",
        "centesimus",
        "ducentesimus",
        "trecentesimus",
        "quadringentesimus",
        "quingentesimus",
        "sescentesimus",
        "septingentesimus",
        "octingentesimus",
        "nongentesimus",
        "millesimus",
    }
    _unsupported_context = {
        "minus",
        "plus",
        "comma",
        "commate",
        "punctum",
        "virgula",
        "percentum",
        "procentum",
        "denarius",
        "denarii",
        "denariis",
        "sestertius",
        "sestertii",
        "sestertiis",
        "aureus",
        "aurei",
        "nummus",
        "nummi",
        "hora",
        "horam",
        "horae",
        "minutum",
        "minuta",
        "secundum",
        "secunda",
        "dies",
        "die",
        "diem",
        "mensis",
        "mense",
        "annus",
        "anno",
        "kalendae",
        "kalendis",
        "nonae",
        "nonas",
        "idus",
        "idibus",
        "ianuarius",
        "februarius",
        "martius",
        "aprilis",
        "maius",
        "iunius",
        "iulius",
        "augustus",
        "september",
        "october",
        "november",
        "december",
    }
    _number_words = (
        set(_small)
        | set(_tens)
        | set(_hundreds)
        | set(_hundred_inflections)
        | {
            "et",
            "mille",
            "milia",
            "millia",
            "milium",
            "milibus",
            "decies",
            "ter",
            "triciens",
            "centena",
            "vicies",
            "ac",
            "septies",
            "milies",
        }
        | _ordinal_words
    )
    _thousand_scales = {"milia", "millia", "milium", "milibus"}
    _large_cardinal_aliases = _LATIN_LARGE_CARDINAL_ALIASES
    _ambiguous_singletons = {
        word for word, value in _small.items() if value in {0, 1, 2, 3}
    }

    def __init__(self, ordinal: bool = False, roman_numerals: bool = True) -> None:
        """Retain the paired normalizer's existing constructor options.

        Args:
            ordinal: Paired renderer option, retained for API compatibility.
            roman_numerals: Paired renderer option, retained for API
                compatibility.
        """
        self.digits_to_words_normalizer = LatinDigitsToWordsNumberNormalizer(
            ordinal=ordinal, roman_numerals=roman_numerals
        )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Fold case and macrons for numeric matching without changing text."""
        decomposed = unicodedata.normalize("NFD", word.lower())
        return "".join(char for char in decomposed if char != "\u0304")

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Latin cardinal."""
        return word in cls._number_words

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Keep cardinals from being partially consumed in other expressions."""
        context = []
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous is not None:
            context.append(cls._normalize_word(previous))
        if following is not None:
            context.append(cls._normalize_word(following))
        if any(word in cls._unsupported_context for word in context):
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True

    @classmethod
    def _parse_below_hundred(cls, words: tuple[str, ...]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            return cls._small.get(word, cls._tens.get(word))

        if len(words) == 3 and words[1] == "et":
            first, _, last = words
            # The grammar documents unit + (et) + tens and specifically
            # ``decem (et) tres`` as an alternative form of thirteen. Do not
            # generalize that one additive form to every teen.
            if first in cls._small and cls._small[first] in range(1, 10):
                tens = cls._tens.get(last)
                if tens is not None:
                    return tens + cls._small[first]
            if first == "decem" and cls._small.get(last) == 3:
                return 13
        if len(words) == 2:
            first, last = words
            # Allen and Greenough give the descending tens + unit order as
            # canonical and document unit + (et) + tens as an alternative.
            if first in cls._tens and last in cls._small:
                unit = cls._small[last]
                return cls._tens[first] + unit if 1 <= unit <= 9 else None
            if first == "decem" and cls._small.get(last) == 3:
                return 13
        return None

    @classmethod
    def _parse_below_thousand(cls, words: tuple[str, ...]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            hundred = cls._hundreds.get(word, cls._hundred_inflections.get(word))
            return hundred if hundred is not None else cls._parse_below_hundred(words)

        for index, word in enumerate(words):
            hundred = cls._hundreds.get(word, cls._hundred_inflections.get(word))
            if hundred is None:
                continue
            remainder = words[index + 1 :]
            if index != 0 or not remainder:
                continue
            if remainder[0] == "et":
                remainder = remainder[1:]
            tail = cls._parse_below_hundred(remainder)
            if tail is not None:
                return hundred + tail if tail > 0 else None
        return cls._parse_below_hundred(words)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Classical Latin cardinal expression up to 999,999."""
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None
        phrase = tuple(words[start:end])
        exact_value = cls._large_cardinal_aliases.get(phrase)
        if exact_value is not None:
            return exact_value, end
        if len(phrase) == 1 and phrase[0] in cls._ambiguous_singletons:
            return None

        if "mille" in phrase:
            if phrase[0] != "mille" or phrase.count("mille") != 1:
                return None
            if len(phrase) == 1:
                return 1_000, end
            remainder = phrase[1:]
            if remainder and remainder[0] == "et":
                remainder = remainder[1:]
                if not remainder:
                    return None
            tail = cls._parse_below_thousand(remainder) if remainder else 0
            return (1_000 + tail, end) if tail is not None and tail > 0 else None

        scale_positions = [
            index for index, word in enumerate(phrase) if word in cls._thousand_scales
        ]
        if scale_positions:
            if len(scale_positions) != 1:
                return None
            scale_index = scale_positions[0]
            coefficient_words = phrase[:scale_index]
            coefficient = cls._parse_below_thousand(coefficient_words)
            scale_word = phrase[scale_index]
            if scale_word in {"milia", "millia"}:
                # Here milia is a neuter plural noun. Duo/tria must therefore
                # use their neuter nominative/accusative forms; other cases of
                # duo/tria (or masculine/feminine forms) cannot modify it.
                if coefficient == 2 and coefficient_words[-1] != "duo":
                    return None
                if coefficient == 3 and coefficient_words[-1] != "tria":
                    return None
            elif scale_word == "milium":
                if coefficient == 2 and coefficient_words[-1] not in {
                    "duorum",
                    "duarum",
                }:
                    return None
                if coefficient == 3 and coefficient_words[-1] != "trium":
                    return None
            elif scale_word == "milibus":
                if coefficient == 2 and coefficient_words[-1] not in {
                    "duobus",
                    "duabus",
                }:
                    return None
                if coefficient == 3 and coefficient_words[-1] != "tribus":
                    return None
            remainder = phrase[scale_index + 1 :]
            if remainder and remainder[0] == "et":
                remainder = remainder[1:]
                if not remainder:
                    return None
            tail = cls._parse_below_thousand(remainder) if remainder else 0
            if coefficient is None or coefficient < 2 or coefficient > 999:
                return None
            if tail is None:
                return None
            if remainder and tail == 0:
                return None
            value = coefficient * 1_000 + tail
        else:
            value = cls._parse_below_thousand(phrase)
            if value is None:
                return None
            if value == 0:
                return None

        if value > cls.max_value:
            return None
        return value, end
