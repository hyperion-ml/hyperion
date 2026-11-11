"""Slovak cardinal and selected numeric-expression normalization.

References:
https://www.quark.sk/ako-citame-a-sklonujeme-desatinne-cisla/
https://korpus.sk/jazykova-poradna-percent-vs-percenta/
https://nbs.sk/o-narodnej-banke/medzinarodne-vztahy/nbs-v-eurosysteme/euro-na-slovensku/
https://nbs.sk/bankovky-a-mince/eurove-mince/
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_SK.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_sk.py
https://www.gpnr.sk/obsah/predmety/subory/informatika/tabproc.pdf
https://4ec30337d7.cbaul-cdnwnd.com/e81a9eddd6cd78ceaa8d8d5af4239864/200000018-056ca056cc/Matematick%C3%BD%20apar%C3%A1t%20fyziky.pdf?ph=4ec30337d7

Supports cardinal integers through 10**33 - 1, comma decimals through three
fractional digits, negative values, percentages, and explicitly marked EUR
amounts through two fractional digits. Other currencies remain unchanged.
Scientific notation uses Slovak comma decimals, signed exponents, and an
explicit exponent construction; powers are not evaluated. The cardinal renderer
uses masculine standalone forms; it does not infer agreement with surrounding
nouns.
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

_SLOVAK_ONES = (
    "nula",
    "jeden",
    "dva",
    "tri",
    "štyri",
    "päť",
    "šesť",
    "sedem",
    "osem",
    "deväť",
)

_SLOVAK_FEMININE_TWO_SCALE_INDICES = {1, 3, 5, 7, 9}

_SLOVAK_TEENS = (
    "desať",
    "jedenásť",
    "dvanásť",
    "trinásť",
    "štrnásť",
    "pätnásť",
    "šestnásť",
    "sedemnásť",
    "osemnásť",
    "devätnásť",
)

_SLOVAK_TENS = (
    "",
    "",
    "dvadsať",
    "tridsať",
    "štyridsať",
    "päťdesiat",
    "šesťdesiat",
    "sedemdesiat",
    "osemdesiat",
    "deväťdesiat",
)

_SLOVAK_HUNDREDS = (
    "",
    "sto",
    "dvesto",
    "tristo",
    "štyristo",
    "päťsto",
    "šesťsto",
    "sedemsto",
    "osemsto",
    "deväťsto",
)

_SLOVAK_SCALES = (
    ("tisíc", "tisíc", "tisíc"),
    ("milión", "milióny", "miliónov"),
    ("miliarda", "miliardy", "miliárd"),
    ("bilión", "bilióny", "biliónov"),
    ("biliarda", "biliardy", "biliárd"),
    ("trilión", "trilióny", "triliónov"),
    ("triliarda", "triliardy", "triliárd"),
    ("kvadrilión", "kvadrilióny", "kvadriliónov"),
    ("kvadriliarda", "kvadriliardy", "kvadriliárd"),
    ("kvintilión", "kvintilióny", "kvintiliónov"),
)


class SlovakDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Slovak cardinals and selected numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 10**33 - 1
    _ones = _SLOVAK_ONES
    ones_forms = _ones
    _feminine_two_scales = _SLOVAK_FEMININE_TWO_SCALE_INDICES
    feminine_two_scale_indices = _feminine_two_scales
    _teens = _SLOVAK_TEENS
    teen_forms = _teens
    _tens = _SLOVAK_TENS
    tens_forms = _tens
    _hundreds = _SLOVAK_HUNDREDS
    hundred_forms = _hundreds
    _scales = _SLOVAK_SCALES
    scale_forms = _scales
    _GROUPING_SEPARATORS = (" ", "\u00a0", "\u202f")
    _DECIMAL_PATTERN = regex.compile(
        BaseNumberNormalizer._decimal_percent_expression_pattern(
            decimal_separators=(",",), grouping_separators=_GROUPING_SEPARATORS
        ).pattern.replace(r"(?P<sign>[\-−]?)", r"(?P<sign>[+\-−]?)")
    )
    _AMOUNT = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}{1,2})?"
    _EUR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>EUR|€)\s*"
        rf"(?P<prefix_amount>{_AMOUNT})|(?P<suffix_amount>{_AMOUNT})\s*"
        rf"(?P<suffix>EUR|€))(?P<sign_after>[+\-−]?)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,:/+\-−]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[-−]?\p{Nd}+\.(?!\p{Nd})"
    )
    _UNSUPPORTED_EUR_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:EUR|€)\s*[+\-−]?"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:EUR|€))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_EUR_ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"[+\-−]?\s*(?:EUR|€)\s*[+\-−]?\s*{_AMOUNT}"
        rf"\s*[+\-−]\s*{_AMOUNT}|"
        rf"[+\-−]?\s*{_AMOUNT}\s*[+\-−]\s*{_AMOUNT}"
        rf"\s*(?:EUR|€))(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Slovak numbers, percentages, currencies, and exponents.

        Args:
            text: Text containing numeric expressions supported by this class.

        Returns:
            Text with supported numeric expressions spelled in Slovak.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_euro_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )

        def replace_expression(match: regex.Match[str]) -> str:
            original = match.group()
            integer = match.group("integer")
            fraction = match.group("fraction")
            percent = match.group("percent") is not None
            integer_digits = self._ascii_digits(integer, self._GROUPING_SEPARATORS)
            if integer_digits is None:
                return original
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return original
            value = int(integer_digits)
            if value > self.max_value:
                return original
            if fraction is not None:
                fraction_digits = self._ascii_digits(fraction)
                if fraction_digits is None or not 1 <= len(fraction_digits) <= 3:
                    return original
                words = self._spell_decimal_fraction(value, fraction_digits)
            else:
                words = self._spell(value)
            if percent:
                if fraction is not None:
                    words += " percenta"
                elif value == 1:
                    words = "jedno percento"
                elif value in {2, 3, 4}:
                    words = f"{self._feminine_spell(value)} percentá"
                else:
                    words += " " + self._percent_form(value)
            if match.group("sign") in {"-", "−"}:
                words = "mínus " + words
            elif match.group("sign") == "+":
                words = "plus " + words
            return words

        text = self._DECIMAL_PATTERN.sub(replace_expression, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported forms while allowing Slovak scientific input."""
        additional_pattern = regex.compile(
            rf"(?:{cls._UNSUPPORTED_ORDINAL_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_EUR_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_EUR_ARITHMETIC_PATTERN.pattern})",
            flags=cls._UNSUPPORTED_ORDINAL_PATTERN.flags
            | cls._UNSUPPORTED_EUR_SCIENTIFIC_PATTERN.flags
            | cls._UNSUPPORTED_EUR_ARITHMETIC_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _ascii_digits(
        cls, text: str, grouping_separators: tuple[str, ...] = ()
    ) -> str | None:
        """Convert a Unicode decimal digit group to ASCII without rounding."""
        try:
            return "".join(
                str(unicodedata.decimal(char))
                for char in text
                if char not in grouping_separators
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _number_form(value: int, singular: str, paucal: str, plural: str) -> str:
        if value == 1:
            return singular
        if 2 <= value <= 4:
            return paucal
        return plural

    @classmethod
    def _feminine_spell(cls, value: int) -> str:
        words = cls()._spell(value)
        last_two = value % 100
        if value == 2:
            return "dve"
        if last_two == 2 and value >= 20:
            return words[:-3] + "dve"
        return words

    @classmethod
    def _spell_decimal_fraction(cls, whole: int, digits: str) -> str:
        """Render a standard Slovak decimal with its exact place value."""
        place_words = {
            1: ("desatina", "desatiny", "desatín"),
            2: ("stotina", "stotiny", "stotín"),
            3: ("tisícina", "tisíciny", "tisícin"),
        }
        fraction = int(digits)
        fraction_words = cls._feminine_spell(fraction)
        place = place_words[len(digits)]
        place_form = cls._number_form(fraction, *place)
        last_two = whole % 100
        if whole == 1:
            whole_words = "jedna celá"
        elif last_two in {2, 3, 4}:
            whole_words = f"{cls._feminine_spell(whole)} celé"
        else:
            whole_words = f"{cls()._spell(whole)} celých"
        return f"{whole_words} {fraction_words} {place_form}"

    @staticmethod
    def _percent_form(value: int) -> str:
        if value == 1:
            return "percento"
        if value in {2, 3, 4}:
            return "percentá"
        return "percent"

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate a Slovak comma-decimal or percentage expression."""
        match = cls._DECIMAL_PATTERN.fullmatch(token)
        if match is None:
            return False
        fraction = match.group("fraction")
        if fraction is not None and not 1 <= len(fraction) <= 3:
            return False
        integer = match.group("integer")
        for separator in cls._GROUPING_SEPARATORS[1:]:
            integer = integer.replace(separator, " ")
        groups = integer.split(" ")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        digits = cls._ascii_digits(integer, (" ",))
        return (
            digits is not None
            and not (len(digits) > 1 and digits.startswith("0"))
            and int(digits) <= cls.max_value
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Slovak comma-decimal scientific notation exactly."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is not None and len(parts[2]) > 3:
            return None
        return parts

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Accept validated decimals/percents and scientific literals."""
        euro_match = cls._EUR_PATTERN.fullmatch(token)
        if euro_match is not None:
            sign_before = euro_match.group("sign_before") or ""
            sign_after = euro_match.group("sign_after") or ""
            amount = euro_match.group("prefix_amount") or euro_match.group(
                "suffix_amount"
            )
            return (
                not (sign_before and sign_after)
                and cls._parse_euro_amount(amount) is not None
            )
        if cls._is_supported_decimal_percent(token):
            return True
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = (
            self._spell_decimal_fraction(int(integer_digits), fraction_digits)
            if fraction_digits
            else self._spell(int(integer_digits or "0"))
        )
        if sign in {"-", "−"}:
            mantissa = "mínus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "mínus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} krát desať na exponent {exponent}"

    @classmethod
    def _parse_euro_amount(cls, amount: str) -> tuple[int, int] | None:
        integer, decimal, fraction = amount.partition(",")
        groups = regex.split(r"[ \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = cls._ascii_digits(integer, cls._GROUPING_SEPARATORS)
        fraction_digits = cls._ascii_digits(fraction) if decimal else "00"
        if digits is None or fraction_digits is None:
            return None
        if len(digits) > 1 and digits.startswith("0"):
            return None
        if int(digits) > cls.max_value:
            return None
        return int(digits), int(fraction_digits.ljust(2, "0"))

    @classmethod
    def _replace_euro_amounts(cls, text: str) -> str:
        """Render explicit EUR amounts in Slovak euro and cent forms."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_euro_amount(amount)
            if parsed is None:
                return match.group()
            euros, cents = parsed
            parts = []
            if euros or not cents:
                if euros == 1:
                    euro_words = "jedno euro"
                elif 2 <= euros <= 4:
                    euro_words = f"{cls._feminine_spell(euros)} eurá"
                else:
                    euro_words = f"{cls()._spell(euros)} eur"
                parts.append(euro_words)
            if cents:
                cent_form = (
                    "cent" if cents == 1 else "centy" if 2 <= cents <= 4 else "centov"
                )
                parts.append(f"{cls()._spell(cents)} {cent_form}")
            words = " a ".join(parts)
            if (
                sign_before == "-"
                or sign_after == "-"
                or sign_before == "−"
                or sign_after == "−"
            ):
                words = "mínus " + words
            elif sign_before == "+" or sign_after == "+":
                words = "plus " + words
            return words

        return cls._EUR_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        digits = match.group()
        if len(digits) > 1 and digits.startswith("0"):
            return digits
        value = int(digits)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, scale_index: int = 0) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = [self._hundreds[hundreds]] if hundreds else []
        tens, ones = divmod(remainder, 10)
        if tens == 1:
            parts.append(self._teens[ones])
        else:
            if tens:
                parts.append(self._tens[tens])
            if ones:
                word = self._ones[ones]
                if (
                    ones == 2
                    and hundreds == 0
                    and tens == 0
                    and scale_index in self._feminine_two_scales
                ):
                    word = "dve"
                parts.append(word)
        return "".join(parts)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        if value == 1:
            return forms[0]
        if 0 < value < 5:
            return forms[1]
        return forms[2]

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        chunks = []
        while value:
            chunks.append(value % 1000)
            value //= 1000
        parts = []
        for scale_index in range(len(chunks) - 1, -1, -1):
            chunk = chunks[scale_index]
            if not chunk:
                continue
            number = self._under_thousand(chunk, scale_index)
            if scale_index:
                scale = self._scale_form(chunk, self._scales[scale_index - 1])
                if chunk == 1:
                    parts.append(scale)
                elif scale_index == 1:
                    parts.append(f"{number}{scale}")
                else:
                    parts.append(f"{number} {scale}")
            else:
                if len(chunks) > 1 and chunks[1]:
                    parts[-1] += number
                else:
                    parts.append(number)
        return " ".join(parts)


class SlovakWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Slovak compound cardinals and inflected scale groups.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = SlovakDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["nula"])
    max_value = SlovakDigitsToWordsNumberNormalizer.max_value
    _ones = {word: value for value, word in enumerate(_SLOVAK_ONES)}
    _ones["dve"] = 2
    _teens = {word: value + 10 for value, word in enumerate(_SLOVAK_TEENS)}
    _tens = {word: value * 10 for value, word in enumerate(_SLOVAK_TENS) if word}
    _hundreds = {
        word: value * 100 for value, word in enumerate(_SLOVAK_HUNDREDS) if word
    }
    _scale_words = {
        word: scale_index + 1
        for scale_index, forms in enumerate(_SLOVAK_SCALES)
        for word in forms
    }
    feminine_two_scale_indices = _SLOVAK_FEMININE_TWO_SCALE_INDICES
    # Slovake.eu gives these nominative forms for agreement with feminine,
    # neuter, and masculine animate nouns. Forward scoring maps them to the
    # same numeric value while leaving the counted noun untouched.
    _contextual_ones = {
        "dve": 2,
        "dvaja": 2,
        "traja": 3,
        "štyria": 4,
        "piati": 5,
    }
    _number_words = (
        set(_ones)
        | set(_teens)
        | set(_tens)
        | set(_hundreds)
        | set(_scale_words)
        | set(_contextual_ones)
        | {"tisíc"}
    )
    _unsupported_number_context_words = frozenset(
        {
            # Slovake.eu gives these as arithmetic operators; keep both
            # operands intact instead of normalizing only part of an equation.
            "plus",
            "mínus",
            "krát",
            "deleno",
            "sa",
            "rovná",
            # Slovak National Corpus guidance documents these spoken decimal
            # and fractional constructions.
            "celá",
            "celé",
            "celých",
            "desatina",
            "desatiny",
            "desatín",
            "stotina",
            "stotiny",
            "stotín",
            "tisícina",
            "tisíciny",
            "tisícin",
            "polovica",
            "poloviny",
            "tretina",
            "tretiny",
            "štvrtina",
            "štvrtiny",
            # Month genitives occur next to ordinal dates and date years.
            "januára",
            "februára",
            "marca",
            "apríla",
            "mája",
            "júna",
            "júla",
            "augusta",
            "septembra",
            "októbra",
            "novembra",
            "decembra",
            # Common clock units and currencies are outside cardinal parsing.
            "hodina",
            "hodiny",
            "hodín",
            "minúta",
            "minúty",
            "minút",
            "sekunda",
            "sekundy",
            "sekúnd",
            "euro",
            "eura",
            "eurá",
            "eur",
            "dolár",
            "doláre",
            "dolárov",
            "koruna",
            "koruny",
            "korún",
            "percento",
            "percentá",
            "percenta",
            "percent",
            "promile",
        }
    )
    # Higher compound ordinals may begin with cardinal hundreds/thousands,
    # followed by an ordinal component (e.g. ``tisíc druhý``). Keep the whole
    # expression instead of normalizing its cardinal-looking prefix.
    _ordinal_stems = (
        "prv",
        "druh",
        "tret",
        "štvrt",
        "piat",
        "šiest",
        "siedm",
        "ôsm",
        "deviat",
        "desiat",
        "jedenást",
        "dvanást",
        "trinást",
        "štrnást",
        "pätnást",
        "šestnást",
        "sedemnást",
        "osemnást",
        "devätnást",
        "dvadsiat",
        "tridsiat",
        "štyridsiat",
        "päťdesiat",
        "šesťdesiat",
        "sedemdesiat",
        "osemdesiat",
        "deväťdesiat",
        "st",
        "dvest",
        "trist",
        "štyrist",
        "päťst",
        "šesťst",
        "sedemst",
        "osemst",
        "deväťst",
        "tisíc",
    )
    _ordinal_endings = (
        "ý",
        "á",
        "é",
        "ého",
        "ému",
        "ej",
        "om",
        "ým",
        "ých",
        "ými",
        "í",
        "ieho",
        "iemu",
        "ího",
        "ímu",
        "ím",
        "ích",
        "ími",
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
        # ``a pol`` is a spoken mixed-number construction (e.g. 2.5), not an
        # integer followed by independent surrounding words.
        if words[end : end + 2] == ["a", "pol"]:
            return False
        following = cls._following_word_in_sentence(text, matches, end)
        if following is not None and cls._is_ordinal_form(following):
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _is_ordinal_form(cls, word: str) -> bool:
        """Return whether a token is a common inflected Slovak ordinal."""
        return any(
            word == stem + ending
            for stem in cls._ordinal_stems
            for ending in cls._ordinal_endings
        )

    @classmethod
    def _parse_under_100(cls, word: str, scale_index: int = 0) -> int | None:
        """Parse a Slovak one- or two-digit compound."""
        if word in cls._ones:
            value = cls._ones[word]
            if word == "dve" and scale_index not in cls.feminine_two_scale_indices:
                return None
            return value
        if word in cls._teens:
            return cls._teens[word]
        if word in cls._tens:
            return cls._tens[word]
        for tens_word, tens_value in sorted(
            cls._tens.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if word.startswith(tens_word):
                ones = cls._parse_under_100(word[len(tens_word) :])
                if ones is not None and 0 < ones < 10:
                    return tens_value + ones
        return None

    @classmethod
    def _parse_under_1000(cls, word: str, scale_index: int = 0) -> int | None:
        """Parse one Slovak compound below one thousand."""
        if word in cls._hundreds:
            return cls._hundreds[word]
        for hundred_word, hundred_value in sorted(
            cls._hundreds.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if word.startswith(hundred_word):
                remainder = cls._parse_under_100(word[len(hundred_word) :])
                if remainder is not None:
                    return hundred_value + remainder
        return cls._parse_under_100(word, scale_index)

    @classmethod
    def _scale_form(cls, value: int, scale_index: int) -> str:
        """Return the required scale noun form for a coefficient."""
        forms = _SLOVAK_SCALES[scale_index - 1]
        form_index = 0 if value == 1 else 1 if 0 < value < 5 else 2
        return forms[form_index]

    @classmethod
    def _parse_fused_thousands(cls, word: str) -> int | None:
        """Parse a thousand group fused with its optional lower remainder."""
        if "tisíc" not in word:
            return None
        prefix, remainder = word.split("tisíc", 1)
        coefficient = 1 if not prefix else cls._parse_under_1000(prefix, 1)
        if coefficient is None or coefficient == 0:
            return None
        lower = 0 if not remainder else cls._parse_under_1000(remainder)
        if lower is None:
            return None
        return coefficient * 1_000 + lower

    @classmethod
    def _parse_cardinal_span(
        cls,
        words: list[str],
        start: int,
        end: int,
        max_scale_index: int = len(_SLOVAK_SCALES) + 1,
        numeric_context: bool = False,
    ) -> int | None:
        """Parse strictly descending Slovak scale groups."""
        if end == start + 1:
            fused_thousands = cls._parse_fused_thousands(words[start])
            if fused_thousands is not None:
                return fused_thousands

        # Slovak spelling permits a fused thousand group followed by lower
        # cardinal groups written separately (for example, ``dvetisíc tristo
        # dvadsaťdva``). A fused token that already contains a lower remainder
        # is complete and cannot safely take another adjacent numeric group.
        if end > start + 1:
            fused_thousands = cls._parse_fused_thousands(words[start])
            if fused_thousands is not None:
                if fused_thousands % 1_000:
                    return None
                remainder = cls._parse_under_1000("".join(words[start + 1 : end]))
                return None if remainder is None else fused_thousands + remainder

        markers = [
            (index, cls._scale_words[word], word)
            for index in range(start, end)
            if (word := words[index]) in cls._scale_words
        ]
        if markers:
            index, scale_index, marker = max(markers, key=lambda item: item[1])
            if scale_index >= max_scale_index:
                return None
            coefficient = (
                1
                if index == start
                else cls._parse_under_1000("".join(words[start:index]), scale_index)
            )
            if coefficient is None or coefficient == 0:
                return None
            if marker != cls._scale_form(coefficient, scale_index):
                return None
            remainder = (
                0
                if index + 1 == end
                else cls._parse_cardinal_span(
                    words,
                    index + 1,
                    end,
                    max_scale_index=scale_index,
                    numeric_context=True,
                )
            )
            if remainder is None or remainder >= 1_000**scale_index:
                return None
            return coefficient * (1_000**scale_index) + remainder

        if end != start + 1:
            return None
        if words[start] in cls._contextual_ones:
            return cls._contextual_ones[words[start]]
        value = cls._parse_under_1000(words[start])
        if value == 1 and words[start] == "jeden" and not numeric_context:
            return None
        return value

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match the longest valid Slovak cardinal span."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._parse_cardinal_span(words, start, end)
            if value is not None and value <= cls.max_value:
                return value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can belong to a Slovak numeric expression."""
        return (
            word in cls._number_words
            or cls._parse_under_1000(word) is not None
            or cls._parse_fused_thousands(word) is not None
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Preserve cardinal words attached to unsupported numeric symbols."""
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )
