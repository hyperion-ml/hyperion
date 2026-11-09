"""Serbian cardinal and numeric-expression normalization in either script.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_SR.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_sr.py
https://elon.io/grammar/serbian/numbers/cardinals-11-100
https://govorimsrpski.com/grammar/numbers-a1?script=cyrillic
https://preply.com/en/blog/serbian-numbers/

Supports nonnegative cardinal integers through 999,999,999,999. Latin and
Cyrillic number words are recognized and emitted in one configured script.
Comma decimals, negative values, percentages, and explicitly marked RSD, BAM,
and EUR amounts are also supported. Scientific notation is read as a product
of ten to a signed exponent; other unsupported numeric forms are preserved.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "ђ": "đ",
        "е": "e",
        "ж": "ž",
        "з": "z",
        "и": "i",
        "ј": "j",
        "к": "k",
        "л": "l",
        "љ": "lj",
        "м": "m",
        "н": "n",
        "њ": "nj",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "ћ": "ć",
        "у": "u",
        "ф": "f",
        "х": "h",
        "ц": "c",
        "ч": "č",
        "џ": "dž",
        "ш": "š",
    }
)
_LATIN_TO_CYRILLIC = {
    "dž": "џ",
    "lj": "љ",
    "nj": "њ",
    "a": "а",
    "b": "б",
    "c": "ц",
    "č": "ч",
    "ć": "ћ",
    "d": "д",
    "đ": "ђ",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "ј",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "r": "р",
    "s": "с",
    "š": "ш",
    "t": "т",
    "u": "у",
    "v": "в",
    "z": "з",
    "ž": "ж",
}


def _serbian_cyrillicize(text: str) -> str:
    """Map standard Serbian Latin letters to their Cyrillic equivalents."""
    return re.sub(
        r"dž|lj|nj|[a-zčćđšž]",
        lambda match: _LATIN_TO_CYRILLIC.get(match.group(), match.group()),
        text,
    )


class SerbianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Serbian cardinal integers in a selected script.

    Attributes:
        max_value: Largest supported cardinal integer.
        script: Output script, either ``cyrillic`` or ``latin``.
    """

    max_value = 999_999_999_999
    _ones = (
        "нула",
        "један",
        "два",
        "три",
        "четири",
        "пет",
        "шест",
        "седам",
        "осам",
        "девет",
    )
    _feminine_ones = (
        "нула",
        "једна",
        "две",
        "три",
        "четири",
        "пет",
        "шест",
        "седам",
        "осам",
        "девет",
    )
    _teens = (
        "десет",
        "једанаест",
        "дванаест",
        "тринаест",
        "четрнаест",
        "петнаест",
        "шеснаест",
        "седамнаест",
        "осамнаест",
        "деветнаест",
    )
    _tens = (
        "",
        "",
        "двадесет",
        "тридесет",
        "четрдесет",
        "педесет",
        "шездесет",
        "седамдесет",
        "осамдесет",
        "деведесет",
    )
    _hundreds = (
        "",
        "сто",
        "двеста",
        "триста",
        "четиристо",
        "петсто",
        "шестсто",
        "седамсто",
        "осамсто",
        "деветсто",
    )
    _scales = (
        (1_000_000_000, "милијарда", "милијарде", "милијарди", "f"),
        (1_000_000, "милион", "милиона", "милиона", "m"),
        (1_000, "хиљада", "хиљаде", "хиљада", "f"),
    )
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",)
    )
    _CURRENCY_CODES = r"(?:RSD|BAM|EUR|KM|€)"
    _SERBIAN_CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?i)(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        rf"(?P<sign>[\-−]?)(?:(?P<prefix>{_CURRENCY_CODES})\s*"
        r"(?P<prefix_sign>[\-−]?)(?P<prefix_amount>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?)|"
        r"(?P<suffix_sign>[\-−]?)(?P<suffix_amount>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        rf"(?:,\d{{1,2}})?)\s*(?P<suffix>{_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
    )
    _SERBIAN_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?i)(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])[+\-−]?"
        rf"(?:(?:{_CURRENCY_CODES}|KM)\s*[+\-−]?\d[\d., \u00a0\u202f]*|"
        rf"\d[\d., \u00a0\u202f]*\s*(?:{_CURRENCY_CODES}|KM))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(
        self, script: str = "cyrillic", currency_locale: str | None = None
    ) -> None:
        """Set the output script.

        Args:
            script: ``cyrillic`` (default) or ``latin``.
            currency_locale: Serbian locale used to resolve ``KM`` as the
                Bosnia and Herzegovina convertible-mark symbol.
        """
        script = script.lower()
        if script not in {"cyrillic", "latin"}:
            raise ValueError("script must be 'cyrillic' or 'latin'")
        self.script = script
        locale_parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_km_symbol = (
            len(locale_parts) >= 2
            and locale_parts[0] in {"sr", "srp"}
            and locale_parts[-1] in {"ba", "bih"}
        )

    @staticmethod
    def _latinize(text: str) -> str:
        return text.translate(_CYRILLIC_TO_LATIN)

    @staticmethod
    def _cyrillicize(text: str) -> str:
        return _serbian_cyrillicize(text)

    def _to_script(self, text: str) -> str:
        return (
            self._latinize(text) if self.script == "latin" else self._cyrillicize(text)
        )

    def __call__(self, text: str) -> str:
        """Expand digits and canonicalize validated number phrases by script.

        Args:
            text: Transcript or text containing Serbian numbers.

        Returns:
            Text with supported numbers written in the selected script.
        """
        text, protected = self.protect_unsupported_numbers(text)
        # Canonicalize only phrases accepted by the source-offset-aware
        # cardinal parser. Transliteration by individual word changed
        # nonnumeric homographs and could produce mixed-script expressions.
        parser = SerbianWordToDigitsNumberNormalizer.__new__(
            SerbianWordToDigitsNumberNormalizer
        )
        text = parser(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_serbian_currency_amounts(text)
        text = self._replace_decimals_and_percentages(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return BaseNumberNormalizer.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported formats and pass supported Serbian forms through."""

        def supported(token: str) -> bool:
            token = token.rstrip(".!?;:")
            if self._scientific_components(token) is not None:
                return True
            amount_match = self._SERBIAN_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
            if amount_match is not None:
                marker = (
                    amount_match.group("prefix") or amount_match.group("suffix")
                ).upper()
                if marker == "KM" and not self._accept_km_symbol:
                    return False
                amount = amount_match.group("prefix_amount") or amount_match.group(
                    "suffix_amount"
                )
                return self._parse_serbian_currency_amount(amount) is not None
            match = self._DECIMAL_PERCENT_PATTERN.fullmatch(token)
            if match is None:
                return False
            fraction = match.group("fraction")
            integer = match.group("integer")
            return (
                (fraction is None or len(fraction) <= 18)
                and not (len(integer) > 1 and integer.startswith("0"))
                and int(integer) <= self.max_value
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            additional_pattern=self._SERBIAN_CURRENCY_CANDIDATE_PATTERN,
        )

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse Serbian scientific notation with comma or point decimals."""
        for separator in (",", "."):
            components = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if components is None:
                continue
            _, integer_digits, _, _, _ = components
            if len(integer_digits) == 1 and integer_digits != "0":
                return components
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read a scientific literal using the configured Serbian script."""
        components = self._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = components
        mantissa = self._spell(int(integer))
        if fraction:
            mantissa += " zarez " + " ".join(
                self._spell(int(digit)) for digit in fraction
            )
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        return self._to_script(f"{mantissa} puta deset na stepen {exponent}")

    @classmethod
    def _parse_serbian_currency_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse a locally grouped Serbian currency amount exactly."""
        integer, comma, fraction = amount.partition(",")
        if comma and len(fraction) not in {1, 2}:
            return None
        if re.fullmatch(r"\d{1,3}(?:[. \u00a0\u202f]\d{3})+", integer):
            integer = re.sub(r"[. \u00a0\u202f]", "", integer)
        elif not integer.isdigit():
            return None
        if len(integer) > 1 and integer.startswith("0"):
            return None
        major = int(integer)
        if major > cls.max_value:
            return None
        minor = int(fraction.ljust(2, "0")) if comma else 0
        return major, minor

    def _replace_serbian_currency_amounts(self, text: str) -> str:
        """Render explicitly identified RSD, BAM, and EUR amounts."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if amount is None:
                return match.group()
            parsed = self._parse_serbian_currency_amount(amount)
            if parsed is None:
                return match.group()
            major, minor = parsed
            code = (match.group("prefix") or match.group("suffix")).upper()
            code = "EUR" if code == "€" else code
            if code == "KM":
                if not self._accept_km_symbol:
                    return match.group()
                code = "BAM"
            words = self._render_serbian_currency(code, major, minor)
            if (
                match.group("sign")
                or match.group("prefix_sign")
                or match.group("suffix_sign")
            ):
                words = f"минус {words}"
            return self._to_script(words)

        return self._SERBIAN_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    def _render_serbian_currency(self, code: str, major: int, minor: int) -> str:
        """Render one supported currency using its Serbian agreement rules."""
        if code == "RSD":
            major_noun = self._plural_form(major, ("динар", "динара", "динара"))
            minor_noun = self._plural_form(minor, ("пара", "паре", "пара"))
            major_words = f"{self._spell(major)} {major_noun}"
            minor_words = f"{self._spell(minor, feminine=True)} {minor_noun}"
            if major == 0 and minor:
                return minor_words
        elif code == "EUR":
            major_noun = self._plural_form(major, ("евро", "евра", "евра"))
            minor_noun = self._plural_form(minor, ("цент", "цента", "центи"))
            major_words = f"{self._spell(major)} {major_noun}"
            minor_words = f"{self._spell(minor)} {minor_noun}"
        else:
            major_noun = self._plural_form(
                major,
                ("конвертибилна марка", "конвертибилне марке", "конвертибилних марака"),
            )
            minor_noun = self._plural_form(minor, ("фенинг", "фенинга", "фенинга"))
            major_words = f"{self._spell(major, feminine=True)} {major_noun}"
            minor_words = f"{self._spell(minor)} {minor_noun}"

        if not minor:
            return major_words
        # Keep the major currency explicit for subunit-only values.
        return f"{major_words} и {minor_words}"

    def _replace_decimals_and_percentages(self, text: str) -> str:
        """Read comma decimals and percentages using Serbian conventions."""

        def replace(match: regex.Match[str]) -> str:
            original = match.group()
            integer = match.group("integer")
            fraction = match.group("fraction")
            if len(integer) > 1 and integer.startswith("0"):
                return original
            value = int(integer)
            if value > self.max_value or (fraction is not None and len(fraction) > 18):
                return original
            words = self._spell(value)
            if fraction is not None:
                if "0" in fraction:
                    fraction_words = " ".join(
                        self._ones[int(digit)] for digit in fraction
                    )
                else:
                    fraction_words = self._spell(int(fraction))
                words += f" zarez {fraction_words}"
            if match.group("percent"):
                if fraction is not None:
                    percent_form = "процената"
                else:
                    percent_form = self._plural_form(
                        value, ("проценат", "процента", "процената")
                    )
                words += f" {percent_form}"
            if match.group("sign"):
                words = f"минус {words}"
            return self._to_script(words)

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if value > self.max_value:
            return match.group()
        return self._to_script(self._spell(value))

    @staticmethod
    def _plural_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last_digit = value % 10
        if last_digit == 1:
            return forms[0]
        if 2 <= last_digit <= 4:
            return forms[1]
        return forms[2]

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = [self._hundreds[hundreds]] if hundreds else []
        if remainder >= 20:
            tens, ones = divmod(remainder, 10)
            parts.append(self._tens[tens])
            if ones:
                parts.append(
                    self._feminine_ones[ones] if feminine else self._ones[ones]
                )
        elif remainder >= 10:
            parts.append(self._teens[remainder - 10])
        elif remainder:
            parts.append(
                self._feminine_ones[remainder] if feminine else self._ones[remainder]
            )
        return " ".join(parts)

    def _spell(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return "нула"
        parts = []
        for divisor, singular, paucal, plural, gender in self._scales:
            group, value = divmod(value, divisor)
            if not group:
                continue
            if divisor == 1_000 and group == 1:
                parts.append("хиљаду")
                continue
            elif divisor >= 1_000_000 and group == 1:
                prefix = ""
            else:
                prefix = self._under_thousand(group, feminine=(gender == "f"))
            form = self._plural_form(group, (singular, paucal, plural))
            parts.append(" ".join(part for part in (prefix, form) if part))
        if value:
            parts.append(self._under_thousand(value, feminine=feminine))
        return " ".join(parts)


_SR_ONES = {
    "нула": 0,
    "један": 1,
    "једна": 1,
    "једно": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четири": 4,
    "пет": 5,
    "шест": 6,
    "седам": 7,
    "осам": 8,
    "девет": 9,
}
_SR_TEENS = {
    "десет": 10,
    "једанаест": 11,
    "дванаест": 12,
    "тринаест": 13,
    "четрнаест": 14,
    "петнаест": 15,
    "шеснаест": 16,
    "седамнаест": 17,
    "осамнаест": 18,
    "деветнаест": 19,
}
_SR_TENS = {
    "двадесет": 20,
    "тридесет": 30,
    "четрдесет": 40,
    "педесет": 50,
    "шездесет": 60,
    "седамдесет": 70,
    "осамдесет": 80,
    "деведесет": 90,
}
_SR_HUNDREDS = {
    "сто": 100,
    "двеста": 200,
    "триста": 300,
    "четиристо": 400,
    "петсто": 500,
    "шестсто": 600,
    "седамсто": 700,
    "осамсто": 800,
    "деветсто": 900,
}
_SR_SCALE_FORMS = {
    "хиљада": (1_000, ("хиљада", "хиљаде", "хиљада")),
    "хиљаде": (1_000, ("хиљада", "хиљаде", "хиљада")),
    "милион": (1_000_000, ("милион", "милиона", "милиона")),
    "милиона": (1_000_000, ("милион", "милиона", "милиона")),
    "милијарда": (1_000_000_000, ("милијарда", "милијарде", "милијарди")),
    "милијарде": (1_000_000_000, ("милијарда", "милијарде", "милијарди")),
    "милијарди": (1_000_000_000, ("милијарда", "милијарде", "милијарди")),
}
_SR_NUMBER_WORDS = (
    set(_SR_ONES)
    | set(_SR_TEENS)
    | set(_SR_TENS)
    | set(_SR_HUNDREDS)
    | set(_SR_SCALE_FORMS)
    | {"хиљаду", "стотине"}
)
_SR_ORDINAL_STEMS = (
    "једанаест",
    "дванаест",
    "тринаест",
    "четрнаест",
    "петнаест",
    "шеснаест",
    "седамнаест",
    "осамнаест",
    "деветнаест",
    "двадесет",
    "тридесет",
    "четрдесет",
    "педесет",
    "шездесет",
    "седамдесет",
    "осамдесет",
    "деведесет",
    "четврт",
    "трећ",
    "прв",
    "друг",
    "пет",
    "шест",
    "седм",
    "осм",
    "девет",
    "десет",
)
_SR_ORDINAL_ENDINGS = frozenset(
    {"и", "а", "о", "ог", "е", "ом", "ој", "у", "им", "их", "има"}
)


class SerbianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Serbian cardinal words in either standard script.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal value accepted by this parser.
        script: Retained reverse-rendering setting; recognition accepts both scripts.
    """

    digits_to_words_normalizer_class = SerbianDigitsToWordsNumberNormalizer
    max_value = SerbianDigitsToWordsNumberNormalizer.max_value
    _unsupported_number_prefix_words = frozenset(
        {
            "минус",
            "плус",
            "негативан",
            "негативна",
            "негативно",
            "пола",
            "по",
        }
    )
    _unsupported_number_context_words = frozenset(
        {
            "проценат",
            "процента",
            "проценти",
            "процената",
            "постотак",
            "постотка",
            "евро",
            "евра",
            "динар",
            "динара",
            "динари",
            "долар",
            "долара",
            "долари",
            "долара",
            "цент",
            "цента",
            "центи",
            "пара",
            "половина",
            "половине",
            "половину",
            "трећина",
            "трећине",
            "трећину",
            "четвртина",
            "четвртине",
            "четвртину",
            "јануар",
            "јануара",
            "фебруар",
            "фебруара",
            "март",
            "марта",
            "април",
            "априла",
            "мај",
            "маја",
            "јун",
            "јуна",
            "јул",
            "јула",
            "август",
            "августа",
            "септембар",
            "септембра",
            "октобар",
            "октобра",
            "новембар",
            "новембра",
            "децембар",
            "децембра",
            "сат",
            "сата",
            "сати",
            "час",
            "часа",
            "часова",
            "минут",
            "минута",
            "минути",
            "секунд",
            "секунда",
            "секунде",
            "први",
            "прва",
            "прво",
            "првог",
            "првом",
            "други",
            "друга",
            "друго",
            "другог",
            "другом",
            "трећи",
            "трећа",
            "треће",
            "трећег",
            "трећем",
        }
    )

    def __init__(self, script: str = "cyrillic") -> None:
        """Retain the configured reverse script and paired renderer attribute.

        Args:
            script: ``cyrillic`` (default) or ``latin``.

        Raises:
            ValueError: If ``script`` is not a supported Serbian script.
        """
        script = script.lower()
        if script not in {"cyrillic", "latin"}:
            raise ValueError("script must be 'cyrillic' or 'latin'")
        self.script = script
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class(
            script=script
        )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Lowercase and map both alphabets to the listed Cyrillic forms."""
        return _serbian_cyrillicize(word.lower())

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in _SR_NUMBER_WORDS

    @staticmethod
    def _is_common_ordinal(word: str) -> bool:
        """Recognize common inflected ordinal forms through ninety-ninth.

        Serbian ordinals inflect like definite adjectives. This narrow guard
        prevents converting a cardinal prefix in compound ordinals and dates;
        ordinal conversion itself is unsupported.
        """
        word = _serbian_cyrillicize(word)
        for stem in _SR_ORDINAL_STEMS:
            if word.startswith(stem) and word[len(stem) :] in _SR_ORDINAL_ENDINGS:
                return True
        return False

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _SR_ONES or word in _SR_TEENS:
            return _SR_ONES.get(word, _SR_TEENS.get(word)), start + 1
        if word in _SR_TENS:
            value = _SR_TENS[word]
            if start + 1 < len(words) and words[start + 1] in _SR_ONES:
                unit = _SR_ONES[words[start + 1]]
                if unit == 0:
                    return None
                return value + unit, start + 2
            return value, start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if (
            start + 1 < len(words)
            and words[start] in {"две", "три"}
            and words[start + 1] == "стотине"
        ):
            value = 200 if words[start] == "две" else 300
            end = start + 2
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        if words[start] in _SR_HUNDREDS:
            value = _SR_HUNDREDS[words[start]]
            end = start + 1
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        return cls._parse_under_hundred(words, start)

    @staticmethod
    def _expected_scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start < len(words) and words[start] in _SR_SCALE_FORMS:
            scale, forms = _SR_SCALE_FORMS[words[start]]
            if words[start] != forms[0]:
                return None
            total, previous_scale, end = scale, scale, start + 1
            if end == len(words):
                return total, end
            if words[end] in _SR_SCALE_FORMS:
                group = 1
            else:
                remainder = cls._parse_under_thousand(words, end)
                if remainder is None or remainder[0] == 0:
                    return None
                group, end = remainder
        elif start < len(words) and words[start] == "хиљаду":
            total, previous_scale, end = 1_000, 1_000, start + 1
            if end == len(words):
                return total, end
            if words[end] in _SR_SCALE_FORMS:
                group = 1
            else:
                remainder = cls._parse_under_thousand(words, end)
                if remainder is None or remainder[0] == 0:
                    return None
                group, end = remainder
        else:
            first = cls._parse_under_thousand(words, start)
            if first is None:
                return None
            group, end = first
            if group == 0:
                return 0, end
            total, previous_scale = 0, cls.max_value * 10

        while end < len(words) and words[end] in _SR_SCALE_FORMS:
            scale, forms = _SR_SCALE_FORMS[words[end]]
            if scale >= previous_scale:
                return None
            if words[end] != cls._expected_scale_form(group, forms):
                return None
            total += group * scale
            if total > cls.max_value:
                return None
            previous_scale = scale
            end += 1
            if end == len(words):
                return total, end
            if words[end] in _SR_SCALE_FORMS:
                group = 1
                continue
            parsed = cls._parse_under_thousand(words, end)
            if parsed is None or parsed[0] == 0:
                return None
            group, end = parsed

        value = total + group
        return (value, end) if value <= cls.max_value else None

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ``један другог/другом`` is a reciprocal construction, not a one
        # followed by another cardinal.
        return not (
            words[start] == "један"
            and start + 1 < len(words)
            and words[start + 1] in {"другог", "другом"}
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
        if words[start] == "сто":
            # Serbian ``сто`` also means "table". Keep an isolated occurrence
            # intact; it is numeric inside a larger phrase or sentence.
            previous = cls._previous_word_in_sentence(text, matches, start)
            following = cls._following_word_in_sentence(text, matches, end)
            if end == start + 1 and previous is None and following is None:
                return False
        if (
            start >= 2
            and words[start - 1] == "и"
            and words[start - 2] in _SR_SCALE_FORMS
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            # Serbian cardinal groups are adjacent without a conjunction. If
            # ``и`` follows a scale, do not normalize only the remainder of a
            # malformed or unsupported compound such as ``две хиљаде и пет``.
            return False
        # Keep the numeral and ``и по`` together: this is the spoken fractional
        # construction “and a half”, outside the supported integer grammar.
        if (
            words[end : end + 2] == ["и", "по"]
            and end + 1 < len(matches)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            return False
        following = cls._following_word_in_sentence(text, matches, end)
        parsed = cls._parse_number_words(words, start)
        if parsed is not None and parsed == (1, end) and following is not None:
            # Serbian ``jedan/jedna/jedno + noun`` can express an exact count
            # or an indefinite, article-like reading. Without syntax or
            # discourse information, keep that construction intact.
            return False
        if following is not None and cls._is_common_ordinal(following):
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
