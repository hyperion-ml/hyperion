"""Georgian cardinal and numeric expression normalizers.

References:
https://www.omniglot.com/language/numbers/georgian.htm
https://en.wikipedia.org/wiki/Georgian_numerals
https://easygeorgian.com/blog/numbers-in-georgian/
https://mes.gov.ge/uploads/griphireba/dackebiti-safexuri/pedagogika/6%20KL%20MASWAVLEBLIS%20WIGNI.pdf
https://nbg.gov.ge/en/georgian-money/georgian-lari

The digit-to-words converter supports cardinals through 999,999,999,999,
comma decimals through three fractional places, signs, percentages, and
explicit GEL/lari amounts with up to two tetri digits, and scientific notation
with comma mantissas and signed exponents. Explicit GEL/₾ scientific amounts
append ``ლარი`` to the scientific reading, and scientific percentages append
``პროცენტი``; these are deterministic scoring compositions that preserve
rather than evaluate the exponent. Currency-attached scientific percentages,
ordinals, and other currencies remain unchanged.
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

_GEORGIAN_UNDER_TWENTY = (
    "ნული",
    "ერთი",
    "ორი",
    "სამი",
    "ოთხი",
    "ხუთი",
    "ექვსი",
    "შვიდი",
    "რვა",
    "ცხრა",
    "ათი",
    "თერთმეტი",
    "თორმეტი",
    "ცამეტი",
    "თოთხმეტი",
    "თხუთმეტი",
    "თექვსმეტი",
    "ჩვიდმეტი",
    "თვრამეტი",
    "ცხრამეტი",
)
_GEORGIAN_TWENTIES = {20: "ოცი", 40: "ორმოცი", 60: "სამოცი", 80: "ოთხმოცი"}
_GEORGIAN_HUNDREDS = {
    100: "ასი",
    200: "ორასი",
    300: "სამასი",
    400: "ოთხასი",
    500: "ხუთასი",
    600: "ექვსასი",
    700: "შვიდასი",
    800: "რვაასი",
    900: "ცხრაასი",
}
_GEORGIAN_SCALES = {
    "ათასი": 1_000,
    "ათას": 1_000,
    "მილიონი": 1_000_000,
    "მილიონ": 1_000_000,
    "მილიარდი": 1_000_000_000,
}
# Independent examples spell this coefficient ``ხუთი`` before thousand
# scales. Keep the bare stem in the token set so an unverified stem + scale
# phrase is preserved as a whole instead of converting the scale by itself.
_GEORGIAN_UNVERIFIED_SCALE_STEMS = {"ხუთ"}


def _georgian_under_hundred(value: int) -> str:
    """Render one Georgian sub-hundred form from its productive grammar."""
    if value < 20:
        return _GEORGIAN_UNDER_TWENTY[value]
    base = value // 20 * 20
    prefix = _GEORGIAN_TWENTIES[base]
    remainder = value - base
    if not remainder:
        return prefix
    return prefix[:-1] + "და" + _georgian_under_hundred(remainder)


_GEORGIAN_UNDER_HUNDRED = {
    _georgian_under_hundred(value): value for value in range(100)
}
_GEORGIAN_HUNDRED_PREFIXES = {
    word[:-1]: value for value, word in _GEORGIAN_HUNDREDS.items()
}
_GEORGIAN_HUNDREDS_BY_WORD = {word: value for value, word in _GEORGIAN_HUNDREDS.items()}
_GEORGIAN_NUMBER_WORDS = (
    set(_GEORGIAN_UNDER_HUNDRED)
    | set(_GEORGIAN_HUNDREDS.values())
    | set(_GEORGIAN_HUNDRED_PREFIXES)
    | _GEORGIAN_UNVERIFIED_SCALE_STEMS
    | set(_GEORGIAN_SCALES)
)

_GEORGIAN_GROUPED_INTEGER = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
_GEORGIAN_NUMERIC_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−\p{{Sc}}])"
    rf"(?P<sign>[+\-−]?)(?P<integer>{_GEORGIAN_GROUPED_INTEGER})"
    r"(?:,(?P<fraction>\d{1,3}))?(?P<percent>[%％])?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−\p{Sc}]|[.,]\d)"
)
_GEORGIAN_CURRENCY_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    rf"(?P<sign>[+\-−]?)(?:(?P<prefix>(?i:GEL)|₾)\s*"
    rf"(?P<prefix_number>{_GEORGIAN_GROUPED_INTEGER}(?:,\d{{1,2}})?)|"
    rf"(?P<suffix_number>{_GEORGIAN_GROUPED_INTEGER}(?:,\d{{1,2}})?)\s*"
    r"(?P<suffix>(?i:GEL)|₾|ლარი|ლარის|თეთრი))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)"
)
_GEORGIAN_CURRENCY_CANDIDATE = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    rf"[+\-−]?(?:(?:GEL|₾)\s*[+\-−]?\s*{_GEORGIAN_GROUPED_INTEGER}(?:,\d+)?|"
    rf"{_GEORGIAN_GROUPED_INTEGER}(?:,\d+)?\s*(?:GEL|₾|ლარი|ლარის|თეთრი))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_GEORGIAN_CURRENCY_SCIENTIFIC = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
    r"(?P<prefix_sign>[+\-−]?)(?P<prefix>(?i:GEL)|₾)\s*"
    r"(?P<prefix_number>\p{Nd}+(?:,\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
    r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
    r"(?P<suffix_number>[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
    r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
    r"(?P<suffix>(?i:GEL)|₾))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
    flags=regex.IGNORECASE,
)


class GeorgianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Georgian cardinals and validated numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:,\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:GEL|₾)\s*"
        rf"[+\-−]?\s*{_SCIENTIFIC_NUMBER}%|[+\-−]?{_SCIENTIFIC_NUMBER}"
        r"\s*(?:GEL|₾)%|[+\-−]?"
        rf"{_SCIENTIFIC_NUMBER}%\s*(?:GEL|₾))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _under_twenty = _GEORGIAN_UNDER_TWENTY
    _twenties = ("", "ოცი", "ორმოცი", "სამოცი", "ოთხმოცი")
    _hundreds = ("", *_GEORGIAN_HUNDREDS.values())
    _fraction_denominators = {1: "მეათედი", 2: "მეასედი", 3: "მეათასედი"}

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with integers spelled in Georgian script.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"GEL|₾|ლარი"
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_currency_scientific(text)
        text = _GEORGIAN_CURRENCY_PATTERN.sub(self._replace_currency, text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = _GEORGIAN_NUMERIC_PATTERN.sub(self._replace_numeric, text)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_numeric(cls, token: str) -> tuple[int, str | None, str, str] | None:
        match = _GEORGIAN_NUMERIC_PATTERN.fullmatch(token)
        if match is None:
            match = regex.fullmatch(
                rf"(?P<sign>[+\-−]?)(?P<integer>{_GEORGIAN_GROUPED_INTEGER})"
                r"(?:,(?P<fraction>\d{1,3}))?",
                token,
            )
        if match is None:
            return None
        digits = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        try:
            digits = "".join(str(unicodedata.decimal(char)) for char in digits)
            value = int(digits)
        except (ValueError, TypeError):
            return None
        if value > cls.max_value or (len(digits) > 1 and digits.startswith("0")):
            return None
        return (
            value,
            match.group("fraction"),
            match.group("sign") or "",
            match.groupdict().get("percent") or "",
        )

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        if cls._is_supported_currency_scientific(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, fraction_digits, _, _ = scientific
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 3
            )
        currency = _GEORGIAN_CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            amount = currency.group("prefix_number") or currency.group("suffix_number")
            return (
                cls._parse_numeric((currency.group("sign") or "") + amount) is not None
            )
        return _GEORGIAN_NUMERIC_PATTERN.fullmatch(token) is not None and (
            cls._parse_numeric(token) is not None
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Georgian scientific notation without evaluating the power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        return (
            not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            and len(fraction_digits) <= 3
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Georgian scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            words = self._render_scientific_expression(number)
            return f"{words} პროცენტი" if words is not None else token

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a Georgian reading of a scientific-notation literal."""
        rendered = self._render_scientific_expression(match.group())
        return rendered if rendered is not None else match.group()

    def _render_scientific_expression(self, token: str) -> str | None:
        """Render one supported Georgian scientific literal."""
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_expression(token):
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._render_numeric(
            int(integer_digits), fraction_digits or None, sign
        )
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"მინუს {exponent}"
        elif exponent_sign == "+":
            exponent = f"პლუს {exponent}"
        # The sourced reading pattern is a mantissa multiplied by ten to a
        # power. The technical exponent label gives one deterministic reading
        # without inventing ordinal inflection for arbitrary exponent values.
        return f"{mantissa} გამრავლებული ათზე ხარისხის მაჩვენებელი {exponent}"

    @classmethod
    def _currency_scientific_components(cls, token: str) -> str | None:
        """Extract a valid scientific literal from an explicit GEL amount."""
        match = _GEORGIAN_CURRENCY_SCIENTIFIC.fullmatch(token)
        if match is None:
            return None
        if match.group("prefix"):
            number = (match.group("prefix_sign") or "") + match.group("prefix_number")
        else:
            number = match.group("suffix_number")
        parts = cls._scientific_components(number)
        if (
            parts is None
            or (len(parts[1]) > 1 and parts[1].startswith("0"))
            or len(parts[2]) > 3
        ):
            return None
        return number

    @classmethod
    def _is_supported_currency_scientific(cls, token: str) -> bool:
        return cls._currency_scientific_components(token) is not None

    def _replace_currency_scientific(self, text: str) -> str:
        """Spell explicit GEL scientific amounts and retain their unit."""

        def replace(match: regex.Match[str]) -> str:
            number = self._currency_scientific_components(match.group())
            if number is None:
                return match.group()
            words = self._render_scientific_expression(number)
            return f"{words} ლარი" if words is not None else match.group()

        return _GEORGIAN_CURRENCY_SCIENTIFIC.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numbers and admit validated Georgian forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{_GEORGIAN_CURRENCY_CANDIDATE.pattern}|"
                rf"{_GEORGIAN_CURRENCY_SCIENTIFIC.pattern}|"
                rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE.pattern})",
                flags=_GEORGIAN_CURRENCY_CANDIDATE.flags
                | _GEORGIAN_CURRENCY_SCIENTIFIC.flags
                | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE.flags,
            ),
        )

    def _render_numeric(
        self, value: int, fraction: str | None, sign: str, percent: str = ""
    ) -> str:
        words = self._spell(value)
        if fraction is not None:
            fractional_value = int(
                "".join(str(unicodedata.decimal(char)) for char in fraction)
            )
            words += (
                f" მთელი {self._spell(fractional_value)} "
                f"{self._fraction_denominators[len(fraction)]}"
            )
        if percent:
            words += " პროცენტი"
        if sign in {"-", "−"}:
            words = "მინუს " + words
        elif sign == "+":
            words = "პლუს " + words
        return words

    def _replace_numeric(self, match: regex.Match[str]) -> str:
        parsed = self._parse_numeric(match.group())
        return match.group() if parsed is None else self._render_numeric(*parsed)

    def _replace_currency(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_number") or match.group("suffix_number")
        parsed = self._parse_numeric((match.group("sign") or "") + amount)
        if parsed is None:
            return match.group()
        value, fraction, sign, _ = parsed
        if match.group("suffix") == "თეთრი":
            if fraction is not None:
                return match.group()
            words = self._spell(value) + " თეთრი"
            if sign in {"-", "−"}:
                words = "მინუს " + words
            elif sign == "+":
                words = "პლუს " + words
            return words
        major = self._spell(value)
        minor = ""
        if fraction is not None:
            minor_value = int(fraction.ljust(2, "0"))
            if minor_value:
                minor = self._spell(minor_value) + " თეთრი"
        if value == 0 and minor:
            words = minor
        elif value and minor:
            words = f"{major} ლარი და {minor}"
        else:
            words = f"{major} ლარი"
        if sign in {"-", "−"}:
            words = "მინუს " + words
        elif sign == "+":
            words = "პლუს " + words
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._under_twenty[value]
        twenties, remainder = divmod(value, 20)
        prefix = self._twenties[twenties]
        if not remainder:
            return prefix
        return prefix[:-1] + "და" + self._under_twenty[remainder]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = self._hundreds[hundreds]
        if not remainder:
            return prefix
        return prefix[:-1] + " " + self._under_hundred(remainder)

    def _below_million(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        thousands, remainder = divmod(value, 1000)
        if thousands == 1:
            prefix = "ათასი" if not remainder else "ათას"
        else:
            scale = "ათასი" if not remainder else "ათას"
            prefix = self._under_thousand(thousands) + " " + scale
        return (
            prefix if not remainder else prefix + " " + self._under_thousand(remainder)
        )

    def _below_billion(self, value: int) -> str:
        if value < 1_000_000:
            return self._below_million(value)
        millions, remainder = divmod(value, 1_000_000)
        prefix = self._under_thousand(millions) + " მილიონი"
        return (
            prefix if not remainder else prefix + " " + self._below_million(remainder)
        )

    def _spell(self, value: int) -> str:
        if value < 1_000_000:
            return self._below_million(value)
        if value < 1_000_000_000:
            return self._below_billion(value)
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = self._under_thousand(billions) + " მილიარდი"
        return (
            prefix if not remainder else prefix + " " + self._below_billion(remainder)
        )


class GeorgianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Georgian cardinals using vigesimal and scale composition.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal value accepted by this parser.
    """

    digits_to_words_normalizer_class = GeorgianDigitsToWordsNumberNormalizer
    max_value = GeorgianDigitsToWordsNumberNormalizer.max_value
    _unsupported_number_context_words = frozenset(
        {
            "პირველი",
            "მეორე",
            "მესამე",
            "მეოთხე",
            "მეხუთე",
            "მეექვსე",
            "მეშვიდე",
            "მერვე",
            "მეცხრე",
            "მეათე",
            "მეთერთმეტე",
            "ოცდამეხუთე",
        }
    )

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in _GEORGIAN_NUMBER_WORDS

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _GEORGIAN_HUNDREDS_BY_WORD:
            value = _GEORGIAN_HUNDREDS_BY_WORD[word]
            end = start + 1
            if end < len(words) and words[end] in _GEORGIAN_UNDER_HUNDRED:
                remainder = _GEORGIAN_UNDER_HUNDRED[words[end]]
                if remainder == 0:
                    return None
                value += remainder
                end += 1
            return value, end
        if word in _GEORGIAN_HUNDRED_PREFIXES:
            value = _GEORGIAN_HUNDRED_PREFIXES[word]
            end = start + 1
            if end >= len(words) or words[end] not in _GEORGIAN_UNDER_HUNDRED:
                return None
            remainder = _GEORGIAN_UNDER_HUNDRED[words[end]]
            if remainder == 0:
                return None
            return value + remainder, end + 1
        value = _GEORGIAN_UNDER_HUNDRED.get(word)
        return None if value is None else (value, start + 1)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start < len(words) and words[start] == "ათასი":
            return 1_000, start + 1
        if start < len(words) and words[start] == "ათას":
            total, end, previous_scale, group = 1_000, start + 1, 1_000, 0
            remainder = cls._parse_group(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                group, end = remainder
        else:
            first = cls._parse_group(words, start)
            if first is None:
                return None
            total, end, previous_scale, group = (
                0,
                first[1],
                1_000_000_000_000,
                first[0],
            )
            if group == 0:
                return 0, end

        while end < len(words) and words[end] in _GEORGIAN_SCALES:
            scale = _GEORGIAN_SCALES[words[end]]
            if scale >= previous_scale or group == 0:
                return None
            total += group * scale
            previous_scale = scale
            end += 1
            if end == len(words):
                return (total, end) if total <= cls.max_value else None
            if words[end] in _GEORGIAN_SCALES:
                group = 1
                continue
            parsed = cls._parse_group(words, end)
            if parsed is None or parsed[0] == 0:
                return None
            group, end = parsed

        value = total + group
        return (value, end) if value <= cls.max_value else None

    @classmethod
    def _parse_group(cls, words: list[str], start: int) -> tuple[int, int] | None:
        return cls._parse_under_thousand(words, start)
