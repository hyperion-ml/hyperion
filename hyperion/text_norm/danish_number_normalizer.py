"""Danish cardinal and numeric-expression normalization.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_DA.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_da.py
https://snl.no/danske_tall
https://literature.hpcalc.org/official/hp10biiplus-ug-da.pdf
https://ordnet.dk/ddo/ordbog/matche%20med/eksponent?def_id=21016392&entry_id=11010912
https://visitgreenland.com/plan-your-trip/currency-and-payment-in-greenland/
https://www.nationalbanken.dk/da/vores-arbejde/sedler-og-moenter/den-faeroeske-seddelserie
https://www.government.fo/en/foreign-relations/foreign-trade/
https://www.government.fo/en/foreign-relations/about-the-faroe-islands
https://ordnet.dk/ddo/ordbog/procent?entry_id=11040937

Supports cardinal integers through 999,999,999,999, signed values, comma
decimals, percentages, explicitly identified DKK amounts, and scientific
notation. Scientific expressions preserve the exponent and use a technical
``opløftet til eksponenten`` construction. The ambiguous ``kr`` marker is
accepted as DKK only with an explicit Denmark or Greenland locale. Explicit
``DKK`` is available independently of locale. Scientific percentages append
``procent`` to the scientific reading as a deterministic construction.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class DanishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Danish cardinal and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _NUMERIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?P<integer>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+))"
        r"(?:,(?P<fraction>\d+))?(?P<percent>%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,])"
    )
    _CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>DKK|kr\.?)\s*(?P<prefix_amount>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>DKK|kr\.?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _DKK_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*DKK\s*[+\-−]?"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*DKK)(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:DKK|EUR|€|kr\.?)"
        )
    )
    _units = (
        "nul",
        "et",
        "to",
        "tre",
        "fire",
        "fem",
        "seks",
        "syv",
        "otte",
        "ni",
    )
    _teens = (
        "ti",
        "elleve",
        "tolv",
        "tretten",
        "fjorten",
        "femten",
        "seksten",
        "sytten",
        "atten",
        "nitten",
    )
    _tens = {
        2: "tyve",
        3: "tredive",
        4: "fyrre",
        5: "halvtreds",
        6: "tres",
        7: "halvfjerds",
        8: "firs",
        9: "halvfems",
    }

    def __init__(self, currency_locale: str | None = None) -> None:
        """Initialize the Danish number normalizer.

        Args:
            currency_locale: Optional Danish language-country locale for
                Denmark, Greenland, or the Faroe Islands that resolves
                ``kr`` as DKK. A locale does not change handling of the
                explicit ``DKK`` code.
        """
        parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_kr_symbol = (
            len(parts) >= 2
            and parts[0] in {"da", "dan"}
            and parts[-1] in {"dk", "dnk", "gl", "grl", "fo", "fro"}
        )

    def __call__(self, text: str) -> str:
        """Convert supported Danish numeric expressions in text.

        Args:
            text: Text containing Danish numeric expressions.

        Returns:
            Text with supported values spelled in Danish.
        """
        currency_identifiers = r"DKK|EUR|€|kr\.?"
        if not self._accept_kr_symbol:
            currency_identifiers = r"DKK|EUR|€"
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, currency_identifiers, scale_pattern=r"million(?:er)?|milliard(?:er)?"
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._CURRENCY_PATTERN.sub(self._replace_currency, text)
        text = self._NUMERIC_PATTERN.sub(self._replace_numeric, text)
        return self.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported expressions while admitting Danish literals."""

        def supported(token: str) -> bool:
            scientific_percent = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
            if scientific_percent is not None:
                parts = self._scientific_components(scientific_percent.group("number"))
                return parts is not None and not (
                    len(parts[1]) > 1 and parts[1].startswith("0")
                )
            currency = self._CURRENCY_PATTERN.fullmatch(token)
            if currency:
                marker = currency.group("prefix") or currency.group("suffix")
                if marker.lower().startswith("kr") and not self._accept_kr_symbol:
                    return False
                amount = currency.group("prefix_amount") or currency.group(
                    "suffix_amount"
                )
                return self._parse_grouped_amount(amount, max_fraction=2) is not None
            numeric = self._NUMERIC_PATTERN.fullmatch(token)
            if numeric is not None and self._parse_numeric(numeric) is not None:
                return True
            parts = self._scientific_components(token)
            return parts is not None and not (
                len(parts[1]) > 1 and parts[1].startswith("0")
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            additional_pattern=regex.compile(
                rf"(?:{self._DKK_SCIENTIFIC_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=(
                    self._DKK_SCIENTIFIC_PATTERN.flags
                    | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                ),
            ),
        )

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append Danish ``procent`` to the existing scientific reading."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            parts = cls._scientific_components(number)
            if parts is None or (len(parts[1]) > 1 and parts[1].startswith("0")):
                return match.group()
            rendered = cls()._replace_scientific(
                cls._SCIENTIFIC_LITERAL_PATTERN.fullmatch(number)
            )
            return f"{rendered} procent"

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Danish comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render Danish scientific notation without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        mantissa_text = integer + ("," + fraction if fraction else "")
        mantissa_match = self._NUMERIC_PATTERN.fullmatch(sign + mantissa_text)
        if mantissa_match is None:
            return match.group()
        mantissa = self._replace_numeric(mantissa_match)
        if sign == "" and mantissa == "et":
            mantissa = "en"
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa} gange ti opløftet til eksponenten {exponent_words}"

    @staticmethod
    def _parse_grouped_amount(
        amount: str | None, *, max_fraction: int | None
    ) -> tuple[int, str | None] | None:
        if amount is None:
            return None
        integer, separator, fraction = amount.partition(",")
        grouping_marks = set(integer) & set(". \u00a0\u202f")
        if len(grouping_marks) > 1:
            return None
        if grouping_marks:
            mark = next(iter(grouping_marks))
            groups = integer.split(mark)
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 for group in groups[1:]
            ):
                return None
            integer = "".join(groups)
        if not integer.isdecimal() or (len(integer) > 1 and integer.startswith("0")):
            return None
        value = int(integer)
        if value > DanishDigitsToWordsNumberNormalizer.max_value:
            return None
        if separator and (
            not fraction.isdecimal()
            or (max_fraction is not None and len(fraction) > max_fraction)
        ):
            return None
        return value, fraction if separator else None

    @classmethod
    def _parse_numeric(cls, match: regex.Match[str]) -> tuple[int, str | None] | None:
        amount = match.group("integer")
        fraction = match.group("fraction")
        return cls._parse_grouped_amount(
            amount + ("," + fraction if fraction else ""), max_fraction=None
        )

    def _replace_numeric(self, match: regex.Match[str]) -> str:
        parsed = self._parse_numeric(match)
        if parsed is None:
            return match.group()
        value, fraction = parsed
        words = self._spell(value)
        if fraction is not None:
            fraction_words = (
                " ".join(self._units[int(digit)] for digit in fraction)
                if "0" in fraction
                else self._spell(int(fraction))
            )
            words = f"{words} komma {fraction_words}"
        if match.group("percent"):
            words += " procent"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    def _replace_currency(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_grouped_amount(amount, max_fraction=2)
        if parsed is None:
            return match.group()
        value, fraction = parsed
        words = "en krone" if value == 1 else f"{self._spell(value)} kroner"
        ore = int(fraction.ljust(2, "0")) if fraction else 0
        if ore:
            ore_words = "en" if ore == 1 else self._spell(ore)
            words = f"{words} og {ore_words} øre" if value else f"{ore_words} øre"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value - 10]
        tens, units = divmod(value, 10)
        if units == 0:
            return self._tens[tens]
        unit = "en" if units == 1 else self._units[units]
        return f"{unit}og{self._tens[tens]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "hundrede" if hundreds == 1 else f"{self._units[hundreds]} hundrede"
        if not remainder:
            return prefix
        remainder_words = "en" if remainder == 1 else self._under_hundred(remainder)
        return f"{prefix} og {remainder_words}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        scales = (
            (1_000_000_000, "milliard", "milliarder"),
            (1_000_000, "million", "millioner"),
            (1000, "tusinde", "tusinde"),
        )
        parts: list[str] = []
        remainder = value
        for scale, singular, plural in scales:
            count, remainder = divmod(remainder, scale)
            if not count:
                continue
            if scale == 1000:
                prefix = (
                    "et tusinde"
                    if count == 1 and remainder >= 100
                    else (
                        "tusinde"
                        if count == 1
                        else f"{self._under_thousand(count)} tusinde"
                    )
                )
            else:
                noun = singular if count == 1 else plural
                prefix = f"{'en' if count == 1 else self._spell(count)} {noun}"
            parts.append(prefix)
        if remainder:
            last_scale = next((scale for scale, _, _ in scales if value >= scale), 0)
            joiner = " og " if last_scale and remainder < 100 else " "
            remainder_words = (
                "en" if remainder == 1 else self._under_thousand(remainder)
            )
            parts.append(remainder_words)
            if len(parts) > 1 and joiner == " og ":
                parts[-2] += " og"
        return " ".join(parts) if parts else self._under_thousand(value)


class DanishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Danish cardinal words using unit-before-tens and scale grammar.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = DanishDigitsToWordsNumberNormalizer
    max_value = DanishDigitsToWordsNumberNormalizer.max_value
    _units = {
        "nul": 0,
        "et": 1,
        "en": 1,
        "to": 2,
        "tre": 3,
        "fire": 4,
        "fem": 5,
        "seks": 6,
        "syv": 7,
        "otte": 8,
        "ni": 9,
    }
    _teens = {
        "ti": 10,
        "elleve": 11,
        "tolv": 12,
        "tretten": 13,
        "fjorten": 14,
        "femten": 15,
        "seksten": 16,
        "sytten": 17,
        "atten": 18,
        "nitten": 19,
    }
    _tens = {
        "tyve": 20,
        "tredive": 30,
        "fyrre": 40,
        "halvtreds": 50,
        "tres": 60,
        "halvfjerds": 70,
        "firs": 80,
        "halvfems": 90,
    }
    _hundreds = {"hundrede": 100, "hundred": 100}
    _compound_units = {
        "en": 1,
        "to": 2,
        "tre": 3,
        "fire": 4,
        "fem": 5,
        "seks": 6,
        "syv": 7,
        "otte": 8,
        "ni": 9,
    }
    _scales = {
        "tusinde": (1_000, 0),
        "tusind": (1_000, 0),
        "million": (1_000_000, 1),
        "millioner": (1_000_000, -1),
        "milliard": (1_000_000_000, 1),
        "milliarder": (1_000_000_000, -1),
    }
    _number_words = (
        set(_units) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales) | {"og"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Danish cardinal."""
        if word in cls._number_words:
            return True
        return any(
            word.endswith("og" + tens)
            and word[: -(len(tens) + 2)] in cls._compound_units
            for tens in cls._tens
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Do not start a parse at ``og``, which is an ordinary conjunction."""
        return word != "og" and cls._is_number_word(word)

    @classmethod
    def _is_number_boundary_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Distinguish ordinary conjunctions from malformed scale linkers."""
        if (
            end + 1 < len(words)
            and words[end] == "og"
            and cls._is_number_word(words[end + 1])
        ):
            if any(word in cls._scales for word in words[start:end]):
                # Danish uses ``og`` before a final remainder below one
                # hundred, not before another hundred group after a scale.
                return False
            return True
        return super()._is_number_boundary_in_text(text, matches, words, start, end)

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        """Allow spaces and hyphens between Danish number-word tokens."""
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (gap.isspace() or gap in {"-", "‐", "‑"})

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Reject unsupported arithmetic and symbol contexts around cardinals."""
        if not all(
            (gap := text[matches[i - 1].end() : matches[i].start()]).isspace()
            or gap in {"-", "‐", "‑"}
            for i in range(start + 1, end)
        ):
            return False

        # Danish arithmetic commonly reads expressions as e.g. "to plus to er
        # fire", "ti delt med to", or "ni divideret med tre er lig med tre".
        # Keep each operand in these unsupported constructions unchanged.
        words = [match.group().lower() for match in matches]
        before = cls._previous_word_in_sentence(text, matches, start) or ""
        after = cls._following_word_in_sentence(text, matches, end) or ""
        if before in {"plus", "minus", "gange", "divideret", "delt"}:
            return False
        if after in {"plus", "minus", "gange", "divideret", "delt"}:
            return False
        if (
            before == "med"
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
            and words[start - 2]
            in {
                "divideret",
                "delt",
                "lig",
            }
        ):
            return False
        if (
            before == "med"
            and start >= 3
            and words[start - 2 : start] == ["lig", "med"]
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False
        if (
            after == "er"
            and end + 2 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
            and words[end + 1 : end + 3]
            == [
                "lig",
                "med",
            ]
        ):
            return False
        if (
            after == "lig"
            and end + 1 < len(words)
            and words[end + 1] == "med"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            return False
        if (
            after == "med"
            and end
            and words[end - 1] == "lig"
            and cls._tokens_share_sentence(text, matches, end - 1, end)
        ):
            return False
        if (
            after == "med"
            and end
            and words[end - 1] in {"divideret", "delt"}
            and cls._tokens_share_sentence(text, matches, end - 1, end)
        ):
            return False
        if before == "er" and any(
            word in {"plus", "minus", "gange", "divideret", "delt"}
            and cls._tokens_share_sentence(text, matches, index, start)
            for index, word in enumerate(
                words[max(0, start - 5) : start - 1], max(0, start - 5)
            )
        ):
            return False

        # Keep signed values, arithmetic expressions, and adjacent currency or
        # percent expressions intact; these have separate normalization rules.
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int):
        """Parse a Danish unit, teen, or unit-before-tens expression.

        Args:
            words: Normalized tokens in the current phrase.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no expression
            starts at ``start``.
        """
        if start >= len(words):
            return None
        word = words[start]

        # Accept orthographic or ASR-separated versions such as
        # ``otte-og-halvtreds`` alongside the closed ``otteoghalvtreds``.
        if (
            start + 2 < len(words)
            and words[start] in cls._units
            and words[start + 1] == "og"
            and words[start + 2] in cls._tens
        ):
            unit = cls._units[words[start]]
            if 1 <= unit <= 9:
                return unit + cls._tens[words[start + 2]], start + 3

        direct = cls._units.get(word)
        if direct is not None:
            return direct, start + 1
        direct = cls._teens.get(word, cls._tens.get(word))
        if direct is not None:
            return direct, start + 1
        for tens, tens_value in sorted(
            cls._tens.items(), key=lambda item: -len(item[0])
        ):
            if word.endswith("og" + tens):
                unit = cls._compound_units.get(word[: -(len(tens) + 2)])
                if unit is not None:
                    return unit + tens_value, start + 1

        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a Danish cardinal group below one thousand.

        Args:
            words: Normalized tokens in the current phrase.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no group starts
            at ``start``.
        """
        if start >= len(words):
            return None
        if words[start] in cls._hundreds:
            value, end = 100, start + 1
        else:
            prefix = cls._parse_under_hundred(words, start)
            if prefix is None:
                return None
            coefficient, coefficient_end = prefix
            if (
                coefficient_end >= len(words)
                or words[coefficient_end] not in cls._hundreds
            ):
                return prefix
            if not 1 <= coefficient <= 9:
                return None
            if coefficient == 1 and words[start] != "et":
                return None
            value, end = coefficient * 100, coefficient_end + 1

        if end < len(words) and words[end] == "og":
            remainder = cls._parse_under_hundred(words, end + 1)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                return value + remainder[0], remainder[1]
        remainder = cls._parse_under_hundred(words, end)
        if remainder is not None:
            if remainder[0] == 0:
                return None
            return value + remainder[0], remainder[1]
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Danish cardinal expression with descending scales.

        Args:
            words: Normalized tokens in the current punctuation-bounded span.
            start: Index of the first candidate number word.

        Returns:
            The integer and exclusive end index, or ``None`` for invalid or
            ambiguous input.
        """
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] in {"tusinde", "tusind"}:
                scale, _ = cls._scales[words[index]]
                if scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                saw_scale = True
                index += 1
                if index < len(words) and words[index] == "og":
                    remainder = cls._parse_under_hundred(words, index + 1)
                    if remainder is not None:
                        total += remainder[0]
                        index = remainder[1]
                        break
                continue

            parsed = cls._parse_under_thousand(words, index)
            if parsed is None:
                break
            group, end = parsed

            if end < len(words) and words[end] in cls._scales:
                scale_word = words[end]
                scale, agreement = cls._scales[scale_word]
                if group == 0 or scale >= previous_scale:
                    return None
                if agreement == 1 and group != 1:
                    return None
                if agreement == -1 and group == 1:
                    return None
                if scale == 1_000 and group > 999:
                    return None
                if group == 1 and scale in {1_000_000, 1_000_000_000}:
                    if words[index] != "en":
                        return None
                if group == 1 and scale == 1_000 and words[index] != "et":
                    return None
                total += group * scale
                previous_scale = scale
                saw_scale = True
                index = end + 1
                # The paired reverse renderer and SNL examples use ``og``
                # before a final remainder below one hundred.
                if index < len(words) and words[index] == "og":
                    remainder = cls._parse_under_hundred(words, index + 1)
                    if remainder is not None:
                        if remainder[0] >= 100:
                            return None
                        total += remainder[0]
                        index = remainder[1]
                        break
                continue

            if saw_scale:
                if group == 0 or group >= previous_scale:
                    return None
                total += group
                index = end
            elif group == 1 and end == start + 1:
                # ``en`` and ``et`` can be articles; preserve bare occurrences.
                return None
            else:
                total += group
                index = end
            break

        if index == start or total > cls.max_value:
            return None
        return total, index
