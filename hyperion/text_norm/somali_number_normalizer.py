"""Standard Somali cardinal number words.

References:
https://qaamuus.net/somali-numbers-and-counting/
https://morgannilsson.se/LearnersSomaliGrammar.pdf
https://www.somalilanguagecentre.co.uk/learn
https://arcadia.sba.uniroma3.it/bitstream/2307/5859/3/Somali%20Grammar_Vol.1_Warner.pdf
https://www.morgannilsson.se/BeginnersSomaliGrammar.Aug2023.pdf
https://www.somalilandlaw.com/xeerka_baananka_islaamiga_ah.pdf
https://bankofsomaliland.com/about

Supports nonnegative cardinal integers through 999,999,999,999. The
units-first form is used for compounds, consistent with common standard
examples. The forward parser also recognizes independently attested tens-first
forms and selected spelling variants. Digit sequences and non-cardinal forms
are preserved.
"""

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class SomaliDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Expand validated Somali cardinal and basic numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _EXPRESSION_PATTERN = regex.compile(
        r"(?<![\w\p{M}.,/:+\-$€£¥₹])"
        r"(?P<sign_before>[+\-−]?)"
        r"(?:(?P<currency>USD|US\$|SOS|DJF|ETB|KES|SLSH)\s*"
        r"(?P<sign_after_currency>[+\-−]?)\s*)?"
        r"(?P<number>(?:\d+(?:\.\d+)?|\.\d+))"
        r"(?P<percent>\s*%)?"
        r"(?:\s*(?P<currency_suffix>USD|US\$|SOS|DJF|ETB|KES|SLSH))?"
        r"(?![\w\p{M},/:+\-]|\.(?:\p{Nd}|[%％]))",
        regex.IGNORECASE,
    )
    _units = (
        "eber",
        "kow",
        "laba",
        "saddex",
        "afar",
        "shan",
        "lix",
        "toddoba",
        "siddeed",
        "sagaal",
    )
    _teens = {
        10: "toban",
        11: "kow iyo toban",
        12: "laba iyo toban",
        13: "saddex iyo toban",
        14: "afar iyo toban",
        15: "shan iyo toban",
        16: "lix iyo toban",
        17: "toddoba iyo toban",
        18: "siddeed iyo toban",
        19: "sagaal iyo toban",
    }
    _tens = {
        20: "labaatan",
        30: "soddon",
        40: "afartan",
        50: "konton",
        60: "lixdan",
        70: "toddobaatan",
        80: "siddeetan",
        90: "sagaashan",
    }
    _scales = (
        (1_000_000_000, "bilyan", "hal bilyan"),
        (1_000_000, "milyan", "hal milyan"),
        (1_000, "kun", "kun"),
    )

    def __call__(self, text: str) -> str:
        """Expand sourced Somali cardinal, decimal, signed, percent, and USD forms.

        Args:
            text: Transcript text containing numeric expressions.

        Returns:
            Text with supported cardinal integers written in Somali.
        """
        text = text.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
        )
        text = self._replace_scientific_percentages(text)
        text = self._replace_scientific_expressions(text)
        return self._EXPRESSION_PATTERN.sub(self._replace_expression, text)

    def _is_supported_scientific_percentage(self, token: str) -> bool:
        """Check scientific percentages against Somali renderer limits."""
        match = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return match is not None and (
            self._render_scientific_percentage(match.group("number"))
            != match.group("number")
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render validated scientific percentages with Somali ``boqolkiiba``."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percentage,
            self._render_scientific_percentage,
            "",
        )

    def _render_scientific_percentage(self, token: str) -> str:
        """Render a scientific percentage using Somali's prefix construction."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign = parts[0]
        unsigned_token = token[1:] if sign else token
        scientific_words = self._render_scientific_token(unsigned_token)
        if scientific_words == unsigned_token:
            return token
        return f"{self._sign_word(sign)}boqolkiiba {scientific_words}"

    def _replace_scientific_expressions(self, text: str) -> str:
        """Expand bare scientific literals, leaving unvalidated attachments intact."""

        def replace(match: regex.Match[str]) -> str:
            prefix = text[: match.start()]
            suffix = text[match.end() :]
            if regex.search(
                r"(?:USD|SOS|DJF|ETB|KES|SLSH|\p{Sc})\s*$",
                prefix,
                flags=regex.IGNORECASE,
            ) or regex.match(
                r"\s*(?:USD|SOS|DJF|ETB|KES|SLSH|\p{Sc}|%)",
                suffix,
                flags=regex.IGNORECASE,
            ):
                return match.group()
            return self._replace_scientific(match)

        return BaseNumberNormalizer._replace_scientific_expressions(text, replace)

    def _replace_expression(self, match: regex.Match[str]) -> str:
        token = match.group()
        currency = (
            match.group("currency") or match.group("currency_suffix") or ""
        ).upper()
        if currency == "US$":
            currency = "USD"
        if match.group("currency") and match.group("currency_suffix"):
            return token
        sign_before = match.group("sign_before") or ""
        sign_after_currency = match.group("sign_after_currency") or ""
        if sign_before and sign_after_currency:
            return token
        sign = sign_before or sign_after_currency
        number = match.group("number")
        is_percent = match.group("percent") is not None
        integer_part = number.partition(".")[0]
        if len(integer_part) > 1 and integer_part.startswith("0"):
            return token

        if currency and currency not in {"USD", "SOS", "DJF", "ETB", "KES", "SLSH"}:
            return token

        if currency == "SLSH":
            # Whole-unit wording composes the university grammar's "shan
            # shilin" amount phrase with the official Somali legal form
            # "shilin Somaliland". No decimal subdivision is inferred.
            if "." in number or is_percent:
                return token
            value = self._integer_words(number)
            if value is None:
                return token
            if number.lstrip("0") == "1":
                value = "hal"
            if value == "toban milyan":
                amount_words = "toban milyan oo shilin Somaliland ah"
            else:
                amount_words = f"{value} shilin Somaliland"
            return f"{self._sign_word(sign)}{amount_words}"

        if currency in {"ETB", "KES"} and "." in number:
            major, _, fraction = number.partition(".")
            if not major or len(fraction) not in {1, 2} or is_percent:
                return token
            minor_value = int(fraction.ljust(2, "0"))
            major_words = self._integer_words(major)
            if major_words is None:
                return token
            if major.lstrip("0") == "1":
                major_words = "hal"
            currency_name = "birr" if currency == "ETB" else "shilingka Kenya"
            result = f"{self._sign_word(sign)}{major_words} {currency_name}"
            if minor_value:
                minor_words = self._integer_words(str(minor_value))
                if minor_words is None:
                    return token
                if minor_value == 1:
                    minor_words = "hal"
                result += f" iyo {minor_words} senti"
            return result

        if currency in {"SOS", "DJF", "ETB", "KES"}:
            if is_percent:
                return token
            if "." in number:
                major, _, fraction = number.partition(".")
                # Somalia's shilling is divided into 100 senti. Preserve
                # other precision instead of rounding it.
                if currency != "SOS" or not major or len(fraction) not in {1, 2}:
                    return token
                minor_value = int(fraction.ljust(2, "0"))
            else:
                major = number
                minor_value = 0
            value = self._integer_words(major)
            if value is None:
                return token
            if major.lstrip("0") == "1":
                value = "hal"
            currency_name = {
                "SOS": "shilin",
                "DJF": "faranka Jabuuti",
                "ETB": "birr",
                "KES": "shilingka Kenya",
            }[currency]
            result = f"{self._sign_word(sign)}{value} {currency_name}"
            if minor_value:
                minor_words = self._integer_words(str(minor_value))
                if minor_words is None:
                    return token
                if minor_value == 1:
                    minor_words = "hal"
                result += f" iyo {minor_words} senti"
            return result

        if currency == "USD":
            if is_percent:
                return token
            major, dot, minor = number.partition(".")
            if dot and (len(minor) > 2 or not minor):
                return token
            major_words = self._integer_words(major or "0")
            if major_words is None:
                return token
            if (major or "0").lstrip("0") == "1":
                major_words = "hal"
            result = f"{self._sign_word(sign)}{major_words} doolar"
            if dot and int(minor or "0"):
                minor_words = self._integer_words(str(int(minor)))
                if minor_words is None:
                    return token
                if int(minor) == 1:
                    minor_words = "hal"
                result += f" iyo {minor_words} senti"
            return result

        integer, dot, fraction = number.partition(".")
        integer_words = self._integer_words(integer or "0")
        if integer_words is None:
            return token
        if dot:
            if len(fraction) > 18:
                return token
            fractional_words = " ".join(self._units[int(digit)] for digit in fraction)
            integer_words += f" dhibic {fractional_words}"
        if is_percent:
            integer_words = f"boqolkiiba {integer_words}"
        return f"{self._sign_word(sign)}{integer_words}"

    def _is_supported_expression(self, token: str) -> bool:
        """Return whether a rich numeric token will actually be converted."""
        if self._is_supported_scientific_percentage(token):
            return True
        if self._scientific_components(token) is not None:
            return True
        match = self._EXPRESSION_PATTERN.fullmatch(token)
        return match is not None and self._replace_expression(match) != token

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Somali scientific notation without evaluating it."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation with sourced Somali math vocabulary.

        The phrase is a deterministic scoring convention assembled from
        Somali terms for multiplication and powers; it does not evaluate the
        exponent or claim to be the only natural spoken construction.
        """
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render a validated scientific literal without evaluating it."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return token
        mantissa = integer_digits + ("." + fraction_digits if fraction_digits else "")
        mantissa_match = self._EXPRESSION_PATTERN.fullmatch(mantissa)
        if mantissa_match is None:
            return token
        mantissa_words = self._replace_expression(mantissa_match)
        if sign in {"-", "−"}:
            mantissa_words = "taban " + mantissa_words
        elif sign == "+":
            mantissa_words = "togan " + mantissa_words
        exponent_words = self._integer_words(exponent_digits)
        if exponent_words is None:
            return token
        if exponent_sign in {"-", "−"}:
            exponent_words = "taban " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "togan " + exponent_words
        return f"{mantissa_words} lagu dhuftay toban la jibaaray {exponent_words}"

    @staticmethod
    def _sign_word(sign: str) -> str:
        if sign in {"-", "−"}:
            return "taban "
        if sign == "+":
            return "togan "
        return ""

    def _integer_words(self, digits: str) -> str | None:
        significant = digits.lstrip("0") or "0"
        if len(significant) > len(str(self.max_value)):
            return None
        value = int(significant)
        return self._spell(value) if value <= self.max_value else None

    def _replace_digits(self, match: regex.Match[str]) -> str:
        token = match.group()
        significant = token.lstrip("0") or "0"
        if len(significant) > len(str(self.max_value)):
            return token
        value = int(significant)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        tens = value // 10 * 10
        unit = value % 10
        if not unit:
            return self._tens[tens]
        return f"{self._units[unit]} iyo {self._tens[tens]}"

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "boqol" if hundreds == 1 else f"{self._units[hundreds]} boqol"
        if not remainder:
            return prefix
        return f"{prefix} iyo {self._under_hundred(remainder)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._units[0]
        parts = []
        for scale, scale_word, singular in self._scales:
            group, value = divmod(value, scale)
            if not group:
                continue
            if scale == 1_000 and group == 1:
                parts.append(singular)
            elif group == 1:
                parts.append(singular)
            else:
                parts.append(f"{self._under_thousand(group)} {scale_word}")
        if value:
            parts.append(self._under_thousand(value))
        return " iyo ".join(parts)


class SomaliWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Somali cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = SomaliDigitsToWordsNumberNormalizer
    max_value = SomaliDigitsToWordsNumberNormalizer.max_value

    _units = {
        "kow": 1,
        "laba": 2,
        "labo": 2,
        "saddex": 3,
        "seddex": 3,
        "afar": 4,
        "shan": 5,
        "lix": 6,
        "toddoba": 7,
        "toddobo": 7,
        "siddeed": 8,
        "sagaal": 9,
    }
    _teens = {"toban": 10}
    _tens = {
        "labaatan": 20,
        "soddon": 30,
        "afartan": 40,
        "konton": 50,
        "lixdan": 60,
        "toddobaatan": 70,
        "siddeetan": 80,
        "sagaashan": 90,
    }
    _scales = {
        "kun": 1_000,
        "milyan": 1_000_000,
        "malyuun": 1_000_000,
        "bilyan": 1_000_000_000,
    }
    _connectors = {"iyo", "yo"}
    _unsupported_context = {
        # Ordinal and non-cardinal constructions must not be partially reduced.
        "koowaad",
        "kowaaad",
        "labaad",
        "saddexaad",
        "afraad",
        "afaraad",
        "shanaad",
        "lixaad",
        "siddeedaad",
        "sagaalaad",
        "tobnaad",
        "meelood",
        "doolar",
        "dollar",
        "shilin",
        "senti",
        "sent",
        "nus",
        "badh",
        "bar",
        "rubuc",
        "rubac",
        "boqolkiiba",
        "dhibic",
        "komma",
        "oo",
        # Gregorian month names from Qaamuus's dates section. Protect a
        # cardinal immediately before or after them from partial date parsing.
        "janaayo",
        "febraayo",
        "maarso",
        "abriil",
        "maajo",
        "juun",
        "juunyo",
        "luulyo",
        "luuliyo",
        "agoosto",
        "sebteembar",
        "sebtembar",
        "oktoobar",
        "nofeembar",
        "diseembar",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word == "eber"
            or word == "boqol"
            or word == "hal"
            or word in cls._units
            or word in cls._teens
            or word in cls._tens
            or word in cls._scales
            or word in cls._connectors
            or word in cls._unsupported_context
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in cls._connectors and cls._is_number_word(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Keep two cardinals joined by ordinary ``iyo`` from becoming a sum."""
        if (
            words[start] == "toban"
            and end == start + 1
            and words[end : end + 2] == ["iyo", "kow"]
        ):
            # Without a following count noun, the 10 + 1 reading is ambiguous.
            return False
        return (
            end + 1 < len(words)
            and words[end] in cls._connectors
            and cls._is_number_word(words[end + 1])
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[regex.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Reject spans adjacent to unsupported Somali number constructions.

        The shared scanner deliberately treats punctuation as an expression
        boundary. Inspect neighboring source tokens here so punctuation does
        not allow a decimal, fraction, currency, or ordinal phrase to be
        partially converted.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        before = cls._previous_word_in_sentence(text, matches, start) or ""
        after = cls._following_word_in_sentence(text, matches, end) or ""
        before_before = ""
        if start > 1 and cls._tokens_share_sentence(
            text, matches, start - 2, start - 1
        ):
            before_before = cls._normalize_word(matches[start - 2].group())
        after_after = ""
        if end + 1 < len(matches) and cls._tokens_share_sentence(
            text, matches, end - 1, end + 1
        ):
            after_after = cls._normalize_word(matches[end + 1].group())
        after_after_after = (
            cls._normalize_word(matches[end + 2].group())
            if end + 2 < len(matches)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
            else ""
        )
        if before in cls._unsupported_context or after in cls._unsupported_context:
            return False
        # The Somali numbers guide gives ``Waxaan dhashay 2000`` as a birth
        # year and recommends reading 2000 as ``laba kun``. Keep a spoken
        # year after ``dhashay`` intact; ordinary quantities after the verb
        # (for example, a number of children) remain eligible for conversion.
        parsed = cls._parse_number_words(words, start)
        sentence_start = cls._sentence_start_offset(text, matches[start].start())
        sentence_prefix = [
            cls._normalize_word(match.group())
            for match in matches[:start]
            if match.start() >= sentence_start
        ]
        birth_verb = next(
            (
                index
                for index in range(len(sentence_prefix) - 1, -1, -1)
                if sentence_prefix[index] == "dhashay"
            ),
            None,
        )
        if birth_verb is not None:
            year_prefix = sentence_prefix[birth_verb + 1 :]
            year_scales = {"kun", "milyan", "bilyan"}
            if ("dhashay" == before and parsed is not None and parsed[0] >= 1000) or (
                year_prefix
                and year_scales.intersection(year_prefix)
                and all(cls._is_number_word(word) for word in year_prefix)
            ):
                return False
        if (
            before in cls._connectors
            and before_before in cls._unsupported_context
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False
        if (
            after in cls._connectors
            and after_after in cls._unsupported_context
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            return False
        if (
            after in cls._connectors
            and cls._is_number_word(after_after)
            and after_after_after in cls._unsupported_context
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
        ):
            return False
        return True

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Somali units-first or attested tens-first values below 100."""
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._teens:
            return cls._teens[word], start + 1
        if word in cls._tens:
            value, end = cls._tens[word], start + 1
            if (
                end + 1 < len(words)
                and words[end] in cls._connectors
                and words[end + 1] in cls._units
            ):
                return value + cls._units[words[end + 1]], end + 2
            return value, end
        if word not in cls._units:
            return None
        value, end = cls._units[word], start + 1
        if end + 1 < len(words) and words[end] in cls._connectors:
            if words[end + 1] in cls._teens:
                return value + cls._teens[words[end + 1]], end + 2
            if words[end + 1] in cls._tens:
                return value + cls._tens[words[end + 1]], end + 2
        return value, end

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Somali hundreds and their additive remainders."""
        if start >= len(words):
            return None
        if words[start] == "boqol":
            value, end = 100, start + 1
        else:
            parsed = cls._parse_under_hundred(words, start)
            if parsed is None:
                return None
            value, end = parsed
            if end < len(words) and words[end] == "boqol":
                if not 1 <= value <= 9:
                    return None
                value *= 100
                end += 1

        if value >= 100 and end + 1 < len(words) and words[end] in cls._connectors:
            remainder = cls._parse_under_hundred(words, end + 1)
            if remainder is not None:
                value += remainder[0]
                end = remainder[1]
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one complete Somali cardinal phrase with descending scales."""
        # Learner's Somali Grammar §7 attests ``toban iyo kow buug`` for
        # eleven books. Require the following noun context so an arithmetic or
        # list-like ``toban iyo kow`` is not collapsed into one cardinal.
        if (
            start + 3 < len(words)
            and words[start : start + 3] == ["toban", "iyo", "kow"]
            and not cls._is_number_word(words[start + 3])
        ):
            return 11, start + 3

        if words[start] == "hal" and not (
            start + 1 < len(words) and words[start + 1] in cls._scales
        ):
            if start + 1 == len(words) or not cls._is_number_word(words[start + 1]):
                return 1, start + 1
            return None

        if words[start] == "eber":
            return (0, start + 1) if start + 1 == len(words) else None

        total = 0
        previous_scale = cls.max_value + 1
        i = start
        parsed_any = False
        while i < len(words):
            if words[i] == "hal" and i + 1 < len(words) and words[i + 1] in cls._scales:
                chunk, end = 1, i + 1
            elif words[i] in cls._scales:
                # Some references give the million scale without an overt
                # coefficient (milyan/malyuun).
                chunk, end = 1, i
            else:
                parsed = cls._parse_under_thousand(words, i)
                if parsed is None:
                    return None
                chunk, end = parsed

            if end < len(words) and words[end] in cls._scales:
                scale = cls._scales[words[end]]
                if scale >= previous_scale or chunk == 0:
                    return None
                total += chunk * scale
                previous_scale = scale
                i = end + 1
                parsed_any = True
                if i < len(words) and words[i] in cls._connectors:
                    i += 1
                    if i >= len(words):
                        return None
                    continue
                if i < len(words) and cls._is_number_word(words[i]):
                    return None
                break

            total += chunk
            i = end
            parsed_any = True
            break

        if not parsed_any or i == start:
            return None
        if total > cls.max_value:
            return None
        # An unrecognized attached construction (such as currency, ordinal,
        # decimal, or fraction wording) invalidates the entire number phrase.
        if i < len(words) and words[i] in cls._unsupported_context:
            return None
        if (
            i + 1 < len(words)
            and words[i] in cls._connectors
            and words[i + 1] in cls._unsupported_context
        ):
            return None
        return total, i
