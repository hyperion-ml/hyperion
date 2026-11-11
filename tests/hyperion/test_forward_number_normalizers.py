"""Round-trip checks for multilingual word-to-digit number normalizers."""

import ast
import importlib
import re
import unicodedata
from pathlib import Path

import pytest

from hyperion.text_norm.base_number_normalizer import (
    BaseNumberNormalizer,
    CharacterToDigitsNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_TEXT_NORM_DIR = Path(__file__).resolve().parents[2] / "hyperion" / "text_norm"
_MODULES = sorted(
    path.stem
    for path in _TEXT_NORM_DIR.glob("*_number_normalizer.py")
    if path.stem != "base_number_normalizer" and not path.name.startswith("english")
)


def _explicit_word_parser_modules() -> list[str]:
    """Return modules whose forward parser uses the shared explicit framework."""
    module_names = []
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        for cls in vars(module).values():
            if not isinstance(cls, type) or cls.__module__ != module.__name__:
                continue
            if cls.__name__.endswith("DigitsToWordsNumberNormalizer"):
                continue
            if issubclass(cls, WordTokenToDigitsNumberNormalizer):
                module_names.append(module_name)
                break
    return module_names


_EXPLICIT_MODULES = _explicit_word_parser_modules()
_CUSTOM_MODULES = sorted(set(_MODULES) - set(_EXPLICIT_MODULES))


def _get_digits_to_words_normalizer(text_normalizer):
    """Return the configured digit-to-words converter from a text normalizer."""
    normalizer = getattr(text_normalizer, "digits_to_words_number_normalizer", None)
    if normalizer is None:
        normalizer = getattr(text_normalizer, "number_normalizer", None)
    return getattr(normalizer, "_normalizer", normalizer)


def _get_words_to_digits_normalizer(text_normalizer):
    """Return the configured words-to-digits converter from a text normalizer."""
    normalizer = getattr(text_normalizer, "forward_number_normalizer", None)
    return getattr(normalizer, "_normalizer", normalizer)


_VALUES = (
    0,
    1,
    2,
    9,
    10,
    11,
    19,
    20,
    21,
    42,
    99,
    100,
    101,
    999,
    1000,
    1001,
    1234,
    9999,
    10000,
    12345,
    999999,
    1000000,
    123456789,
)


def test_number_normalizer_direction_hierarchy() -> None:
    """Keep concrete converters under the base for their conversion direction."""
    from hyperion.text_norm.english_number_normalizers import (
        EnglishDigitsToWordsNumberNormalizer,
        EnglishWordToDigitsNumberNormalizer,
    )

    assert issubclass(WordToDigitsNumberNormalizer, BaseNumberNormalizer)
    assert issubclass(DigitsToWordsNumberNormalizer, BaseNumberNormalizer)
    assert issubclass(WordTokenToDigitsNumberNormalizer, WordToDigitsNumberNormalizer)
    assert issubclass(CharacterToDigitsNumberNormalizer, WordToDigitsNumberNormalizer)
    assert not issubclass(
        EnglishWordToDigitsNumberNormalizer, DigitsToWordsNumberNormalizer
    )
    assert not issubclass(
        EnglishDigitsToWordsNumberNormalizer, WordToDigitsNumberNormalizer
    )
    assert not issubclass(
        EnglishWordToDigitsNumberNormalizer, EnglishDigitsToWordsNumberNormalizer
    )
    assert not issubclass(
        EnglishDigitsToWordsNumberNormalizer, EnglishWordToDigitsNumberNormalizer
    )
    assert not hasattr(WordToDigitsNumberNormalizer, "_build_word_trie")

    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        assert issubclass(forward_class, WordToDigitsNumberNormalizer), module_name
        reverse_classes = [
            cls
            for cls in vars(module).values()
            if isinstance(cls, type)
            and cls.__module__ == module.__name__
            and cls.__name__.endswith("DigitsToWordsNumberNormalizer")
        ]
        assert len(reverse_classes) == 1, module_name
        assert issubclass(
            reverse_classes[0], DigitsToWordsNumberNormalizer
        ), module_name


def test_documented_whisper_number_normalizer_inventory_matches_factory() -> None:
    """Keep the inventory synchronized with Whisper's 99 default language codes.

    OpenAI Whisper's tokenizer defines these codes in ``LANGUAGES``. Its newer
    trailing ``yue`` entry is outside the default 99-language token inventory.
    """
    from hyperion.text_norm import TextNormalizerFactory
    from hyperion.text_norm.base_number_normalizer import (
        WordToDigitsNumberNormalizer,
        WordTokenToDigitsNumberNormalizer,
    )

    class ForwardParserProbe:
        """Verify the text normalizer actually invokes its forward parser."""

        def __call__(self, text: str) -> str:
            return "forwardprobe"

    docs = _TEXT_NORM_DIR.parents[1] / "docs" / "text_norm_language_support.rst"
    source = docs.read_text(encoding="utf-8")
    scope_table = source.split(".. list-table::", maxsplit=1)[1].split(
        "Normalizer class registry", maxsplit=1
    )[0]
    scope_rows = re.split(r"(?m)^   \* - ``([a-z]{2,3})``\s*$", scope_table)
    scopes = dict(zip(scope_rows[1::2], scope_rows[2::2]))
    inventory = source.split(
        ".. list-table:: Whisper-code number-normalizer classes", maxsplit=1
    )[1].split("\n.. ", maxsplit=1)[0]

    documented: dict[str, tuple[str, str]] = {}
    for row in re.split(r"\n   \* - ", inventory):
        fields = re.findall(r"``([^`]+)``", row)
        if len(fields) >= 3 and re.fullmatch(r"[a-z]{2,3}", fields[0]):
            code, forward_name, reverse_name = fields[:3]
            documented[code] = (forward_name, reverse_name)

    expected_codes = set("""
        en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms
        cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn
        et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be
        tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha
        ba jw su
        """.split())
    assert set(documented) == expected_codes
    for code, (forward_name, reverse_name) in documented.items():
        text_normalizer = TextNormalizerFactory.create(code)
        digits_to_words_normalizer = _get_digits_to_words_normalizer(text_normalizer)
        assert type(digits_to_words_normalizer).__name__ == reverse_name, code
        if code != "en":
            forward_normalizer = _get_words_to_digits_normalizer(text_normalizer)
            assert type(forward_normalizer).__name__ == forward_name, code
            text_normalizer.forward_number_normalizer = ForwardParserProbe()
            assert text_normalizer("input") == "forwardprobe", code

        module = importlib.import_module(type(digits_to_words_normalizer).__module__)
        forward_class = getattr(module, forward_name)
        assert forward_class.__name__ == forward_name, code
        if code != "en":
            assert issubclass(forward_class, WordToDigitsNumberNormalizer), code
            if issubclass(forward_class, WordTokenToDigitsNumberNormalizer):
                assert "_parse_number_words" in forward_class.__dict__, code
        paired_reverse_class = getattr(
            forward_class, "digits_to_words_normalizer_class", None
        )
        if paired_reverse_class is None:
            pytest.fail(f"missing digits-to-words pairing metadata for {code}")
        else:
            assert paired_reverse_class is type(digits_to_words_normalizer), code
        forward_max = getattr(forward_class, "max_value", None)
        if code != "en":
            assert forward_max is not None, (code, "forward range must be explicit")
        reverse_max = getattr(type(digits_to_words_normalizer), "max_value", None)
        if (
            forward_max is not None
            and reverse_max is not None
            and forward_max > reverse_max
        ):
            scope_fields = re.findall(
                r"(?m)^     - (.*?)(?=^     - |\Z)",
                scopes[code],
                re.DOTALL,
            )
            assert "reverse" in (scope_fields[2] + scope_fields[4]).lower(), (
                code,
                "forward coverage beyond reverse range must be documented",
            )


def test_registered_digits_to_words_normalizers_preserve_zero_padded_sequences() -> (
    None
):
    """A zero-padded token may be an identifier, not a cardinal number."""
    from hyperion.text_norm import TextNormalizerFactory

    for code in TextNormalizerFactory.normalizers:
        text_normalizer = TextNormalizerFactory.create(code)
        digits_to_words_normalizer = _get_digits_to_words_normalizer(text_normalizer)
        assert digits_to_words_normalizer("0007") == "0007", code

    protected_text, protected = BaseNumberNormalizer.protect_unsupported_numbers("٠٠٠٧")
    assert (
        BaseNumberNormalizer.restore_protected_numbers(protected_text, protected)
        == "٠٠٠٧"
    )


def test_registered_digits_to_words_normalizers_preserve_malformed_numeric_tokens() -> (
    None
):
    """Malformed decimals and common non-cardinal tokens must remain atomic."""
    from hyperion.text_norm import TextNormalizerFactory

    unsupported = (
        "1.2.3",  # malformed decimal/version-like token
        "1,2,3",  # malformed grouped/decimal token
        "1..2",  # repeated decimal punctuation
        "1,,2",  # repeated decimal punctuation
        "1.2..3",  # repeated punctuation after a valid-looking decimal
        "1e+",  # malformed scientific notation
        "1×10^3e4",  # chained scientific notation with a valid-looking suffix
        "1e2e3",  # repeated exponent markers
        "1×10^2×10^3",  # chained multiplication/exponent expressions
        "1e2×10^3",  # mixed scientific notation forms
        "2024-07-03",  # date
        "10:30",  # time
        "1/2",  # fraction
        "1-2",  # range
        "--1",  # conflicting unary signs
        "+-1",  # conflicting unary signs
        "-+1",  # conflicting unary signs
        "+USD -1",  # conflicting signs around an explicit currency code
        "USD +-1",  # conflicting signs after a currency code
        "$+-1",  # conflicting signs after a currency symbol
        "USD 1 EUR",  # conflicting explicit currency codes
        "$1€",  # conflicting currency symbols
    )
    for code in TextNormalizerFactory.normalizers:
        text_normalizer = TextNormalizerFactory.create(code)
        digits_to_words_normalizer = _get_digits_to_words_normalizer(text_normalizer)
        for token in unsupported:
            assert digits_to_words_normalizer(token) == token, (code, token)


def test_whisper_support_inventory_documents_scope_sources_and_limitations() -> None:
    """Require all 99 language rows to document source and parser scope."""
    from hyperion.text_norm import TextNormalizerFactory

    docs = _TEXT_NORM_DIR.parents[1] / "docs" / "text_norm_language_support.rst"
    source = docs.read_text(encoding="utf-8")
    table = source.split(".. list-table::", maxsplit=1)[1].split(
        "Normalizer class registry", maxsplit=1
    )[0]
    rows = re.split(r"(?m)^   \* - ``([a-z]{2,3})``\s*$", table)
    documented = list(zip(rows[1::2], rows[2::2]))

    assert len(documented) == 99
    range_validation_gaps = (
        "the full interval is not independently validated",
        "not independently validated at its upper boundary",
        "not independently checked for every composition",
        "not independently validated for every composition",
        "not independently validated over its full interval",
        "not independently validated across the entire interval",
        "not independently validated throughout the full range",
        "not validated throughout its full range",
        "not the complete enforced",
        "not every composition through the parser bound",
        "not every integer through the enforced",
        "not every value up to the enforced",
        "not every composition up to the syntactic limit",
        "do not validate the entire bound",
        "do not prove the full parser limit",
        "do not exhaustively validate the full parser limit",
        "do not validate the upper boundary at 999,999",
        "the configured upper bound of 999,999,999,999 is not independently validated",
        "independent grammar examples do not validate every value in that range",
        "the full parser interval is not independently verified",
    )
    for code, row in documented:
        fields = re.findall(r"(?m)^     - (.*?)(?=^     - |\Z)", row, re.DOTALL)
        assert len(fields) == 5, (code, fields)
        assert fields[0].strip(), (code, "missing language")
        assert fields[1].strip() in {"Implemented", "Partial"}, (code, fields[1])
        assert fields[2].strip(), (code, "missing supported scope")
        assert "https://" in fields[3], (code, "missing source links")
        assert fields[4].strip(), (code, "missing limitations")
        normalizer = TextNormalizerFactory.create(code)
        forward_normalizer = getattr(normalizer, "forward_number_normalizer", None)
        if forward_normalizer is not None:
            assert issubclass(
                type(forward_normalizer), WordToDigitsNumberNormalizer
            ), code
        if any(gap in fields[4].lower() for gap in range_validation_gaps):
            assert fields[1].strip() == "Partial", (
                code,
                "unvalidated parser-range coverage must be marked Partial",
            )


@pytest.mark.parametrize("module_name", _MODULES)
def test_forward_normalizers_inherit_the_word_to_digits_base(
    module_name: str,
) -> None:
    """Ensure language parsers inherit the shared words-to-digits direction base.

    Args:
        module_name: Module containing a language's forward and reverse classes.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    assert issubclass(forward_class, WordToDigitsNumberNormalizer), module_name


def test_forward_normalizers_preserve_mixed_script_digit_tokens() -> None:
    """Keep word numerals attached to digits and their combining marks intact."""
    digits = ("1", "١", "१", "១", "༡")
    checked = 0
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        reverse_class = forward_class.digits_to_words_normalizer_class
        assert reverse_class is not None, module_name
        forward, reverse = forward_class(), reverse_class()
        numeral = reverse("2")
        if numeral == "2":
            continue
        for digit in digits:
            for mixed in (
                f"{numeral}{digit}",
                f"{digit}{numeral}",
                f"{digit}\u0301{numeral}",
                f"{numeral}\u0301{digit}",
            ):
                assert forward(mixed) == mixed, (module_name, mixed)
                checked += 1
    assert checked == 1940


def test_shared_word_parsers_preserve_numbers_embedded_in_other_words() -> None:
    """Do not convert visible fragments of a longer mixed-script token.

    A language parser can otherwise convert the final number word in
    ``x twenty and three`` or the first number word in ``twenty threex``.
    Exercise every normalizer using its own canonical 23 spelling.
    """
    checked = 0
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        if not issubclass(forward_class, WordTokenToDigitsNumberNormalizer):
            continue
        forward = forward_class()
        reverse_class = forward.digits_to_words_normalizer_class
        assert reverse_class is not None, module_name
        phrase = reverse_class()("23")
        if phrase == "23":
            continue
        for mixed in (f"x{phrase}", f"{phrase}x"):
            assert forward(mixed) == mixed, (module_name, mixed)
            checked += 1
    assert checked >= 160


def test_shared_forward_normalizers_accept_decomposed_unicode() -> None:
    """Normalize NFD spellings without changing surrounding source text."""
    shared_parser_bases = (
        WordTokenToDigitsNumberNormalizer,
        CharacterToDigitsNumberNormalizer,
    )
    checked = 0
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        if not issubclass(forward_class, shared_parser_bases):
            continue
        reverse_class = forward_class.digits_to_words_normalizer_class
        assert reverse_class is not None, module_name
        phrase = reverse_class()("23")
        if phrase == "23":
            continue
        decomposed = unicodedata.normalize("NFD", phrase)
        text = f"before {decomposed} after"
        assert forward_class()(text) == "before 23 after", (module_name, text)
        checked += 1
    assert checked == 91


def test_custom_forward_normalizers_accept_decomposed_unicode() -> None:
    """Exercise decomposed spellings in every direct language parser."""
    examples = {
        "burmese_number_normalizer": ("နှစ်ဆယ့်သုံး", "23"),
        "korean_number_normalizer": ("이십삼", "23"),
        "lao_number_normalizer": ("ຊາວສາມ", "23"),
        "thai_number_normalizer": ("ยี่สิบสาม", "23"),
        "tibetan_number_normalizer": ("ཉི་ཤུ་རྩ་གཅིག", "21"),
    }
    shared_parser_bases = (
        WordTokenToDigitsNumberNormalizer,
        CharacterToDigitsNumberNormalizer,
    )
    direct_modules = set()
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        if not issubclass(forward_class, shared_parser_bases):
            direct_modules.add(module_name)
    assert set(examples) == direct_modules
    for module_name, (phrase, value) in examples.items():
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        normalize = _get_forward_class(module)()
        decomposed = unicodedata.normalize("NFD", phrase)
        text = f"before {decomposed} after"
        assert normalize(text) == f"before {value} after", (module_name, text)


def test_forward_parser_architecture_matches_support_inventory_summary() -> None:
    """Keep the shared-versus-language-specific parser count documented."""
    shared_bases = {
        WordTokenToDigitsNumberNormalizer,
        CharacterToDigitsNumberNormalizer,
    }
    shared = set()
    language_specific = set()
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        if any(base in forward_class.__mro__ for base in shared_bases):
            shared.add(forward_class)
            if issubclass(forward_class, WordTokenToDigitsNumberNormalizer):
                assert "_parse_number_words" in forward_class.__dict__, module_name
            else:
                assert issubclass(forward_class, CharacterToDigitsNumberNormalizer)
                assert "_parse_number_characters" in forward_class.__dict__, module_name
        else:
            language_specific.add(forward_class)

    assert len(_MODULES) == 97
    assert len(shared) == 92
    assert language_specific == {
        importlib.import_module(f"hyperion.text_norm.{module_name}").__dict__[
            class_name
        ]
        for module_name, class_name in (
            ("burmese_number_normalizer", "BurmeseWordToDigitsNumberNormalizer"),
            ("korean_number_normalizer", "KoreanWordToDigitsNumberNormalizer"),
            ("lao_number_normalizer", "LaoWordToDigitsNumberNormalizer"),
            ("thai_number_normalizer", "ThaiWordToDigitsNumberNormalizer"),
            ("tibetan_number_normalizer", "TibetanWordToDigitsNumberNormalizer"),
        )
    }


@pytest.mark.parametrize("module_name", _MODULES)
def test_forward_normalizers_do_not_read_reverse_lexical_tables(
    module_name: str,
) -> None:
    """Keep forward grammar independent of reverse-renderer lexical tables.

    Args:
        module_name: Module containing a language's forward and reverse classes.
    """
    module_path = _TEXT_NORM_DIR / f"{module_name}.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    violations = []
    for class_node in ast.walk(tree):
        if not isinstance(class_node, ast.ClassDef):
            continue
        if not class_node.name.endswith("NumberNormalizer") or class_node.name.endswith(
            "DigitsToWordsNumberNormalizer"
        ):
            continue
        for node in ast.walk(class_node):
            if not isinstance(node, ast.Attribute):
                continue
            owner = node.value
            if (
                isinstance(owner, ast.Name)
                and owner.id.endswith("DigitsToWordsNumberNormalizer")
                and node.attr != "max_value"
            ):
                violations.append((class_node.name, node.lineno, ast.unparse(node)))
            elif (
                isinstance(owner, ast.Attribute)
                and owner.attr == "digits_to_words_normalizer"
            ) and node.attr != "dialect":
                violations.append((class_node.name, node.lineno, ast.unparse(node)))

    assert not violations, (module_name, violations)


@pytest.mark.parametrize("module_name", _MODULES)
def test_forward_normalizers_do_not_parse_through_reverse_instances(
    module_name: str,
) -> None:
    """Keep reverse renderers out of forward parser execution.

    A few forward classes retain ``digits_to_words_normalizer`` as a compatibility
    attribute. That attribute may be assigned during initialization, and the
    Arabic parser may read its resolved dialect. Forward recognition must not
    call the renderer or inspect its data to construct or parse number words.

    Args:
        module_name: Module containing a language's forward and reverse classes.
    """
    module_path = _TEXT_NORM_DIR / f"{module_name}.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    violations = []
    for class_node in ast.walk(tree):
        if not isinstance(class_node, ast.ClassDef):
            continue
        if not class_node.name.endswith("NumberNormalizer") or class_node.name.endswith(
            "DigitsToWordsNumberNormalizer"
        ):
            continue
        parents = {
            child: parent
            for parent in ast.walk(class_node)
            for child in ast.iter_child_nodes(parent)
        }

        def enclosing_method(node: ast.AST) -> str | None:
            parent = parents.get(node)
            while parent is not None and not isinstance(parent, ast.FunctionDef):
                parent = parents.get(parent)
            return parent.name if isinstance(parent, ast.FunctionDef) else None

        for node in ast.walk(class_node):
            if (
                not isinstance(node, ast.Attribute)
                or node.attr != "digits_to_words_normalizer"
            ):
                continue
            if isinstance(node.ctx, ast.Store):
                continue
            parent = parents.get(node)
            if (
                class_node.name == "ArabicWordToDigitsNumberNormalizer"
                and enclosing_method(node) == "__init__"
                and isinstance(parent, ast.Attribute)
                and parent.attr == "dialect"
                and isinstance(parent.ctx, ast.Load)
            ):
                continue
            violations.append((class_node.name, node.lineno, ast.unparse(node)))

    assert not violations, (module_name, violations)


@pytest.mark.parametrize("module_name", _MODULES)
def test_forward_normalizers_preserve_symbol_attached_cardinals(
    module_name: str,
) -> None:
    """Ensure unsupported symbols prevent partial cardinal conversion.

    The reverse renderer supplies a convenient number phrase for exercising
    the shared symbol-boundary contract; it is not used as linguistic evidence.

    Args:
        module_name: Module containing a language's forward and reverse classes.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    reverse_class = forward_class.digits_to_words_normalizer_class
    assert reverse_class is not None
    normalize = forward_class()
    number_words = reverse_class()("123")

    for expression in (f"€{number_words}", f"{number_words}∑", f"−{number_words}"):
        assert normalize(expression) == expression, (module_name, expression)


@pytest.mark.parametrize("module_name", _EXPLICIT_MODULES)
def test_forward_normalizers_treat_sentence_separators_as_expression_boundaries(
    module_name: str,
) -> None:
    """Normalize independent canonical numbers after sentence separators.

    Args:
        module_name: Module containing a language's forward and reverse classes.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    reverse_class = forward_class.digits_to_words_normalizer_class
    assert reverse_class is not None
    normalize = forward_class()
    number_words = reverse_class()("123")
    one_number = normalize(number_words)

    for separator in ("\n", "\r\n", "\u2028", "\u2029", "; ", ". ", "? "):
        text = f"{number_words}{separator} {number_words}"
        expected = f"{one_number}{separator} {one_number}"
        assert normalize(text) == expected, (module_name, repr(separator))


@pytest.mark.parametrize("module_name", _CUSTOM_MODULES)
def test_custom_forward_normalizers_treat_sentence_separators_as_boundaries(
    module_name: str,
) -> None:
    """Check custom parsers on line and unambiguous punctuation boundaries.

    Args:
        module_name: Module with a language-specific forward parser.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    reverse_class = forward_class.digits_to_words_normalizer_class
    assert reverse_class is not None
    normalize = forward_class()
    number_words = reverse_class()("123")
    one_number = normalize(number_words)

    for separator in ("\n", "\r\n", "; ", "? "):
        text = f"{number_words}{separator}{number_words}"
        expected = f"{one_number}{separator}{one_number}"
        assert normalize(text) == expected, (module_name, repr(separator))


@pytest.mark.parametrize(
    "module_name",
    (
        "hawaiian_number_normalizer",
        "maltese_number_normalizer",
        "maori_number_normalizer",
    ),
)
def test_language_specific_joiners_do_not_cross_line_breaks(module_name: str) -> None:
    """Keep commas that join number words from joining across a new line.

    Args:
        module_name: Module whose number grammar permits comma joiners.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    reverse_class = forward_class.digits_to_words_normalizer_class
    assert reverse_class is not None
    normalize = forward_class()
    number_words = reverse_class()("123")

    text = f"{number_words},\n {number_words}"
    expected = f"{normalize(number_words)},\n {normalize(number_words)}"
    assert normalize(text) == expected


def test_narrow_forward_ranges_preserve_the_first_unsupported_reverse_form() -> None:
    """Keep values beyond a narrower forward range from partial conversion."""
    checked = []
    for module_name in _MODULES:
        module = importlib.import_module(f"hyperion.text_norm.{module_name}")
        forward_class = _get_forward_class(module)
        reverse_class = forward_class.digits_to_words_normalizer_class
        if reverse_class is None:
            continue
        forward_max = getattr(forward_class, "max_value", None)
        reverse_max = getattr(reverse_class, "max_value", None)
        if forward_max is None or reverse_max is None or forward_max >= reverse_max:
            continue

        unsupported_value = forward_max + 1
        words = reverse_class()(str(unsupported_value))
        assert forward_class()(words) == words, module_name
        checked.append(module_name)

    assert checked


@pytest.mark.parametrize("module_name", _MODULES)
def test_forward_normalizer_round_trips_canonical_cardinals(module_name: str) -> None:
    """Check representative forms from each class's paired renderer.

    Args:
        module_name: Module containing one language's forward and reverse classes.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    reverse_class = forward_class.digits_to_words_normalizer_class
    assert reverse_class is not None
    assert forward_class.__name__ == reverse_class.__name__.replace(
        "DigitsToWords", "WordToDigits"
    )

    forward = forward_class()
    reverse = reverse_class()
    for value in _VALUES:
        if module_name == "korean_number_normalizer" and value in {1, 2}:
            # Bare 일 is ambiguous between the numeral and common nouns, and
            # bare 이 is also the common demonstrative determiner.
            assert forward(reverse(str(value))) == reverse(str(value))
            continue
        max_value = getattr(forward_class, "max_value", None)
        if max_value is not None and value > max_value:
            continue
        if module_name == "pashto_number_normalizer" and 100_000 <= value < 1_000_000:
            # The reverse renderer uses the sourced lakh scale, but the
            # forward parser does not yet generalize lakh compositions.
            continue
        if module_name == "occitan_number_normalizer" and value >= 1_000_000:
            # The parser accepts a single million/milliard scale group, but
            # does not combine a scale with another scale or a large remainder.
            # The reverse renderer's broader range is not a forward-parser
            # round-trip guarantee.
            continue
        if module_name == "breton_number_normalizer" and value > 1_000:
            # Breton's higher thousand values are intentionally sparse and
            # only the independently sourced 1,200, 1,500, and 2,000 forms
            # are recognized; this generic renderer round-trip set includes
            # unsupported gaps such as 1,001.
            continue
        words = reverse(str(value))
        if module_name == "hebrew_number_normalizer" and 1 <= value <= 9:
            # Hebrew standalone units can be ambiguous without a following noun.
            assert forward(words) == words
            continue
        if module_name == "burmese_number_normalizer" and value in {1, 2, 3, 7}:
            # These standalone Burmese forms are ambiguous with ordinary
            # determiners/words; the parser requires a compound or classifier.
            assert forward(words) == words
            continue
        if module_name == "shona_number_normalizer" and value == 0:
            # BantuNomics lists ``zai`` for zero, but dictionaries also use it
            # for the common noun “egg”; preserve this ambiguous standalone.
            assert forward(words) == words
            continue
        if module_name == "serbian_number_normalizer" and value == 100:
            # Standalone ``сто`` can mean the ordinary noun “table”.
            assert forward(words) == words
            continue
        if module_name == "uzbek_number_normalizer" and value == 100:
            # Bare ``yuz/юз`` can mean “face”; conversion requires a number
            # word that establishes the cardinal reading.
            assert forward(words) == words
            continue
        # Some reverse renderers use punctuation inside a large cardinal.
        # The forward parser deliberately treats punctuation as a hard
        # boundary, so those outputs are not valid round-trip fixtures.
        if "," in words:
            continue
        # In these languages, the standalone one form is also a common article
        # or determiner, so the forward parser intentionally keeps it without
        # numeric context.
        if (
            module_name
            in {
                "dutch_number_normalizer",
                "portuguese_number_normalizer",
                "catalan_number_normalizer",
                "albanian_number_normalizer",
                "hungarian_number_normalizer",
                "estonian_number_normalizer",
                "danish_number_normalizer",
                "persian_number_normalizer",
                "swedish_number_normalizer",
                "welsh_number_normalizer",
                "galician_number_normalizer",
                "tajik_number_normalizer",
                "bengali_number_normalizer",
                "assamese_number_normalizer",
                "breton_number_normalizer",
                "occitan_number_normalizer",
                "faroese_number_normalizer",
                "yoruba_number_normalizer",
                "maltese_number_normalizer",
                "malayalam_number_normalizer",
                "slovak_number_normalizer",
                "ukrainian_number_normalizer",
                "icelandic_number_normalizer",
                "armenian_number_normalizer",
                "haitian_creole_number_normalizer",
                "bosnian_number_normalizer",
                "pashto_number_normalizer",
                "bulgarian_number_normalizer",
                "basque_number_normalizer",
                "croatian_number_normalizer",
                "czech_number_normalizer",
                "polish_number_normalizer",
                "greek_number_normalizer",
                "russian_number_normalizer",
                "macedonian_number_normalizer",
                "lithuanian_number_normalizer",
                "latvian_number_normalizer",
                "javanese_number_normalizer",
                "punjabi_number_normalizer",
                "sinhala_number_normalizer",
                "tamil_number_normalizer",
                "mongolian_number_normalizer",
                "kazakh_number_normalizer",
                "tatar_number_normalizer",
                "urdu_number_normalizer",
                "hebrew_number_normalizer",
                "uzbek_number_normalizer",
                "marathi_number_normalizer",
                "khmer_number_normalizer",
                "kannada_number_normalizer",
                "sindhi_number_normalizer",
                "amharic_number_normalizer",
                "gujarati_number_normalizer",
            }
            and value == 1
        ):
            continue
        if module_name == "assamese_number_normalizer" and value == 9:
            # The single-token Assamese form ``ন`` also participates in negation.
            continue
        # Azerbaijani ``bir`` is an indefinite article and bare ``yüz`` also
        # means "face"; preserve both without numeric context.
        if module_name == "azerbaijani_number_normalizer" and value in {1, 100}:
            continue
        # Welsh ``cant`` is also an ordinary count noun when it appears alone.
        if module_name == "welsh_number_normalizer" and value == 100:
            continue
        # Croatian standalone one forms can be determiners and ``sto`` can
        # be a count noun; both remain accepted inside larger numerals.
        if module_name == "croatian_number_normalizer" and value in {1, 100}:
            continue
        # Czech standalone ``jedna`` can be a determiner and ``sto`` can be
        # the count noun; both are parsed in larger number expressions.
        if module_name == "czech_number_normalizer" and value in {1, 100}:
            continue
        if module_name == "polish_number_normalizer" and value in {1, 100}:
            continue
        if module_name == "greek_number_normalizer" and value == 1:
            continue
        # Latin ``nihil``, forms of ``unus``, ``duo``, and ``tres`` are
        # ambiguous without a larger numeric phrase.
        if module_name == "latin_number_normalizer" and value in {0, 1, 2, 3}:
            continue
        if module_name == "bashkir_number_normalizer" and value == 1:
            # Standalone бер also serves as an indefinite determiner.
            continue
        if module_name == "turkmen_number_normalizer" and value in {1, 100}:
            # Bare bir is an article, and bare ýüz also means “face”.
            continue
        if module_name == "turkish_number_normalizer" and value == 1:
            # Bare bir is also the indefinite article.
            continue
        if module_name == "hindi_number_normalizer" and value == 1:
            # Ek can serve as an indefinite determiner; require numeric context.
            assert forward(words) == words
            continue
        if module_name == "nepali_number_normalizer" and value == 1:
            # Ek is ambiguous without classifier, scale, or list context.
            assert forward(words) == words
            continue
        if module_name == "turkish_number_normalizer" and value == 100:
            # Bare yüz also means “face”; the parser accepts it in numeric context.
            continue
        if module_name == "bosnian_number_normalizer" and value == 100:
            # Bare sto also means “table”; it is recognized inside cardinals.
            continue
        if module_name == "kazakh_number_normalizer" and value == 100:
            # Bare жүз can mean “face”.
            continue
        if module_name == "tatar_number_normalizer" and value in {5, 7, 40, 100}:
            # Tatarica identifies these standalone forms as potentially
            # nonnumeric; they remain supported inside larger phrases.
            continue
        if module_name == "sanskrit_number_normalizer" and 11 <= value <= 19:
            # The cited table gives identical cardinal and ordinal spellings.
            assert forward(words) == words
            continue
        if module_name == "javanese_number_normalizer" and 1 <= value <= 9:
            continue
        expected = str(value)
        if module_name == "maori_number_normalizer" and words.startswith("e "):
            # Preserve the Māori counted-object prefix around the numeral.
            expected = "e " + expected
        assert forward(words) == expected, (module_name, value, words)


def test_macedonian_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check independently sourced Macedonian composition and boundaries.

    The examples come from the Macedonian course grammar, the national
    orthography guide, and the Pinhok number guide; they are not generated
    from the reverse normalizer during this test.
    """
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianWordToDigitsNumberNormalizer,
    )

    normalize = MacedonianWordToDigitsNumberNormalizer()
    examples = {
        "нула": "0",
        "седум": "7",
        "единаесет": "11",
        "дваесет": "20",
        "дваесет и еден": "21",
        "дваесет и една": "21",
        "дваесет и три": "23",
        "деведесет и девет": "99",
        "сто": "100",
        "сто и еден": "101",
        "сто и пет": "105",
        "сто педесет и еден": "151",
        "двесте и два": "202",
        "двесте и дваесет": "220",
        "триста и три": "303",
        "четиристотини и четири": "404",
        "шестотини и шеесет": "660",
        "седумстотини дваесет и седум": "727",
        "илјада": "1000",
        "илјада и еден": "1001",
        "илјада двесте триесет и четири": "1234",
        "две илјади": "2000",
        "две илјади и два": "2002",
        "две илјади дваесет и три": "2023",
        "дваесет илјади и дваесет": "20020",
        "четиристотини и една илјада": "401000",
        "милион": "1000000",
        "шест милиони": "6000000",
        "триста осумдесет и еден милион": "381000000",
        "две милијарди": "2000000000",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words
    assert normalize("еден") == "еден"  # Also a determiner.
    assert normalize("пет и шест") == "5 и 6"  # Independent list items.
    assert normalize("дваесет и") == "дваесет и"
    assert normalize("дваесет и втори") == "дваесет и втори"
    assert normalize("триста единаесетти") == "триста единаесетти"
    assert normalize("триста дваесетти") == "триста дваесетти"
    assert normalize("триста петнаесеттиот") == "триста петнаесеттиот"
    assert normalize("педесет проценти") == "педесет проценти"
    assert normalize("пет часа") == "пет часа"
    assert normalize("пет третини") == "пет третини"
    assert normalize("пет пати") == "пет пати"
    assert normalize("сто и дваесет и три") == "сто и дваесет и три"
    assert normalize("илјада и дваесет и три") == "илјада и дваесет и три"
    assert normalize("имам дваесет и една книга.") == "имам 21 книга."
    assert normalize("минус пет; 1.5; 2024-01-02") == "минус пет; 1.5; 2024-01-02"
    assert normalize("пет денари и шест") == "пет денари и шест"
    assert normalize("минус. три") == "минус. 3"
    assert normalize("три. минус") == "3. минус"
    assert normalize("минус три") == "минус три"


def test_word_parsers_preserve_zero_after_a_positive_cardinal_group() -> None:
    """Do not consume a zero token as an empty remainder after a scale."""
    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    cases = {
        "cat": "mil zero",
        "fil": "isang libo sero",
        "fra": "mille zéro",
        "glg": "mil cero",
        "hun": "ezer nulla",
        "kan": "ಸಾವಿರ ಸೊನ್ನೆ",
        "kaz": "мың нөл",
        "lav": "tūkstotis nulle",
        "mal": "ആയിരം പൂജ്യം",
        "mlt": "elf żero",
        "mon": "мянга тэг",
        "nld": "duizend nul",
        "oci": "mila zèro",
        "pan": "ਹਜ਼ਾਰ ਸਿਫਰ",
        "por": "mil zero",
        "sin": "එක් දහස් බිංදුව",
        "slk": "tisíc nula",
        "spa": "mil cero",
        "swe": "ett tusen noll",
        "tam": "ஆயிரம் பூஜ்ஜியம்",
        "tat": "мең ноль",
        "urd": "ایک ہزار صفر",
        "uzb": "ming nol",
        "yid": "טויזנט נול",
    }
    for language, phrase in cases.items():
        normalizer = TextNormalizerFactory.create(language).forward_number_normalizer
        assert normalizer(phrase) == phrase, (language, phrase)


def test_language_context_guards_do_not_cross_sentence_boundaries() -> None:
    """Context cues apply within, and reset at, sentence boundaries."""
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.french_number_normalizer import (
        FrenchWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.galician_number_normalizer import (
        GalicianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.latin_number_normalizer import (
        LatinWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.lithuanian_number_normalizer import (
        LithuanianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.luxembourgish_number_normalizer import (
        LuxembourgishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.malagasy_number_normalizer import (
        MalagasyWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.romanian_number_normalizer import (
        RomanianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.sinhala_number_normalizer import (
        SinhalaWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.ukrainian_number_normalizer import (
        UkrainianWordToDigitsNumberNormalizer,
    )

    cases = (
        (FrenchWordToDigitsNumberNormalizer(), "deux. juin", "2. juin", "deux juin"),
        (FrenchWordToDigitsNumberNormalizer(), "juin. deux", "juin. 2", "juin deux"),
        (
            FrenchWordToDigitsNumberNormalizer(),
            "deux. seconde",
            "2. seconde",
            "deux seconde",
        ),
        (
            ItalianWordToDigitsNumberNormalizer(),
            "due. gennaio",
            "2. gennaio",
            "due gennaio",
        ),
        (
            ItalianWordToDigitsNumberNormalizer(),
            "gennaio. due",
            "gennaio. 2",
            "gennaio due",
        ),
        (ItalianWordToDigitsNumberNormalizer(), "alle. due", "alle. 2", "alle due"),
        (
            LatinWordToDigitsNumberNormalizer(),
            "minus. quinque",
            "minus. 5",
            "minus quinque",
        ),
        (ArabicWordToDigitsNumberNormalizer(), "سالب. ثلاثة", "سالب. 3", "سالب ثلاثة"),
        (ArabicWordToDigitsNumberNormalizer(), "سالب؟ ثلاثة", "سالب؟ 3", "سالب ثلاثة"),
        (HindiWordToDigitsNumberNormalizer(), "माइनस। तीन", "माइनस। 3", "माइनस तीन"),
        (
            LithuanianWordToDigitsNumberNormalizer(),
            "minus. trys",
            "minus. 3",
            "minus trys",
        ),
        (
            HawaiianWordToDigitsNumberNormalizer(),
            "ka. ʻelua",
            "ka. 2",
            "ka ʻelua o ke keiki",
        ),
        (MalagasyWordToDigitsNumberNormalizer(), "faha. telo", "faha. 3", "faha telo"),
        (RomanianWordToDigitsNumberNormalizer(), "minus. doi", "minus. 2", "minus doi"),
        (
            UkrainianWordToDigitsNumberNormalizer(),
            "мінус. три",
            "мінус. 3",
            "мінус три",
        ),
        (
            GalicianWordToDigitsNumberNormalizer(),
            "menos. tres",
            "menos. 3",
            "menos tres",
        ),
        (BashkirWordToDigitsNumberNormalizer(), "минус. өс", "минус. 3", "минус өс"),
        (
            LuxembourgishWordToDigitsNumberNormalizer(),
            "minus. dräi",
            "minus. 3",
            "minus dräi",
        ),
        (SinhalaWordToDigitsNumberNormalizer(), "ඍණ. පහ", "ඍණ. 5", "ඍණ පහ"),
    )
    for normalize, separated, expected, same_sentence in cases:
        assert normalize(separated) == expected
        assert normalize(same_sentence) == same_sentence


def test_korean_forward_parser_uses_sourced_systems_and_counter_context() -> None:
    """Validate Korean number-system choices against NIKL and Monash examples.

    The Sino-Korean scale example is copied from the National Institute of
    Korean Language's spacing article. Native-counter and number-system
    examples come from NIKL guidance and Monash Korean Studies.
    """
    from hyperion.text_norm.korean_number_normalizer import (
        KoreanWordToDigitsNumberNormalizer,
    )

    normalize = KoreanWordToDigitsNumberNormalizer()
    examples = {
        "영": "0",
        # Choo and Kwak, *Using Korean*, §14.1.1, lists native cardinals
        # through 99, including 열아홉, 스물하나, and 아흔아홉.
        "열아홉": "19",
        "스물하나": "21",
        "아흔아홉": "99",
        "십": "10",
        "십일": "11",
        # NIKL confirms both leading-one and omitted-one forms (100/백,
        # 111/일백십일, 10/일십) and specifies spacing after the large unit.
        "일십": "10",
        "이십삼": "23",
        "일백": "100",
        "일백십일": "111",
        "일억 일": "100000001",
        # NIKL dictionary lists 일 as both “one” and several common nouns.
        # Preserve it bare, but convert it before clearly numeric counters.
        "일": "일",
        "일 개": "1 개",
        "일개월": "1개월",
        "일 층": "1 층",
        "일이 많다": "일이 많다",
        # NIKL identifies the spaced ``이`` in ``이 사람`` as a demonstrative
        # determiner. Other common ``이`` compounds are also ambiguous, so the
        # parser accepts it only before the independently attested units below.
        "이 사람": "이 사람",
        "이 사람들": "이 사람들",
        "이번 주에": "이번 주에",
        "이번에는": "이번에는",
        "이분이 오셨다": "이분이 오셨다",
        "이시간에": "이시간에",
        "이달에는": "이달에는",
        "이해가 필요하다": "이해가 필요하다",
        "이층이 문제다": "이층이 문제다",
        # The bare year phrase has insufficient context to rule out a
        # demonstrative/date reading.
        "이 년": "이 년",
        "이 년 전": "이 년 전",
        "이 개월": "2 개월",
        "이 그램": "2 그램",
        # The National Institute of Korean Language gives these as examples
        # of Sino-Korean numerals before units: 삼 년, 삼 개월, 삼 그램.
        "삼 년 삼 개월 삼 그램": "3 년 3 개월 3 그램",
        # Choo and Kwak, *Using Korean*, §14.2.1, gives 구 as Sino-Korean 9.
        # This also protects the parser's disambiguation from the large-scale
        # unit spelled 구 in values above 10**32.
        "구": "9",
        "백이십삼": "123",
        "천": "1000",
        "이천삼백사십오": "2345",
        # ``구조`` can be the compositional numeral 구 + 조 (9 trillion),
        # but is also the common noun “structure”; preserve this ambiguous
        # standalone form in ordinary sentence contexts.
        "구조": "구조",
        "대한민국의 구조": "대한민국의 구조",
        "대한민국의 구조가 중요하다.": "대한민국의 구조가 중요하다.",
        "삼천이백사십삼조 칠천팔백육십칠억 팔천구백이십칠만 육천삼백오십사": (
            "3243786789276354"
        ),
        "복숭아 다섯 개 주세요.": "복숭아 5 개 주세요.",
        "한 개": "1 개",
        "네 명": "4 명",
        "한 권": "1 권",
        "두 명": "2 명",
        "스무 살": "20 살",
        "스물두 살": "22 살",
        "이 개월": "2 개월",
        "라떼 하나랑 샌드위치 두 개": "라떼 1랑 샌드위치 2 개",
        # The elliptical count must start at a Korean word boundary; do not
        # match 하나 as a suffix inside a larger Hangul word.
        "말하나랑 샌드위치 두 개": "말하나랑 샌드위치 2 개",
        # Do not treat a number expression embedded in a Unicode word as a
        # standalone numeral, including mixed-script and combining-mark cases.
        "x이십삼": "x이십삼",
        "漢이십삼": "漢이십삼",
        "이십삼abc": "이십삼abc",
        # A counter spelling inside a larger lexical word is not a boundary.
        "십일개념": "십일개념",
        "이십삼\u0301": "이십삼\u0301",
        "x한 개": "x한 개",
        "漢한 개": "漢한 개",
        "이백삼십사 호가 어디예요?": "234 호가 어디예요?",
        "2024년 10월 22일": "2024년 10월 22일",
        "이천이십사 년 오 월": "이천이십사 년 오 월",
        "오 월 이십이 일": "오 월 이십이 일",
        "십이 월 삼 일": "십이 월 삼 일",
        "오후 세 시 십 분": "오후 세 시 십 분",
        "하나": "하나",
        "둘": "둘",
        "열": "열",
        "하나 개": "하나 개",
        "스무두 살": "스무두 살",
        "오 달러": "오 달러",
        "삼 점 오": "삼 점 오",
        "마이너스 오": "마이너스 오",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    decomposed_number = unicodedata.normalize("NFD", "이십삼")
    decomposed_surrounding = unicodedata.normalize("NFD", "가나다")
    decomposed_suffix = unicodedata.normalize("NFD", "마지막")
    assert normalize(decomposed_number) == "23"
    assert (
        normalize(f"{decomposed_surrounding} {decomposed_number} {decomposed_suffix}")
        == f"{decomposed_surrounding} 23 {decomposed_suffix}"
    )

    for mixed in ("삼2", "2삼", "삼٢", "٢삼", "삼²", "²삼"):
        assert normalize(mixed) == mixed


def test_ukrainian_forward_parser_uses_sourced_nominative_cardinals() -> None:
    """Check independently documented Ukrainian cardinals and boundaries.

    Forms come from the Peace Corps Ukrainian Grammar Reference Handbook,
    pp. 17–19; NTU Kharkiv Polytechnic compound-number examples, pp. 7–8;
    the Read Ukrainian numeral table; and the independently authored Ukrainian
    number vectors in num2words' test_uk.py.
    """
    from hyperion.text_norm.ukrainian_number_normalizer import (
        UkrainianWordToDigitsNumberNormalizer,
    )

    normalize = UkrainianWordToDigitsNumberNormalizer()
    examples = {
        "нуль": "0",
        "одинадцять": "11",
        "двадцять": "20",
        "двадцять один": "21",
        "двадцять два": "22",
        "дві": "2",
        "два студенти": "2 студенти",
        "двадцять дві машини": "22 машини",
        "сто чотири зошити": "104 зошити",
        "двісті": "200",
        "триста двадцять одне дерево": "321 дерево",
        "сорок три столи": "43 столи",
        "дві тисячі": "2000",
        "одна тисяча п'ятсот тридцять": "1530",
        "один мільярд двісті тридцять чотири мільйони "
        "п'ятсот шістдесят сім тисяч вісімсот дев'яносто": "1234567890",
        "двадцять третє липня": "двадцять третє липня",
        "два і три": "2 і 3",
        "сто нуль": "сто нуль",
        "двадцять нуль": "двадцять нуль",
        "один, два": "один, 2",
        "двадцять один мільйон": "21000000",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_latvian_forward_parser_uses_explicit_cardinal_grammar() -> None:
    """Check Latvian forms from the grammar and independent num2words tests."""
    from hyperion.text_norm.latvian_number_normalizer import (
        LatvianWordToDigitsNumberNormalizer,
    )

    normalize = LatvianWordToDigitsNumberNormalizer()
    # Latvian Grammar documents 101–999 constructions including "simtu viens"
    # and "divsimt divdesmit astoņi". num2words' independent tests additionally
    # give 154, 1,135, 418,531, and 1,000,139.
    examples = {
        "nulle": "0",
        "Nulle ir skaitlis.": "0 ir skaitlis.",
        "divdesmit viens": "21",
        "divi desmiti": "20",
        "simts": "100",
        "simtu viens": "101",
        "divi simti": "200",
        "simts piecdesmit četri": "154",
        "divsimt divdesmit astoņi": "228",
        "tūkstoš": "1000",
        "tūkstoš viens": "1001",
        "divtūkstoš": "2000",
        "divtūkstoš trīssimt četrdesmit pieci": "2345",
        "trīstūkstoš": "3000",
        "piectūkstoš": "5000",
        "pieci tūkstoši": "5000",
        "astoņtūkstoš piecsimt divdesmit pieci": "8525",
        "tūkstotis simts trīsdesmit pieci": "1135",
        "četri simti astoņpadsmit tūkstoši pieci simti trīsdesmit viens": "418531",
        "miljons simts trīsdesmit deviņi": "1000139",
        "divi miljoni trīs simti četrdesmit pieci tūkstoši seši simti septiņdesmit astoņi": "2345678",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("viens") == "viens"  # Ambiguous pronoun/determiner.
    assert normalize("viens simti") == "viens simti"  # Invalid plural agreement.
    assert normalize("Nulle ir skaitlis.") == "0 ir skaitlis."
    assert normalize("viens cilvēks") == "viens cilvēks"
    assert normalize("pieci un seši") == "5 un 6"  # Independent list items.
    assert normalize("divdesmit pirmais") == "divdesmit pirmais"  # Ordinal.
    assert normalize("pieci eiro") == "pieci eiro"  # Currency amount.
    assert normalize("nulle eiro") == "nulle eiro"  # Unsupported currency.
    assert normalize("viens komats pieci") == "viens komats pieci"  # Decimal.
    assert normalize("divi tūkstotis") == "divi tūkstotis"  # Bad agreement.
    assert normalize("viens tūkstoši") == "viens tūkstoši"  # Bad agreement.
    assert normalize("astoņtūkstoš piecsimt divdesmit pieci nulle") == (
        "astoņtūkstoš piecsimt divdesmit pieci nulle"
    )  # Do not partially consume an adjacent malformed numeral.
    assert normalize("desmiti") == "desmiti"  # Plural noun, no coefficient.
    assert normalize("simti") == "simti"  # Plural noun, no coefficient.
    assert normalize("divi desmiti trīs") == "divi desmiti trīs"


def test_somali_forward_parser_uses_sourced_conjunction_and_scale_rules() -> None:
    """Check Somali cardinal forms from linguistic references."""
    from hyperion.text_norm.somali_number_normalizer import (
        SomaliWordToDigitsNumberNormalizer,
    )

    normalize = SomaliWordToDigitsNumberNormalizer()
    # Somali Language Centre and Qaamuus independently document these forms,
    # including units-first and tens-first constructions and larger scales.
    examples = {
        "eber": "0",
        "Waa eber.": "Waa 0.",
        "kow": "1",
        "hal": "1",
        "hal buug": "1 buug",
        "laba": "2",
        "shan": "5",
        "seddex": "3",  # Harvard ELIAS spelling variant.
        "toban": "10",
        "kow iyo toban": "11",
        "toban iyo kow buug": "11 buug",
        "sagaal iyo toban": "19",
        "labaatan": "20",
        "kow iyo labaatan": "21",
        "shan iyo soddon": "35",
        "toddoba iyo afartan": "47",
        "sagaal iyo sagaashan": "99",
        "boqol": "100",
        "boqol iyo kow": "101",
        "laba boqol": "200",
        "laba boqol iyo konton": "250",
        "kun": "1000",
        "laba kun": "2000",
        "laba kun iyo shan boqol": "2500",
        "toban kun": "10000",
        "boqol kun": "100000",
        "milyan": "1000000",
        "hal milyan": "1000000",
        "bilyan": "1000000000",
        "malyuun": "1000000",
        # Harvard ELIAS, Unit One, attests this 1,300,000 composition.
        "hal milyan iyo seddex boqol kun": "1300000",
        "labaatan iyo shan": "25",  # Attested tens-first alternative.
        "labo iyo labaatan": "22",  # Attested lexical variant.
        "toddobo boqol": "700",  # Attested spelling variant.
        "kow yo toban": "11",  # Shortened conjunction in the grammar source.
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("casharka toddobaad") == "casharka toddobaad"  # Ordinal.
    assert normalize("laba iyo toban doolar") == "laba iyo toban doolar"
    assert normalize("hal doolar") == "hal doolar"
    assert normalize("laba kun oo shilin") == "laba kun oo shilin"
    assert normalize("laba, dhibic shan") == "laba, dhibic shan"
    assert normalize("laba. dhibic shan") == "2. dhibic shan"
    assert normalize("dhibic. laba") == "dhibic. 2"
    assert normalize("dhibic laba") == "dhibic laba"
    assert normalize("afar, meelood saddex") == "afar, meelood saddex"
    assert normalize("konton, boqolkiiba") == "konton, boqolkiiba"
    assert normalize("laba, doolar") == "laba, doolar"
    assert normalize("afar meelood saddex") == "afar meelood saddex"  # Fraction.
    assert normalize("shan iyo lix meelood") == "shan iyo lix meelood"
    assert normalize("laba dhibic shan") == "laba dhibic shan"  # Decimal.
    assert normalize("laba iyo bar") == "laba iyo bar"  # Mixed fraction.
    assert normalize("nus kiilo") == "nus kiilo"  # Fraction.
    assert normalize("laba toddobaad") == "2 toddobaad"  # Cardinal + unit.
    assert normalize("Waa labaatan iyo shan buug.") == "Waa 25 buug."
    assert normalize("kow iyo") == "kow iyo"  # Malformed phrase.
    assert normalize("toban iyo kow") == "toban iyo kow"  # Ambiguous without a noun.
    assert normalize("kun bilyan") == "kun bilyan"  # Above the parser limit.
    assert normalize("laba bilyan milyan") == "laba bilyan milyan"  # Bad scale order.
    assert normalize("shan iyo lix") == "5 iyo 6"  # Separate list items.
    assert normalize("shan, lix") == "5, 6"  # Punctuation separates cardinals.
    # Qaamuus gives ``Waxaan dhashay 2000`` as a birth-year example and
    # recommends reading the year as ``laba kun``. Keep spoken years intact.
    assert normalize("Waxaan dhashay laba kun.") == "Waxaan dhashay laba kun."
    assert normalize("Waxaan dhashay laba kun iyo lix iyo labaatan.") == (
        "Waxaan dhashay laba kun iyo lix iyo labaatan."
    )
    # This cue is specific to year-sized phrases; ordinary quantities survive.
    assert normalize("Waxaan dhalay laba carruur ah.") == (
        "Waxaan dhalay 2 carruur ah."
    )
    # Qaamuus lists Gregorian Somali month names and gives day-month date
    # examples. Dates are unsupported, so do not partially convert either
    # side of a number/month expression.
    for month in (
        "Janaayo",
        "Febraayo",
        "Maarso",
        "Abriil",
        "Maajo",
        "Juun",
        "Juunyo",
        "Luulyo",
        "Luuliyo",
        "Agoosto",
        "Sebteembar",
        "Sebtembar",
        "Oktoobar",
        "Nofeembar",
        "Diseembar",
    ):
        assert normalize(f"afar {month}") == f"afar {month}"
        assert normalize(f"{month} afar") == f"{month} afar"
    assert normalize("afar. Janaayo") == "4. Janaayo"
    assert normalize("Janaayo. afar") == "Janaayo. 4"
    assert normalize("laba kun iyo lix iyo labaatan Sebteembar") == (
        "laba kun iyo lix iyo labaatan Sebteembar"
    )


def test_gujarati_forward_parser_uses_explicit_irregular_and_indian_scales() -> None:
    """Check Gujarati cardinals against Omniglot and Pearson examples."""
    import unicodedata

    from hyperion.text_norm.gujarati_number_normalizer import (
        GujaratiWordToDigitsNumberNormalizer,
    )

    normalize = GujaratiWordToDigitsNumberNormalizer()
    # Omniglot lists the irregular cardinal vocabulary through 99. Pearson's
    # Gujarati specification independently supplies hundred, thousand, lakh,
    # crore, and selected alternate spellings and compositions.
    examples = {
        "શૂન્ય": "0",
        # ``એક`` is also a common indefinite/individualizing article. Only
        # larger cardinal compounds or comma-delimited numeric lists resolve
        # that ambiguity reliably for this context-free normalizer.
        "એક": "એક",
        "બે": "2",
        "નવ": "9",
        "દસ": "10",
        "અગિયાર": "11",
        "અઢાર": "18",
        "ઓગણિસ": "19",
        "ઓગણીસ": "19",
        "વીસ": "20",
        "એકવીસ": "21",
        "તેવીસ": "23",
        "ત્રેવીસ": "23",
        "પચ્ચીસ": "25",
        "પચીસ": "25",
        "ઓગણત્રીસ": "29",
        "સડત્રીસ": "37",
        "સાડત્રીસ": "37",
        "ચાલીસ": "40",
        "પચાસ": "50",
        "સાઈઠ": "60",
        "સિત્તેર": "70",
        "એંસી": "80",
        "નેવું": "90",
        "નવ્વાણું": "99",
        "સો": "100",
        "એકસો એક": "101",
        "બસો": "200",
        "નવસો નવ્વાણું": "999",
        "હજાર": "1000",
        "હજાર શૂન્ય": "હજાર શૂન્ય",
        "એક હજાર ને એક": "1001",
        "અગિયારસો": "1100",
        "બારસો": "1200",
        "બે હજાર": "2000",
        "દસ હજાર": "10000",
        "લાખ": "100000",
        "દસ લાખ": "1000000",
        "વીસ લાખ": "2000000",
        "કરોડ": "10000000",
        # Composition follows independently sourced irregular groups and
        # lakh/thousand/hundred place values rather than a reverse round trip.
        "બાર લાખ ચોત્રીસ હજાર પાંચસો સડસઠ": "1234567",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    decomposed = unicodedata.normalize("NFD", "એકવીસ")
    assert normalize(decomposed) == "21"
    assert normalize("મારી પાસે એકવીસ પુસ્તકો છે.") == "મારી પાસે 21 પુસ્તકો છે."
    assert normalize("એક પુસ્તક") == "એક પુસ્તક"
    # Ordinals are outside the cardinal conversion scope. In particular,
    # retain the whole phrase when a cardinal prefix would otherwise be
    # converted before a listed Gujarati ordinal form.
    for ordinal_phrase in (
        "એકસો પ્રથમ",
        "બે લાખ ત્રીજું",
        "બે હજાર પાંચમાં",
        "એક લાખ એકવીસમું",
        "એકસો પાંચમી",
    ):
        assert normalize(ordinal_phrase) == ordinal_phrase
    assert normalize("વીસમી") == "વીસમી"
    assert normalize("એકવીસમી") == "એકવીસમી"
    assert normalize("એકવીસ") == "21"
    assert normalize("મારી પાસે બે પુસ્તકો છે.") == "મારી પાસે 2 પુસ્તકો છે."
    assert normalize("બે, એક, ત્રણ") == "2, 1, 3"
    assert normalize("બે, એક") == "2, 1"
    assert normalize("બે, એક.") == "2, 1."
    assert normalize("બે, એક પુસ્તક") == "2, એક પુસ્તક"
    assert normalize("એક, બે અને ત્રણ") == "1, 2 અને 3"
    assert normalize("બે હજાર રૂપિયા") == "બે હજાર રૂપિયા"  # Currency unsupported.
    for currency in (
        "ડોલર",
        "ડૉલર",
        "ડોલરમાં",
        "ડૉલરમાં",
        "યુરો",
        "યુરોમાં",
        "પાઉન્ડ",
        "સેન્ટ",
    ):
        assert normalize(f"બે {currency}") == f"બે {currency}"
        assert normalize(f"{currency} બે") == f"{currency} બે"
    assert normalize("બે ડોલર અને પાંચ સેન્ટ") == "બે ડોલર અને પાંચ સેન્ટ"
    assert normalize("વીસ મે") == "વીસ મે"  # Date phrase unsupported.
    # Gujarati date phrase and era markers follow the cited calendar sources.
    assert normalize("વીસ તારીખે") == "વીસ તારીખે"
    assert normalize("તારીખે વીસ") == "તારીખે વીસ"
    assert normalize("સન બે હજાર ચૌદ") == "સન બે હજાર ચૌદ"
    assert normalize("બે હજાર ચૌદ સન") == "બે હજાર ચૌદ સન"
    assert normalize("બે વર્ષ પછી") == "2 વર્ષ પછી"
    assert normalize("અબજ") == "1000000000"
    assert normalize("ખર્વ") == "10000000000"
    assert normalize("નિખર્વ") == "100000000000"
    assert normalize("નવ્વાણું નિખર્વ") == "નવ્વાણું નિખર્વ"  # Above the parser limit.
    assert normalize("બે હજાર કરોડ") == "બે હજાર કરોડ"  # Invalid scale order.
    assert normalize("કરોડ લાખ") == "કરોડ લાખ"  # Adjacent bare scales.
    assert normalize("લાખ હજાર") == "લાખ હજાર"  # Do not add bare scales.


def test_nepali_forward_parser_uses_explicit_cardinal_grammar() -> None:
    """Check Nepali lexical forms, classifiers, and scale composition.

    Lexical examples and lakh/crore anchors follow Omniglot's Nepali table;
    UBC's Nepali numeral lesson independently supports the 0–20 forms,
    classifiers, and the ``दश`` variant for ten. A Course in Nepali supplies
    the ``एक सय एक`` (101) construction, while Nepal's IT data book and the
    Linguistic Survey of India volume on Sikkim describe cardinal composition
    and the larger South Asian scale vocabulary.
    """
    import unicodedata

    from hyperion.text_norm.nepali_number_normalizer import (
        NepaliWordToDigitsNumberNormalizer,
    )

    normalize = NepaliWordToDigitsNumberNormalizer()
    examples = {
        "सुन्ना": "0",
        "शून्य": "0",
        "एक": "एक",  # Ambiguous between a cardinal and an indefinite use.
        "दुई": "2",
        "पाँच": "5",
        "नौ": "9",
        "दस": "10",
        "दश": "10",
        "एघार": "11",
        "उन्नाइस": "19",
        "बीस": "20",
        "बिस": "20",
        "एक्काइस": "21",
        "उनन्तीस": "29",
        "चौबिस": "24",
        "तिस": "30",
        "चालिस": "40",
        "साठी": "60",
        "नब्बे": "90",
        "उनान्सय": "99",
        "सय": "100",
        "एक सय एक": "101",
        "दुई सय": "200",
        "नौ सय उनान्सय": "999",
        "हजार": "1000",
        "एक हजार शून्य": "एक हजार शून्य",
        "लाख हजार": "लाख हजार",
        "एक लाख हजार": "एक लाख हजार",
        "एक लाख एक हजार": "101000",
        "दुई हजार तीन सय": "2300",
        "दस हजार": "10000",
        "पच्चिस हजार पाँच सय पचहत्तर": "25575",
        "लाख": "100000",
        "दस लाख": "1000000",
        "करोड": "10000000",
        "अर्ब": "1000000000",
        "खर्ब": "100000000000",
        "बाह्र लाख चौतिस हजार पाँच सय सतसट्ठी": "1234567",
    }
    for words, expected in examples.items():
        assert normalize(words) == expected, words

    # Nepalilanguage.org documents irregular ordinals and the -ौँ/-औँ
    # suffixes; preserve a cardinal-looking prefix instead of half-parsing it.
    for ordinal in (
        "एक सय पहिलो",
        "दुई हजार दोस्रो",
        "दुई सय चौथो",
        "एक सय एकौँ",
        "दुई हजार पाँचौँ",
    ):
        assert normalize(ordinal) == ordinal, ordinal

    assert normalize(unicodedata.normalize("NFD", "एक्काइस")) == "21"
    assert normalize("एक किताब") == "एक किताब"
    assert normalize("एक वटा किताब") == "1 वटा किताब"
    assert normalize("एक जना विद्यार्थी") == "1 जना विद्यार्थी"
    assert normalize("दुई जना विद्यार्थी") == "2 जना विद्यार्थी"
    assert normalize("मेरो घरमा दुई वटा किताब छन्।") == "मेरो घरमा 2 वटा किताब छन्।"
    assert normalize("एक, दुई र तीन") == "1, 2 र 3"
    assert normalize("दुई, एक") == "2, 1"
    assert normalize("दुई र एक") == "2 र 1"
    assert normalize("एक वा दुई") == "1 वा 2"
    assert normalize("दुई, एक किताब") == "2, एक किताब"
    assert normalize("दुई तीन") == "दुई तीन"  # Adjacent independent cardinals.
    assert normalize("दुई दशमलव पाँच") == "दुई दशमलव पाँच"
    assert normalize("दुई रुपैयाँ") == "दुई रुपैयाँ"
    assert normalize("दुई सालपछि") == "2 सालपछि"
    assert normalize("दुई वर्ष पछि") == "2 वर्ष पछि"
    assert normalize("दुई हजार उनन्तीस साल") == "दुई हजार उनन्तीस साल"
    assert normalize("वर्ष दुई हजार पच्चिस") == "वर्ष दुई हजार पच्चिस"
    assert normalize("सन् उन्नाइस सय उनन्चालिस") == "सन् उन्नाइस सय उनन्चालिस"
    assert (
        normalize("बैसाख एक गते दुई हजार उनन्तीस साल")
        == "बैसाख एक गते दुई हजार उनन्तीस साल"
    )
    assert normalize("बैसाख दस") == "बैसाख दस"
    assert normalize("दस बैसाख") == "दस बैसाख"
    assert normalize("जेठ एघार") == "जेठ एघार"
    assert normalize("दुई गुणा तीन") == "दुई गुणा तीन"
    assert normalize("दुई जोड तीन बराबर पाँच") == "दुई जोड तीन बराबर पाँच"
    assert normalize("दुई डलर") == "दुई डलर"
    assert normalize("डलर दुई") == "डलर दुई"
    assert normalize("तीन युरो") == "तीन युरो"
    assert normalize("पाउन्ड पाँच") == "पाउन्ड पाँच"
    assert normalize("दुई किताब र तीन कलम") == "2 किताब र 3 कलम"
    assert normalize("दुई हजार उनन्तीस साल। पाँच") == "दुई हजार उनन्तीस साल। 5"
    assert normalize("दुई हजार लाख") == "दुई हजार लाख"  # Ascending scale.
    assert normalize("दुई लाख दुई लाख") == "दुई लाख दुई लाख"  # Repeated scale.
    assert normalize("दुई सय सय") == "दुई सय सय"  # Malformed continuation.
    assert normalize("एक खर्ब दस") == "100000000010"
    assert normalize("दुई सय एक") == "201"
    assert (
        normalize(
            "उनान्सय खर्ब उनान्सय अर्ब उनान्सय करोड उनान्सय लाख "
            "उनान्सय हजार नौ सय उनान्सय"
        )
        == "9999999999999"
    )
    assert normalize("सय खर्ब") == "सय खर्ब"  # Above the documented limit.
    assert normalize("10000000000000") == "10000000000000"


def test_nepali_forward_parser_matches_omniglot_cardinals_zero_to_ninety_nine() -> None:
    """Validate Nepali lexical forms against Omniglot's full cardinal table."""
    from hyperion.text_norm.nepali_number_normalizer import (
        NepaliWordToDigitsNumberNormalizer,
    )

    normalize = NepaliWordToDigitsNumberNormalizer()
    omniglot_cardinals = (
        "सुन्ना",
        "एक",
        "दुई",
        "तीन",
        "चार",
        "पाँच",
        "छ",
        "सात",
        "आठ",
        "नौ",
        "दस",
        "एघार",
        "बाह्र",
        "तेह्र",
        "चौध",
        "पन्ध्र",
        "सोह्र",
        "सत्र",
        "अठार",
        "उन्नाइस",
        "बिस",
        "एक्काइस",
        "बाइस",
        "तेइस",
        "चौबिस",
        "पच्चिस",
        "छब्बिस",
        "सत्ताइस",
        "अट्ठाइस",
        "उनन्तिस",
        "तिस",
        "एकतिस",
        "बत्तिस",
        "तेत्तिस",
        "चौतिस",
        "पैँतिस",
        "छत्तिस",
        "सैँतिस",
        "अठतिस",
        "उनन्चालिस",
        "चालिस",
        "एकचालिस",
        "बयालिस",
        "त्रिचालिस",
        "चवालिस",
        "पैँतालिस",
        "छयालिस",
        "सतचालिस",
        "अठचालिस",
        "उनन्चास",
        "पचास",
        "एकाउन्न",
        "बाउन्न",
        "त्रिपन्न",
        "चवन्न",
        "पचपन्न",
        "छपन्न",
        "सन्ताउन्न",
        "अन्ठाउन्न",
        "उनसट्ठी",
        "साठी",
        "एकसट्ठी",
        "बयसट्ठी",
        "त्रिसट्ठी",
        "चौसट्ठी",
        "पैँसट्ठी",
        "छयसट्ठी",
        "सतसट्ठी",
        "अठसट्ठी",
        "उनन्सत्तरी",
        "सत्तरी",
        "एकहत्तर",
        "बहत्तर",
        "त्रिहत्तर",
        "चौहत्तर",
        "पचहत्तर",
        "छयहत्तर",
        "सतहत्तर",
        "अठहत्तर",
        "उनासी",
        "असी",
        "एकासी",
        "बयासी",
        "त्रियासी",
        "चौरासी",
        "पचासी",
        "छयासी",
        "सतासी",
        "अठासी",
        "उनान्नब्बे",
        "नब्बे",
        "एकान्नब्बे",
        "बयान्नब्बे",
        "त्रियान्नब्बे",
        "चौरान्नब्बे",
        "पन्चान्नब्बे",
        "छयान्नब्बे",
        "सन्तान्नब्बे",
        "अन्ठान्नब्बे",
        "उनान्सय",
    )
    for value, words in enumerate(omniglot_cardinals):
        if value == 1:
            # Standalone एक is ambiguous; classifier and list contexts are tested above.
            assert normalize(words) == words
            continue
        assert normalize(words) == str(value), (value, words)


def test_tagalog_forward_parser_uses_native_cardinal_grammar() -> None:
    """Check independently attested Filipino forms, linkers, and boundaries.

    Examples follow native-cardinal tables from Learning Tagalog, Omniglot,
    and Pinhok, together with contemporary linker rules and sentence examples
    in the Filipino Grammar guide from Elon.io.
    """
    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogWordToDigitsNumberNormalizer,
    )

    normalize = TagalogWordToDigitsNumberNormalizer()
    examples = {
        "sero": "0",
        "isa": "1",
        "dalawa": "2",
        "apat": "4",
        "sampu": "10",
        "labing-isa": "11",
        "labindalawa": "12",
        "labing-apat": "14",
        "labinlima": "15",
        "dalawampu": "20",
        "dalawampu't isa": "21",
        "dalawampu’t dalawa": "22",
        "tatlumpu't dalawa": "32",
        "walumpu't lima": "85",
        "siyamnapu": "90",
        "isang daan": "100",
        "sandaan": "100",
        "isang daan at dalawampu": "120",
        "dalawang daan": "200",
        "tatlong daan": "300",
        "apat na raan": "400",
        "limang daan": "500",
        "anim na raan": "600",
        "pitong daan": "700",
        "walong daan": "800",
        "siyam na raan": "900",
        "isang libo": "1000",
        "sanlibo": "1000",
        "isang libo't-isa": "1001",
        "isang libo’t isa": "1001",
        "dalawang libo": "2000",
        "sampung libo": "10000",
        "isang libong tao": "1000 tao",
        "sampung libong tao": "10000 tao",
        "isang daang libo": "100000",
        "limang daang libo": "500000",
        "isang milyon": "1000000",
        "limang milyong tao": "5000000 tao",
        "isang bilyong tao": "1000000000 tao",
        "isang daang milyon": "100000000",
        (
            "isang milyon dalawang daan at tatlumpu't apat na libo "
            "limang daan at animnapu't pito"
        ): "1234567",
    }
    for words, expected in examples.items():
        assert normalize(words) == expected, words

    assert normalize("May dalawampu't isa akong aklat.") == ("May 21 akong aklat.")
    assert normalize("dalawampu't limang kalahok") == "25 kalahok"
    assert normalize("dalawa, tatlo at apat") == "2, 3 at 4"
    assert normalize("dalawa tatlo") == "dalawa tatlo"
    assert normalize("limang piso") == "limang piso"  # Currency context.
    assert normalize("siyam na piso") == "siyam na piso"
    assert normalize("dalawa punto lima") == "dalawa punto lima"
    assert normalize("dalawa at kalahati") == "dalawa at kalahati"
    assert normalize("dalawa Mayo") == "dalawa Mayo"  # Date-like context.
    assert normalize("Mayo dalawa") == "Mayo dalawa"  # Month before date number.
    assert normalize("negatibo lima") == "negatibo lima"  # Word-signed number.
    assert normalize("minus lima") == "minus lima"  # Word-signed number.
    assert normalize("ika lima") == "ika lima"  # Ordinal marker.
    assert normalize("Mayo. lima") == "Mayo. 5"  # Sentence boundary resets context.
    assert normalize("alas dos") == "alas dos"  # Spanish-derived clock form.
    assert normalize("dalawa libo") == "dalawa libo"  # Missing linker.
    assert normalize("dalawang daan libo") == "dalawang daan libo"
    assert normalize("isang libong") == "isang libong"
    assert normalize("isang libong lima") == "isang libong lima"
    assert normalize("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"

    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogDigitsToWordsNumberNormalizer,
    )

    reverse = TagalogDigitsToWordsNumberNormalizer()
    assert reverse("12345") == ("labindalawang libo tatlong daan at apatnapu't lima")


def test_bashkir_forward_parser_uses_explicit_cardinal_composition() -> None:
    """Check Bashkir composition against its grammar and number table.

    The independent examples are listed in Usmanova's learner grammar,
    Bashlang's official grammar and vocabulary, and Omniglot. Bare ``бер``
    remains unchanged because it is also an indefinite determiner.
    """
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirWordToDigitsNumberNormalizer,
    )

    normalize = BashkirWordToDigitsNumberNormalizer()
    examples = {
        "нуль": "0",
        "ике": "2",
        "өс": "3",
        "ун": "10",
        "ун бер": "11",
        "ун туғыҙ": "19",
        "егерме": "20",
        "егерме бер": "21",
        "етмеш бер": "71",
        "йөҙ": "100",
        "йөҙ ҙә бер": "101",
        "ике йөҙ": "200",
        "ике йөҙ бер": "201",
        "мең": "1000",
        "бер мең": "1000",
        "бер мең бер йөҙ ҙә етмеш ете": "1177",
        "бер мең туғыҙ йөҙ ҡырҡ алты": "1946",
        "миллион": "1000000",
        "бер миллион бер": "1000001",
        "миллиард": "1000000000",
        "бер миллиард": "1000000000",
        "бер миллиард бер": "1000000001",
        (
            "туғыҙ йөҙ туҡһан туғыҙ миллиард туғыҙ йөҙ туҡһан туғыҙ миллион "
            "туғыҙ йөҙ туҡһан туғыҙ мең туғыҙ йөҙ туҡһан туғыҙ"
        ): "999999999999",
        "Миндә егерме бер китап.": "Миндә 21 китап.",
        "бер йөҙ, ике йөҙ": "100, 200",
        "бер китап": "бер китап",
        "йөҙ нуль": "йөҙ нуль",
        "йөҙ ҙә нуль": "йөҙ ҙә нуль",
        "ике йөҙ нуль": "ике йөҙ нуль",
        "ике йөҙөнсө": "ике йөҙөнсө",
        "егерме-ләп": "егерме-ләп",
        "ике март": "ике март",
        # Bashlang §23: distributive forms are not cardinal expressions.
        "ун икешәр": "ун икешәр",
        "икешәр йөҙ": "икешәр йөҙ",
        # Bashlang §23: approximation and fractional constructions stay intact.
        "егерме тирәһе": "егерме тирәһе",
        "бер илле": "бер илле",
        "дүрттән бер": "дүрттән бер",
        "етенән өс": "етенән өс",
        "бер бөтөн ундан ике": "бер бөтөн ундан ике",
        "ун сәғәт": "ун сәғәт",
        "ике һум": "ике һум",
        "ике нөктә биш": "ике нөктә биш",
        "минус ике": "минус ике",
        "ике һәм өс": "2 һәм 3",
        "ике өс": "ике өс",
        "мең миллион": "мең миллион",
        "ике миллион мең": "2001000",
        "нуль мең": "нуль мең",
        "1.5 -2 2024-01-02": "1.5 -2 2024-01-02",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_luxembourgish_forward_parser_uses_compound_cardinal_rules() -> None:
    """Check sourced Luxembourgish compounds, gender forms, and boundaries."""
    from hyperion.text_norm.luxembourgish_number_normalizer import (
        LuxembourgishWordToDigitsNumberNormalizer,
    )

    normalize = LuxembourgishWordToDigitsNumberNormalizer()
    examples = {
        "null": "0",
        "eent": "1",
        "zwee": "2",
        "zwou": "2",
        "dräi": "3",
        "véier": "4",
        "fënnef": "5",
        "néng": "9",
        "zéng": "10",
        "eelef": "11",
        "zwielef": "12",
        "dräizéng": "13",
        "véierzéng": "14",
        "fofzéng": "15",
        "siechzéng": "16",
        "siwwenzéng": "17",
        "uechtzéng": "18",
        "nonzéng": "19",
        "zwanzeg": "20",
        "eenanzwanzeg": "21",
        "zweeanzwanzeg": "22",
        "dräianzwanzeg": "23",
        "véieranzwanzeg": "24",
        "fënnefanzwanzeg": "25",
        "nénganzwanzeg": "29",
        "drësseg": "30",
        "véierzeg": "40",
        "fofzeg": "50",
        "sechzeg": "60",
        "siwwenzeg": "70",
        "achtzeg": "80",
        "nonzeg": "90",
        "néngannonzeg": "99",
        "honnert": "100",
        "honnerteent": "101",
        "honnertzéng": "110",
        "honnertfënnefanzwanzeg": "125",
        "zweehonnert": "200",
        "nénghonnertnéngannonzeg": "999",
        "dausend": "1000",
        "zweedausend": "2000",
        "zweedausendsechsanzwanzeg": "2026",
        "eng millioun": "1000000",
        "Ech hunn eenanzwanzeg Bicher.": "Ech hunn 21 Bicher.",
        "zwee Kanner": "2 Kanner",
        "zwee Meter Stoff": "2 Meter Stoff",
        "Ech si fënnefanzwanzeg (Joer al).": "Ech si 25 (Joer al).",
        "am Joer zweedausendsechsanzwanzeg": ("am Joer zweedausendsechsanzwanzeg"),
        "eng Fra": "eng Fra",
        "een Mann": "een Mann",
        "ee Kand": "ee Kand",
        "dräi Euro fofzeg": "dräi Euro fofzeg",
        "zéng Komma fënnef": "zéng Komma fënnef",
        "fënnef op dräi": "fënnef op dräi",
        "zwielef Mee": "zwielef Mee",
        "zwee an dräi": "2 an 3",
        "zwee dausend": "zwee dausend",
        "zwee milliounen": "zwee milliounen",
        "eent millioun": "eent millioun",
        "een millioun": "een millioun",
        "eng milliard": "eng milliard",
        "1.250,50 € -2": "1.250,50 € -2",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_yiddish_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Yiddish's sourced cardinal grammar and conservative boundaries."""
    from hyperion.text_norm.yiddish_number_normalizer import (
        YiddishWordToDigitsNumberNormalizer,
    )

    normalize = YiddishWordToDigitsNumberNormalizer()
    examples = {
        "נול": "0",
        "אײנס": "1",
        "צװײ": "2",
        "דרײַ": "3",
        "צען": "10",
        "עלף": "11",
        "דרײַצן": "13",
        "צוואַנציק": "20",
        "איין און צוואנציק": "21",
        "צוויי און צוואנציק": "22",
        "נײַן און צוואנציק": "29",
        "דרײַסיק": "30",
        # Independent YiddishPOP grammar examples validate productive
        # unit-before-tens, hundred, thousand, and million composition.
        "אײן און צװאַנציק": "21",
        "פֿיר און דרײַסיק": "34",
        "צװײ הונדערט אײן און צװאַנציק": "221",
        "דרײַ הונדערט פֿינף און זיבעציק": "375",
        "פֿינף טױזנט נײַן הונדערט פֿיר און פֿערציק": "5944",
        "פֿינף און זעכציק טױזנט נײַן הונדערט פֿיר און פֿערציק": "65944",
        "זיבן און צװאַנציק מיליאָן זעקס הונדערט זיבן און אַכציק טױזנט אַכט הונדערט צװעלף": "27687812",
        "הונדערט און אײנס": "101",
        "טױזנט און אײנס": "1001",
        "אַ מיליאָן": "1000000",
        "אַ מיליאַרד": "1000000000",
        "צוויי מיליאָנען": "2000000",
        "נײַנציק": "90",
        "הונדערט": "100",
        "הונדערט נול": "הונדערט נול",
        "צװײ הונדערט": "200",
        "דרײַ הונדערט": "300",
        "טויזנט": "1000",
        "צען טויזנט": "10000",
        "הונדערט טויזנט": "100000",
        "מיליאָן": "1000000",
        "ביליאָן": "1000000000",
        "טריליאָן": "1000000000000",
    }
    for words, expected in examples.items():
        assert normalize(words) == expected, words

    assert normalize("איך האָב צװײ הונדערט ביכער.") == "איך האָב 200 ביכער."
    assert normalize("צען עלף") == "צען עלף"  # Adjacent number phrases.
    assert normalize("צען און עלף") == "10 און 11"
    assert normalize("צען, עלף און צוועלף") == "10, 11 און 12"
    assert normalize("צען פּונקט איין") == "צען פּונקט איין"
    assert normalize("דרײַ פּראָצענט") == "דרײַ פּראָצענט"
    assert normalize("מיליאָנען") == "מיליאָנען"
    assert normalize("איין מיליאָנען") == "איין מיליאָנען"
    assert normalize("אַ הונדערט עפּל") == "אַ הונדערט עפּל"
    assert normalize("איין הונט") == "1 הונט"
    assert normalize("צוואַנציקסטער") == "צוואַנציקסטער"  # Ordinal.
    assert normalize("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"


def test_lingala_forward_parser_uses_sourced_na_and_scale_grammar() -> None:
    """Check Lingala cardinals against the dictionary's source-authored vectors."""
    import unicodedata

    from hyperion.text_norm.lingala_number_normalizer import (
        LingalaWordToDigitsNumberNormalizer,
    )

    normalize = LingalaWordToDigitsNumberNormalizer()
    examples = {
        "libungutulu": "0",
        "mókó": "1",
        "míbalé": "2",
        "mísáto": "3",
        "mínei": "4",
        "mítáno": "5",
        "motóbá": "6",
        "nsambo": "7",
        "mwámbe": "8",
        "libwá": "9",
        "zómi": "10",
        "zómi na mókó": "11",
        "zómi na mítáno": "15",
        "ntúkú míbalé": "20",
        "ntúkú míbalé na mókó": "21",
        "ntúkú mísáto na míbalé": "32",
        "nkámá": "100",
        "nkámá na mókó": "101",
        "nkámá na zómi": "110",
        "nkámá na zómi na mítáno": "115",
        "nkámá na ntúkú míbalé": "120",
        "nkámá na ntúkú míbalé na motóbá": "126",
        "nkámá na ntúkú mítáno na nsambo": "157",
        "nkámá míbalé": "200",
        "nkámá míbalé na mókó": "201",
        "nkámá míbalé na zómi": "210",
        "nkámá míbalé na ntúkú míbalé na míbalé": "222",
        "nkámá mítáno": "500",
        "nkámá nsambo na ntúkú mítáno na mísáto": "753",
        "nkóto": "1000",
        "nkóto na nkámá míbalé na ntúkú mísáto na mínei": "1234",
        "nkóto libwá na nkámá mwámbe na ntúkú nsambo na mítáno": "9875",
        "nkóto nsambo na nkámá mítáno na ntúkú mísáto na libwá": "7539",
        "minkoko mínei na nkóto nsambo na nkámá mítáno na ntúkú mísáto na libwá": "47539",
        (
            "bilúndu mwámbe na minkoko mínei na nkóto nsambo na nkámá mítáno "
            "na ntúkú mísáto na libwá"
        ): "847539",
        "efúku": "1000000",
    }
    for words, expected in examples.items():
        assert normalize(words) == expected, words

    assert normalize("mísató") == "3"  # Omniglot spelling variant.
    assert normalize("motóba") == "6"
    assert normalize("sámbó") == "7"
    assert normalize("monkámá") == "100"
    assert normalize("makiasi") == "1000000"
    assert normalize(unicodedata.normalize("NFD", "mókó")) == "1"
    assert normalize("Nazali na ntúkú míbalé na mókó buku.") == ("Nazali na 21 buku.")
    assert normalize("mókó, míbalé mpe mísáto") == "1, 2 mpe 3"
    assert normalize("mókó míbalé") == "mókó míbalé"
    assert normalize("mókó na míbalé") == "mókó na míbalé"  # Not an additive sum.
    assert normalize("mókó na mókó") == "mókó na mókó"  # Distributive phrase.
    assert normalize("mibale ya mbongo") == "mibale ya mbongo"  # Currency context.
    assert normalize("nkámá na nkóto") == "nkámá na nkóto"  # Ascending scale.
    assert normalize("efúku na mókó") == "efúku na mókó"  # Above parser bound.
    assert normalize("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"


def test_amharic_forward_parser_uses_explicit_additive_grammar() -> None:
    """Check Amharic cardinals and the sourced one/determiner ambiguity."""
    from hyperion.text_norm.amharic_number_normalizer import (
        AmharicDigitsToWordsNumberNormalizer,
        AmharicWordToDigitsNumberNormalizer,
    )

    normalize = AmharicWordToDigitsNumberNormalizer()
    cases = {
        "ዜሮ": "0",
        "አንድ": "አንድ",  # Also a masculine indefinite determiner.
        "ሁለት": "2",
        # Appleyard's Colloquial Amharic table lists this spelling of three.
        "ሦስት": "3",
        "አስራ ሦስት": "13",
        "ሁለት መቶ ሦስት": "203",
        "አስር": "10",
        "አሥር": "10",
        "አስራ አንድ": "11",
        "አስራ ሁለት": "12",
        "አስራ ሶስት": "13",
        "አስራ አራት": "14",
        "አስራ አምስት": "15",
        "አስራ ስድስት": "16",
        "አስራ ሰባት": "17",
        "አስራ ስምንት": "18",
        "አስራ ዘጠኝ": "19",
        "ሀያ": "20",
        "ሃያ": "20",
        "ሀያ አንድ": "21",
        "ሃያ ሦስት": "23",
        "ሰላሳ": "30",
        "ሠላሳ": "30",
        "ሠላሳ አንድ": "31",
        "ሰላሳ አምስት": "35",
        "አርባ": "40",
        "ሀምሳ": "50",
        "ሃምሳ": "50",
        "ሀምሳ አንድ": "51",
        "ስልሳ": "60",
        "ስድሳ": "60",
        "ሰባ": "70",
        "ሰማንያ": "80",
        "ሰማንያ ዘጠኝ": "89",
        "ዘጠና": "90",
        "መቶ": "100",
        "መቶ አምስት": "105",
        "መቶ አስራ ሁለት": "112",
        "መቶ አምሳ ሰባት": "157",
        "ሁለት መቶ ሰላሳ": "230",
        "ሁለት መቶ አስራ ሁለት": "212",
        "ሺህ": "1000",
        "ስምንት ሺህ አምስት መቶ ዘጠና ሶስት": "8593",
        # Harvard ELIAS independently gives six thousand five hundred.
        "ስድስት ሺ አምስት መቶ": "6500",
        "አስር ሺህ": "10000",
        "አሥር ሺህ": "10000",
        "መቶ ሺህ": "100000",
        "አንድ ሚሊዮን": "1000000",
        # The Amhara Grade 4 mathematics textbook lists billion place values
        # and exercises composing large values from million/thousand groups.
        "አንድ ቢሊዮን": "1000000000",
        "መቶ ቢሊዮን": "100000000000",
        "አንድ ቢሊዮን አምስት መቶ ሀያ ሶስት ሚሊዮን አንድ መቶ ሀያ ስድስት ሺህ ሰባት መቶ አርባ ስምንት": "1523126748",
        # Harvard ELIAS uses the alternative spelling ``ቢልዮን``.
        "አምስት ቢልዮን": "5000000000",
        # Harvard ELIAS, Numbers monologue: “one million three hundred thousand”.
        "አንድ ሚሊዮን ሰዎስት መቶ ሺ": "1300000",
        "አንድ ሰው": "አንድ ሰው",
        "አንድ መቶ": "100",
        "አንድ ሺህ": "1000",
        "አንድ, ሁለት": "1, 2",
        "አንድ፣ ሁለት": "1፣ 2",
        "ሁለት, አንድ": "2, 1",
        "ሁለት, አንድ ሰው": "2, አንድ ሰው",
        "በ2025 ሰዎች መጡ": "በ2025 ሰዎች መጡ",
        "ሀያ, አንድ": "20, 1",
        "ሁለት ሶስት": "ሁለት ሶስት",
        "አስራ": "አስራ",
        "ሁለት ሺህ መቶ": "2100",
    }
    for words, expected in cases.items():
        assert normalize(words) == expected, words
    assert AmharicDigitsToWordsNumberNormalizer()("1000000") == "አንድ ሚሊዮን"
    assert AmharicDigitsToWordsNumberNormalizer()("1300000") == ("አንድ ሚሊዮን ሶስት መቶ ሺህ")
    reverse = AmharicDigitsToWordsNumberNormalizer()
    maximum = AmharicWordToDigitsNumberNormalizer.max_value
    maximum_words = reverse(str(maximum))
    assert normalize(maximum_words) == str(maximum)
    assert reverse(str(maximum + 1)) == str(maximum + 1)
    assert normalize("ሀምሳ አንድ, ሰማንያ") == "51, 80"
    assert normalize("አስር ሁለት") == "አስር ሁለት"
    assert normalize("አሥር አንድ") == "አሥር አንድ"
    assert normalize("ሀያ አስር") == "ሀያ አስር"
    assert normalize("ሀያ አስር ሺህ") == "ሀያ አስር ሺህ"
    assert normalize("መቶ ዜሮ") == "መቶ ዜሮ"
    assert normalize("ሺህ ዜሮ") == "ሺህ ዜሮ"
    assert normalize("አንድ ሚሊዮን ሁለት") == "1000002"
    assert normalize("ሁለት ሚሊዮን") == "2000000"
    assert normalize("አንድ ቢሊዮን ሁለት ሚሊዮን") == "1002000000"
    assert normalize("አንድ ቢሊዮን ሺህ") == "አንድ ቢሊዮን ሺህ"
    assert normalize("አንድ ትሪሊዮን") == "አንድ ትሪሊዮን"
    # Unsupported decimal, percentage, and currency phrases must not be
    # partially converted into separate cardinal numbers.
    assert normalize("ሁለት ነጥብ አምስት") == "ሁለት ነጥብ አምስት"
    assert normalize("ዘጠና ዘጠኝ በመቶ") == "ዘጠና ዘጠኝ በመቶ"
    assert normalize("ሁለት ብር አምስት ሳንቲም") == "ሁለት ብር አምስት ሳንቲም"
    assert normalize("ስድስት ዶላር") == "ስድስት ዶላር"
    assert normalize("ሁለተኛ") == "ሁለተኛ"  # Source lists it as an ordinal.
    assert normalize("፪") == "፪"  # Ethiopic numeral glyphs are unsupported.
    # Date/time contexts are outside the cardinal parser's scope.
    assert normalize("ጥር ሀምሳ") == "ጥር ሀምሳ"
    assert normalize("ሀምሳ ጥር") == "ሀምሳ ጥር"
    assert normalize("ሁለት ሰዓት") == "ሁለት ሰዓት"
    assert normalize("ከሰዓት ሁለት") == "ከሰዓት ሁለት"
    assert normalize("ሁለት ሰዓት ሰላሳ ደቂቃ") == "ሁለት ሰዓት ሰላሳ ደቂቃ"


def test_javanese_forward_parser_uses_register_aware_explicit_grammar() -> None:
    """Check Javanese register variants, place composition, and ambiguity."""
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseWordToDigitsNumberNormalizer,
    )

    normalize = JavaneseWordToDigitsNumberNormalizer()
    cases = {
        "das": "0",  # Official KBJI: circle-shaped sign, numeral zero.
        "nul": "0",  # Omniglot's independently listed cardinal zero.
        "sepuluh": "10",
        "sedasa": "10",
        "sewelas": "11",
        "nembelas": "16",
        "ro welas": "12",
        "kalih welas": "12",
        # Omniglot lists these Krama spellings as fused Latin compounds.
        "kalihwelas": "12",
        "tigangwelas": "13",
        "sekawanwelas": "14",
        "gangsalwelas": "15",
        "salikur": "21",
        "ro likur": "22",
        "kalih likur": "22",
        "setunggallikur": "21",
        "kalihlikur": "22",
        "telulikur": "23",
        "tiganglikur": "23",
        "sekawanlikur": "24",
        "nemlikur": "26",
        "pitulikur": "27",
        "wolulikur": "28",
        "sangalikur": "29",
        "salawe": "25",
        "salangkung": "25",
        "telung puluh siji": "31",
        "rongpuluh": "20",
        "kalihdasa": "20",
        "telungpuluh": "30",
        "tigangdasa": "30",
        "patangpuluh": "40",
        "patangdasa": "40",
        "pitungpuluh": "70",
        "pitungdasa": "70",
        "wolungpuluh": "80",
        "wolungdasa": "80",
        "sangangpuluh": "90",
        "sangangdasa": "90",
        "selawé": "25",
        "patlikur": "24",
        "kawan likur": "24",
        "rorikur": "22",
        "pat sasur": "35",
        "limang sasur": "45",
        "nem sasur": "55",
        "salapan": "salapan",
        "salapan dina": "35 dina",
        "rong taun": "2 taun",
        "siji taun": "1 taun",
        "limang kilo": "5 kilo",
        "wolung jam": "8 jam",
        "tigang dinten": "3 dinten",
        # TUFS Javanese 1, §6, pp. 35–38: preserve complete clock/date
        # constructions, including their minute/year/day numerals.
        "Jam loro kurang sepuluh menit": "Jam loro kurang sepuluh menit",
        "Jam setengah nem luwih lima ésuk": "Jam setengah nem luwih lima ésuk",
        "Pukul setunggal langkung sadasa menit": (
            "Pukul setunggal langkung sadasa menit"
        ),
        "Saiki taun rong èwu pitulas": "Saiki taun rong èwu pitulas",
        "Saiki tanggal selawé Januari": "Saiki tanggal selawé Januari",
        "telulas koma sepuluh": "telulas koma sepuluh",
        "telulas persen": "telulas persen",
        "telulas rupiah": "telulas rupiah",
        "telulas ringgit": "telulas ringgit",
        "telulas%": "telulas%",
        "$telulas": "$telulas",
        "₽telulas": "₽telulas",
        "minus sepuluh": "minus sepuluh",
        "telulas plus sepuluh": "telulas plus sepuluh",
        "telulas + sepuluh": "telulas + sepuluh",
        "sèket": "50",
        "sawidak": "60",
        "satus": "100",
        "setunggal atus": "100",
        "rong atus lima": "205",
        "satus das": "satus das",
        "rong atus das": "rong atus das",
        "sèwu das": "sèwu das",
        "rong yuta das": "rong yuta das",
        "telung puluh lima": "35",
        "sèwu": "1000",
        "setunggal èwu": "1000",
        "saiwu": "1000",
        # A scale noun needs a coefficient; zero cannot multiply a scale.
        "ewu": "ewu",
        "ewu telu": "ewu telu",
        "das ewu": "das ewu",
        "nul yuta": "nul yuta",
        "das yuta": "das yuta",
        "siji ewu rong atus telung puluh lima": "1235",
        "loro ewu telung atus patang puluh lima": "2345",
        "satus ewu": "100000",
        "sayuta": "1000000",
        "seyuta": "1000000",
        "setunggal yuta": "1000000",
        "rong yuta": "2000000",
        "telung yuta": "3000000",
        "satus yuta": "100000000",
        "samilyar": "1000000000",
        "semilyar": "1000000000",
        "setunggal milyar": "1000000000",
        "rong milyar": "2000000000",
        "sangang atus milyar": "900000000000",
        "rong milyar telung yuta": "2003000000",
        "milyar": "milyar",
        "siji yuta rong ewu": "1002000",
        (
            "sangang atus sangang puluh sangang yuta "
            "sangang atus sangang puluh sangang ewu "
            "sangang atus sangang puluh sangang"
        ): "999999999",
        "yuta": "yuta",  # Bare scale noun is not the attested one-million form.
        "rong yuta lan telung yuta": "2000000 lan 3000000",
        "loro": "loro",  # Ambiguous with the adjective meaning “sick”.
        "siji": "siji",  # Keep an uncontextualized unit unchanged.
        "Aku loro teka.": "Aku loro teka.",  # Standalone adjective in a sentence.
        "loro telu": "loro telu",  # Adjacent independent numerals.
        "rong puluh lima": "25",
    }
    for words, expected in cases.items():
        assert normalize(words) == expected, words

    krama = JavaneseWordToDigitsNumberNormalizer(register="krama")
    assert krama("kalih dasa kalih") == "22"
    assert krama("rong puluh loro") == "22"
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseDigitsToWordsNumberNormalizer,
    )

    assert JavaneseDigitsToWordsNumberNormalizer(register="krama")("kalihwelas") == (
        "kalih welas"
    )


def test_javanese_reverse_renderer_supports_sourced_large_scales() -> None:
    """Check million/billion forms and canonical register output."""
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseDigitsToWordsNumberNormalizer,
        JavaneseWordToDigitsNumberNormalizer,
    )

    ngoko = JavaneseDigitsToWordsNumberNormalizer()
    krama = JavaneseDigitsToWordsNumberNormalizer(register="krama")
    assert ngoko("1000000 2000000 3000000 100000000") == (
        "sayuta rong yuta telung yuta satus yuta"
    )
    assert krama("1000000 2000000") == "setunggal yuta kalih yuta"
    assert ngoko("1000000000 2000000000 1000000001") == (
        "samilyar rong milyar samilyar siji"
    )
    assert krama("1000000000 2000000000 1000000001") == (
        "setunggal milyar kalih milyar setunggal milyar setunggal"
    )
    ngoko_examples = (
        ("rolikur", "22"),
        ("patlikur", "24"),
        ("nem likur", "26"),
        ("telung atus", "300"),
        ("patang atus", "400"),
        ("limang atus", "500"),
    )
    krama_examples = (
        ("tiga likur", "23"),
        ("kawan likur", "24"),
        ("nem likur", "26"),
        ("kawan dasa", "40"),
        ("sewidak", "60"),
        ("tigang atus", "300"),
        ("kawan atus", "400"),
    )
    ngoko_forms = " ".join(phrase for phrase, _ in ngoko_examples)
    krama_forms = " ".join(phrase for phrase, _ in krama_examples)
    assert ngoko("22 24 26 300 400 500") == ngoko_forms
    assert krama("23 24 26 40 60 300 400") == krama_forms
    ngoko_normalize = JavaneseWordToDigitsNumberNormalizer()
    krama_normalize = JavaneseWordToDigitsNumberNormalizer(register="krama")
    for phrase, value in ngoko_examples:
        assert ngoko_normalize(phrase) == value
    for phrase, value in krama_examples:
        assert krama_normalize(phrase) == value
    assert krama("23") == "tiga likur"  # TUFS §6, p. 32.
    assert JavaneseWordToDigitsNumberNormalizer(register="krama")("tiga likur") == "23"
    assert ngoko("1002000") == "sayuta rong èwu"
    assert ngoko("100000") == "satus èwu"
    assert krama("100000") == "satus èwu"
    assert (
        JavaneseWordToDigitsNumberNormalizer(register="krama")("satus èwu") == "100000"
    )
    assert ngoko("999999999") == (
        "sangang atus sangang puluh sanga yuta "
        "sangang atus sangang puluh sanga èwu "
        "sangang atus sangang puluh sanga"
    )
    assert ngoko("999999999999") == (
        "sangang atus sangang puluh sanga milyar "
        "sangang atus sangang puluh sanga yuta "
        "sangang atus sangang puluh sanga èwu "
        "sangang atus sangang puluh sanga"
    )
    assert ngoko("1000000000000") == "1000000000000"
    assert JavaneseWordToDigitsNumberNormalizer()("samilyar") == "1000000000"
    assert (
        JavaneseWordToDigitsNumberNormalizer(register="krama")("setunggal milyar")
        == "1000000000"
    )
    assert JavaneseWordToDigitsNumberNormalizer()("semilyar") == "1000000000"
    assert JavaneseWordToDigitsNumberNormalizer()("rong milyar") == "2000000000"
    assert JavaneseWordToDigitsNumberNormalizer()("milyar") == "milyar"
    assert JavaneseWordToDigitsNumberNormalizer()(ngoko("999999999999")) == (
        "999999999999"
    )
    from hyperion.text_norm.javanese_text_normalizer import JavaneseTextNormalizer

    assert JavaneseTextNormalizer()("Aku duwe 1000000000 buku.") == (
        "aku duwe samilyar buku"
    )
    assert (
        JavaneseTextNormalizer(register="krama")("Aku duwe 1000000000 buku.")
        == "aku duwe setunggal milyar buku"
    )
    assert JavaneseWordToDigitsNumberNormalizer()(ngoko("999999999")) == "999999999"


def test_javanese_reverse_renderer_supports_explicit_rupiah_subunits() -> None:
    """Render only explicit IDR amounts using sourced Javanese unit words."""
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseDigitsToWordsNumberNormalizer,
    )

    ngoko = JavaneseDigitsToWordsNumberNormalizer()
    krama = JavaneseDigitsToWordsNumberNormalizer(register="krama")
    assert ngoko("Rp1.000,50") == "sèwu rupiah sèket sen"
    assert ngoko("0,01 IDR") == "das rupiah siji sen"
    assert krama("IDR 1,50") == "setunggal rupiah sèket sen"
    assert ngoko("Rp1.000,000") == "Rp1.000,000"
    assert ngoko("$1.50") == "$1.50"


def test_javanese_reverse_renderer_matches_tufs_cardinal_table() -> None:
    """Validate canonical Ngoko and Krama forms against TUFS §6, pp. 31–32."""
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseDigitsToWordsNumberNormalizer,
    )

    ngoko = JavaneseDigitsToWordsNumberNormalizer()
    krama = JavaneseDigitsToWordsNumberNormalizer(register="krama")
    ngoko_examples = {
        1: "siji",
        2: "loro",
        3: "telu",
        4: "papat",
        5: "lima",
        6: "enem",
        7: "pitu",
        8: "wolu",
        9: "sanga",
        10: "sepuluh",
        11: "sewelas",
        12: "rolas",
        13: "telulas",
        14: "patbelas",
        15: "limalas",
        16: "nembelas",
        17: "pitulas",
        18: "wolulas",
        19: "sangalas",
        20: "rong puluh",
        21: "selikur",
        22: "rolikur",
        23: "telu likur",
        24: "patlikur",
        25: "selawé",
        26: "nem likur",
        27: "pitu likur",
        28: "wolu likur",
        29: "sanga likur",
        30: "telung puluh",
        31: "telung puluh siji",
        32: "telung puluh loro",
        40: "patang puluh",
        50: "sèket",
        52: "sèket loro",
        60: "sewidak",
        64: "sewidak papat",
        70: "pitung puluh",
        80: "wolung puluh",
        90: "sangang puluh",
        100: "satus",
        300: "telung atus",
        1000: "sèwu",
        2000: "rong èwu",
        10000: "sepuluh èwu",
        100000: "satus èwu",
        1000000: "sayuta",
    }
    krama_examples = {
        1: "setunggal",
        2: "kalih",
        3: "tiga",
        4: "sekawan",
        5: "gangsal",
        6: "nem",
        7: "pitu",
        8: "wolu",
        9: "sanga",
        10: "sedasa",
        11: "sewelas",
        12: "kalih welas",
        13: "tiga welas",
        14: "sekawan welas",
        15: "gangsal welas",
        16: "nembelas",
        17: "pitulas",
        18: "wolulas",
        19: "sangalas",
        20: "kalih dasa",
        21: "selikur",
        22: "kalih likur",
        23: "tiga likur",
        24: "kawan likur",
        25: "selangkung",
        26: "nem likur",
        27: "pitu likur",
        28: "wolu likur",
        29: "sanga likur",
        30: "tigang dasa",
        31: "tigang dasa setunggal",
        32: "tigang dasa kalih",
        40: "kawan dasa",
        50: "sèket",
        52: "sèket kalih",
        60: "sewidak",
        64: "sewidak sekawan",
        70: "pitung dasa",
        80: "wolung dasa",
        90: "sangang dasa",
        100: "setunggal atus",
        300: "tigang atus",
        1000: "setunggal èwu",
        2000: "kalih èwu",
        10000: "sedasa èwu",
        100000: "satus èwu",
        1000000: "setunggal yuta",
    }
    for value, words in ngoko_examples.items():
        assert ngoko(str(value)) == words, value
    for value, words in krama_examples.items():
        assert krama(str(value)) == words, value


def test_sundanese_reverse_renderer_supports_integer_percentages() -> None:
    """Use the dictionary-attested Sundanese ``persén`` percentage unit."""
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    assert normalize("5%") == "lima persén"
    assert normalize("20％") == "dua puluh persén"
    assert normalize("−25٪") == "minus dua puluh lima persén"
    assert normalize("٥٠%") == "lima puluh persén"
    assert normalize("+5%") == "positif lima persén"
    assert normalize("05%") == "05%"
    assert normalize("1000000%") == "sajuta persén"
    assert normalize("5.5%") == "5.5%"


def test_sundanese_large_cardinal_anchors_are_exact_and_bidirectional() -> None:
    """Support only the two larger cardinal forms attested by the sources."""
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
        SundaneseWordToDigitsNumberNormalizer,
    )

    digits_to_words = SundaneseDigitsToWordsNumberNormalizer()
    words_to_digits = SundaneseWordToDigitsNumberNormalizer()
    assert digits_to_words("1000000000") == "samiliar"
    assert digits_to_words("1000000000000") == "satiriliun"
    assert digits_to_words("−1000000000") == "minus samiliar"
    assert digits_to_words("+1000000000000") == "positif satiriliun"
    assert digits_to_words("1000000001") == "1000000001"
    assert digits_to_words("999999999999") == "999999999999"
    assert digits_to_words("1000000000,5") == "1000000000,5"
    assert digits_to_words("1000000000%") == "1000000000%"
    assert digits_to_words("Rp1000000000") == "Rp1000000000"
    assert words_to_digits("samiliar") == "1000000000"
    assert words_to_digits("satiriliun") == "1000000000000"


def test_sundanese_reverse_renderer_supports_scientific_notation() -> None:
    """Use sourced math terms in a deterministic, non-evaluating convention."""
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    assert normalize("1e3") == "hiji kali sapuluh pangkat tilu"
    assert normalize("1,05 × 10**−3") == (
        "hiji koma enol lima kali sapuluh pangkat minus tilu"
    )
    assert normalize("−2,4E5") == "minus dua koma opat kali sapuluh pangkat lima"
    assert normalize("10e3") == "10e3"
    assert normalize("1.2e3") == "1.2e3"
    assert normalize("+1e3") == "positif hiji kali sapuluh pangkat tilu"
    assert normalize("Rp1e3") == "Rp1e3"
    assert normalize("1e3%") == "1e3%"
    assert normalize("1e10000001") == "1e10000001"
    assert normalize("1e") == "1e"


def test_sundanese_forward_parser_uses_sourced_decimal_cardinal_grammar() -> None:
    """Check published Sundanese native, Lilikuran, and scale examples."""
    import unicodedata

    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseWordToDigitsNumberNormalizer,
    )

    normalize = SundaneseWordToDigitsNumberNormalizer()
    cases = {
        "enol": "0",
        "nol": "0",
        "hiji": "1",
        "salapan": "9",
        "sabelas": "11",
        "dua belas": "12",
        "salapan belas": "19",
        "dua puluh hiji": "21",
        "salikur": "21",
        "dua likur": "22",
        "salapan likur": "29",
        "lima likur": "25",
        "salawé": "25",
        "saraju": "40",
        "sékat": "50",
        "sawidak": "60",
        "tujuh puluh lima": "75",
        "saratus tujuh puluh lima": "175",
        "saratus enol": "saratus enol",
        "tilu ratus enol": "tilu ratus enol",
        "samas": "400",
        "domas": "800",
        "salapan ratus salapan puluh salapan": "999",
        "sarébu": "1000",
        "sarébu enol": "sarébu enol",
        "tilu rébu tujuh": "3007",
        "lima rébu lima ratus": "5500",
        "salapan rébu salapan ratus salapan puluh salapan": "9999",
        "salaksa": "10000",
        "dua puluh lima rébu": "25000",
        "saketi": "100000",
        "tujuh ratus dua puluh lima rébu saratus genep puluh": "725160",
        "salapan ratus salapan puluh salapan rébu salapan ratus salapan puluh salapan": "999999",
        "sajuta": "1000000",
        "sabaran": "10000000",
        "samaliyun": "10000000",
        "salapan juta salapan ratus salapan puluh salapan rébu salapan ratus salapan puluh salapan": "9999999",
        "Angka 2026 teu dirobah.": "Angka 2026 teu dirobah.",
        "dua, tilu": "2, 3",
        "dua tilu": "dua tilu",
        "dua belas puluh": "dua belas puluh",
    }
    for words, expected in cases.items():
        assert normalize(words) == expected, words

    decomposed = unicodedata.normalize("NFD", "sarébu")
    assert normalize(decomposed) == "1000"


def test_lithuanian_forward_parser_uses_explicit_cardinal_grammar() -> None:
    """Check Lithuanian cardinals against independent grammar examples.

    Composition vectors come from num2words' separately maintained tests;
    lexical forms and scale agreement are checked against Lithuanian grammar
    references and the LDC language description.
    """
    from hyperion.text_norm.lithuanian_number_normalizer import (
        LithuanianDigitsToWordsNumberNormalizer,
        LithuanianWordToDigitsNumberNormalizer,
    )

    normalize = LithuanianWordToDigitsNumberNormalizer()
    examples = {
        "nulis": "0",
        "du": "2",
        "dešimt": "10",
        "vienuolika": "11",
        "devyniolika": "19",
        "dvidešimt": "20",
        "dvidešimt vienas": "21",
        "dvidešimt viena": "21",
        "trisdešimt devyni": "39",
        "devyniasdešimt devyni": "99",
        "šimtas": "100",
        "vienas šimtas dvidešimt trys": "123",
        "du šimtai": "200",
        "penki šimtai": "500",
        "du šimtai trisdešimt keturi": "234",
        "vienas tūkstantis": "1000",
        "vienas tūkstantis vienas": "1001",
        "dešimt tūkstančių": "10000",
        "vienuolika tūkstančių": "11000",
        "dvylika tūkstančių": "12000",
        "dvidešimt vienas tūkstantis": "21000",
        "šimtas tūkstančių": "100000",
        "du tūkstančiai dvylika": "2012",
        "vienas milijardas du šimtai trisdešimt keturi milijonai "
        "penki šimtai šešiasdešimt septyni tūkstančiai aštuoni šimtai "
        "devyniasdešimt": "1234567890",
        "du šimtai penkiolika naintilijonų keturi šimtai šešiasdešimt "
        "vienas oktilijonas keturi šimtai septyni septilijonai "
        "aštuoni šimtai devyniasdešimt du sikstilijonai trisdešimt devyni "
        "kvintilijonai du kvadrilijonai vienas šimtas penkiasdešimt "
        "septyni trilijonai vienas šimtas aštuoniasdešimt devyni "
        "milijardai aštuoni šimtai aštuoniasdešimt trys milijonai "
        "devyni šimtai vienas tūkstantis šeši šimtai septyniasdešimt šeši": "215461407892039002157189883901676",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("vienas") == "vienas"  # Ambiguous as an indefinite pronoun.
    assert normalize("viena") == "viena"
    assert normalize("aš turiu dvidešimt vieną knygą") == (
        "aš turiu dvidešimt vieną knygą"
    )  # Accusative inflection is outside this nominative parser.
    assert normalize("du ir trys") == "2 ir 3"
    assert normalize("minus penki") == "minus penki"
    assert normalize("dvidešimt pirmas") == "dvidešimt pirmas"
    assert normalize("dvidešimt vienuoliktas") == "dvidešimt vienuoliktas"
    assert normalize("dvidešimt gegužės") == "dvidešimt gegužės"
    assert normalize("dvidešimt pirmąją gegužės dieną") == (
        "dvidešimt pirmąją gegužės dieną"
    )
    assert (
        normalize("Du tūkstančiai dvidešimt šeštų metų gegužės dvidešimt trečia diena")
        == "Du tūkstančiai dvidešimt šeštų metų gegužės dvidešimt trečia diena"
    )
    assert normalize("penkios valandos") == "penkios valandos"
    assert normalize("dešimt kablelis penki") == "dešimt kablelis penki"
    assert normalize("penki kartus") == "penki kartus"
    decomposed = unicodedata.normalize("NFD", "dvidešimt šeši")
    assert normalize(decomposed) == "26"
    assert normalize("penki eurai ir šeši centai") == "penki eurai ir šeši centai"
    assert normalize("penki procentai") == "penki procentai"
    assert normalize("penki trečdaliai") == "penki trečdaliai"
    assert normalize("vienas tūkstančių") == "vienas tūkstančių"
    assert normalize("Turiu 21 knygą.") == "Turiu 21 knygą."

    huge_digits = "9" * 5000
    assert LithuanianDigitsToWordsNumberNormalizer()(huge_digits) == huge_digits


def test_hungarian_forward_parser_uses_explicit_compound_grammar() -> None:
    """Check Hungarian number spellings and orthographic group boundaries.

    Larger examples follow Hungarian Academy of Sciences orthography rule
    291/a and are independent of the paired reverse renderer.
    """
    from hyperion.text_norm.hungarian_number_normalizer import (
        HungarianWordToDigitsNumberNormalizer,
    )

    normalize = HungarianWordToDigitsNumberNormalizer()
    cases = {
        "nulla": "0",
        "tizennégy": "14",
        "huszonegy": "21",
        "nyolcszázkilencvenhat": "896",
        "ezerhétszázhetvenkettő": "1772",
        "kétezer-egy": "2001",
        "háromezer-tizenhat": "3016",
        "ötvenháromezer": "53000",
        "negyvenhétezer-ötszázhatvanhárom": "47563",
        "hatvankétmillió": "62000000",
        "hétmillió-négyszázkilencvenezer-ötszázharminc": "7490530",
        "A kétezer-egy fős csoport megérkezett.": "A 2001 fős csoport megérkezett.",
        "egy könyv": "egy könyv",
        "egy": "egy",
        "nulla, egy": "0, egy",
        "húsz harminc": "húsz harminc",
        # Signs, decimals, fractions, prices, dates, and spoken time readings
        # are outside this cardinal-integer parser's scope.
        "mínusz öt": "mínusz öt",
        "öt mínusz három": "öt mínusz három",
        "három egész öt tized": "három egész öt tized",
        "három egész öt": "három egész öt",
        "két harmad": "két harmad",
        "öt százalék": "öt százalék",
        "öt forint": "öt forint",
        "öt forintért": "öt forintért",
        "május öt": "május öt",
        "öt óra": "öt óra",
        "fél kilenc": "fél kilenc",
        "százszáz": "százszáz",
        "száznulla": "száznulla",
        "ezernulla": "ezernulla",
        "kétezer-egy-három": "kétezer-egy-három",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    from hyperion.text_norm.swedish_text_normalizer import SwedishTextNormalizer

    text_normalize = SwedishTextNormalizer()
    assert text_normalize("2,50 SEK") == "två kronor och femtio öre"
    assert text_normalize("€ 200,50") == "tvåhundra euro och femtio cent"
    assert text_normalize("12 kr") == "12 kr"

    decomposed = unicodedata.normalize("NFD", "kétezer-egy")
    assert normalize(f"A {decomposed} fős csoport megérkezett.") == (
        "A 2001 fős csoport megérkezett."
    )


def test_maori_forward_parser_uses_sourced_decimal_cardinal_grammar() -> None:
    """Check sourced Māori forms, place composition, and preserved contexts."""
    from hyperion.text_norm.maori_number_normalizer import (
        MaoriWordToDigitsNumberNormalizer,
    )

    normalize = MaoriWordToDigitsNumberNormalizer()
    cases = {
        "kore": "0",
        "tahi": "1",
        "rua": "2",
        "whā": "4",
        "tekau": "10",
        "tekau mā tahi": "11",
        "tekau mā iwa": "19",
        "rua tekau": "20",
        "rua tekau mā tahi": "21",
        "whā tekau mā whā": "44",
        "kotahi rau": "100",
        "kotahi rau, toru tekau mā rua": "132",
        "iwa rau, iwa tekau mā iwa": "999",
        "ono mano mā whitu": "6007",
        "rua mano rua tekau mā rima": "2025",
        "kotahi mano, iwa rau, waru tekau mā waru": "1988",
        "kotahi miriona": "1000000",
        "rua miriona": "2000000",
        "kotahi mano kore": "kotahi mano kore",
        "kotahi miriona kore": "kotahi miriona kore",
        "Ko te tau rua mano rua tekau mā rima.": "Ko te tau 2025.",
        "whā tekau ma whā": "44",
        "wha tekau ma wha": "44",
        "mā te whare": "mā te whare",
        "tuaono": "tuaono",
        "toko rua": "toko rua",
        "tahi, rua": "tahi, rua",
        "rua tekau tahi": "rua tekau tahi",
        "rua mano miriona": "rua mano miriona",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("toko. rua") == "toko. 2"
    assert normalize("rua. toko") == "2. toko"
    assert normalize("toko rua") == "toko rua"

    assert normalize("wha\u0304 tekau mā whā") == "44"


def test_hawaiian_forward_parser_uses_sourced_decimal_cardinals() -> None:
    """Check Hawaiian cardinal morphology, scale composition, and boundaries."""
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianWordToDigitsNumberNormalizer,
    )

    normalize = HawaiianWordToDigitsNumberNormalizer()
    cases = {
        "ʻole": "0",
        "ʻaʻohe": "0",
        "ʻekahi": "1",
        "ʻelua": "2",
        "ʻeiwa": "9",
        "ʻumi": "10",
        "ʻumikūmākahi": "11",
        "ʻumikūmāiwa": "19",
        "ʻumikumamāiwa": "19",
        "iwakālua": "20",
        "iwakāluakūmākahi": "21",
        "kanahikukūmāono": "76",
        "kanaiwa": "90",
        "hoʻokahi haneli": "100",
        "hoʻokahi haneli a me ʻeiwa": "109",
        "ʻehā kaukani, ʻekolu haneli kanalimakūmālua": "4352",
        "ʻekolu kaukani a me ʻelua": "3002",
        "kaukani a me ʻekahi": "1001",
        "ʻeiwa haneli kanaiwakūmāiwa": "999",
        "hoʻokahi haneli kaukani": "100000",
        "kaukani": "1000",
        "miliona": "1000000",
        "He ʻelua mau iʻa.": "He 2 mau iʻa.",
        "ka lua o ke keiki": "ka lua o ke keiki",
        "ka iwakāluakumākahi o ka lā": "ka iwakāluakumākahi o ka lā",
        "hapakolu": "hapakolu",
        "kanakolu ʻehā": "kanakolu ʻehā",
        "ʻekahi, ʻelua": "ʻekahi, ʻelua",
        "ʻumi ʻelua": "ʻumi ʻelua",
        "ʻelua kaukani miliona": "ʻelua kaukani miliona",
        "ʻelua miliona": "2000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # Preserve the ʻokina and kahakō in untouched surrounding words.
    assert normalize("ʻelua Hawaiʻi") == "2 Hawaiʻi"


def test_hawaiian_digits_to_words_preserves_signs_on_usd_amounts() -> None:
    """Compose the sourced Hawaiian negative term with explicit USD amounts."""
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hawaiian_text_normalizer import HawaiianTextNormalizer

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    examples = {
        "-USD 2": "emi ʻelua kālā",
        "−USD 2.05": "emi ʻelua kālā me ʻelima keneka",
        "USD -2.05": "emi ʻelua kālā me ʻelima keneka",
        "-2.05 USD": "emi ʻelua kālā me ʻelima keneka",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("+USD 2", "USD -+2", "USD 0", "-USD 0.00"):
        assert normalize(unsupported) == unsupported, unsupported

    assert HawaiianTextNormalizer()("Total: −USD 2.05.") == (
        "total emi ʻelua kālā me ʻelima keneka"
    )


def test_hausa_forward_parser_uses_nigerian_standard_cardinal_grammar() -> None:
    """Check sourced Hausa place composition and preserve ambiguous contexts."""
    from hyperion.text_norm.hausa_number_normalizer import (
        HausaWordToDigitsNumberNormalizer,
    )

    normalize = HausaWordToDigitsNumberNormalizer()
    cases = {
        "sifili": "0",
        "sifiri": "0",
        "ɗaya": "1",
        "shidda": "6",
        "goma": "10",
        "goma da ɗaya": "goma da ɗaya",  # 11 requires ``sha``.
        "goma sha bakwai": "17",
        "sha ɗaya": "11",
        "ashirin": "20",
        "ashirin biyu babu": "18",
        "ashirin gaira biyu": "18",
        "ashirin gaira ɗaya": "19",
        "ashirin gaira daya": "19",
        "talatin biyu babu": "28",
        "talatin gaira ɗaya": "29",
        "arba'in biyu babu": "38",
        "arba'in ɗaya babu": "39",
        "hamsin biyu babu": "48",
        "hamsin gaira ɗaya": "49",
        "sittin ɗaya babu": "59",
        "sittin gaira biyu": "58",
        "saba'in gaira biyu": "68",
        "saba'in ɗaya babu": "69",
        "tamanin ɗaya babu": "79",
        "tamanin gaira biyu": "78",
        "casa'in biyu babu": "88",
        "casa'in gaira ɗaya": "89",
        "ɗari gaira biyu": "98",
        "dari gaira biyu": "98",
        "ɗari ɗaya babu": "99",
        "ɗari gaira ɗaya": "99",
        "ashirin da ɗaya": "21",
        "ashirin gaira uku": "ashirin gaira uku",
        "hamsin da huɗu": "54",
        "casa’in da tara": "99",
        "ɗari": "100",
        "dari": "100",
        "ɗari da ɗaya": "101",
        "ɗari da ashirin da biyar": "125",
        "ɗari shida da tara": "609",
        "ɗari uku da biyar": "305",
        "ɗari huɗu da saba’in": "470",
        "ɗari shida da tamanin da biyu": "682",
        "ɗari uku da arba’in da bakwai": "347",
        "dubu": "1000",
        "alif": "alif",
        "alif ɗaya": "1000",
        "alif biyu": "2000",
        "alif ɗaya da ɗari tara da tamanin da bakwai": "1987",
        "dubu ɗaya da goma sha huɗu": "1014",
        "dubu ɗaya da talatin da biyu": "1032",
        "dubu biyu da goma": "2010",
        "dubu biyu da arba’in": "2040",
        "dubu biyu da ɗari uku da goma sha takwas": "2318",
        "dubu biyu da ɗari huɗu da biyar": "2405",
        "dubu uku da goma sha huɗu": "3014",
        "dubu ɗaya da goma sha tara": "1019",
        "dubu huɗu da ɗari bakwai da goma sha shida": "4716",
        "dubu biyar da ɗari huɗu da ashirin da takwas": "5428",
        "dubu shida da ɗari tara da casa’in da tara": "6999",
        "dubu ɗaya da tara": "1009",
        "dubu goma da ɗaya": "10001",
        "dubu ɗari tara da casa’in da tara da ɗari tara da casa’in da tara": ("999999"),
        "Mutane dubu huɗu da ɗari bakwai da goma sha shida sun iso.": (
            "Mutane 4716 sun iso."
        ),
        "arba’in da ɗaya": "41",
        "arba'in da ɗaya": "41",
        "na biyu": "na biyu",
        "ta goma sha biyu": "ta goma sha biyu",
        "ɗaya motàr": "ɗaya motàr",
        "ɗaya yāròn": "ɗaya yāròn",
        "daya yāròn": "daya yāròn",
        "ɗaya ne": "1 ne",
        "naira dubu biyu": "naira dubu biyu",
        "naira. goma": "naira. 10",
        "goma. naira": "10. naira",
        "naira, goma": "naira, goma",
        "goma, naira": "goma, naira",
        "ƙarfe goma sha huɗu": "ƙarfe goma sha huɗu",
        "ranar goma sha ɗaya ga watan Yuli": ("ranar goma sha ɗaya ga watan Yuli"),
        "biyar cikin shida": "biyar cikin shida",
        "ashirin ɗaya": "ashirin ɗaya",
        "ɗaya-biyu": "ɗaya-biyu",
        "goma sha goma": "goma sha goma",
        "ɗari da sifiri": "ɗari da sifiri",
        "dubu ɗaya da sifiri": "dubu ɗaya da sifiri",
        "dubu ashirin da ɗaya": "dubu ashirin da ɗaya",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ɗaya, biyu") == "1, 2"


def test_estonian_forward_parser_uses_independent_institute_examples() -> None:
    """Check Estonian compounds, spacing, scale inflection, and ambiguity.

    Examples and spacing rules are from the Estonian Language Institute's
    number orthography guide; small cardinal spellings are also checked against
    the independent Omniglot number table.
    """
    from hyperion.text_norm.estonian_number_normalizer import (
        EstonianWordToDigitsNumberNormalizer,
    )

    normalize = EstonianWordToDigitsNumberNormalizer()
    cases = {
        "null": "0",
        "üksteist": "11",
        "neliteist": "14",
        "kakskümmend üks": "21",
        "nelikümmend viis": "45",
        "sada seitse": "107",
        "viissada": "500",
        "tuhat": "1000",
        "üks tuhat üheksasada kuuskümmend kolm": "1963",
        "viis tuhat": "5000",
        "kümme miljonit": "10000000",
        "üks miljard": "1000000000",
        "üks miljon": "1000000",
        "kaks miljonit": "2000000",
        "sada kaheksakümmend miljonit seitsesada kakskümmend viis tuhat": "180725000",
        "üks sada kaheksakümmend miljonit seitsesada kakskümmend viis tuhat": "180725000",
        "üks raamat": "üks raamat",
        "üks": "üks",
        "üks, kaks": "üks, 2",
        "kakskümmend, üks": "20, üks",
        "üks kaks": "üks kaks",
        "kaks miljon": "kaks miljon",
        "kaks miljonit kaks miljardit": "kaks miljonit kaks miljardit",
        "null tuhat": "null tuhat",
        "üks miljon null": "üks miljon null",
        "sada null": "sada null",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_pashto_forward_parser_uses_sourced_unit_before_tens_forms() -> None:
    """Recognize Pashto 31–99 composition from the CAL textbook table.

    Tegey and Robson, *Beginning Pashto*, Unit 11, §2, pp. 125–126,
    lists the 30s and 70s and explicitly states that units precede tens;
    it documents the 30–60 unit stems separately from 70–99 and gives
    examples for the 40s, 50s, and 80s.
    """
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoWordToDigitsNumberNormalizer,
    )

    normalize = PashtoWordToDigitsNumberNormalizer()
    examples = {
        "یو دیرش": "31",
        "دو دیرش": "32",
        "دری دیرش": "33",
        "څلور دیرش": "34",
        "پنځه دیرش": "35",
        "شپږ دیرش": "36",
        "اوہ دیرش": "37",
        "اته دیرش": "38",
        "نه دیرش": "39",
        "دو څلوېښت": "42",
        "دو پنځوس": "52",
        "یو اویا": "71",
        "دوه اویا": "72",
        "پنځه اویا": "75",
        "اوہ اویا": "77",
        "دوه اتیا": "82",
        "دوه نوی": "92",
        "په کابل کې یو دیرش زده کوونکي وو": "په کابل کې 31 زده کوونکي وو",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("يو") == "يو"  # Indefinite determiner remains ambiguous.
    assert normalize("یو دیرش، دو دیرش") == "31، 32"
    assert normalize("لس صفر پنځه") == "لس صفر پنځه"
    # Decimal and percentage constructions are outside the cardinal parser;
    # preserve the whole construction rather than converting one component.
    assert normalize("لس اعشاريه پنځه") == "لس اعشاريه پنځه"
    assert normalize("درې سلنه") == "درې سلنه"
    assert normalize("پنځه فيصدي") == "پنځه فيصدي"


def test_pashto_reverse_renderer_emits_sourced_unit_before_tens_forms() -> None:
    """Spell 31–99 using the same sourced forms accepted by the parser."""
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("31 42 77 99") == "یو دیرش دو څلوېښت اوہ اویا نه نوی"
    assert normalize("30 100") == "دېرش سل"
    assert normalize("32 123") == "دو دیرش یو سل او در ویشت"
    assert normalize("101 145 200 210 700") == (
        "یو سل او يو یو سل او پنځه څلوېښت دوه سوه دوه سوه لس اووه سوه"
    )
    assert normalize("1000 1001 1100 2145 10000 100000 999999 1000000") == (
        "زر یو زر يو یو زر سل دوه زره یو سل او پنځه څلوېښت "
        "لس زره لک نهه لکه نه نوی زره نهه سوه نه نوی ميليون"
    )

    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoWordToDigitsNumberNormalizer,
    )

    parse = PashtoWordToDigitsNumberNormalizer()
    for value in (
        101,
        145,
        200,
        210,
        700,
        1000,
        1001,
        1100,
        2145,
        10000,
    ):
        assert parse(normalize(str(value))) == str(value)
    assert parse(normalize("1000000")) == "1000000"


def test_pashto_reverse_renderer_supports_explicit_afghan_afghani_amounts() -> None:
    """Render AFN with the sourced feminine unit and preserve unsupported forms."""
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("AFN 5") == "پنځه افغانۍ"
    assert normalize("10 AFN") == "لس افغانۍ"
    assert normalize("AFN 1") == "يوه افغانۍ"
    assert normalize("AFN 31") == "یو دیرش افغانۍ"
    assert normalize("PKR 10") == "لس روپۍ"
    assert normalize("10000 PKR") == "لس زره روپۍ"
    assert normalize("AFN 5.50") == "پنځه افغانۍ او پنځوس پوله"
    assert normalize("AFN +5") == "AFN +5"
    assert normalize("USD 5") == "USD 5"

    from hyperion.text_norm.pashto_text_normalizer import PashtoTextNormalizer

    assert PashtoTextNormalizer()("AFN 10") == "لس افغانۍ"


def test_pashto_reverse_renderer_supports_percentages() -> None:
    """Render percent notation with the Pashto ``سلنه`` unit.

    The Afghan Ministry of Education Grade 8 mathematics text uses ``2%``
    in a worked percentage example and names the topic ``فیصد (سلنه)``.
    CLDR's Pashto long percent pattern is ``{0} سلنه``.
    """
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("2%") == "دوه سلنه"
    assert normalize("2.50٪") == "دوه عشاریه پنځه صفر سلنه"
    assert normalize("-2％") == "منفي دوه سلنه"
    assert normalize("+2%") == "مثبت دوه سلنه"
    assert normalize("999999999999%") == (
        "نهه سوه نه نوی میلیارده نهه سوه نه نوی میلیونه "
        "نهه لکه نه نوی زره نهه سوه نه نوی سلنه"
    )
    assert normalize("2.123%") == "دوه عشاریه يو دوه درې سلنه"


def test_pashto_forward_parser_accepts_sourced_fused_teen_spellings() -> None:
    """Accept fused Pashto teens attested in independent teaching sources.

    Beginning Pashto and the Parsemus introductory course write the 11–19
    forms as single words. David's descriptive grammar also records Western
    Pashto ``نونس`` for 19. Omniglot's spaced forms remain accepted aliases.
    """
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoWordToDigitsNumberNormalizer,
    )

    normalize = PashtoWordToDigitsNumberNormalizer()
    cases = {
        "یوولس": "11",
        "یولس": "11",
        "دیارلس": "13",
        "ديارلس": "13",
        "څوارلس": "14",
        "څورلس": "14",
        "پنځلس": "15",
        "اوولس": "17",
        "اتلس": "18",
        "نونس": "19",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_pashto_forward_parser_uses_sourced_hundred_and_thousand_grammar() -> None:
    """Check Pashto scale morphology and multiscale examples from CAL.

    Tegey and Robson, *Beginning Pashto*, Unit 11, §2, pp. 126–127,
    document the plural forms ``سوه`` and ``زره``, the linker after one
    hundred, optional linking after other hundreds, and the descending
    composition in 2,145. Their table also gives 100, 200, 1,000, and 2,000.
    The 2025 Pashto introductory course, p. 319, independently attests the
    Persian-yeh million spelling and larger lakh/million/billion expressions;
    unsupported compositions must remain intact.
    """
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoWordToDigitsNumberNormalizer,
    )

    normalize = PashtoWordToDigitsNumberNormalizer()
    cases = {
        "سل": "100",
        "سل او یو": "101",
        "یو سل او پنځه څلوېښت": "145",
        "دوه سوه": "200",
        "دوه سوه لس": "210",
        "دوه سوه او لس": "210",
        "اووه سوه": "700",
        "زر": "1000",
        "یو زر": "1000",
        "دوه زره": "2000",
        "دوه زره یو سل او پنځه څلوېښت": "2145",
        # The newer Pashto introductory course attests both one-million
        # spellings. Larger lakh/million/billion compositions remain outside
        # this parser's validated range and must not be partly converted.
        "میلیون": "1000000",
        "یو میلیون": "1000000",
        "یو میلیون یو": "یو میلیون یو",
        "دوه میلیون اتیا": "دوه میلیون اتیا",
        "دوه میلیونه اتیا": "دوه میلیونه اتیا",
        "دوه میلیارد اتیا": "دوه میلیارد اتیا",
        "دوه میلیارده اتیا": "دوه میلیارده اتیا",
        "دوه لک اته زره": "دوه لک اته زره",
        "دوه او درې": "2 او 3",  # The conjunction separates cardinals here.
        "دوه زره او پنځه": "دوه زره او پنځه",  # Unsupported linker placement.
        "دوه سوه او": "دوه سوه او",  # Do not partially consume malformed scale phrases.
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_armenian_forward_parser_uses_sourced_compound_cardinals() -> None:
    """Check Eastern Armenian compounds from the NLA reference grammar.

    Sakayan, *Armenian: Modern Eastern Armenian*, §2.3, pp. 118–120,
    documents tens-before-units without a linker, compound hundreds and
    scales, and gives 25, 351, and 2,368 as examples.
    """
    from hyperion.text_norm.armenian_number_normalizer import (
        ArmenianWordToDigitsNumberNormalizer,
    )

    normalize = ArmenianWordToDigitsNumberNormalizer()
    cases = {
        "զրո": "0",
        # Dum-Tragut, *Modern Eastern Armenian*, §2.3.1 classifies 1000,
        # million, and milliard as simple cardinal numerals (p. 118).
        "հարյուր": "100",
        "հազար": "1000",
        "միլիոն": "1000000",
        "միլիարդ": "1000000000",
        "տասնմեկ": "11",
        "քսանհինգ": "25",
        "երեսունչորս": "34",
        "երեք հարյուր հիսունմեկ": "351",
        "երկու հազար երեք հարյուր վաթսունութ": "2368",
        "ինն հարյուր": "900",
        "հարյուր ինն": "109",
        "հիսունինն": "59",
        "հազար ինն հարյուր հիսունինն": "1959",
        "ինն": "ինն",  # Contextual allomorph is not accepted as a bare value.
        "երկուհարյուր": "200",
        "երեքհարյուր հիսունմեկ": "351",
        "չորսհարյուր": "400",
        "հինգհարյուր": "500",
        "վեցհարյուր": "600",
        "յոթհարյուր քառասունհինգ": "745",
        "ութհարյուր հինգ": "805",
        "իննհարյուր իննսունինը": "999",
        "երկուհարյուրքառասունհինգ": "երկուհարյուրքառասունհինգ",
        "երեք տոմս": "3 տոմս",
        "մեկ": "մեկ",  # Bare մեկ can also be an indefinite determiner.
        "մեկ գիրք": "մեկ գիրք",  # Deliberately conservative on ambiguity.
        "քսան, հինգ": "20, 5",
        "հարյուր առաջին": "հարյուր առաջին",
        "երկու հազար երկրորդ": "երկու հազար երկրորդ",
        "մեկ միլիոն երրորդ": "մեկ միլիոն երրորդ",
        "հարյուր երկու գրքեր": "102 գրքեր",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_basque_forward_parser_uses_sourced_vigesimal_composition() -> None:
    """Check Basque vigesimal compounds and scale conjunctions.

    The examples are independently listed in Omniglot's Basque number table,
    which cites the University of the Basque Country grammar and standard
    Basque references as sources.
    """
    from hyperion.text_norm.basque_number_normalizer import (
        BasqueWordToDigitsNumberNormalizer,
    )

    normalize = BasqueWordToDigitsNumberNormalizer()
    cases = {
        "zero": "0",
        "hamalau": "14",
        "hamairu": "13",  # UPV/EHU grammar's listed form for thirteen.
        "hamazortzi": "18",  # Attested alternative to ``hemezortzi``.
        "hogeita bat": "21",
        "berrogeita hamar": "50",
        "hirurogeita hamazazpi": "77",
        "laurogeita hamazortzi": "98",
        "ehun eta bat": "101",
        "ehun eta hogeita bi": "122",
        "mila eta ehun": "1100",
        "mila eta berrehun": "1200",
        "mila berrehun eta bi": "1202",
        "bost mila": "5000",
        "milioi bat": "1000000",
        "hiru milioi eta bostehun mila": "3500000",
        "hiru milioi bostehun eta laurogeita bi mila seiehun eta hirurogeita hamar": "3582670",
        # The Government's convention requires exactly one linker across a
        # scale remainder; without it, these adjacent groups are malformed.
        "mila berrehun": "mila berrehun",
        "hiru milioi bostehun mila": "hiru milioi bostehun mila",
        "hiru txartel": "3 txartel",
        "bat": "bat",  # Ambiguous article/numeral remains unchanged.
        "hogei, bat": "20, bat",
        "hogei bat": "hogei bat",  # No conjunction; do not guess composition.
        "bi. eta huts": "2. eta huts",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_bosnian_forward_parser_uses_sourced_cardinal_composition() -> None:
    """Check Bosnian cardinals in two independent grammar tables.

    The Bosnian Grammar tables list the 21–100 ordering and optional ``i``
    (chapter "Die Zahlen von 21 bis 100"), then examples from 101 through
    milliard ("Die Zahlen ab 101").
    """
    from hyperion.text_norm.bosnian_number_normalizer import (
        BosnianWordToDigitsNumberNormalizer,
    )

    normalize = BosnianWordToDigitsNumberNormalizer()
    cases = {
        "nula": "0",
        "jedanaest": "11",
        "dvadeset i dva": "22",
        "trideset jedan": "31",
        "četrdeset pet": "45",
        "sto deset": "110",
        "sto": "sto",  # Also the Bosnian noun for "table".
        "dvjesto": "200",
        "četiristo": "400",
        "devetsto devedeset i devet": "999",
        "hiljada": "1000",
        "jedna hiljada": "1000",
        "jedan hiljada": "jedan hiljada",  # Feminine scale agreement.
        "dvije hiljade": "2000",
        "dva hiljade": "dva hiljade",  # Feminine scale agreement.
        "devet hiljada": "9000",
        "dvadeset jedna hiljada": "21000",
        "dvadeset jedan hiljada": "dvadeset jedan hiljada",
        "sto jedna hiljada": "101000",
        "sto jedan hiljada": "sto jedan hiljada",
        "sto hiljada": "100000",
        "milion": "1000000",
        "jedan milion": "1000000",
        "jedna milion": "jedna milion",  # Masculine scale agreement.
        "dva miliona": "2000000",
        "dvije miliona": "dvije miliona",  # Masculine scale agreement.
        # ZDK Assembly transcript: "dvadeset i jedan milion maraka".
        "dvadeset i jedan milion": "21000000",
        "sto jedan milion": "101000000",
        "dvadeset i dva miliona": "22000000",
        "jedanaest miliona": "11000000",
        "dvadeset i jedan milion maraka": "dvadeset i jedan milion maraka",
        "milijarda": "1000000000",
        "jedna milijarda": "1000000000",
        "jedan milijarda": "jedan milijarda",  # Feminine scale agreement.
        "dvije milijarde": "2000000000",
        "dva milijarde": "dva milijarde",  # Feminine scale agreement.
        "dvije knjige": "2 knjige",
        "jedan": "jedan",  # Article/numeral ambiguity is unresolved alone.
        "dvadeset, dva": "20, 2",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("dvadeset i jedanaest milion") == "dvadeset i jedanaest milion"


def test_faroese_forward_parser_uses_sourced_finite_phrase_table() -> None:
    """Check listed Faroese cardinal forms and spelling alternatives.

    Faroese Online lists the modern forms including fused ``einogtjúgu`` and
    alternatives for the tens; Omniglot independently gives gendered forms
    and the spaced ``ein og tjúgu`` construction.
    """
    from hyperion.text_norm.faroese_number_normalizer import (
        FaroeseDigitsToWordsNumberNormalizer,
        FaroeseWordToDigitsNumberNormalizer,
    )

    normalize = FaroeseWordToDigitsNumberNormalizer()
    cases = {
        "null": "0",
        "eitt": "eitt",  # Ambiguous article is not replaced alone.
        "ein": "ein",
        "einar": "einar",
        "tvey": "2",
        "tveir": "2",
        "tvær": "2",
        "trý": "3",
        "tríggir": "3",
        "tríggjar": "3",
        "fýra": "4",
        "fimm": "5",
        "seks": "6",
        "sjey": "7",
        "átta": "8",
        "níggju": "9",
        "tíggju": "10",
        "ellivu": "11",
        "tólv": "12",
        "trettan": "13",
        "fjórtan": "14",
        "fjúrtan": "14",
        "fimmtan": "15",
        "fimtan": "15",
        "sekstan": "16",
        "seytjan": "17",
        "átjan": "18",
        "nítjan": "19",
        "tjúgu": "20",
        "ein og tjúgu": "21",
        "einogtjúgu": "21",
        "tveir og tjúgu": "22",
        "tríggir og tjúgu": "23",
        "fýra og tjúgu": "24",
        "fimm og tjúgu": "25",
        "seks og tjúgu": "26",
        "sjey og tjúgu": "27",
        "átta og tjúgu": "28",
        "níggju og tjúgu": "29",
        # GiellaLT's Faroese transcriptor grammar licenses compact
        # tens+unit forms and the older unit+og+tens construction.
        "tjúgueitt": "21",
        "tjúgutvey": "22",
        "tríatieitt": "31",
        "fýratiseks": "46",
        "fimmogfimmti": "55",
        "seksoghálvfjerðs": "76",
        "fýrsníggju": "89",
        "tredivu": "30",
        "fýrati": "40",
        "fjøruti": "40",
        "hálvtrýss": "50",
        "trýss": "60",
        "hálvfjers": "70",
        "hálvfjerðs": "70",
        "fýrs": "80",
        "hálvfems": "90",
        "eitt hundrað": "100",
        "tvey hundrað": "200",
        "trý hundrað": "300",
        "eitt túsund": "1000",
        "tvey túsund": "2000",
        "hundrað túsund": "100000",
        "ein millión": "1000000",
        "tveir milliónir": "2000000",
        "ein milliard": "1000000000",
        "ein billión": "1000000000000",
        "eitt": "eitt",  # Ambiguous article is not replaced alone.
        "tveir menn": "2 menn",  # Sourced masculine form in numeral context.
        "ein": "ein",  # Gendered form can also be an article.
        "tjúgu, fimm": "20, 5",
        "xtríatieitt": "xtríatieitt",
        "tríatieittx": "tríatieittx",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    reverse = FaroeseDigitsToWordsNumberNormalizer()
    assert reverse("2000000") == "tveir milliónir"
    assert reverse("1000000000") == "ein milliard"
    assert reverse("1000000000000") == "ein billión"


def test_sanskrit_forward_parser_preserves_cardinal_ordinal_homographs() -> None:
    """Check sourced Sanskrit table entries and ordinal homograph policy.

    Omniglot's Devanagari table lists the cardinal and ordinal columns side by
    side; Whitney §475–476 documents the cardinal composition and variants.
    For 11–18, the identical spelling in both columns is preserved. The
    alternative forms of 19 are listed only as cardinals and are recognized.
    """
    from hyperion.text_norm.sanskrit_number_normalizer import (
        SanskritWordToDigitsNumberNormalizer,
    )

    normalize = SanskritWordToDigitsNumberNormalizer()
    cases = {
        "शून्य": "0",
        "एक": "1",
        "दश": "10",
        "एकादश": "एकादश",  # Same form is cardinal and ordinal.
        "अष्टादश": "अष्टादश",  # Same form is cardinal and ordinal.
        "नवदश": "नवदश",  # The listed form is also ordinal.
        "एकोनविंशति": "19",
        "ऊनविंशति": "19",
        "विंशति": "20",
        "एकविंशति": "21",
        "द्वाविंशति": "22",
        "त्रयोविंशति": "23",
        "चतुर्विंशति": "24",
        "पञ्चविंशति": "25",
        "षड्विंशति": "26",
        "सप्तविंशति": "27",
        "अष्टाविंशति": "28",
        "नवविंशति": "29",
        "त्रिंशति": "30",
        "एकत्रिंशत्": "31",
        "त्रयस्त्रिंशत्": "33",
        "त्रिचत्वारिंशत्": "43",
        "एकोनपञ्चाशत्": "49",
        "द्विपञ्चाशत्": "52",
        "अष्टपञ्चाशत्": "58",
        "ऊनसप्तति": "69",
        "अष्टसप्तति": "78",
        "एकान्नाशीति": "79",
        "द्व्यशीति": "82",
        "एकोननवति": "89",
        "त्रिनवति": "93",
        "षण्णवति": "96",
        "एकान्नशत": "99",
        "द्विशत": "200",
        "सहस्र": "1000",
        "लक्ष": "100000",
        "प्रयुत": "1000000",
        "कोटि": "10000000",
        "दश श्लोक": "10 श्लोक",
        "दश, विंशति": "10, 20",
        "एकोनत्रिंशत्": "29",
        "दश and एकत्रिंशत्": "10 and 31",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_breton_forward_parser_uses_sourced_modern_vigesimal_forms() -> None:
    """Check Breton gender variants, vigesimal phrases, hundreds, and limits.

    Omniglot and NHU Bretagne independently list the unit gender forms,
    vigesimal constructions, mutation-sensitive hundreds, and ``mil``.
    Lexilogos lists ``seitek`` and the exact 99/150 phrases.
    """
    from hyperion.text_norm.breton_number_normalizer import (
        BretonWordToDigitsNumberNormalizer,
    )

    normalize = BretonWordToDigitsNumberNormalizer()
    cases = {
        "zero": "0",
        "mann": "mann",  # Also means “nothing”; preserve the ambiguous use.
        "mann, daou": "0, 2",
        "daou, mann": "2, 0",
        "mann ha daou": "mann ha daou",  # No numeric-list boundary.
        "daou": "2",
        "div": "2",
        "teir": "3",
        "peder": "4",
        "unnek": "11",
        "seitek": "17",
        "unan warn-ugent": "21",
        "div warn-ugent": "22",
        "unan ha tregont": "31",
        "pevar ha daou-ugent": "44",
        "c'hwec'h ha hanter-kant": "56",
        "naontek ha pevar-ugent": "99",
        "kant nemet unan": "99",
        "kant hanter": "150",
        "kant": "100",
        "daou c'hant": "200",
        "nav c'hant": "900",
        "nav c’hant": "900",
        "mil": "1000",
        "unan": "unan",  # Ambiguous indefinite article remains unchanged.
        "tri bloaz": "3 bloaz",
        "mil daou c'hant": "1200",
        "mil pemp kant": "1500",
        "daou vil": "2000",
        "daou vil unan": "daou vil unan",  # Unattested 2,001 composition.
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_breton_digits_to_words_renders_sourced_rich_numeric_forms() -> None:
    """Check documented Breton decimals, signs, percentages, and euro amounts.

    The Office Public de la Langue Bretonne gives decimal readings with
    ``virgulenn``; Brezhoneg21 gives ``tri negativel`` and ``dek dre gant``.
    Culture Bretagne supplies the monetary constructions, including the exact
    566,37 EUR example.
    """
    from hyperion.text_norm.breton_number_normalizer import (
        BretonDigitsToWordsNumberNormalizer,
    )

    normalize = BretonDigitsToWordsNumberNormalizer()
    cases = {
        "1,9": "unan virgulenn nav",
        "2,07": "daou virgulenn zero seizh",
        "−3": "tri negativel",
        "20%": "ugent dre gant",
        "EUR 2": "daou euro",
        "+EUR 2": "pozitivel daou euro",
        "EUR +2,50": "pozitivel daou euro, hanter-kant sent",
        "EUR 21": "un euro warn-ugent",
        "32 €": "daou euro ha tregont",
        "53 EUR": "tri euro hag hanter-kant",
        "566,37 €": "pemp kant c'hwec'h euro ha tri-ugent, seizh sent ha tregont",
        "1.000.000 EUR": "milion a euroioù",
        "2.000.000 EUR": "daou vilion a euroioù",
        "3.000.000 EUR": "tri milion a euroioù",
        "EUR 3.000.000": "tri milion a euroioù",
        "EUR 5.000.000.000": "pemp miliard a euroioù",
        "999.000.000.000 EUR": "nav kant naontek ha pevar-ugent miliard a euroioù",
        "1000000000": "ur miliard",
        "2000000000": "daou viliard",
        "3000000000": "tri miliard",  # Independently listed exact numeral.
        "4000000000": "pevar miliard",  # Attested in Al Liamm, 1972.
        "5000000000": "pemp miliard",
        "6000000000": "c'hwec'h miliard",
        "4000000001": "pevar miliard unan",
        "999999999999": (
            "nav kant naontek ha pevar-ugent miliard "
            "nav kant naontek ha pevar-ugent milion "
            "nav kant naontek ha pevar-ugent mil "
            "nav kant naontek ha pevar-ugent"
        ),
        "1000000000000": "1000000000000",  # Beyond the supported bound.
        "1.234": "1.234",  # Ambiguous decimal/grouping mark.
        "1.000.000,01 EUR": "1.000.000,01 EUR",  # Unsupported million fractions.
        "3.500.000 EUR": "3.500.000 EUR",  # Only whole-million scales are sourced.
        "3.000.000,01 EUR": "3.000.000,01 EUR",  # No scaled minor-unit grammar.
        "+2": "daou pozitivel",  # TES gives + notation and positive values.
        "+EUR +2": "+EUR +2",  # Conflicting unary signs remain unchanged.
        "1e3": "unan liesaat dek d'ar mac'h tri",
        "2026-10-31": "2026-10-31",  # Date must not be partly expanded.
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_breton_text_normalizer_composes_cardinal_scales_through_baseline() -> None:
    """Exercise productive scale composition through the English range limit."""
    from hyperion.text_norm.breton_text_normalizer import BretonTextNormalizer

    normalize = BretonTextNormalizer()
    assert normalize("1000000000, 2000000000, 3000000000") == (
        "ur miliard daou viliard tri miliard"
    )
    assert normalize("4000000000, 5000000000, 6000000000") == (
        "pevar miliard pemp miliard c hwec h miliard"
    )
    assert normalize("999999999999 1000000000000") == (
        "nav kant naontek ha pevar ugent miliard "
        "nav kant naontek ha pevar ugent milion "
        "nav kant naontek ha pevar ugent mil "
        "nav kant naontek ha pevar ugent 1000000000000"
    )
    assert normalize("EUR 3.000.000") == "tri milion a euroioù"
    assert normalize("EUR 5.000.000.000") == "pemp miliard a euroioù"
    assert normalize("999.000.000.000 EUR") == (
        "nav kant naontek ha pevar ugent miliard a euroioù"
    )
    assert normalize("EUR 3.500.000") == "eur 3.500.000"


def test_haitian_creole_forward_parser_uses_sourced_cardinal_examples() -> None:
    """Check Standard Haitian Creole forms and the independently sourced scales.

    Omniglot lists the canonical forms through 100 and the scale words. How-To
    Creole provides independently composed examples such as 742, 938, 1,038,
    700,231, and 1,200,020; the LDC corpus documents Standard Western Haitian
    Creole and IPN orthography.
    """
    from hyperion.text_norm.haitian_creole_number_normalizer import (
        HaitianCreoleWordToDigitsNumberNormalizer,
    )

    normalize = HaitianCreoleWordToDigitsNumberNormalizer()
    cases = {
        "zewo": "0",
        "onz": "11",
        "venteyen": "21",
        "karannde": "42",
        "swasanndis": "70",
        "swasann-onz": "71",
        "swasann-disèt": "77",
        "katreven-en": "81",
        "katreven-dis": "90",
        "katreven-diznèf": "99",
        "katrevennèf": "89",
        "katrevendis": "90",
        "san": "100",
        "de san": "200",
        "sèt san karann-de": "742",
        "nèf san trantuit": "938",
        "mil trantuit": "1038",
        "de mil": "2000",
        "sèt san mil de san tranteyen": "700231",
        "yon milyon de san mil ven": "1200020",
        "en milya": "1000000000",
        # How-To Creole independently composes a billion, millions, and thousands.
        "en milya kat san milyon de san mil": "1400200000",
        "twa tikè": "3 tikè",
        "yon": "yon",  # Standalone form can also be a determiner.
        "yon milyon": "1000000",
        "de, twa": "2, 3",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    assert normalize("mil milya") == "mil milya"  # Beyond the forward limit.


def test_icelandic_forward_parser_uses_sourced_gender_and_scale_rules() -> None:
    """Check Icelandic gender, conjunction, scales, and unsupported contexts.

    Elon.io documents gender agreement for 1–4 and neuter agreement with
    ``hundrað``/``þúsund``; Omniglot and Lingalot list the cardinal forms and
    compound examples. The dedicated Elon.io arithmetic page identifies
    ``komma``, ``prósent``, ``plús``, ``mínus``, ``sinnum``, and ``deilt með``
    as separate numeric constructions, which this cardinal-only parser keeps
    intact.
    """
    from hyperion.text_norm.icelandic_number_normalizer import (
        IcelandicWordToDigitsNumberNormalizer,
    )

    normalize = IcelandicWordToDigitsNumberNormalizer()
    cases = {
        "núll": "0",
        "tólf": "12",
        "tuttugu og einn": "21",
        "þrjátíu og tvær": "32",
        "níutíu og níu": "99",
        "hundrað": "100",
        "tvö hundruð": "200",
        "tvö hundruð og fjögur": "204",
        "eitt þúsund": "1000",
        "þrjú þúsund": "3000",
        "ein milljón": "1000000",
        "fimm hestar": "5 hestar",
        "einn": "einn",  # Article/pronoun ambiguity alone.
        "milljón": "milljón",  # Bare scale word is ambiguous.
        "tuttugu, þrír": "20, 3",
        "deilt með. tveir": "deilt með. 2",
        "mínus tuttugu og einn": "mínus tuttugu og einn",
        "tveir plús tveir": "tveir plús tveir",
        "þrír sinnum fimm": "þrír sinnum fimm",
        "tveir deilt með tveir": "tveir deilt með tveir",
        "tveir deilt með. tveir": "tveir deilt með. 2",
        "tólf komma núll fimm": "tólf komma núll fimm",
        "tíu prósent": "tíu prósent",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_malayalam_forward_parser_uses_sourced_agglutinated_forms() -> None:
    """Check Malayalam sandhi, spelling alternatives, and scale examples.

    The independent morphology analysis documents fused 108, 623, 817, 999,
    1,008, 2,017, 2,022, 1,122, 16,108, 73,000, and 1,200,090 forms, plus
    common tens variants and the ambiguous bare ``ഒന്ന്``.
    """
    from hyperion.text_norm.malayalam_number_normalizer import (
        MalayalamWordToDigitsNumberNormalizer,
    )

    normalize = MalayalamWordToDigitsNumberNormalizer()
    cases = {
        "പൂജ്യം": "0",
        "നാല്": "4",
        "ഒമ്പത്": "9",
        "ഒൻപത്": "9",
        "ഇരുപത്തിയൊന്ന്": "21",
        "ഇരുപത്തൊന്ന്": "21",
        "അമ്പത്": "50",
        "അൻപത്": "50",
        "എമ്പത്": "80",
        "തൊണ്ണൂറ്റിയെട്ട്": "98",
        "തൊണ്ണൂറ്റെട്ട്": "98",
        "നൂറ്റെട്ട്": "108",
        "അറുനൂറ്റിയിരുപത്തിമൂന്ന്": "623",
        "അറുനൂറ്റിരുപത്തിമൂന്ന്": "623",
        "എണ്ണൂറ്റിപ്പതിനേഴ്": "817",
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റിയൊമ്പത്": "999",
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റൊമ്പത്": "999",
        "ഒരായിരത്തിയെട്ട്": "1008",
        "രണ്ടായിരത്തിപ്പതിനേഴ്": "2017",
        "രണ്ടായിരത്തിയിരുപത്തിരണ്ട്": "2022",
        "ഒരായിരത്തിയൊരുന്നൂറ്റിയിരുപത്തിരണ്ട്": "1122",
        "പതിനാറായിരത്തൊരുനൂറ്റെട്ട്": "16108",
        "എഴുപത്തിമുവ്വായിരം": "73000",
        "എഴുപത്തിമൂന്നായിരം": "73000",
        "മൂവായിരം": "3000",
        "പത്തായിരം": "10000",
        "പന്ത്രണ്ടുലക്ഷത്തിത്തൊണ്ണൂറ്": "1200090",
        "ഒരു ലക്ഷം": "100000",
        "ഒരു കോടി": "10000000",
        "ഒന്ന്": "ഒന്ന്",  # Numeral/article ambiguity alone.
        "ഒരു പുസ്തകം": "ഒരു പുസ്തകം",
        "എട്ട് പുസ്തകങ്ങൾ": "8 പുസ്തകങ്ങൾ",
        # The University Course and Reference Grammar gives Malayalam price
        # and time phrases with രൂപ, മണി, and മിനിറ്റ്. These number types are
        # outside the cardinal parser and must not be partially normalized.
        "അഞ്ച് രൂപ വേണം": "അഞ്ച് രൂപ വേണം",
        "പത്ത് രൂപയാണ്": "പത്ത് രൂപയാണ്",
        "എട്ട് മണി": "എട്ട് മണി",
        "പത്ത് മണിക്ക്": "പത്ത് മണിക്ക്",
        "പത്ത് മിനിറ്റ്": "പത്ത് മിനിറ്റ്",
        "പത്ത് മണി കഴിഞ്ഞു പത്ത് മിനിറ്റ്": "പത്ത് മണി കഴിഞ്ഞു പത്ത് മിനിറ്റ്",
        # UT's Malayalam time resource lists Gregorian and Kollam month names;
        # retain day cardinals next to either calendar's month.
        "ജനുവരി പതിമൂന്ന്": "ജനുവരി പതിമൂന്ന്",
        "പതിമൂന്ന് ജനുവരി": "പതിമൂന്ന് ജനുവരി",
        "ചിങ്ങം പത്ത്": "ചിങ്ങം പത്ത്",
        "ഇരുപത്, മൂന്ന്": "20, 3",
        "ഒന്നാം": "ഒന്നാം",  # Ordinal is outside cardinal scope.
        "നൂറ് ഒന്നാം": "നൂറ് ഒന്നാം",
        "നൂറ് ആറാം": "നൂറ് ആറാം",
        "ഒരു ലക്ഷം പതിനൊന്നാം": "ഒരു ലക്ഷം പതിനൊന്നാം",
        "നൂറ് പതി മൂന്നാം": "നൂറ് പതി മൂന്നാം",
        "രണ്ടായിരം രണ്ടാം": "രണ്ടായിരം രണ്ടാം",
        "ഒരു ലക്ഷം മൂന്നാം": "ഒരു ലക്ഷം മൂന്നാം",
        "ഒരു ലക്ഷം അഞ്ചാമത്തെ": "ഒരു ലക്ഷം അഞ്ചാമത്തെ",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_maltese_forward_parser_uses_official_glossary_compositions() -> None:
    """Check Maltese cardinal compositions from the Education Ministry glossary.

    The National Literacy Agency glossary (pp. 12–15) lists basic forms,
    412, 5,412, 65,412, 650,412, and 1,650,412, using commas to separate
    thousand and million groups. Its ordinal examples also support preserving
    cardinal-homographic and article-prefixed ordinal forms.
    """
    from hyperion.text_norm.maltese_number_normalizer import (
        MalteseWordToDigitsNumberNormalizer,
    )

    normalize = MalteseWordToDigitsNumberNormalizer()
    cases = {
        "żero": "0",
        "tnejn": "2",
        "ħdax": "11",
        "wieħed u għoxrin": "21",
        "erbgħin": "40",
        "erba’ mija u tnax": "412",
        "ħamest elef, erba’ mija u tnax": "5412",
        "ħamsa u sittin elf, erba’ mija u tnax": "65412",
        "sitt mija u ħamsin elf, erba’ mija u tnax": "650412",
        "miljun, sitt mija u ħamsin elf, erba’ mija u tnax": "1650412",
        # A Maltese civil judgment attests ``miljun u ħames mitt elf`` for
        # 1,500,000. The linker is supported here only before a full thousand
        # group, not before an independently unvalidated sub-thousand tail.
        "miljun u ħames mitt elf": "1500000",
        "miljun u ħames mitt elf lira Maltin": "miljun u ħames mitt elf lira Maltin",
        "ħamsa u għoxrin ewro": "ħamsa u għoxrin ewro",
        "ħamsa u għoxrin dollars": "ħamsa u għoxrin dollars",
        "miljun u ħames mitt": "miljun u ħames mitt",
        "wieħed": "wieħed",  # Bare form can also be a pronoun/determiner.
        "il-ħdax-il": "il-ħdax-il",  # Ordinal spelling is retained.
        "wieħed, tnejn": "wieħed, 2",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_maltese_forward_parser_bounds_phrase_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep phrase-end search proportional to numeric runs, not sentence length."""
    from hyperion.text_norm.maltese_number_normalizer import (
        MalteseWordToDigitsNumberNormalizer,
    )

    calls = 0
    parse_span = MalteseWordToDigitsNumberNormalizer._parse_cardinal_span

    def count_parse_span(cls, words, start, end):
        nonlocal calls
        calls += 1
        return parse_span(words, start, end)

    monkeypatch.setattr(
        MalteseWordToDigitsNumberNormalizer,
        "_parse_cardinal_span",
        classmethod(count_parse_span),
    )
    normalize = MalteseWordToDigitsNumberNormalizer()
    text = ("mija u għoxrin ordinary " * 40).strip()

    assert normalize(text) == ("120 ordinary " * 40).strip()
    assert calls <= 40 * 5


def test_occitan_forward_parser_uses_sourced_languedocian_forms() -> None:
    """Check Occitan forms and composition boundaries against its grammar.

    Easy Occitan gives the cardinal table, ``vint-e-un``, ``dos cents``,
    ``mila``, ``un milion``, and the 1,998 construction. Toulouse's grammar
    additionally documents hyphens below 100 and singular/plural agreement
    for million and milliard (``cinc milions``, ``sièis miliards``). Un is
    retained when it is a standalone article.
    """
    from hyperion.text_norm.occitan_number_normalizer import (
        OccitanDigitsToWordsNumberNormalizer,
        OccitanWordToDigitsNumberNormalizer,
    )

    normalize = OccitanWordToDigitsNumberNormalizer()
    cases = {
        "zèro": "0",
        "onze": "11",
        "dètz-e-nòu": "19",
        "vint-e-un": "21",
        "vint-e-quatre": "24",
        "trenta-un": "31",
        "trenta-dos": "32",
        "quatre-vints": "80",
        "quatre-vints-dos": "82",
        "ochanta-tres": "83",
        "nonanta-nòu": "99",
        # Toulouse's Occitan grammar requires hyphens in compounds below 100.
        "trenta dos": "trenta dos",
        "quaranta un": "quaranta un",
        "dos cents": "200",
        "cent un": "101",
        "dos cents tres": "203",
        "mila tres": "1003",
        "quatre mila": "4000",
        "mila nòu cents nonanta uèch": "1998",
        "un milion": "1000000",
        "cinc milions": "5000000",
        "un miliard": "1000000000",
        "sièis miliards": "6000000000",
        "cinc milion": "cinc milion",  # Scale noun must agree in number.
        "sièis miliard": "sièis miliard",
        "una milions": "una milions",  # Invalid coefficient agreement.
        "sièis miliards e cinc": "sièis miliards e cinc",
        # Do not partially convert an unsupported additive construction.
        "un": "un",  # Indefinite article / numeral ambiguity.
        "una": "una",  # Feminine article / numeral ambiguity.
        "un libre": "un libre",
        "dos, tres": "2, 3",  # Comma separates independent numbers.
        "dètz-e-uèch-en": "dètz-e-uèch-en",  # Ordinal is unsupported.
        "un milion un": "un milion un",  # Mixed-scale composition is unsupported.
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    reverse = OccitanDigitsToWordsNumberNormalizer()
    assert reverse("32") == "trenta-dos"
    assert reverse("83") == "ochanta-tres"
    assert normalize(reverse("1998")) == "1998"


def test_turkmen_forward_parser_uses_descriptive_grammar_examples() -> None:
    """Check Turkmen cardinal composition and preserve ambiguous words.

    Cardinal forms and the multiscale example are from Gray, §5.4.1. The
    examples independently exercise units, teens, tens, hundreds, thousands,
    and the million scale.
    """
    from hyperion.text_norm.turkmen_number_normalizer import (
        TurkmenWordToDigitsNumberNormalizer,
    )

    normalize = TurkmenWordToDigitsNumberNormalizer()
    cases = {
        "nol": "0",
        "bir kitap": "bir kitap",
        "ýüz": "ýüz",
        "on bir": "11",
        "ýigrimi bir": "21",
        "togsan": "90",
        "üç ýüz": "300",
        "ýüz elli iki": "152",
        "müň": "1000",
        "iki müň": "2000",
        "bir million": "1000000",
        "bir million üç ýüz elli iki müň alty ýüz kyrk ýedi": "1352647",
        "Ol iki goýun aldy.": "Ol 2 goýun aldy.",
        "bir, iki": "bir, 2",
        "bir iki": "bir iki",
        "iki million bir million": "iki million bir million",
        "milliard": "milliard",
        "on nol": "on nol",
        "ýigrimi nol": "ýigrimi nol",
        "ýüz nol": "ýüz nol",
        "ýüz elli nol": "ýüz elli nol",
        "müň nol": "müň nol",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_georgian_forward_parser_uses_vigesimal_cardinal_grammar() -> None:
    """Check Georgian vigesimal forms, spacing, and scale composition.

    The 1–99 composition rules and 55 example follow the Georgian.se numerals
    grammar; 21, 89, 65, 1,527, and 2,005,316 are listed by PeaceBridge.
    Pinhok and the FSI course independently list five thousand and 5,678 with
    the coefficient ``ხუთი``.
    """
    from hyperion.text_norm.georgian_number_normalizer import (
        GeorgianDigitsToWordsNumberNormalizer,
        GeorgianWordToDigitsNumberNormalizer,
    )

    normalize = GeorgianWordToDigitsNumberNormalizer()
    cases = {
        "ნული": "0",
        "ერთი": "1",
        "თერთმეტი": "11",
        "თხუთმეტი": "15",
        "ოცი": "20",
        "ოცდაერთი": "21",
        "ოცდაათი": "30",
        "ორმოცდახუთი": "45",
        "ორმოცდათხუთმეტი": "55",
        "სამოცდახუთი": "65",
        "ოთხმოცდაცხრა": "89",
        "ასი": "100",
        "ორასი": "200",
        "ორას ოცდაერთი": "221",
        "ათას ხუთას ოცდაშვიდი": "1527",
        "ხუთი ათასი": "5000",
        "ხუთი ათას ექვსას სამოცდათვრამეტი": "5678",
        "ორი მილიონ ხუთი ათას სამას თექვსმეტი": "2005316",
        "ხუთ ათას": "ხუთ ათას",
        "ერთი მილიარდი": "1000000000",
        "შვიდი ბავშვი": "7 ბავშვი",
        "ოცი, ერთი": "20, 1",
        "ოცი ერთი": "ოცი ერთი",
        "ერთი ათასი ორი მილიონი": "ერთი ათასი ორი მილიონი",
        "ორი მილიონი ნული": "ორი მილიონი ნული",
        "ასი ნული": "ასი ნული",
        "ორასი ნული": "ორასი ნული",
        "ასი პირველი": "ასი პირველი",
        "ორი ათასი მეორე": "ორი ათასი მეორე",
        "სამასი მეხუთე": "სამასი მეხუთე",
        "ასი წიგნი": "100 წიგნი",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    # Pairing consistency check: the documented maximum must be rendered and
    # recognized without the reverse formatter overflowing its sub-million
    # helper. This is not an independent linguistic example.
    maximum = "999999999999"
    maximum_words = GeorgianDigitsToWordsNumberNormalizer()(maximum)
    assert normalize(maximum_words) == maximum
    assert GeorgianDigitsToWordsNumberNormalizer()("1000000000000") == "1000000000000"


def test_belarusian_forward_parser_uses_attested_nominative_cardinals() -> None:
    """Check Belarusian gender variants, agreement, and compound cardinals.

    Pinhok independently lists the cardinal examples through one billion;
    Fundamentals of Modern Belarusian supplies gender variants and the
    reciprocal use of ``адзін``.
    """
    from hyperion.text_norm.belarusian_number_normalizer import (
        BelarusianWordToDigitsNumberNormalizer,
    )

    normalize = BelarusianWordToDigitsNumberNormalizer()
    cases = {
        "нуль": "0",
        "адзін": "1",
        "адна": "1",
        "адно": "1",
        "дзве": "2",
        "дзесяць": "10",
        "адзінаццаць": "11",
        "дзевятнаццаць": "19",
        "дваццаць адзін": "21",
        "пяцьдзясят пяць": "55",
        "дзевяноста адзін": "91",
        "сто адзін": "101",
        "дзвесце шэсцьдзясят два": "262",
        "адна тысяча адзін": "1001",
        "адна тысяча дзвесце трыццаць чатыры": "1234",
        "дзве тысячы трыста сорак пяць": "2345",
        "пяць тысяч шэсцьсот семдзесят восем": "5678",
        "дзесяць тысяч": "10000",
        "дваццаць тысяч дваццаць": "20020",
        "сто тысяч": "100000",
        "шэсць мільёнаў": "6000000",
        "адзін мільярд": "1000000000",
        "два новыя сталы": "2 новыя сталы",
        "адзін аднаго": "адзін аднаго",
        "пяць, шэсць": "5, 6",
        "пяць шэсць": "пяць шэсць",
        "адзін мільён два мільярды": "адзін мільён два мільярды",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    feminine = BelarusianWordToDigitsNumberNormalizer(gender="feminine")
    assert feminine("адзін мільён") == "1000000"
    assert feminine("адна тысяча") == "1000"


def test_serbian_forward_parser_recognizes_both_scripts_and_scale_forms() -> None:
    """Check Serbian cardinal grammar, gender variants, scripts, and ambiguity.

    Preply independently presents both alphabets and examples through 1,000;
    Study Serbian lists million/billion compositions, and Serbian: An Essential
    Grammar documents the reciprocal construction with ``један``.
    """
    from hyperion.text_norm.serbian_number_normalizer import (
        SerbianDigitsToWordsNumberNormalizer,
        SerbianWordToDigitsNumberNormalizer,
    )

    normalize = SerbianWordToDigitsNumberNormalizer()
    cases = {
        "нула": "0",
        "jedan": "1",  # Isolated “one” is an unambiguous cardinal.
        "једна кафа": "једна кафа",  # Count/determiner reading is ambiguous.
        "једно пиво": "једно пиво",  # Count/determiner reading is ambiguous.
        "две сестре": "2 сестре",
        "једанаест": "11",
        "четрнаест": "14",
        "двадесет један": "21",
        "двадесет један човек": "21 човек",  # Compound cardinal is explicit.
        "ДВАДЕСЕТ ЈЕДАН": "21",
        "DVADESET JEDAN": "21",
        "četrdeset sedam": "47",
        "две стотине": "200",
        "tri stotine dvadeset pet": "325",
        "двеста четрдесет седам": "247",
        "хиљаду": "1000",
        "један милион": "1000000",  # Scale makes the cardinal reading clear.
        "хиљаду двеста педесет шест": "1256",
        "девет хиљада сто два": "9102",
        "пет милијарди": "5000000000",
        "сто": "сто",  # Also means "table" when isolated.
        "sto": "sto",
        "сто један": "101",
        "један другог": "један другог",
        "xylophone": "xylophone",
        "два taxi четири": "2 taxi 4",
        "пет, шест": "5, 6",
        "пет шест": "пет шест",
        "два милиона два милијарди": "два милиона два милијарди",
        "dva procenta": "dva procenta",
        "dve trećine": "dve trećine",
        "dva i po": "dva i po",
        "dva evra pedeset centi": "dva evra pedeset centi",
        "minus dva": "minus dva",
        "два сата": "два сата",
        "три четвртине": "три четвртине",
        "пола два": "пола два",
        "две хиљаде и пет": "две хиљаде и пет",
        "две хиљаде и. пет": "две хиљаде и. 5",
        "двадесет први март": "двадесет први март",
        "двадесет четврти март": "двадесет четврти март",
        "dvadeset četvrti mart": "dvadeset četvrti mart",
        "двадесет петог марта": "двадесет петог марта",
        "dvadeset petog marta": "dvadeset petog marta",
        "двадесет пет књига": "25 књига",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    latin = SerbianWordToDigitsNumberNormalizer(script="latin")
    assert latin("двадесет један") == "21"
    assert latin("dvadeset jedan") == "21"
    assert latin("двадесет jedan") == "21"
    assert SerbianDigitsToWordsNumberNormalizer(script="latin")("DVADESET JEDAN") == (
        "dvadeset jedan"
    )


def test_mongolian_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check TUFS cardinal forms and scale compositions independently.

    Examples are taken from the Tokyo University of Foreign Studies grammar
    and the Mongolian national dictionary, rather than generated by the paired
    reverse normalizer.
    """
    from hyperion.text_norm.mongolian_number_normalizer import (
        MongolianWordToDigitsNumberNormalizer,
    )

    normalize = MongolianWordToDigitsNumberNormalizer()
    examples = {
        "тэг": "0",
        "арван нэг": "11",
        "хорин нэг": "21",
        "зуун": "100",
        "хоёр зуу": "200",
        "гурван зуу": "300",
        "таван зуун ерэн зургаа": "596",
        "мянга": "1000",
        "мянга хоёр зуу": "1200",
        "сая дөчин таван мянга": "1045000",
        "гурван зуун наян долоон тэрбум зуун хорин нэгэн сая "
        "таван зуун дөчин долоон мянга таван зуун ерэн зургаа": "387121547596",
        "наян гурван тэрбум дөчин тав": "83000000045",
        "их наяд": "1000000000000",
        "нэг их наяд": "1000000000000",
        "триллион": "1000000000000",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("Би нэг ном авлаа.") == "Би нэг ном авлаа."
    assert normalize("Нийт нь хорин нэг.") == "Нийт нь 21."
    assert normalize("арван нэг хоёр") == "арван нэг хоёр"
    assert normalize("хоёр тэрбум гурван сая") == "2003000000"
    assert normalize("хоёр тэрбум гурван тэрбум") == "хоёр тэрбум гурван тэрбум"
    assert normalize("нэг сая арван хоёр сая") == "нэг сая арван хоёр сая"
    # TUFS distinguishes ``он`` for a calendar year from ``жил`` for duration.
    assert normalize("хоёр мянга хорин дөрөв он") == "хоёр мянга хорин дөрөв он"
    assert normalize("хоёр мянга хорин дөрөв оны") == "хоёр мянга хорин дөрөв оны"
    assert normalize("хоёр жил өнгөрчээ") == "2 жил өнгөрчээ"


def test_mongolian_reverse_normalizer_supports_explicit_chinese_yuan() -> None:
    """Expand whole-unit CNY with the locally attested Mongolian name."""
    from hyperion.text_norm.mongolian_number_normalizer import (
        MongolianDigitsToWordsNumberNormalizer,
    )

    normalize = MongolianDigitsToWordsNumberNormalizer()
    examples = {
        "CNY 1": "нэг Хятадын юань",
        "2 CNY": "хоёр Хятадын юань",
        "CNY 1234": "мянга хоёр зуун гучин дөрвөн Хятадын юань",
        "−CNY 5": "сөрөг таван Хятадын юань",
        "+CNY 0": "эерэг тэг Хятадын юань",
        "−CNY 0": "−CNY 0",  # Preserve signed zero.
        "CNY 01": "CNY 01",  # Preserve identifier-like leading zeroes.
        "CNY 1,5": "CNY 1,5",  # No validated Mongolian minor-unit form.
        "¥5": "¥5",  # Ambiguous without a configured locale.
        "12 + CNY 5": "12 + CNY 5",  # Preserve arithmetic atomically.
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_kazakh_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Kazakh scale composition against the national grammar source."""
    from hyperion.text_norm.kazakh_number_normalizer import (
        KazakhWordToDigitsNumberNormalizer,
    )

    normalize = KazakhWordToDigitsNumberNormalizer()
    cases = {
        "нөл": "0",
        "он бір": "11",
        "жиырма бес": "25",
        "тоқсан тоғыз": "99",
        "жүз алпыс жеті": "167",
        "бір жүз": "100",
        "екі жүз": "200",
        "тоғыз жүз тоқсан тоғыз": "999",
        "мың бір": "1001",
        "он бес мың": "15000",
        "екі жүз мың": "200000",
        "он мың бір жүз жетпіс екі": "10172",
        "бір жүз он үш мың төрт жүз жиырма жеті": "113427",
        "екі миллион бес жүз отыз төрт мың алты жүз сексен жеті": "2534687",
        "жүз жетпіс миллион": "170000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("бір кісі келді.") == "бір кісі келді."
    assert normalize("Жүз көрдім.") == "Жүз көрдім."
    assert normalize("Менде жиырма бір кітап бар.") == ("Менде 21 кітап бар.")
    assert normalize("он бір екі") == "он бір екі"
    assert normalize("екі миллион үш миллиард") == "екі миллион үш миллиард"
    assert normalize("үш миллион екі мың") == "3002000"
    assert normalize("миллиард миллион") == "миллиард миллион"
    assert normalize("бір миллиард миллион") == "бір миллиард миллион"
    assert normalize("миллион мың") == "миллион мың"
    # Ordinal suffixes on the last element must not leave a cardinal prefix.
    assert normalize("он бесінші") == "он бесінші"
    assert normalize("жиырма бірінші") == "жиырма бірінші"
    assert normalize("жиырмасыншы") == "жиырмасыншы"
    assert normalize("үш мың алты жүз тоқсан сегізінші") == (
        "үш мың алты жүз тоқсан сегізінші"
    )
    assert normalize("он. бес") == "10. 5"


def test_tatar_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Tatar compounds, allowed conjunctions, and source ambiguities."""
    from hyperion.text_norm.tatar_number_normalizer import (
        TatarWordToDigitsNumberNormalizer,
    )

    normalize = TatarWordToDigitsNumberNormalizer()
    cases = {
        "ноль": "0",
        "ун": "10",
        "унбер": "11",
        "унтугыз": "19",
        "егерме бер": "21",
        "утыз биш": "35",
        "алтмыш сигез": "68",
        "йөз бер": "101",
        "йөз дә алты": "106",
        "ике йөз": "200",
        "мең": "1000",
        "мең дә бер": "1001",
        "мең дә туксан тугыз": "1099",
        "мең дә ике йөз": "мең дә ике йөз",
        "ике мең": "2000",
        "өч мең биш йөз җитмеш тугыз": "3579",
        "өч йөз мең алты йөз сиксән дүрт": "300684",
        "бер миллион да ике йөз мең": "1200000",
        "миллион мең": "миллион мең",
        "бер миллион мең": "бер миллион мең",
        "бер миллион бер мең": "1001000",
        "бер миллиард": "1000000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("Бер кеше килде.") == "Бер кеше килде."
    assert normalize("йөз") == "йөз"
    assert normalize("биш") == "биш"
    assert normalize("җиде") == "җиде"
    assert normalize("кырык") == "кырык"
    # Burbiel §332 attests ``дистә`` as an alternative for ten, but its
    # examples also use it in a non-cardinal construction; keep it unsupported
    # until its numeric use can be distinguished reliably from other senses.
    assert normalize("дистә") == "дистә"
    assert normalize("биш былтыр") == "биш былтыр"
    assert normalize("җиде юл чаты") == "җиде юл чаты"
    # Tatarica states that ordinals are formed with -ынчы/-енче/-нчы/-нче,
    # attached to the final component of a compound numeral. Do not rewrite
    # an earlier cardinal prefix when the ordinal itself is unsupported.
    for ordinal in (
        "егерме беренче",
        "егерме икенче",
        "утыз бишенче май",
        "йөз беренче көн",
        "егерме-бишенче",
    ):
        assert normalize(ordinal) == ordinal, ordinal
    assert normalize("биш китап укыдым.") == "5 китап укыдым."
    assert normalize("минус. ике") == "минус. 2"
    assert normalize("ике, өч") == "2, 3"
    assert normalize("ике ун бер") == "ике ун бер"
    assert normalize("ике ун") == "ике ун"
    assert normalize("өч ун") == "өч ун"
    assert normalize("сигез ун") == "сигез ун"
    assert normalize("ике, ун") == "2, 10"
    assert normalize("ике өч") == "ике өч"
    assert normalize("егерме дә ике") == "егерме дә ике"
    assert normalize("ике миллион өч миллиард") == "ике миллион өч миллиард"
    for expression in (
        "ике плюс өч",
        "ике минус өч",
        "ике тапкыр өч",
        "ике плюс өч тигез биш",
        "ике + өч = биш",
        "ике×өч",
        "өч %",
        "€ике",
        "֏ике",
        "ике∑",
        "минус ике",
    ):
        assert normalize(expression) == expression
    assert normalize("өч тапкыр килде") == "3 тапкыр килде"


def test_hebrew_forward_parser_handles_sourced_compounds_and_ambiguity() -> None:
    """Normalize sourced Hebrew teens/tens while preserving bare units."""
    from hyperion.text_norm.hebrew_number_normalizer import (
        HebrewWordToDigitsNumberNormalizer,
    )

    normalize = HebrewWordToDigitsNumberNormalizer()
    examples = {
        "אפס": "0",
        "אחד עשר": "11",
        "אחת עשרה": "11",
        "שנים עשר": "12",
        "שתיים עשרה": "12",
        "שלושה עשר": "13",
        "שלוש עשרה": "13",
        "ארבעה עשר": "14",
        "ארבע עשרה": "14",
        "חמישה עשר": "15",
        "חמש עשרה": "15",
        "שישה עשר": "16",
        "שש עשרה": "16",
        "שבעה עשר": "17",
        "שבע עשרה": "17",
        "שמונה עשר": "18",
        "שמונה עשרה": "18",
        "תשעה עשר": "19",
        "תשע עשרה": "19",
        "עשרים": "20",
        "שלושים": "30",
        "ארבעים": "40",
        "חמישים": "50",
        "שישים": "60",
        "שבעים": "70",
        "שמונים": "80",
        "תשעים": "90",
        "עשרים ואחד": "21",
        "עשרים ואחת": "21",
        "עשרים ושניים": "22",
        "עשרים ושתיים": "22",
        "עשרים ושלוש": "23",
        "שלושים וארבע": "34",
        "ארבעים וחמישה": "45",
        "חמישים ושש": "56",
        "שישים ושבע": "67",
        "שבעים ושמונה": "78",
        "שמונים ותשע": "89",
        "שלושים וחמש": "35",
        "תשעים ותשע": "99",
        # Hebrew vav is a written proclitic conjunction. Preserve it while
        # converting the attached cardinal, including in another counted
        # phrase after an ordinary noun.
        "ושלושה ספרים": "ו3 ספרים",
        "ועשרים ואחת תלמידות": "ו21 תלמידות",
        "וְשְׁלוֹשָׁה סְפָרִים": "וְ3 סְפָרִים",
        "שלושה אנשים וארבעה ספרים": "3 אנשים ו4 ספרים",
        "היו עשרים ואחת תלמידות": "היו 21 תלמידות",
        "יש לי שלושה ספרים": "יש לי 3 ספרים",
        "שלוש בנות": "3 בנות",
        "עֶשְׂרִים וְאַחַת": "21",
    }
    for text, expected in examples.items():
        assert normalize(text) == expected, text

    for text in (
        "אחת",
        "אחד",
        "שבעה",  # May refer to the mourning period (shiva).
        "שבעה של המשפחה",  # Explicitly ambiguous with the mourning period.
        "שלושת אלפים",
        "עשרים ושלושים",
        "שלוש וארבע",  # Two independent cardinals are not an additive number.
        "שלוש ואחד",  # Do not partially convert a vav-coordinated number list.
        "שלוש ואחד עשר",  # Also preserve a compound after a vav-prefixed number.
        "ושלושה",  # A context-gated unit without a counted noun stays unchanged.
        "שלושה ועוד אחד",  # Arithmetic is outside the cardinal parser.
        "מינוס שלושה",
        "שלוש נקודה חמש",  # Spoken decimal.
        "עשרים אחוז",
        "שלושה שקלים וחצי",  # Currency and fractional amount.
        "שלושה רבעים",
        "שלוש וחצי",
        "שלושה ורבע",
        "אחד באפריל",
        "עשרים וחמישה באפריל",
    ):
        assert normalize(text) == text

    assert normalize("שלושה ספרים") == "3 ספרים"


def test_tibetan_forward_parser_only_converts_attested_standalone_forms() -> None:
    """Check Jäschke §18 forms, Omniglot zero, and excluded grammar."""
    from hyperion.text_norm.tibetan_number_normalizer import (
        TibetanWordToDigitsNumberNormalizer,
    )

    normalize = TibetanWordToDigitsNumberNormalizer()
    assert TibetanWordToDigitsNumberNormalizer.max_value == 10_000_000
    examples = {
        "ཀླད་ཀོར": "0",
        "གཅིག": "1",
        "གཉིས": "2",
        "བཅུ": "10",
        "བཅུ་གཅིག": "11",
        "བཅོ་ལྔ": "15",
        "བཅོ་བརྒྱད": "18",
        "ཉི་ཤུ": "20",
        "སུམ་ཅུ": "30",
        "དགུ་བཅུ": "90",
        "བརྒྱ": "100",
        "ཉི་བརྒྱ": "200",
        "སུམ་བརྒྱ": "300",
        "བཞི་བརྒྱ": "400",
        # Omniglot's Tibetan number table lists the remaining round hundreds.
        "བརྒྱ་ལྔ": "500",
        "བརྒྱ་དྲུག": "600",
        "བརྒྱ་བདུན": "700",
        "བརྒྱ་པརྒྱད": "800",
        "བརྒྱ་དགུ": "900",
        "སྟོང": "1000",
        "ཁྲི": "10000",
        "འབུམ": "100000",
        "ས་ཡ": "1000000",
        "བྱེ་བ": "10000000",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("ང་ལ་དེབ་གཅིག་ཡོད།") == "ང་ལ་དེབ་1་ཡོད།"
    assert normalize("ཉི་ཤུ་རྩ་གཅིག") == "21"
    assert normalize("ཉི་ཤུ་རྩ་གཉིས") == "22"
    assert normalize("རྩ་གཉིས") == "22"
    assert normalize("དགུ་བཅུ་རྩ་དགུ") == "99"
    assert normalize("ཉེར་གཅིག") == "21"
    # Jäschke §18 lists these shorter forms as alternatives for the full
    # unit–tens forms; test each cited decade rather than only one example.
    for source, expected in {
        "སོ་གཅིག": "31",
        "ཞེ་གཅིག": "41",
        "ང་གཅིག": "51",
        "རེ་གཅིག": "61",
        "དོན་གཅིག": "71",
        "གྱ་གཅིག": "81",
        "གོ་གཅིག": "91",
    }.items():
        assert normalize(source) == expected, source
    assert normalize("བརྒྱ་དང་གཅིག") == "101"
    assert normalize("བརྒྱ་རྩ་གཅིག") == "101"
    # Jäschke notes readers may interpret this documented 1002 construction
    # as 1022, so preserve the ambiguous expression.
    assert normalize("སྟོང་དང་རྩ་གཉིས") == "སྟོང་དང་རྩ་གཉིས"
    assert normalize("སྟོང་དང་རྩ་གསུམ") == "སྟོང་དང་རྩ་གསུམ"
    assert normalize("སྟོང་ཕྲག་ཉི་ཤུ") == "སྟོང་ཕྲག་ཉི་ཤུ"
    assert normalize("སྟོང་ཕྲག་ཉི་ཤུ་རྩ་གཅིག") == "སྟོང་ཕྲག་ཉི་ཤུ་རྩ་གཅིག"
    # The source lists 10,000,000, but this finite parser does not compose
    # multiples or remainders around that scale anchor.
    assert normalize("བྱེ་བ་གཉིས") == "བྱེ་བ་གཉིས"
    assert normalize("གཉིས་གསུམ") == "གཉིས་གསུམ"
    assert normalize("ལན་གཅིག") == "ལན་གཅིག"
    assert normalize("གཅིག་པ") == "གཅིག་པ"
    assert normalize("བཅུ། གཅིག") == "10། 1"
    assert normalize("བཅུ་གཉིས12") == "བཅུ་གཉིས12"
    assert normalize("12བཅུ་གཉིས") == "12བཅུ་གཉིས"
    # Do not partially convert mixed word/digit expressions, including
    # Tibetan numeric characters (Unicode category N).
    for mixed in ("གཅིག2", "2གཅིག", "གཅིག༢", "༢གཅིག"):
        assert normalize(mixed) == mixed


def test_tibetan_reverse_renderer_supports_explicit_whole_currencies() -> None:
    """Use Tibetan currency names only with explicit codes and listed cardinals."""
    from hyperion.text_norm.tibetan_number_normalizer import (
        TibetanDigitsToWordsNumberNormalizer,
    )

    normalize = TibetanDigitsToWordsNumberNormalizer()
    assert normalize("INR 80") == "བརྒྱད་ཅུ་རྒྱ་སྒོར"
    assert normalize("CNY 10") == "བཅུ་ཡུན"
    assert normalize("CNY 30.3") == "སུམ་ཅུ་ཡུན་དང་གསུམ་ཇའོ"
    assert normalize("RMB 5.30") == "ལྔ་ཡུན་དང་གསུམ་ཇའོ"
    assert normalize("USD 20") == "ཉི་ཤུ་ཨ་སྒོར"
    assert normalize("EUR 1") == "གཅིག་ཡུ་རོ"
    assert normalize("INR 99") == "INR 99"
    assert normalize("JPY 10") == "JPY 10"
    assert normalize("CNY 0.5") == "CNY 0.5"
    assert normalize("CNY 1.05") == "CNY 1.05"
    assert normalize("CNY 1.23") == "CNY 1.23"
    assert normalize("USD 1.5") == "USD 1.5"


def test_tibetan_reverse_renderer_supports_attested_integer_percentages() -> None:
    """Render supported integer percentages using the sourced Tibetan order."""
    from hyperion.text_norm.tibetan_number_normalizer import (
        TibetanDigitsToWordsNumberNormalizer,
    )

    normalize = TibetanDigitsToWordsNumberNormalizer()
    assert normalize("9%") == "བརྒྱ་ཆ་དགུ"
    assert normalize("15 %") == "བརྒྱ་ཆ་བཅོ་ལྔ"
    assert normalize("100%") == "བརྒྱ་ཆ་བརྒྱ"
    assert normalize("༡༥%") == "བརྒྱ་ཆ་བཅོ་ལྔ"
    assert normalize("1.5") == "གཅིག་དང་ཚེག་ལྔ"
    assert normalize("0.5") == "ཀླད་ཀོར་དང་ཚེག་ལྔ"
    # Percentages remain restricted to whole listed cardinal forms.
    assert normalize("-9%") == "-9%"
    assert normalize("1.50") == "གཅིག་དང་ཚེག་ལྔ་བཅུ"
    assert normalize("1.5%") == "1.5%"
    assert normalize("1000%") == "བརྒྱ་ཆ་སྟོང"


def test_uzbek_forward_parser_uses_largest_first_cardinal_grammar() -> None:
    """Check Uzbek cardinal composition and both sourced scripts."""
    from hyperion.text_norm.uzbek_number_normalizer import (
        UzbekWordToDigitsNumberNormalizer,
    )

    normalize = UzbekWordToDigitsNumberNormalizer()
    examples = {
        "nol": "0",
        "ноль": "0",
        "нол": "0",
        "bir": "bir",
        "ikki": "2",
        "oʻn bir": "11",
        "ўн бир": "11",
        "yigirma bir": "21",
        "йигирма бир": "21",
        "toʻqson toʻqqiz": "99",
        "тўқсон тўққиз": "99",
        "yuz": "yuz",  # Also means "face" when isolated.
        "юз": "юз",
        "yuz bir": "101",
        "bir yuz": "100",
        "bir yuz": "100",
        "yuz qirq besh": "145",
        "ikki yuz oʻttiz toʻrt": "234",
        "toʻqqiz yuz toʻqson toʻqqiz": "999",
        "ming": "1000",
        "bir ming": "1000",
        "ikki ming besh yuz": "2500",
        "qirq besh ming": "45000",
        # Pinhok's independent Uzbek number table lists mixed groups through
        # 800 million, covering scale transitions beyond the 45,000 example.
        "yuz ming": "100000",
        "besh yuz ming": "500000",
        "million": "1000000",
        "bir million": "1000000",
        "oʻn million": "10000000",
        "yetmish million": "70000000",
        "yuz million": "100000000",
        "sakkiz yuz million": "800000000",
        "ikki million uch yuz ming": "2300000",
        "milliard": "1000000000",
        "bir milliard ikki million uch ming toʻrt": "1002003004",
        "bir trillion": "1000000000000",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("to'rt") == "4"
    assert normalize("to’qqiz") == "9"
    assert normalize("Менда йигирма бир китоб бор") == "Менда 21 китоб бор"
    assert normalize("soat. ikki") == "soat. 2"
    assert normalize("ikki. soat") == "2. soat"
    assert normalize("bir. ikki") == "bir. 2"
    assert normalize("nol kishi topilmadi") == "0 kishi topilmadi"
    assert normalize("Менда ноль китоб бор") == "Менда 0 китоб бор"
    assert normalize("bir kishi") == "bir kishi"
    assert normalize("bitta non") == "bitta non"
    assert normalize("birinchi kun") == "birinchi kun"
    assert normalize("yigirma birinchi") == "yigirma birinchi"
    assert normalize("toʻqqiz ming besh yuz oʻttizinchi") == (
        "toʻqqiz ming besh yuz oʻttizinchi"
    )
    assert normalize("toʻqson toʻqqizta muammo") == "toʻqson toʻqqizta muammo"
    assert normalize("ikki uch") == "ikki uch"
    assert normalize("ikki, uch") == "2, 3"
    assert normalize("bir, ikki") == "1, 2"
    assert normalize("ikki, bir") == "2, 1"
    assert normalize("ikki, bir, uch") == "2, 1, 3"
    assert normalize("ikki, bir kishi") == "2, bir kishi"
    assert normalize("yigirma va bir") == "20 va bir"
    assert normalize("bir yarim million") == "bir yarim million"
    assert normalize("oʻn foiz") == "oʻn foiz"
    assert normalize("oʻn foizga") == "oʻn foizga"
    assert normalize("ikki butun besh") == "ikki butun besh"
    assert normalize("uchdan bir") == "uchdan bir"
    assert normalize("yigirma uchdan bir") == "yigirma uchdan bir"
    assert normalize("manfiy ikki") == "manfiy ikki"
    assert normalize("soat ikki oʻttiz") == "soat ikki oʻttiz"
    # Cyrillic clock and calendar contexts need the same guards as Latin;
    # otherwise the numeral inside the unsupported expression is partially
    # rewritten. CLDR supplies these Uzbek Cyrillic month spellings.
    for unsupported in (
        "соат ўн бир",
        "ўн бир соат",
        "икки январ",
        "январ икки",
        "ўн бир янв",
        "икки декабр",
        "икки бутун беш",
        "ўн фоиз",
        "манфий икки",
    ):
        assert normalize(unsupported) == unsupported, unsupported
    assert normalize("икки дақиқа") == "2 дақиқа"
    assert normalize("yigirma bir mart") == "yigirma bir mart"
    assert normalize("bir trillion bir milliard") == "bir trillion bir milliard"
    assert normalize("trillion") == "trillion"
    assert normalize("oʻn trillion") == "oʻn trillion"
    assert normalize("bir million ikki milliard") == "bir million ikki milliard"
    assert normalize("oʻn ming million") == "oʻn ming million"
    assert normalize("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"

    cyrillic = UzbekWordToDigitsNumberNormalizer(script="cyrillic")
    assert cyrillic("yigirma bir") == "21"
    assert cyrillic("бир, икки") == "1, 2"
    assert cyrillic("икки, бир") == "2, 1"
    assert cyrillic.digits_to_words_normalizer("21") == "йигирма бир"
    assert cyrillic.digits_to_words_normalizer("yigirma bir") == "йигирма бир"
    assert cyrillic.digits_to_words_normalizer("йигирма бир") == "йигирма бир"
    # ``bir``/``бир`` can be an indefinite article; preserve an isolated form
    # in ordinary text while still canonicalizing it inside number compounds.
    assert cyrillic.digits_to_words_normalizer("bir") == "bir"
    assert cyrillic.digits_to_words_normalizer("бир") == "бир"
    assert cyrillic.digits_to_words_normalizer("bir kishi") == "bir kishi"
    assert cyrillic.digits_to_words_normalizer("bir yuz") == "юз"


def test_urdu_forward_parser_uses_sourced_cardinal_and_scale_grammar() -> None:
    """Check DLI's Urdu cardinal table, South Asian scales, and boundaries."""
    from hyperion.text_norm.urdu_number_normalizer import (
        UrduWordToDigitsNumberNormalizer,
    )

    normalize = UrduWordToDigitsNumberNormalizer()
    cases = {
        "صفر": "0",
        "چھہ": "6",
        "چھ": "6",
        "گیارہ": "11",
        "انیس": "19",
        "اکیس": "21",
        "بائس": "22",
        "بائیس": "22",
        "تیئیس": "23",
        "تئیس": "23",
        "اکیاون": "51",
        "چوّن": "54",
        "تریسٹھ": "63",
        "چونسٹھ": "64",
        "سڑسٹھ": "67",
        "اڑتیس": "38",
        "چالیس": "40",
        "چوھتر": "74",
        "پچھتر": "75",
        "ستتر": "77",
        "اٹھہتر": "78",
        "اسّی": "80",
        "نوے": "90",
        "ننانوے": "99",
        "ایک سو": "100",
        "ایک سو ایک": "101",
        "دو سو": "200",
        "ایک سو چوھتر": "174",
        "نو سو ننانوے": "999",
        "ایک ہزار": "1000",
        "ایک ھزار": "1000",
        "انیس سو سینتالیس": "1947",
        "بتیس سو چھپن": "3256",
        "سات لاکھ بائس ہزار پانچ سو تیس": "722530",
        "دس لاکھ": "1000000",
        "ایک کروڑ": "10000000",
        "ایک ارب": "1000000000",
        "ایک کھرب": "100000000000",
        "چورانوے لاکھ پینتیس ہزار سات سو چوراسی": "9435784",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ایک کتاب میرے پاس ہے۔") == "ایک کتاب میرے پاس ہے۔"
    assert normalize("ایک") == "ایک"
    assert normalize("سو") == "سو"
    assert normalize("میرے پاس اکیس کتابیں ہیں۔") == "میرے پاس 21 کتابیں ہیں۔"
    assert normalize("میرے پاس بائیس کتابیں ہیں۔") == "میرے پاس 22 کتابیں ہیں۔"
    assert normalize("ایک، دو") == "1، 2"
    assert normalize("ایک, دو") == "1, 2"
    assert normalize("دو، ایک") == "2، 1"
    assert normalize("دو، ایک کتاب") == "2، ایک کتاب"
    assert normalize("دو، تین") == "2، 3"
    assert normalize("دو تین") == "دو تین"
    # A bare scale may stand for one only as a complete initial scale. A
    # later descending group needs its own coefficient.
    assert normalize("لاکھ ہزار") == "لاکھ ہزار"
    assert normalize("ایک لاکھ ہزار") == "ایک لاکھ ہزار"
    assert normalize("ایک لاکھ ایک ہزار") == "101000"
    assert normalize("دو اعشاریہ پانچ") == "دو اعشاریہ پانچ"
    assert normalize("تین فی صد") == "تین فی صد"
    assert normalize("منفی تین") == "منفی تین"
    # Currency amounts have a separate number and unit grammar. Keep the
    # complete phrase unchanged instead of partially converting its amounts.
    assert normalize("ایک روپیہ") == "ایک روپیہ"
    assert normalize("دو روپے") == "دو روپے"
    assert normalize("منفی. ایک سو") == "منفی. 100"
    assert normalize("روپے. ایک سو") == "روپے. 100"
    assert normalize("دو روپے پانچ پیسے") == "دو روپے پانچ پیسے"
    assert normalize("پانچ پیسے") == "پانچ پیسے"
    for unsupported in (
        "دو بٹا سات",
        "تین تہائی",
        "تین چوتھائی",
        "پانچ جنوری",
        "دو بجے",
        "تین بجکر پندرہ منٹ",
        "دو منٹ پہلے",
        "پلس دو",
        "+ دو",
        "دو فیصد٪",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("دو کروڑ تین کھرب") == "دو کروڑ تین کھرب"
    assert normalize("ایک کھرب ایک ارب") == "101000000000"
    assert normalize("دس کھرب") == "دس کھرب"


def test_danish_forward_parser_uses_danish_vigesimal_and_scale_grammar() -> None:
    """Check Danish cardinal composition against SNL and independent tests."""
    from hyperion.text_norm.danish_number_normalizer import (
        DanishWordToDigitsNumberNormalizer,
    )

    normalize = DanishWordToDigitsNumberNormalizer()
    cases = {
        "nul": "0",
        "elleve": "11",
        "enogtyve": "21",
        "halvtreds": "50",
        "otteoghalvtreds": "58",
        "otte-og-halvtreds": "58",
        "tres": "60",
        "syvogtres": "67",
        "femoghalvfjerds": "75",
        "fireogfirs": "84",
        "nioghalvfems": "99",
        "hundrede": "100",
        "hundred": "100",
        "et hundrede": "100",
        "en hundrede": "en hundrede",
        "hundrede nul": "hundrede nul",
        "tusinde og hundrede": "tusinde og hundrede",
        "tusind og hundrede": "tusind og hundrede",
        "et tusinde og hundrede": "et tusinde og hundrede",
        "hundrede og fem": "105",
        "hundrede og femoghalvtreds": "155",
        "hundrede tooghalvfems": "192",
        "to hundred tre": "203",
        "to hundred og tre": "203",
        "to hundred og niogtyve": "229",
        "tre tusind to hundred og niogtyve": "3229",
        "to tusinde tre hundrede og fireoghalvtreds": "2354",
        "tusinde og en": "1001",
        "et tusinde et hundrede": "1100",
        "en tusinde": "en tusinde",
        "to tusinde og en": "2001",
        "en million": "1000000",
        "et million": "et million",
        "to millioner": "2000000",
        "en milliard": "1000000000",
        "en million og en": "1000001",
        "en mand": "en mand",
        "et hus": "et hus",
        "en": "en",
        "et": "et",
        "to plus tre": "to plus tre",
        "to minus tre": "to minus tre",
        "to gange tre": "to gange tre",
        "seks delt med to": "seks delt med to",
        "seks divideret med to": "seks divideret med to",
        "to plus to er fire": "to plus to er fire",
        "ni divideret med tre er lig med tre": "ni divideret med tre er lig med tre",
        "to + tre = fem": "to + tre = fem",
        "plus. to": "plus. 2",
        "to×tre": "to×tre",
        "€to": "€to",
        "to %": "to %",
        "to, tre": "2, 3",
        "halvtreds og tres": "50 og 60",
        "to og tre": "2 og 3",
        "to millioner to milliarder": "to millioner to milliarder",
        "etogtyve": "etogtyve",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # Exercise the declared parser boundary as a reverse/forward consistency
    # check; this is not counted as independent linguistic evidence.
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    max_value = DanishDigitsToWordsNumberNormalizer.max_value
    assert normalize(DanishDigitsToWordsNumberNormalizer()(str(max_value))) == str(
        max_value
    )


def test_azerbaijani_forward_parser_uses_sourced_cardinal_composition() -> None:
    """Check Azerbaijani cardinal forms against UT Austin and Wikibooks.

    The larger examples and the rule requiring an explicit ``min`` for
    thousands follow *Essentials of Azerbaijani*, Unit 13, part II. The
    Wikibooks table independently corroborates the compositional patterns and
    the ``milyard``/``milyar`` alternatives.
    """
    from hyperion.text_norm.azerbaijani_number_normalizer import (
        AzerbaijaniWordToDigitsNumberNormalizer,
    )

    normalize = AzerbaijaniWordToDigitsNumberNormalizer()
    cases = {
        "sıfır": "0",
        "on bir": "11",
        "on doqquz": "19",
        "on sıfır": "on sıfır",
        "iyirmi bir": "21",
        "iyirmi sıfır": "iyirmi sıfır",
        "əlli dörd": "54",
        "həştad": "80",
        "səksən": "80",
        "yüz doqquz": "109",
        "iki yüz səksən beş": "285",
        "min": "1000",
        "min iki yüz otuz dörd": "1234",
        "iki min yeddi yüz": "2700",
        "iyirmi beş min dörd yüz altmış bir": "25461",
        "milyon": "1000000",
        "bir milyon": "1000000",
        "milyard": "1000000000",
        "milyar": "1000000000",
        (
            "doqquz yüz qırx bir milyon səkkiz yüz otuz yeddi "
            "min beş yüz iyirmi altı"
        ): "941837526",
        "Bu, iki yüz səksən beş kitabdır.": "Bu, 285 kitabdır.",
        "iki, üç": "2, 3",
        "üç vergül beş": "üç vergül beş",
        "iki manat": "iki manat",
        "iki iyun": "iki iyun",
        "iyun iki": "iyun iki",
        "üç dekabr": "üç dekabr",
        "iyunun on üçündə": "iyunun on üçündə",
        "fevralın on ikisində": "fevralın on ikisində",
        "iyun. iki": "iyun. 2",
        "118,2 milyon dollar": "118,2 milyon dollar",
        "saat üç": "saat üç",
        "mənfi üç": "mənfi üç",
        "bir": "bir",
        "bir kitab": "bir kitab",
        "yüz": "yüz",
        "bir yüz": "bir yüz",
        "iki yüz üç manat": "iki yüz üç manat",
        "iki yüz milyon iki min": "200002000",
        "iyirmi bir trilyon": "iyirmi bir trilyon",
        "iyirmi birinci": "iyirmi birinci",
        "min doqquz yüz səksən altıncı ildə": ("min doqquz yüz səksən altıncı ildə"),
        "bir katrilyon": "bir katrilyon",
        "mənfi. üç": "mənfi. 3",
        "üç. manat": "3. manat",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # CLDR's complete Azerbaijani Gregorian month list. Dates are unsupported,
    # so preserve a cardinal in either day-month or month-day order.
    for month in (
        "yanvar",
        "fevral",
        "mart",
        "aprel",
        "may",
        "iyun",
        "iyul",
        "avqust",
        "sentyabr",
        "oktyabr",
        "noyabr",
        "dekabr",
    ):
        assert normalize(f"iki {month}") == f"iki {month}"
        assert normalize(f"{month} iki") == f"{month} iki"

    decomposed = unicodedata.normalize("NFD", "üç")
    assert normalize(decomposed) == "3"
    decomposed_sentence = unicodedata.normalize("NFD", "Öncə üç, sonra")
    assert normalize(decomposed_sentence) == (
        unicodedata.normalize("NFD", "Öncə ")
        + "3"
        + unicodedata.normalize("NFD", ", sonra")
    )


def test_slovenian_forward_parser_uses_independent_test_corpus_examples() -> None:
    """Check Slovenian cardinal compounds and scale agreement.

    Cases follow the independently maintained ``zapis-slovenskih-stevil``
    corpus as exposed in num2words' tests, with scale composition additionally
    checked against that implementation's documented outputs.
    """
    from hyperion.text_norm.slovenian_number_normalizer import (
        SlovenianWordToDigitsNumberNormalizer,
    )

    normalize = SlovenianWordToDigitsNumberNormalizer()
    cases = {
        "nič": "0",
        "ena": "1",
        "enajst": "11",
        "enaindvajset": "21",
        "dvaindvajset": "22",
        "triindvajset": "23",
        "štiriindvajset": "24",
        "štirideset": "40",
        "devetdeset": "90",
        "sto": "100",
        "sto ena": "101",
        "dvesto": "200",
        "devetsto devetindevetdeset": "999",
        "tisoč": "1000",
        "tisoč enaindvajset": "1021",
        "tisoč dvaindvajset": "1022",
        "dva tisoč": "2000",
        "sto en tisoč": "101000",
        "sto ena tisoč": "sto ena tisoč",
        "milijon": "1000000",
        "dva milijona": "2000000",
        "dve milijardi": "2000000000",
        "sto en milijon": "101000000",
        "sto ena milijarda": "101000000000",
        "trije milijoni": "3000000",
        "tisoč sto enaindvajset": "1121",
        "dva tisoč štiristo ena": "2401",
        "dvesto en milijon tisoč štiri": "201001004",
        (
            "milijarda osemsto trije milijoni šeststo tri tisoč " "osemsto ena"
        ): "1803603801",
        "Imam enaindvajset knjig.": "Imam 21 knjig.",
        "dve, tri": "2, 3",
        "sto nič": "sto nič",
        "ena knjiga": "1 knjiga",
        "en": "en",
        "en milijon": "en milijon",
        "dva evra": "dva evra",
        "enaindvajset procentov": "enaindvajset procentov",
        "dve tretjine": "dve tretjine",
        "dva in pol": "dva in pol",
        "tri celih štiri osem": "tri celih štiri osem",
        "minus pet": "minus pet",
        "leta dva tisoč štiriindvajset": "leta dva tisoč štiriindvajset",
        "dvesto prvi": "dvesto prvi",
        "dvesto enaindvajseti": "dvesto enaindvajseti",
        "dva milijon": "dva milijon",
        "dva milijarda": "dva milijarda",
        "ena milijon": "ena milijon",
        "dve milijona": "dve milijona",
        "tri milijoni": "tri milijoni",
        "štiri milijoni": "štiri milijoni",
        "dva milijardi": "dva milijardi",
        "trije milijarde": "trije milijarde",
        "sto ena milijon": "sto ena milijon",
        "sto en milijarda": "sto en milijarda",
        "milijon dva milijardi": "milijon dva milijardi",
        "leta. tri": "leta. 3",  # Context guards reset after a sentence.
        "tri. leta": "3. leta",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    decomposed = unicodedata.normalize("NFD", "nič")
    assert normalize(decomposed) == "0"


def test_finnish_forward_parser_uses_sourced_nominative_composition() -> None:
    """Check Finnish cardinals illustrated by JYU and Uusi Kielemme."""
    from hyperion.text_norm.finnish_number_normalizer import (
        FinnishWordToDigitsNumberNormalizer,
    )

    normalize = FinnishWordToDigitsNumberNormalizer()
    cases = {
        "nolla": "0",
        "yksi": "1",
        "kymmenen": "10",
        "yksitoista": "11",
        "yhdeksäntoista": "19",
        "kaksikymmentä": "20",
        "kaksikymmentäyksi": "21",
        "yhdeksänkymmentäyhdeksän": "99",
        "sata": "100",
        "satayksi": "101",
        "kaksisataa": "200",
        "kaksisataakymmenen": "210",
        "kaksisataayksitoista": "211",
        "kolmesataakolmekymmentäyksi": "331",
        "tuhat": "1000",
        "tuhatyksi": "1001",
        "kahdeksantuhatta": "8000",
        "kymmenentuhatta": "10000",
        "satatuhatta": "100000",
        "kaksisataatuhatta": "200000",
        "tuhatkymmenen": "1010",
        "kaksituhattakymmenen": "2010",
        "kaksituhattayhdeksäntoista": "2019",
        "kaksituhattakaksikymmentä": "2020",
        "miljoona": "1000000",
        "Minulla on kaksikymmentäyksi kirjaa.": "Minulla on 21 kirjaa.",
        # Uusi Kielemme uses these exact nominative number forms in natural
        # sentences; the following noun's partitive inflection is preserved.
        "Huoneessa on yksitoista maalausta.": "Huoneessa on 11 maalausta.",
        "Minulla on seitsemän ystävää.": "Minulla on 7 ystävää.",
        "kaksi, kolme": "2, 3",
        "kahdella": "kahdella",
        "kaksi pilkku viisi": "kaksi pilkku viisi",
        "kaksi euroa": "kaksi euroa",
        "kaksi €": "kaksi €",
        "€ kaksi": "€ kaksi",
        "kaksi %": "kaksi %",
        "֏kaksi": "֏kaksi",
        "kaksi∑": "kaksi∑",
        "− kaksi": "− kaksi",
        "kaksi +": "kaksi +",
        "vuonna kaksituhattakaksikymmentä": "vuonna kaksituhattakaksikymmentä",
        "kaksikymmentä ensimmäinen": "kaksikymmentä ensimmäinen",
        "kaksitoista kolme": "kaksitoista kolme",
        "kaksi sataa": "kaksi sataa",
        "yksi miljoonaa": "yksi miljoonaa",
        "kaksi biljoonaa": "kaksi biljoonaa",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("miinus. kolme") == "miinus. 3"
    assert normalize("kolme. miinus") == "3. miinus"
    assert normalize("miinus kolme") == "miinus kolme"

    decomposed = unicodedata.normalize("NFD", "neljä")
    assert normalize(decomposed) == "4"


def test_welsh_forward_parser_recognizes_both_sourced_number_systems() -> None:
    """Check decimal/vigesimal Welsh forms from Coleg Cymraeg and Omniglot."""
    from hyperion.text_norm.welsh_number_normalizer import (
        WelshWordToDigitsNumberNormalizer,
    )

    normalize = WelshWordToDigitsNumberNormalizer()
    vigesimal_output = WelshWordToDigitsNumberNormalizer(system="vigesimal")
    cases = {
        "sero": "0",
        "dim": "dim",
        "dim dau": "dim dau",
        "un": "un",
        "dau": "2",
        "dwy": "2",
        "tri": "3",
        "tair": "3",
        "thri": "thri",
        "thair": "thair",
        "phump": "phump",
        "phymtheg": "phymtheg",
        "phedwar": "phedwar",
        "phedair": "phedair",
        "thrigain": "thrigain",
        "phedwar ugain": "phedwar ugain",
        "un deg un": "11",
        # Coleg Cymraeg's table explicitly contrasts modern and traditional
        # teens/twenties, gender forms, and vigesimal linker mutations.
        "un deg dwy": "12",
        "deuddeg": "12",
        "tri ar ddeg": "13",
        "un ar bymtheg": "16",
        "dau ar bymtheg": "17",
        "deunaw": "18",
        "dau ddeg un": "21",
        "un ar hugain": "21",
        "dwy ar hugain": "22",
        "deuddeg ar hugain": "32",
        "deg ar hugain": "30",
        "deugain": "40",
        "un a deugain": "41",
        "deugain ac un": "41",
        "hanner cant": "50",
        "hanner cant a dau": "52",
        "tri a thrigain": "63",
        "deg a deugain": "50",
        "trigain": "60",
        "un ar ddeg a thrigain": "71",
        "deg a thrigain": "70",
        "pedair ugain": "80",
        "deg a phedwar ugain": "90",
        "un ar ddeg a phedwar ugain": "91",
        "cant namyn un": "99",
        "cant": "cant",
        "cant sero": "cant sero",
        "dau gant sero": "dau gant sero",
        "cant ac un": "101",
        "cant ac ugain": "120",
        "cant a dau": "102",
        "cant a phymtheg": "115",
        "cant a hanner": "150",
        "cant a hanner cant ac un": "151",
        "cant a hanner cant a dau": "152",
        "cant a hanner cant a thri": "153",
        "cant un deg pump": "115",
        "cant a phedwar ar bymtheg ar hugain": "139",
        "dau gant": "200",
        "tri chant": "300",
        "pum cant": "500",
        "mil": "1000",
        "mil sero": "mil sero",
        "deng mil": "10000",
        "deng mil sero": "deng mil sero",
        "deng mil ac un": "10001",
        "deng": "deng",
        "Deng.": "Deng.",
        "deng biliwn": "deng biliwn",
        "mil deng": "mil deng",
        "deng mlynedd": "deng mlynedd",
        "deg mlynedd": "deg mlynedd",
        "deng mlynedd yn ôl": "deng mlynedd yn ôl",
        "mil ac un": "1001",
        "mil cant wyth deg": "1180",
        "mil cant a phedwar ugain": "1180",
        "can mil": "100000",
        "can": "can",
        # Historical ``mwnt`` is also a common noun (mound/motte), so the
        # parser preserves it without an established disambiguating context.
        "mwnt": "mwnt",
        "dwy fil": "2000",
        "miliwn": "1000000",
        "dwy filiwn": "2000000",
        "biliwn": "1000000000",
        "milfiliwn": "1000000000",
        "dau biliwn": "2000000000",
        "dau filiwn": "2000000000",
        "miliwn ac un": "1000001",
        "Mae gen i un ar hugain o bobl.": "Mae gen i 21 o bobl.",
        "dau, tri": "2, 3",
        "dau a tri": "2 a 3",
        # A and ac can link complete cardinal phrases in ordinary lists; the
        # linker is not part of the number once a full phrase has parsed.
        "un deg un a tri": "11 a 3",
        "dau ar bymtheg a tri": "17 a 3",
        "cant a dau a tri": "102 a 3",
        "mil a dau a tri": "1002 a 3",
        "dau pwynt pump": "dau pwynt pump",
        "dau a hanner": "dau a hanner",
        "dau ewro": "dau ewro",
        "minws dau": "minws dau",
        "un llyfr": "un llyfr",
        "dau biliwn tri biliwn": "dau biliwn tri biliwn",
        "mil biliwn": "mil biliwn",
        "dwy biliwn": "dwy biliwn",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # The output-system setting belongs to reverse rendering; forward parsing
    # accepts both source-attested systems under either configuration.
    assert normalize("un ar hugain") == "21"
    assert normalize("dau ddeg un") == "21"
    assert vigesimal_output("un ar hugain") == "21"
    assert vigesimal_output("dau ddeg un") == "21"
    assert normalize("minws. tri") == "minws. 3"
    assert normalize("tri. minws") == "3. minws"
    assert normalize("minws tri") == "minws tri"


def test_latin_forward_parser_uses_classical_cardinal_grammar() -> None:
    """Check Allen and Greenough's sourced Classical Latin cardinal forms."""
    from hyperion.text_norm.latin_number_normalizer import (
        LatinWordToDigitsNumberNormalizer,
    )

    normalize = LatinWordToDigitsNumberNormalizer()
    cases = {
        "quattuor": "4",
        "septem": "7",
        "decem tres": "13",
        "decem et tres": "13",
        "duodeviginti": "18",
        "octodecim": "18",
        "undeviginti": "19",
        "novendecim": "19",
        "viginti unus": "21",
        "viginti duo": "22",
        "unus et viginti": "21",
        "viginti octo": "28",
        "octo et viginti": "28",
        "centum": "100",
        "centum unus": "101",
        "centum et unus": "101",
        "ducenti": "200",
        "ducentae viginti tres": "223",
        "mille": "1000",
        "mille unus": "1001",
        "mille et unus": "1001",
        "duo milia": "2000",
        "tria milia": "3000",
        "duo millia": "2000",
        "duorum milium": "2000",
        "duobus milibus": "2000",
        "duo milia trecenti quadraginta quinque": "2345",
        # Allen and Greenough §133 independently lists these larger
        # thousand-scale cardinals, including the plural scale spelling.
        "quīnque mīlia": "5000",
        "decem mīlia": "10000",
        "centum mīlia": "100000",
        "centum milia": "100000",
        "Res quattuor adsunt.": "Res 4 adsunt.",
        "vīgintī ūnus": "21",
        "duodēvīgintī": "18",
        # Omniglot lists nihil for 0, but the ordinary lexical meaning
        # “nothing” makes a standalone zero reading ambiguous.
        "nihil": "nihil",
        "unus": "unus",
        "duo": "duo",
        "tres": "tres",
        "duo libri": "duo libri",
        "duorum": "duorum",
        "tribus": "tribus",
        "mille et": "mille et",
        "duo milia et": "duo milia et",
        "viginti nihil": "viginti nihil",
        "viginti unus duo": "viginti unus duo",
        "unus, duo": "unus, duo",
        "mille milia": "mille milia",
        "decem milia milia": "decem milia milia",
        "decem milia milibus": "decem milia milibus",
        "duobus milia": "duobus milia",
        "duorum milia": "duorum milia",
        "duae milia": "duae milia",
        "duos milia": "duos milia",
        "tres milia": "tres milia",
        "viginti primus": "viginti primus",
        "decem unus": "decem unus",
        "decem et unus": "decem et unus",
        "decem duo": "decem duo",
        "decem quattuor": "decem quattuor",
        "decem et septem": "decem et septem",
        "quattuor comma quinque": "quattuor comma quinque",
        "minus viginti unus": "minus viginti unus",
        "viginti denarii": "viginti denarii",
        "die viginti uno": "die viginti uno",
        "viginti unus dies": "viginti unus dies",
        "viginti percentum": "viginti percentum",
        "€ viginti": "€ viginti",
        "XX": "XX",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # The A&G table documents 100,000 directly. Composition is accepted up to
    # the configured bound, but this does not establish the full range
    # independently.
    assert (
        normalize("nongenti nonaginta novem milia nongenti nonaginta novem") == "999999"
    )
    assert normalize("mille milia") == "mille milia"
    assert (
        LatinWordToDigitsNumberNormalizer(ordinal=True, roman_numerals=False)(
            "quattuor"
        )
        == "4"
    )


def test_arabic_forward_parser_uses_sourced_msa_cardinal_grammar() -> None:
    """Check MSA cardinals, gender variants, scales, and expression boundaries."""
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicWordToDigitsNumberNormalizer,
    )

    normalize = ArabicWordToDigitsNumberNormalizer()
    cases = {
        "صفر": "0",
        "خمسة": "5",
        "خمس": "5",
        "أحد عشر": "11",
        "إحدى عشرة": "11",
        "اثنا عشر": "12",
        "اثنتي عشرة": "12",
        "ثلاثة عشر": "13",
        "ثلاث عشرة": "13",
        "أربعة عشر": "14",
        "أربع عشرة": "14",
        "تسعة عشر": "19",
        "تسع عشرة": "19",
        "عشرون": "20",
        "عشرين": "20",
        # The definite article marks an ordinal decade ("the twentieth").
        "العشرون": "العشرون",
        "اليوم العشرون": "اليوم العشرون",
        "والعشرون": "والعشرون",
        # Ryding and the MSA numerals table list gendered ordinal forms;
        # preserve an adjacent cardinal instead of consuming only its prefix.
        "مئة أولى": "مئة أولى",
        "ألف الثانية": "ألف الثانية",
        "مئة ثالث": "مئة ثالث",
        "مئة وثالث": "مئة وثالث",
        "مئة و ثالث": "مئة و ثالث",
        "مئة والحادية عشرة": "مئة والحادية عشرة",
        "واحد و عشرون": "21",
        "إحدى وثلاثون": "31",
        "ثلاثة وثلاثون": "33",
        # Ryding §15.1.6.3 requires wa- in compound tens and after hundreds
        # or scales when a lower cardinal follows.
        "واحد عشرون": "واحد عشرون",
        "مئة واحد": "مئة واحد",
        "ألف ثلاثة": "ألف ثلاثة",
        "مئة": "100",
        "مائة": "100",
        "مئتان": "200",
        "مائتين": "200",
        "ثلاثمئة": "300",
        "أربعمائة": "400",
        "مائة وواحد": "101",
        "مئتان واثنتان وعشرون": "222",
        # Ryding §15.1.6.3 and the MSA numeral table independently give
        # compound cardinal examples above 100 and across a thousand scale.
        "ستمائة وثلاثة وعشرون": "623",
        "ألفان وأحد عشر": "2011",
        "ألفان وَأَحَدَ عَشَرَ": "2011",
        "ألفان ومئتان واثنتان وعشرون": "2222",
        "أربعمائة وخمسة وسبعون ألفا": "475000",
        "ألف": "1000",
        "واحد ألف": "واحد ألف",
        "واحد مليون": "واحد مليون",
        "واحد مليار": "واحد مليار",
        "ألفان": "2000",
        "ثلاثة آلاف": "3000",
        "أربعة آلاف": "4000",
        "خمسة آلاف": "5000",
        "ستة آلاف": "6000",
        "سبعة آلاف": "7000",
        "ثمانية آلاف": "8000",
        "تسعة آلاف": "9000",
        "عشرة آلاف": "10000",
        "ألف وسبعمائة وتسعة وخمسون": "1759",
        "مليون": "1000000",
        "ثلاثة ملايين": "3000000",
        "أحد عشر ألفًا": "11000",
        "خمسة وعشرون ألف رجل": "25000 رجل",
        "ثلاثمائة وخمسة وعشرون ألف شخص": "325000 شخص",
        "مئة وثلاثة آلاف": "103000",
        "مئتان وخمسة آلاف": "205000",
        "مئة وثلاثة عشر ألفا": "113000",
        "مئة وثلاثة وعشرون ألفا": "123000",
        "مئتا ألف": "200000",
        # Modern Standard Arabic numeral table examples independently cover
        # feminine 112, teen coefficients at the thousand scale, and 200,250.
        "مئة واثنتا عشرة فتاة": "112 فتاة",
        "ثلاثة عشر ألف رجل": "13000 رجل",
        "مئتا ألف ومئتان وخمسون شخصا": "200250 شخصا",
        "مليار": "1000000000",
        "خمسة وعشرون ألفًا": "25000",
        "ثمانية آلاف وثمانية دنانير": "ثمانية آلاف وثمانية دنانير",
        "لدي واحد وعشرون كتابًا.": "لدي 21 كتابًا.",
        "وخمسة كتب": "و5 كتب",
        "خمسة و ستة": "5 و 6",
        "خمسة، ستة": "5، 6",
        "خمسة وستة": "5 و6",
        "عشرون ثلاثة": "عشرون ثلاثة",
        "مائة واحد": "مائة واحد",
        "واحد عشر": "واحد عشر",
        "اثنتان عشر": "اثنتان عشر",
        "ثلاث عشر": "ثلاث عشر",
        "ثلاثة عشرة": "ثلاثة عشرة",
        "ثلاث آلاف": "ثلاث آلاف",
        "أربع آلاف": "أربع آلاف",
        "خمس آلاف": "خمس آلاف",
        "ست آلاف": "ست آلاف",
        "سبع آلاف": "سبع آلاف",
        "ثمان آلاف": "ثمان آلاف",
        "تسع آلاف": "تسع آلاف",
        "عشر آلاف": "عشر آلاف",
        "مئة وثلاث آلاف": "مئة وثلاث آلاف",
        "مئتان وخمس آلاف": "مئتان وخمس آلاف",
        "مئة وثلاث عشر ألفا": "مئة وثلاث عشر ألفا",
        "مئة وثلاث وعشرون ألفا": "مئة وثلاث وعشرون ألفا",
        "واحد وواحد": "1 و1",
        "خمسة فاصلة واحد": "خمسة فاصلة واحد",
        "خمسة في المئة": "خمسة في المئة",
        "خمسة بالمئة": "خمسة بالمئة",
        "خمسة دولارات": "خمسة دولارات",
        "₽ خمسة": "₽ خمسة",
        "خمسة₽": "خمسة₽",
        "+ خمسة": "+ خمسة",
        "خمسة٪": "خمسة٪",
        "خمسة + ستة": "خمسة + ستة",
        "خمسة و ستة دولارات": "خمسة و ستة دولارات",
        "في سنة ألف وتسعمائة وتسعين": "في سنة ألف وتسعمائة وتسعين",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ثَلَاثَةٌ وَثَلَاثُونَ") == "33"
    assert ArabicWordToDigitsNumberNormalizer(dialect="ar-001")("عشرون") == "20"
    from hyperion.text_norm.arabic_text_normalizer import ArabicTextNormalizer

    text_normalize = ArabicTextNormalizer(remove_punctuation=False)
    for ordinal_phrase in (
        "مئة أولى",
        "ألف الثانية",
        "مئة وثالث",
        "مئة و ثالث",
        "مئة والحادية عشرة",
    ):
        assert text_normalize(ordinal_phrase) == ordinal_phrase
    assert text_normalize("عشرين") == "عشرون"
    with pytest.raises(NotImplementedError):
        ArabicWordToDigitsNumberNormalizer(dialect="egy")


def test_arabic_expands_explicitly_identified_msa_currencies() -> None:
    """Use the independently tested Arabic currency-unit forms."""
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "SAR 1": "واحد ريال",
        "SAR 2": "اثنان ريالان",
        "SAR 10": "عشرة ريالات",
        "SAR 100": "مائة ريال",
        "SAR 652.12": "ستمائة و اثنان و خمسون ريالاً و اثنتا عشرة هللة",
        "SAR 2,000": "ألفا ريال",
        "−SAR 3.03": "سالب ثلاثة ريالات و ثلاث هللات",
        "EGP 10": "عشرة جنيهات",
        "EGP 20,000.12": "عشرون ألف جنيه و اثنتا عشرة قرش",
        "KWD 1,000,000.099": "مليون دينار و تسع و تسعون فلس",
        "JOD 1": "واحد دينار",
        "JOD 2": "اثنان ديناران",
        "JOD 1.005": "واحد دينار و خمس فلس",
        "AED 1": "واحد درهم",
        "AED 2": "اثنان درهمان",
        "AED 10": "عشرة دراهم",
        "AED 3.03": "ثلاثة دراهم و ثلاث فلوس",
        "TND 1,000.42": "ألف دينار و أربعمائة و عشرون مليم",
        "TND 123.21": "مائة و ثلاثة و عشرون ديناراً و مئتان و عشر مليمات",
        "KMF 1": "واحد فرنك جزر القمر",
        "KMF 2": "اثنان فرنك جزر القمر",
        "KMF 10": "عشرة فرنك جزر القمر",
        "−KMF 3": "سالب ثلاثة فرنك جزر القمر",
        "MRU 1": "واحد أوقية موريتانية",
        "MRU 2": "اثنان أوقيتان موريتانيتان",
        "MRU 10": "عشرة أوقيات موريتانية",
        "−MRU 3": "سالب ثلاثة أوقيات موريتانية",
        "XAF 0": "صفر فرنك وسط أفريقي",
        "XAF 1": "واحد فرنك وسط أفريقي",
        "XAF 2": "اثنان فرنك وسط أفريقي",
        "XAF 10": "عشرة فرنك وسط أفريقي",
        "5 XAF": "خمسة فرنك وسط أفريقي",
        "−XAF 3": "سالب ثلاثة فرنك وسط أفريقي",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("SAR ٥٠.٥٠") == "خمسون ريالاً و خمسون هللة"
    assert normalize("+SAR 1") == "موجب واحد ريال"
    assert (
        normalize("SAR ١٬٢٣٤٫٥٠") == "ألف و مئتان و أربعة و ثلاثون ريالاً و خمسون هللة"
    )
    from hyperion.text_norm.arabic_text_normalizer import ArabicTextNormalizer

    assert ArabicTextNormalizer()("SAR 10.50") == "عشرة ريالات و خمسون هللة"
    assert ArabicTextNormalizer()("XAF 1") == "واحد فرنك وسط أفريقي"
    assert ArabicTextNormalizer()("XAF 1.50") == "xaf 1.50"
    assert ArabicTextNormalizer()("FCFA 3") == "fcfa 3"
    for source in (
        "SAR 1.234",
        "KWD 1.0001",
        "AED 1.005",
        "TND 1.0001",
        "KMF 1.0",
        "MRU 1.0",
        "XAF 1.0",
        "XAF 1.50",
        "FCFA 3",
        "SAR 01.00",
        "SAR 1,00.50",
    ):
        assert normalize(source) == source, source


def test_arabic_expands_explicit_eritrea_nakfa_amounts() -> None:
    """Render ERN using its CLDR Arabic name and cent subdivision."""
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "ERN 0": "صفر ناكفا أريتري",
        "ERN 1": "واحد ناكفا أريتري",
        "ERN 2": "اثنان ناكفا أريتري",
        "ERN 10": "عشرة ناكفا أريتري",
        "ERN 1.01": "واحد ناكفا أريتري و سنت واحد",
        "ERN ١٫٠١": "واحد ناكفا أريتري و سنت واحد",
        "ERN 1.02": "واحد ناكفا أريتري و سنتان",
        "ERN 1.03": "واحد ناكفا أريتري و ثلاثة سنتات",
        "ERN 0.50": "صفر ناكفا أريتري و خمسون سنتاً",
        "ERN ١٬٢٣٤٫٥٠": "ألف و مئتان و أربعة و ثلاثون ناكفا أريتري و خمسون سنتاً",
        "−ERN 1.05": "سالب واحد ناكفا أريتري و خمسة سنتات",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in ("ERN 1.234", "ERN 01.00", "+ERN 1"):
        if source == "+ERN 1":
            assert normalize(source) == "موجب واحد ناكفا أريتري"
        else:
            assert normalize(source) == source, source


def test_galician_forward_parser_handles_gender_variants_and_scales() -> None:
    """Check Galician cardinals against Xunta numeral tables and examples."""
    from hyperion.text_norm.galician_number_normalizer import (
        GalicianDigitsToWordsNumberNormalizer,
        GalicianWordToDigitsNumberNormalizer,
    )

    normalize = GalicianWordToDigitsNumberNormalizer()
    cases = {
        "cero": "0",
        "un": "un",
        "unha": "unha",
        "dous": "2",
        "dúas": "2",
        "dezaseis": "16",
        "dezanove": "19",
        "vinte": "20",
        "vinte e un": "21",
        "vinte e unha": "21",
        "vinte e dous": "22",
        "vinte e dúas": "22",
        "trinta e un": "31",
        "cen": "100",
        "cento unha": "101",
        "douscentos": "200",
        "douscentas": "200",
        "duascentas": "200",
        "duascentas unha": "201",
        "duascentas vinte e dúas": "222",
        "trescentas": "300",
        "catrocentas": "400",
        "cincocentas": "500",
        "quiñentas": "500",
        "seiscentas": "600",
        "setecentas": "700",
        "oitocentas": "800",
        "novecentas": "900",
        "trescentas cincuenta e unha": "351",
        "quiñentos": "500",
        "novecentos noventa e nove": "999",
        "mil": "1000",
        "un mil": "un mil",
        "unha mil": "unha mil",
        "dous mil": "2000",
        "dúas mil": "2000",
        "dez mil vinte e cinco": "10025",
        "cen mil": "100000",
        "un millón": "1000000",
        "unha millón": "unha millón",
        "dous millóns": "2000000",
        "dúas millóns": "dúas millóns",
        "millón": "millón",
        "mil millóns": "1000000000",
        "tres millóns cincocentas corenta e nove mil douscentas oitenta e sete": "3549287",
        "mil dous millóns": "1002000000",
        "vinte, vinte e un": "20, 21",
        "vinte vinte e un": "vinte vinte e un",
        "vinte e dous libros": "22 libros",
        "dezaseisavo": "dezaseisavo",
        "cinco coma dous": "cinco coma dous",
        "vinte por cento": "vinte por cento",
        "cinco euros": "cinco euros",
        "menos cinco": "menos cinco",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    # Consistency check at the declared limit; the sourced cases above remain
    # the primary linguistic validation.
    maximum = "999999999999"
    maximum_words = GalicianDigitsToWordsNumberNormalizer()(maximum)
    assert normalize(maximum_words) == maximum


def test_shona_forward_parser_uses_attested_first_forms_and_boundaries() -> None:
    """Check Shona forms against BantuNomics and independently listed variants."""
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaWordToDigitsNumberNormalizer,
    )

    normalize = ShonaWordToDigitsNumberNormalizer()
    cases = {
        "zai": "zai",
        "ziro": "0",
        "motsi": "1",
        "modza": "1",
        "potsi": "1",
        "poshi": "1",
        "piri": "2",
        "tatu": "3",
        "ina": "4",
        "china": "china",  # Also the weekday name for Thursday.
        "China": "China",  # Bantu Plaza lists both lexical uses.
        "shanu": "5",
        "tanhatu": "6",
        "nomwe": "7",
        "sere": "8",
        "pfumbamwe": "9",
        "gumi": "10",
        "gumi nerimwe": "11",
        "gumi nembiri": "12",
        "gumi nenhatu": "13",
        "gumi nematatu": "13",
        "gumi neina": "14",
        "gumi nemana": "14",
        "gumi neshanu": "15",
        "gumi nenhanhatu": "16",
        "gumi nematanhatu": "16",
        "gumi nenomwe": "17",
        "gumi nemanomwe": "17",
        "gumi nesere": "18",
        "gumi nepfumbamwe": "19",
        "makumi maviri": "20",
        "makumi maviri neimwe": "21",
        "makumi maviri nerimwe": "21",
        "makumi maviri nembiri": "22",
        "makumi matatu": "30",
        # Mofeko's independently listed 35 and 45 examples exercise the
        # fused ne-linker in productive tens composition.
        "makumi matatu neshanu": "35",
        "makumi mana": "40",
        "makumi mana neshanu": "45",
        "makumi mashanu": "50",
        "makumi mashanu neshanu": "55",
        "makumi matanhatu": "60",
        "makumi matanhatu neshanu": "65",
        "makumi manomwe": "70",
        "makumi manomwe neshanu": "75",
        "makumi masere": "80",
        "makumi masere neshanu": "85",
        "makumi mapfumbamwe": "90",
        "makumi mapfumbamwe neshanu": "95",
        "zana": "100",
        "mazana maviri": "200",
        # The Shona grammar documents the relative "have" construction for
        # adding tens to hundreds (V.2, p. 112).
        "mazana maviri ana makumi mana": "240",
        "mazana matatu ana makumi mana": "340",
        "mazana matatu": "300",
        "mazana mana": "400",
        "mazana mashanu": "500",
        "mazana matanhatu": "600",
        "mazana manomwe": "700",
        "mazana masere": "800",
        "mazana mapfumbamwe": "900",
        "zana neimwe": "101",
        # Enjoy Shona, Chapter 2, independently gives these composed hundreds.
        "zana nesere": "108",
        "zana negumi neshanu": "115",
        "zana nemakumi masere nesere": "188",
        "zana nemakumi maviri neimwe": "121",
        "chiuru": "1000",
        "chiuru chimwe": "1000",
        "churu": "1000",
        "zviuru zviviri": "2000",
        "zviuru zvishanu": "5000",
        "zviuru gumi": "10000",
        # ``gumi nerimwe`` can be the thousands coefficient (11,000) or the
        # additive remainder after ``zviuru gumi`` (10,001); preserve it
        # until a language source establishes a disambiguating construction.
        "zviuru gumi nerimwe": "zviuru gumi nerimwe",
        "zviuru zana": "100000",
        # Mofeko lists 100,000 as ``mazana ezviuru``. Shona Bible 1 Sam.
        # 11:8 and VOA Shona independently use the same construction with
        # explicit multipliers for 300,000 and 800,000.
        "mazana ezviuru": "100000",
        "mazana matatu ezviuru": "300000",
        "mazana masere ezviuru": "800000",
        # Shona Contemporary Bible, Nehemiah 7:9 and 7:17, independently
        # attests these ``na``-linked numeral constructions as 372 and 2,322.
        "mazana matatu namakumi manomwe navaviri": "372",
        "zviuru zviviri mazana matatu namakumi maviri navaviri": "2322",
        # Do not convert a valid hundreds prefix from an incomplete compound.
        "mazana matatu namakumi": "mazana matatu namakumi",
        # The additive ``ne`` can attach to the thousand coefficient or to
        # the lower remainder here; retain the expression without choosing.
        "zviuru zana nemotsi": "zviuru zana nemotsi",
        "zviuru zana maviri neimwe": "zviuru zana maviri neimwe",
        # ``ana`` is parsed only in the sourced hundreds + tens construction;
        # an unrelated/incomplete phrase must not become partial digits.
        "ana makumi mana": "ana makumi mana",
        "miriyoni imwe": "1000000",
        "zai iri": "zai iri",
        "motsi iyi": "motsi iyi",
        "motsi wechikwata": "motsi wechikwata",
        "potsi iyi": "potsi iyi",
        "potsi yangu": "potsi yangu",
        "potsi wechikwata": "potsi wechikwata",
        # The VaShona dictionary lists modza as a Zezuru synonym of motsi;
        # keep the same sourced demonstrative/possessive contexts protected.
        "modza iyi": "modza iyi",
        "modza wechikwata": "modza wechikwata",
        "Ndine makumi maviri emabhuku.": "Ndine 20 emabhuku.",
        "makumi maviri, makumi matatu": "20, 30",
        "makumi maviri makumi matatu": "makumi maviri makumi matatu",
        # Ordinal numerals have noun-class concords. Do not partially turn an
        # adjacent cardinal expression into digits when the ordinal is outside
        # this parser's supported scope.
        "makumi maviri wechipiri": "makumi maviri wechipiri",
        "makumi maviri rechípiri": "makumi maviri rechípiri",
        "makumi maviri chechitatu": "makumi maviri chechitatu",
        # Mofeko attests the alternate agreement forms only in these teen
        # phrases; do not extend them to unsupported remainder constructions.
        "makumi maviri nematatu": "makumi maviri nematatu",
        "makumi maviri madhora": "makumi maviri madhora",
        "makumi maviri Ndira": "makumi maviri Ndira",
        "makumi maviri neimwe Kukadzi": "makumi maviri neimwe Kukadzi",
        "makumi maviri Chukumi": "makumi maviri Chukumi",
        "makumi maviri Chikumi": "makumi maviri Chikumi",
        "makumi maviri October": "makumi maviri October",
        "minus makumi maviri": "minus makumi maviri",
        # Mofeko lists the bare loanword for one million; BantuNomics spells
        # the same value as ``miriyoni imwe`` and remains the reverse form.
        "miriyoni": "1000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source
    # FSI Shona Basic Course, Unit 8, contrasts class-agreeing numeral forms
    # such as ``simbí mbirí`` and ``zvigěrò zvivirí``. This parser handles
    # uninflected cardinals and must leave those forms intact.
    for agreement_phrase in (
        "simbí ímwé",
        "simbí mbirí",
        "chigěrò chímwé",
        "zvigěrò zvivirí",
        "zingwa rímwé",
        "mazingwa mavirí",
        "sípo nhatú",
    ):
        assert normalize(agreement_phrase) == agreement_phrase
    assert normalize("minus. tatu") == "minus. 3"
    assert normalize("tatu. minus") == "3. minus"
    assert normalize("minus tatu") == "minus tatu"


def test_swahili_forward_parser_uses_explicit_cardinal_composition() -> None:
    """Check Swahili cardinals against LangMedia and university materials."""
    from hyperion.text_norm.swahili_number_normalizer import (
        SwahiliWordToDigitsNumberNormalizer,
    )

    normalize = SwahiliWordToDigitsNumberNormalizer()
    cases = {
        "sifuri": "0",
        "moja": "1",
        "mbili": "2",
        "tatu": "3",
        "nne": "4",
        "tano": "5",
        "sita": "6",
        "saba": "7",
        "nane": "8",
        "tisa": "9",
        "kumi": "10",
        "kumi na moja": "11",
        "kumi na mbili": "12",
        "kumi na tatu": "13",
        "kumi na nne": "14",
        "kumi na tano": "15",
        "kumi na sita": "16",
        "kumi na saba": "17",
        "kumi na nane": "18",
        "kumi na tisa": "19",
        "ishirini": "20",
        "ishirini na tano": "25",
        "thelathini": "30",
        "arobaini": "40",
        "hamsini": "50",
        "sabini na tano": "75",
        "sitini": "60",
        "sabini": "70",
        "themanini": "80",
        "tisini": "90",
        "mia moja": "100",
        "mia moja na moja": "101",
        # FSI's Swahili course gives the no-na form ``mia moja hamsini`` for
        # 150; other cited teaching materials use na between these groups.
        "mia moja hamsini": "150",
        "mia moja na hamsini na tatu": "153",
        "mia moja na tisini na tisa": "199",
        "mia mbili": "200",
        "mia mbili na arobaini": "240",
        "mia tatu na thelathini na tatu": "333",
        "mia nne na arobaini na tano": "445",
        "mia tano": "500",
        "mia tano na sitini na saba": "567",
        "mia sita na tisini na sita": "696",
        "mia saba na sabini na saba": "777",
        "mia nane na kumi na moja": "811",
        "mia tisa na sitini na tisa": "969",
        "elfu moja": "1000",
        "elfu moja na moja": "1001",
        "elfu moja na mia tano": "1500",
        "elfu moja na mia tisa na tisini na tisa": "1999",
        "elfu mbili": "2000",
        "elfu mbili na tatu": "2003",
        "elfu tatu": "3000",
        "elfu kumi": "10000",
        # Almasi et al. document this spelling as both 10,004 and 14,000.
        "elfu kumi na nne": "elfu kumi na nne",
        # The same source gives coefficient-before-scale order as a way to
        # disambiguate, including ``kumi na nne elfu`` for 14,000.
        "kumi na nne elfu": "14000",
        "kumi na nne milioni": "14000000",
        "mia moja milioni": "100000000",
        # Billion-scale expressions exceed the forward parser's stated bound.
        "mia moja bilioni": "mia moja bilioni",
        "laki moja": "100000",
        "milioni moja": "1000000",
        "Nina miaka ishirini na tisa.": "Nina miaka 29.",
        "moja, mbili": "1, 2",
        "ishirini ishirini": "ishirini ishirini",
        # The comma can be a grouping mark in a sourced 91,580 example, but
        # it is also a list separator. Keep the scale phrase intact rather
        # than converting only the final hundreds group.
        "elfu tisini na moja, mia tano na themanini": (
            "elfu tisini na moja, mia tano na themanini"
        ),
        "elfu moja, mia tano": "elfu moja, mia tano",
        # Almasi et al., Chapter 18 answer key, §B (pp. 191–192), uses commas
        # to group larger cardinals. They can also be read as lists, so keep
        # each scale-bearing expression intact instead of partially consuming
        # its final group.
        "elfu thelathini na nne, mia nane, tisini na tisa": (
            "elfu thelathini na nne, mia nane, tisini na tisa"
        ),
        "laki tano, elfu hamsini na tano, mia tisa, sabini na nane": (
            "laki tano, elfu hamsini na tano, mia tisa, sabini na nane"
        ),
        "elfu nane, mia moja, thelathini na mbili": (
            "elfu nane, mia moja, thelathini na mbili"
        ),
        "mia sita, arobaini na mbili": "mia sita, arobaini na mbili",
        "milioni tisa, laki nne, elfu thelathini na saba, mia nne na hamsini": (
            "milioni tisa, laki nne, elfu thelathini na saba, mia nne na hamsini"
        ),
        "milioni saba, laki saba, elfu tisini na tano, mia saba, tisini na nne": (
            "milioni saba, laki saba, elfu tisini na tano, mia saba, tisini na nne"
        ),
        "nukta tano": "nukta tano",
        "shilingi mia mbili": "shilingi mia mbili",
        "mia mbili shilingi": "mia mbili shilingi",
        "saa kumi na moja": "saa kumi na moja",
        # Northwestern's Elementary Swahili lesson gives this full date
        # example, including ``mwezi wa`` and ``mwaka wa`` before number
        # phrases. Preserve all date components instead of converting only
        # the year after the two-word cue.
        "Nilizaliwa tarehe mbili, mwezi wa tisa, mwaka wa elfu moja mia tisa themanini na tano.": (
            "Nilizaliwa tarehe mbili, mwezi wa tisa, mwaka wa elfu moja mia tisa themanini na tano."
        ),
        "mwezi wa kumi na moja": "mwezi wa kumi na moja",
        "mwaka wa elfu mbili na ishirini na sita": "mwaka wa elfu mbili na ishirini na sita",
        "nambari ya simu ni tatu, mbili, moja": "nambari ya simu ni tatu, mbili, moja",
        "Twende moja kwa moja nyumbani.": "Twende moja kwa moja nyumbani.",
        "Nambari ya simu ni tatu, mbili, moja, lakini nina miaka mingi sana sasa tunazungumza kuhusu kazi ambapo umri wake ni ishirini.": (
            "Nambari ya simu ni tatu, mbili, moja, lakini nina miaka mingi sana sasa tunazungumza kuhusu kazi ambapo umri wake ni 20."
        ),
        "mwaka. mbili": "mwaka. 2",
        "mbili. mwaka": "2. mwaka",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_tajik_forward_parser_uses_sourced_cardinal_composition() -> None:
    """Check Tajik forward parsing against Perry's numeral tables and examples."""
    from hyperion.text_norm.tajik_number_normalizer import (
        TajikWordToDigitsNumberNormalizer,
    )

    normalize = TajikWordToDigitsNumberNormalizer()
    cases = {
        "сифр": "0",
        "ду": "2",
        "се": "3",
        "чор": "4",
        "панҷ": "5",
        "шаш": "6",
        "ҳафт": "7",
        "ҳашт": "8",
        "нӯҳ": "9",
        "даҳ": "10",
        "ёздаҳ": "11",
        "дувоздаҳ": "12",
        "сездаҳ": "13",
        "чордаҳ": "14",
        "понздаҳ": "15",
        "шонздаҳ": "16",
        "ҳабдаҳ": "17",
        "ҳашдаҳ": "18",
        "ҳаждаҳ": "18",
        "нуздаҳ": "19",
        "бист": "20",
        "бисту як": "21",
        "сию як": "31",
        "чил": "40",
        "чихил": "40",
        "навад": "90",
        "наваду нӯҳ": "99",
        "сад": "100",
        "саду як": "101",
        "дусаду сию ду": "232",
        "панҷсад": "500",
        "нӯҳсад": "900",
        "ҳазор": "1000",
        "ҳазору як": "1001",
        "як миллион-у ҳазор": "1001000",
        "як миллиард-у миллион": "1001000000",
        "як ҳазору нӯҳсаду панҷоҳу панҷ": "1955",
        "даҳ ҳазор": "10000",
        "сад ҳазор": "100000",
        "як миллион": "1000000",
        "як саду нуздаҳ ҳазору саду панҷ": "119105",
        "саду бисту се миллиону чорсаду панҷоҳу шаш ҳазору ҳафтсаду ҳаштоду нӯҳ": (
            "123456789"
        ),
        "як миллиард-у дусад-у се миллион-у чорсад-у панҷоҳ-у шаш "
        "ҳазор-у ҳафтсад-у ҳаштод-у нӯҳ": "1203456789",
        "нӯҳсаду наваду нӯҳ миллиарду нӯҳсаду наваду нӯҳ миллиону "
        "нӯҳсаду наваду нӯҳ ҳазору нӯҳсаду наваду нӯҳ": "999999999999",
        "як": "як",
        "як китоб": "як китоб",
        "ду, се": "2, 3",
        "бисту ду китоб": "22 китоб",
        "миллиону": "миллиону",
        "миллион ҳазор": "миллион ҳазор",
        "як миллиард миллион": "як миллиард миллион",
        "сею ним миллион": "сею ним миллион",
        "соати ҳафт": "соати ҳафт",
        "соати ҳафт ва панҷ минут": "соати ҳафт ва панҷ минут",
        "ду сомонӣ": "ду сомонӣ",
        "ду фоиз": "ду фоиз",
        "сомонӣ. ду": "сомонӣ. 2",  # Context does not cross a sentence boundary.
        "ду. сомонӣ": "2. сомонӣ",
        "сомонӣ, ду": "сомонӣ, ду",  # Currency context within the sentence.
        "ду, сомонӣ": "ду, сомонӣ",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_malagasy_forward_parser_uses_sourced_reverse_place_grammar() -> None:
    """Check Malagasy composition against Peace Corps and NACLO examples."""
    from hyperion.text_norm.malagasy_number_normalizer import (
        MalagasyWordToDigitsNumberNormalizer,
    )

    normalize = MalagasyWordToDigitsNumberNormalizer()
    cases = {
        "aotra": "0",
        "iray": "1",
        "roa": "2",
        "telo": "3",
        "efatra": "4",
        "dimy": "5",
        "enina": "6",
        "fito": "7",
        "valo": "8",
        "sivy": "9",
        "folo": "10",
        "iraika ambin'ny folo": "11",
        "fito ambin’ny folo": "17",
        "efapolo": "40",
        "sivifolo": "90",
        "iraika amby roapolo": "21",
        "fito amby fitopolo": "77",
        "iraika amby fitopolo": "71",
        "zato": "100",
        "iraika amby zato": "101",
        "iraika ambin'ny folo amby zato": "111",
        "iraika ambin'ny folo sy roanjato": "211",
        "sivy amby sivifolo amby zato": "199",
        "telonjato": "300",
        "sivinjato": "900",
        "arivo": "1000",
        "dimy arivo": "5000",
        "fito arivo": "7000",
        "iray alina": "10000",
        "roa alina": "20000",
        "enina alina": "60000",
        "iray hetsy": "100000",
        "efatra hetsy": "400000",
        "valo hetsy": "800000",
        "fito ambin'ny folo sy valonjato": "817",
        "valo amby enimpolo sy sivinjato sy dimy arivo sy alina": "15968",
        "telo amby fitopolo sy dimanjato sy sivy arivo sy sivy alina": "99573",
        "valo amby telopolo sy eninjato sy valo alina": "80638",
        "iray sy zato sy iray alina": "10101",
        "folo sy zato": "folo sy zato",
        "iray tapitrisa": "1000000",
        "roa tapitrisa": "roa tapitrisa",
        "iray tapitrisa sy iray": "iray tapitrisa sy iray",
        "folo hetsy": "folo hetsy",
        "fito sy zato": "fito sy zato",
        "dimy ariary": "dimy ariary",
        "telo isan-jato": "telo isan-jato",
        "roa ampahatelony": "roa ampahatelony",
        "faha fito": "faha fito",
        "amin'ny fito ora": "amin'ny fito ora",
        "roa, telo": "2, 3",
        "tapitrisa tapitrisa": "tapitrisa tapitrisa",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_malagasy_digits_to_words_expands_marked_ordinals() -> None:
    """Render numeric Malagasy ordinals using the sourced ``faha`` form."""
    from hyperion.text_norm.malagasy_number_normalizer import (
        MalagasyDigitsToWordsNumberNormalizer,
    )

    normalize = MalagasyDigitsToWordsNumberNormalizer()
    cases = {
        "faha-1": "voalohany",
        "Andininy faha-2": "Andininy faharoa",
        "faha-4": "fahefatra",
        "faha-11": "faha iraika ambin'ny folo",
        "faha-59": "faha sivy amby dimampolo",
        "Faha-५": "fahadimy",
        "faha-0": "faha-0",
        "faha-1000000000000": "faha-1000000000000",
        "faha-02": "faha-02",
        "faha-2x": "faha-2x",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_swedish_forward_parser_uses_sourced_compounds_and_scale_spelling() -> None:
    """Check Swedish cardinal forms against ISOF and grammar examples."""
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
        SwedishWordToDigitsNumberNormalizer,
    )

    normalize = SwedishWordToDigitsNumberNormalizer()
    cases = {
        "noll": "0",
        "ett": "ett",
        "en": "en",
        "ett hus": "ett hus",
        "en bil": "en bil",
        "två": "2",
        "elva": "11",
        "nitton": "19",
        "tjugo": "20",
        "tjugoen": "21",
        "tjugoett": "21",
        "trettioen": "31",
        "trettioett": "31",
        "trettitvå": "32",
        "fyra": "4",
        "hundra": "100",
        "etthundra": "100",
        "hundraett": "101",
        "hundraen": "101",
        "femhundra": "500",
        "fem hundra": "500",
        "fyrahundratjugotre": "423",
        "tusen": "1000",
        "ett tusen": "1000",
        "en tusen": "en tusen",
        "tusenett": "1001",
        "femtusentrettio": "5030",
        "två tusen tre": "2003",
        "en miljon": "1000000",
        "två miljoner": "2000000",
        "ett miljon": "ett miljon",
        "två miljon": "två miljon",
        "en miljard": "1000000000",
        "tjugosex miljarder femhundraåttiosju miljoner": "26587000000",
        "Jag har tjugoett äpplen.": "Jag har 21 äpplen.",
        "två, tre": "2, 3",
        "en, två": "1, 2",
        "två tre": "två tre",
        "två komma fem": "två komma fem",
        "två gånger tre": "två gånger tre",
        "två och ett halvt": "två och ett halvt",
        "halv tre": "halv tre",
        "två kronor": "två kronor",
        "minus fem": "minus fem",
        "två biljoner": "två biljoner",
        "ett första steg": "ett första steg",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # Parser-limit consistency check only; the source examples above establish
    # the independently validated linguistic range.
    maximum = SwedishDigitsToWordsNumberNormalizer.max_value
    maximum_words = SwedishDigitsToWordsNumberNormalizer()(str(maximum))
    assert normalize(maximum_words) == str(maximum)
    assert normalize("tusen miljarder") == "tusen miljarder"
    # An ambiguous standalone one form is numeric only when it composes with
    # another number in the same sentence. A sentence boundary breaks that
    # context, while a compound remains a single numeric expression.
    assert normalize("tjugo. en") == "20. en"
    assert normalize("en. tjugo") == "en. 20"
    assert normalize("ett. tjugo") == "ett. 20"
    assert normalize("tjugo en") == "21"
    assert normalize("tjugoett") == "21"


def test_swedish_digits_to_words_supports_explicit_eur_and_sek_amounts() -> None:
    """Check Swedish currency readings against grammar and TTS references."""
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
    )

    normalize = SwedishDigitsToWordsNumberNormalizer()
    cases = {
        "SEK 1,00": "en krona",
        "2,50 SEK": "två kronor och femtio öre",
        "SEK 0,01": "ett öre",
        "-3:05 SEK": "minus tre kronor och fem öre",
        "1.234 SEK": "ett tusen tvåhundratrettiofyra kronor",
        "€ 200,50": "tvåhundra euro och femtio cent",
        "EUR 0,01": "ett cent",
        "12 EUR": "tolv euro",
        "12 kr": "12 kr",
        "12 USD": "12 USD",
        "$12": "$12",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_japanese_digits_to_words_supports_yen_amounts() -> None:
    """Check Japanese yen composition against grammar and currency references."""
    from hyperion.text_norm.japanese_number_normalizer import (
        JapaneseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.japanese_text_normalizer import JapaneseTextNormalizer

    normalize = JapaneseDigitsToWordsNumberNormalizer()
    cases = {
        "0円": "零円",
        "1円": "一円",
        "100円": "百円",
        "100円です": "百円です",
        "1,200円": "千二百円",
        "28,000円": "二万八千円",
        "100,000,000円": "一億円",
        "JPY 1,000": "千円",
        "100 JPY": "百円",
        "-100円": "マイナス百円",
        "+100円": "プラス百円",
        "-JPY -100": "-JPY -100",
        "¥100": "¥100",
        "100.50円": "100.50円",
        "JPY 100.50": "JPY 100.50",
        "010円": "010円",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    text_normalize = JapaneseTextNormalizer()
    assert text_normalize("28,000円") == "二万八千円"
    assert text_normalize("100円です") == "百円です"
    assert text_normalize("JPY 1,000") == "千円"
    assert text_normalize("¥100") == "¥100"
    assert text_normalize("100.50円") == "100.50円"

    japanese_locale = JapaneseDigitsToWordsNumberNormalizer(dialect="ja-JP")
    assert japanese_locale("¥100") == "百円"
    assert japanese_locale("−¥1,200") == "マイナス千二百円"
    assert japanese_locale("¥100.50") == "¥100.50"

    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    localized_text_normalize = TextNormalizerFactory.create("jpn", dialect="ja-JP")
    assert localized_text_normalize("¥100") == "百円"
    assert TextNormalizerFactory.create("jpn")("¥100") == "¥100"


def test_hindi_digits_to_words_supports_explicit_inr_amounts() -> None:
    """Check Hindi INR forms against RBI and official Hindi amount examples."""
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer

    normalize = HindiDigitsToWordsNumberNormalizer()
    cases = {
        "₹0": "शून्य रुपये",
        "₹1": "एक रुपया",
        "₹2": "दो रुपये",
        "₹1.50": "एक रुपया पचास पैसे",
        "₹0.01": "शून्य रुपये एक पैसा",
        "INR 99.50": "निन्यानवे रुपये पचास पैसे",
        "1.5 INR": "एक रुपया पचास पैसे",
        "NPR 1": "एक नेपाली रुपया",
        "NPR 2": "दो नेपाली रुपये",
        "NPR 1.50": "एक नेपाली रुपया पचास पैसे",
        "NPR 0.50": "शून्य नेपाली रुपये पचास पैसे",
        "−NPR 2.25": "माइनस दो नेपाली रुपये पच्चीस पैसे",
        "₹1,23,456.78": "एक लाख तेईस हज़ार चार सौ छप्पन रुपये अठहत्तर पैसे",
        "₹१२.५०": "बारह रुपये पचास पैसे",
        "−₹2.25": "माइनस दो रुपये पच्चीस पैसे",
        "+₹1": "धनात्मक एक रुपया",
        "₹01": "₹01",
        "₹12.345": "₹12.345",
        "NPR 01": "NPR 01",
        "NPR 1.234": "NPR 1.234",
        "+NPR 1": "धनात्मक एक नेपाली रुपया",
        "$12.50": "$12.50",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    text_normalize = HindiTextNormalizer()
    assert text_normalize("₹1.50") == "एक रुपया पचास पैसे"
    assert text_normalize("NPR 1.50") == "एक नेपाली रुपया पचास पैसे"
    assert text_normalize("₹1,23,456.78") == cases["₹1,23,456.78"]
    assert text_normalize("₹12.345") == "₹12.345"


def test_persian_forward_parser_uses_sourced_conjunction_and_scale_rules() -> None:
    """Check Persian composition against Dastur and Persian Language Online."""
    from hyperion.text_norm.persian_number_normalizer import (
        PersianWordToDigitsNumberNormalizer,
    )

    normalize = PersianWordToDigitsNumberNormalizer()
    cases = {
        "صفر": "0",
        "چهارده": "14",
        "چارده": "14",
        "ده و دو": "12",
        "هژده": "18",
        "بیست و پنج": "25",
        "پنجاه و چهار": "54",
        "چل": "40",
        "پنجه": "50",
        "شست": "60",
        "صد": "100",
        "یک سد": "یک سد",
        "صد و هجده": "118",
        "دویست و دو": "202",
        "دو سد": "دو سد",
        "سیسد": "300",
        "چار سد": "چار سد",
        "پانسد": "500",
        "شش سد و بیست و هفت": "627",
        "هزار": "1000",
        "یک هزار": "1000",
        "ده هزار": "10000",
        "سد هزار": "100000",
        "بیست و سه هزار": "23000",
        "پنجاه هزار و پنجاه": "50050",
        "یک میلیون": "1000000",
        "هزار هزار": "1000000",
        "سد هزار هزار": "100000000",
        "سد": "سد",
        "سد کنار رودخانه": "سد کنار رودخانه",
        "یک سد کنار رودخانه": "یک سد کنار رودخانه",
        "دو سد بزرگ": "دو سد بزرگ",
        "چهار سد بزرگ": "چهار سد بزرگ",
        "چهار سد": "چهار سد",
        "سد هزار": "100000",
        "یک میلیارد": "1000000000",
        "یک تریلیون": "1000000000000",
        "دو تریلیون": "دو تریلیون",
        "شانزده میلیون و هفت سد و بیست و پنج هزار و نه سد و هفتاد و سه": "16725973",
        "یک": "یک",
        "یک کتاب": "یک کتاب",
        "یک، دو": "1، 2",
        "یک و دو": "1 و 2",
        "دو و یک": "2 و 1",
        "یک. دو": "یک. 2",
        "دو، یک کتاب": "2، یک کتاب",
        "دو و یک کتاب": "2 و یک کتاب",
        "دو، یک و سه": "2، 1 و 3",
        "دو و سه": "2 و 3",
        "یک میلیون و دو میلیارد": "1000000 و 2000000000",
        "یک دلار و ده سنت": "یک دلار و ده سنت",
        "سه ممیز پنج": "سه ممیز پنج",
        "منفی سه": "منفی سه",
        "بیست و یکم": "بیست و یکم",
        "بیست‌ویکم": "بیست‌ویکم",
        "بیست و یکمین": "بیست و یکمین",
        "صد و دهم": "صد و دهم",
        "دو هزارم": "دو هزارم",
        "بیست و یک": "21",
        "بیست. یکم": "20. یکم",
        "سال دو هزار و بیست و چهار": "سال دو هزار و بیست و چهار",
        "سه و نیم ساعت": "سه و نیم ساعت",
        "آذر. سه": "آذر. 3",  # Context guards reset at sentence punctuation.
        "سه. سال": "3. سال",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    from hyperion.text_norm.persian_number_normalizer import (
        PersianDigitsToWordsNumberNormalizer,
    )

    max_value = PersianDigitsToWordsNumberNormalizer.max_value
    assert normalize(PersianDigitsToWordsNumberNormalizer()(str(max_value))) == str(
        max_value
    )


@pytest.mark.parametrize(
    ("module_name", "kwargs"),
    [
        ("portuguese_number_normalizer", {"dialect": "pt-BR"}),
        ("vietnamese_number_normalizer", {"dialect": "south"}),
        ("javanese_number_normalizer", {"register": "krama"}),
        ("uzbek_number_normalizer", {"script": "cyrillic"}),
        ("serbian_number_normalizer", {"script": "latin"}),
        ("punjabi_number_normalizer", {"script": "shahmukhi"}),
        ("welsh_number_normalizer", {"system": "vigesimal"}),
    ],
)
def test_forward_normalizer_forwards_language_options(
    module_name: str, kwargs: dict[str, str]
) -> None:
    """Check that the forward converter uses the configured renderer variant.

    Args:
        module_name: Module containing the language's paired normalizers.
        kwargs: Constructor settings for a nondefault language variant.
    """
    module = importlib.import_module(f"hyperion.text_norm.{module_name}")
    forward_class = _get_forward_class(module)
    forward = forward_class(**kwargs)
    reverse = forward_class.digits_to_words_normalizer_class(**kwargs)
    for value in (1, 21, 12345):
        if (
            module_name
            in {
                "portuguese_number_normalizer",
                "catalan_number_normalizer",
                "welsh_number_normalizer",
                "javanese_number_normalizer",
                "punjabi_number_normalizer",
            }
            and value == 1
        ):
            # The one word is also an indefinite article and is kept.
            continue
        if (
            module_name == "javanese_number_normalizer"
            and kwargs.get("register") == "krama"
            and value == 21
        ):
            # The cited numeral table does not attest a Krama 21 form.
            continue
        if module_name == "uzbek_number_normalizer" and value == 1:
            # Bare bir/бир is preserved because it also functions as a
            # determiner; the grammar accepts it inside multiword numerals.
            continue
        words = reverse(str(value))
        assert forward(words) == str(value), (module_name, kwargs, value, words)


def test_punjabi_forward_parser_recognizes_sourced_forms_in_both_scripts() -> None:
    """Check independently documented Punjabi lexical forms and scales."""
    from hyperion.text_norm.punjabi_number_normalizer import (
        PunjabiWordToDigitsNumberNormalizer,
    )

    normalize = PunjabiWordToDigitsNumberNormalizer()
    cases = {
        "ਸਿਫਰ": "0",
        "ਦੋ": "2",
        "ਤਿੰਨ": "3",
        "ਤ੍ਰੈ": "3",
        "ਦਸ": "10",
        "ਦੱਸ": "ਦੱਸ",
        "ਦੱਸ ਕਿਤਾਬਾਂ": "ਦੱਸ ਕਿਤਾਬਾਂ",
        "ਦੱਸ ਸੌ": "1000",
        "ਦੱਸ ਲੱਖ": "1000000",
        "ਦਾਹ": "10",
        # The reference grammar allows explicit ``one hundred`` (for
        # emphasis) and requires it in forms such as ``one hundred fifty``.
        "ਇੱਕ ਸੌ": "100",
        "ਇੱਕ ਸੌ ਪੰਜਾਹ": "150",
        "ਉੱਨੀ": "19",
        "ਵੀਹ": "20",
        "ਇੱਕੀ": "21",
        "ਨੱਬੇ": "90",
        # PunjabiPedia cites the Punjabi University school-level dictionary
        # for ``ਨੜਿੰਨਵੇਂ`` as the cardinal spelling of 99.
        "ਨੜਿੰਨਵੇਂ": "99",
        "ਸੌ": "100",
        "ਸੌ ਇੱਕ": "101",
        "ਦੋ ਸੌ ਵੀਹ": "220",
        # The reference grammar describes ``36 hundred`` as a vague idiom
        # meaning roughly “far too many,” not an exact cardinal.
        "ਛੱਤੀ ਸੌ": "ਛੱਤੀ ਸੌ",
        "ਛੱਤੀ ਸੌ ਮੁੰਡੇ": "ਛੱਤੀ ਸੌ ਮੁੰਡੇ",
        "ਪੰਚਾਸੀ ਸੌ": "8500",
        "ਹਜ਼ਾਰ": "1000",
        "ਦੋ ਹਜ਼ਾਰ ਪੰਜ": "2005",
        "ਦੋ ਲੱਖ": "200000",
        "ਇੱਕ ਕਰੋੜ": "10000000",
        "دو": "2",
        "دو، اِک": "2، 1",
        "اِکّ سَو": "100",
        "اِکّ سَو پنجاہ": "150",
        "اکّ سَو پہلا": "اکّ سَو پہلا",
        "دو ہزار دوسرا": "دو ہزار دوسرا",
        "اک لکھ تیسرا": "اک لکھ تیسرا",
        "اک ہزار": "1000",
        "صفر": "0",
        "صِفر": "0",
        # The sourced zero uses ṣād; do not accept an unverified sīn spelling.
        "سِفَر": "سِفَر",
        "تِنّ": "3",
        "تِن": "3",
        "تین": "3",
        "چھ": "6",
        # The unmarked spelling is also the Punjabi noun for ``body``.
        "تن": "تن",
        "تن دا": "تن دا",
        "تن آدمی": "تن آدمی",
        "تن سو": "300",
        "ست": "ست",
        "ست آدمی": "ست آدمی",
        "ست سو": "700",
        "ست ہزار": "7000",
        "اَٹھ": "8",
        "اَٹھ سو": "800",
        "اٹھ": "اٹھ",
        "اُٹھ": "اُٹھ",
        "اٹھ جا": "اٹھ جا",
        "دس": "دس",
        "دس لکھ": "1000000",
        "ترَے": "3",
        "دَہ": "10",
        # Omniglot lists alternate Shahmukhi spellings in its 0–90 table;
        # these are targeted aliases, not character-level transliterations.
        "اِکی": "21",
        "تیی": "23",
        "چوویہ": "24",
        "پنجھی": "25",
        "چھبی": "26",
        "اُنتی": "29",
        "اِکتیی": "31",
        "بتی": "32",
        "چھتی": "36",
        "اٹھتی": "38",
        "سٹھ": "60",
        "ستر": "70",
        "اسی": "اسی",
        "اسی ہزار": "80000",
        "اسی، دو": "80، 2",
        "اَسی": "اَسی",
        "اِسی": "اِسی",
        "اُسی": "اُسی",
        "نوے": "90",
        "نبے": "90",
        "دو سَو ویہ": "220",
        "دو ہزار پنج": "2005",
        "دو لکھ": "200000",
        "دو کروڑ": "20000000",
        # Alternate standard cardinal spellings listed in the reference
        # grammar's table, distinct from the paired renderer's canonical
        # spellings.
        "ਇਕੱਤਰ": "71",
        "ਪੰਜੰਤਰ": "75",
        "ਪੰਝਤਰ": "75",
        "ਪੰਜਾਸੀ": "85",
        "ਇੱਕ ਸੌ ਪਹਿਲਾ": "ਇੱਕ ਸੌ ਪਹਿਲਾ",
        "ਦੋ ਹਜ਼ਾਰ ਦੂਜਾ": "ਦੋ ਹਜ਼ਾਰ ਦੂਜਾ",
        "ਇੱਕ ਲੱਖ ਤੀਜਾ": "ਇੱਕ ਲੱਖ ਤੀਜਾ",
        "ਮੇਰੇ ਕੋਲ ਦੋ ਕਿਤਾਬਾਂ ਹਨ": "ਮੇਰੇ ਕੋਲ 2 ਕਿਤਾਬਾਂ ਹਨ",
        "ਇੱਕ ਕਿਤਾਬ": "ਇੱਕ ਕਿਤਾਬ",
        "ਇੱਕ, ਦੋ": "1, 2",
        "ਦੋ, ਇੱਕ": "2, 1",
        "ਦੋ, ਇੱਕ ਕਿਤਾਬ": "2, ਇੱਕ ਕਿਤਾਬ",
        "ਇੱਕ ਅਤੇ ਦੋ": "1 ਅਤੇ 2",
        "ਦੋ ਅਤੇ ਇੱਕ": "2 ਅਤੇ 1",
        "ਦੋ ਅਤੇ ਇੱਕ ਕਿਤਾਬ": "2 ਅਤੇ ਇੱਕ ਕਿਤਾਬ",
        "ایک کتاب": "ایک کتاب",
        "دو، اک کتاب": "2، اک کتاب",
        "ਅੱਧਾ": "ਅੱਧਾ",
        "آدھا دو": "آدھا دو",
        "دو آدھا": "دو آدھا",
        "ਦੋ ਸੌ ਦੋ ਸੌ": "ਦੋ ਸੌ ਦੋ ਸੌ",
        "ਦੋ ਤਿੰਨ": "ਦੋ ਤਿੰਨ",
        "ਦੋ, ਤਿੰਨ": "2, 3",
        "ਦੋ ਅਤੇ ਤਿੰਨ": "2 ਅਤੇ 3",
        # Reference Grammar §5.11's alternative vigesimal system is outside
        # this cardinal parser; preserve each complete phrase, not just its
        # noncanonical count operands.
        "ਦੋ ਵੀਹਾਂ": "ਦੋ ਵੀਹਾਂ",
        "ਦੋ ਵੀਹਾਂ, ਤਿੰਨ": "ਦੋ ਵੀਹਾਂ, 3",
        # An unsupported vigesimal expression in another sentence must not
        # suppress an otherwise unambiguous cardinal.
        "ਦੋ ਵੀਹਾਂ। ਤਿੰਨ": "ਦੋ ਵੀਹਾਂ। 3",
        "ਤਿੰਨ। ਦੋ ਵੀਹਾਂ": "3। ਦੋ ਵੀਹਾਂ",
        "ਤਿੰਨ ਵੀਹਾਂ ਤੇ ਦਸ": "ਤਿੰਨ ਵੀਹਾਂ ਤੇ ਦਸ",
        "ਤਿੰਨ ਵੀਹਾਂ ਤੇ ਦਸ, ਪੰਜ": "ਤਿੰਨ ਵੀਹਾਂ ਤੇ ਦਸ, 5",
        "ਛੇ ਵੀਹਾਂ": "ਛੇ ਵੀਹਾਂ",
        "ਇਕ ਘਟ ਤਿੰਨ ਵੀਹਾਂ": "ਇਕ ਘਟ ਤਿੰਨ ਵੀਹਾਂ",
        "ਇਕ ਘਟ ਤਿੰਨ ਵੀਹਾਂ, ਦੋ": "ਇਕ ਘਟ ਤਿੰਨ ਵੀਹਾਂ, 2",
        "ਪੰਜ ਘਟ ਚਾਰ ਵੀਹਾਂ": "ਪੰਜ ਘਟ ਚਾਰ ਵੀਹਾਂ",
        "ਦੋ ਘਟ ਸੌ": "ਦੋ ਘਟ ਸੌ",
        "ਦੋ ਘਟ ਸੌ, ਪੰਜ": "ਦੋ ਘਟ ਸੌ, 5",
        "ਦੋ ਸੌ ਸੌ": "ਦੋ ਸੌ ਸੌ",
        "ਦੋ ਅਕਤੂਬਰ": "ਦੋ ਅਕਤੂਬਰ",
        "دو جولائی": "دو جولائی",
        "ਪੰਜ ਵਜੇ": "ਪੰਜ ਵਜੇ",
        "ਸੱਤ ਵੱਜੇ": "ਸੱਤ ਵੱਜੇ",
        "ਸਾਢੇ ਤਿੰਨ": "ਸਾਢੇ ਤਿੰਨ",
        "ਸਵਾ ਚਾਰ": "ਸਵਾ ਚਾਰ",
        "ਦੋ ਰੁਪਏ": "ਦੋ ਰੁਪਏ",
        "دو روپئے": "دو روپئے",
        "ਦੋ ਫ਼ੀਸਦੀ": "ਦੋ ਫ਼ੀਸਦੀ",
        "ਦੋ ਦਸ਼ਮਲਵ ਪੰਜ": "ਦੋ ਦਸ਼ਮਲਵ ਪੰਜ",
        "دو اکتوبر": "دو اکتوبر",
        "دو بجے": "دو بجے",
        "ਸੌ ਕਰੋੜ": "1000000000",
        "1.5 -2 2024-10-22": "1.5 -2 2024-10-22",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    from hyperion.text_norm.punjabi_number_normalizer import (
        PunjabiDigitsToWordsNumberNormalizer,
    )

    reverse = PunjabiDigitsToWordsNumberNormalizer()
    reverse_shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    assert reverse("صِفر") == "ਸਿਫਰ"
    assert reverse("چھ") == "ਛੇ"
    assert reverse("سِفَر") == "سِفَر"
    assert reverse("ست") == "ست"
    assert reverse("ست ہزار") == "ਸੱਤ ਹਜ਼ਾਰ"
    assert reverse_shahmukhi("ست ہزار") == "سَتّ ہزار"
    assert PunjabiWordToDigitsNumberNormalizer(script="shahmukhi")("دو لکھ") == "200000"
    assert reverse("ਦੱਸ ਸੌ") == "ਹਜ਼ਾਰ"
    assert reverse("ਦੱਸ") == "ਦੱਸ"
    assert reverse("ਮੈਨੂੰ ਦੱਸ") == "ਮੈਨੂੰ ਦੱਸ"


def test_punjabi_unmarked_shahmukhi_das_preserves_imperative_context() -> None:
    """Do not confuse the imperative ``tell`` with cardinal ``ten``."""
    from hyperion.text_norm.punjabi_number_normalizer import (
        PunjabiDigitsToWordsNumberNormalizer,
        PunjabiWordToDigitsNumberNormalizer,
    )

    forward = PunjabiWordToDigitsNumberNormalizer()
    reverse = PunjabiDigitsToWordsNumberNormalizer()
    for text in ("مینوں دس", "اوہنوں دس", "دس مینوں"):
        assert forward(text) == text
        assert reverse(text) == text

    # When the imperative's gemination is written, keep it distinct from the
    # unmarked cardinal spelling even in a longer phrase.
    assert forward("دَسّ کہانیاں") == "دَسّ کہانیاں"
    assert reverse("دَسّ کہانیاں") == "دَسّ کہانیاں"

    # The unmarked homograph remains usable as ten in an ordinary cardinal
    # phrase, and both directions use the same deterministic rule.
    assert forward("دس کتاباں") == "10 کتاباں"
    assert reverse("دس کتاباں") == "ਦਸ کتاباں"

    # Clear number-list separators disambiguate ``one`` from a determiner in
    # both directions, while noun-phrase uses remain unchanged.
    assert forward("ਇਕ, ਦੋ") == "1, 2"
    assert reverse("ਇਕ, ਦੋ") == "ਇੱਕ, ਦੋ"
    assert reverse("دو، اِک") == "ਦੋ، ਇੱਕ"

    assert forward("دس لکھ") == "1000000"
    assert reverse("دس لکھ") == "ਦਸ ਲੱਖ"
    assert forward("اسی") == "اسی"
    assert reverse("اسی") == "اسی"
    assert forward("اسی ہزار") == "80000"
    assert reverse("اسی ہزار") == "ਅੱਸੀ ਹਜ਼ਾਰ"
    assert PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")("اسی ہزار") == (
        "اسّی ہزار"
    )
    with pytest.raises(ValueError):
        PunjabiWordToDigitsNumberNormalizer(script="devanagari")


def test_sinhala_forward_parser_uses_cardinal_grammar_and_sourced_variants() -> None:
    """Check contemporary Sinhala cardinals and phrasebook-attested variants."""
    from hyperion.text_norm.sinhala_number_normalizer import (
        SinhalaWordToDigitsNumberNormalizer,
    )

    normalize = SinhalaWordToDigitsNumberNormalizer()
    examples = {
        # Contemporary canonical forms documented by sinhala-numwords.
        "බිංදුව": "0",
        # Omniglot's ``බින්‍දුව`` spelling (and the no-joiner ``බින්දුව``
        # variant) is independently identified alongside ``බිංදුව`` in a
        # Kelaniya University article on Sinhala spelling variation.
        "බින්දුව": "0",
        "බින්\u200dදුව": "0",
        "දෙක": "2",
        "පහ": "5",
        "නවය": "9",
        "නමය": "9",
        "දහය": "10",
        "එකොළහ": "11",
        "දහතුන": "13",
        "දහහතර": "14",
        "දාහතර": "14",
        "පහළොව": "15",
        "දාසය": "16",
        "දාහත": "17",
        "දහඅට": "18",
        "දහනවය": "19",
        "දහනමය": "19",
        "විස්ස": "20",
        "විසි එක": "21",
        "තිස් පහ": "35",
        "හතළිහ": "40",
        "හතලිහ": "40",
        "හැට එක": "61",
        "හැත්ත එක": "71",
        "අසූ එක": "81",
        "අනූ එක": "91",
        "සියය": "100",
        "එකසීය": "100",
        "එකසිය එක": "101",
        "දෙසිය": "200",
        "තුන්සීය": "300",
        "හරසීය": "400",
        "පන්සීය": "500",
        "හයසීය": "600",
        "හත්සීය": "700",
        "අටසීය": "800",
        "නමසීය": "900",
        "තුන්සිය පනහ": "350",
        "එක් දහස්": "1000",
        "එක් දහස් පන්සිය": "1500",
        "දහය ලක්ෂ": "1000000",
        "දස ලක්ෂය": "1000000",
        "එක් කෝටි": "10000000",
        # Additional forms and values independently listed in the Sinhala
        # phrasebook, including its distinct daah/million counting variants.
        "එක": "එක",
        "දහ තුන": "13",
        "දහ අට": "18",
        "දහ නමය": "19",
        "සීය": "100",
        "දෙසීය": "200",
        "තුන් සීය": "300",
        "තුන් සිය එක": "301",
        "හාර සීය": "400",
        "පන් සීය": "500",
        "හය සීය": "600",
        "හත් සීය": "700",
        "අට සීය": "800",
        "නම සීය": "900",
        "දාහ": "1000",
        "එක් දාස් එක": "1001",
        "දෙදාහ": "2000",
        "තුන්දාහ": "3000",
        "හරදාහ": "4000",
        "පන්දාහ": "5000",
        "හයදාහ": "6000",
        "හත්දාහ": "7000",
        "අටදාහ": "8000",
        "නමදාහ": "9000",
        "දහ දාහ": "10000",
        "දහදාහ": "10000",
        "එකොළොස් දාහ": "11000",
        "එකොළොස්දාහ": "11000",
        "දහ තුන් දාහ": "13000",
        "දහතුන්දාහ": "13000",
        "දොළොස් දාහ": "12000",
        "දාහතර දාහ": "14000",
        "පාළොස් දාහ": "15000",
        "දාසය දාහ": "16000",
        "දාහත් දාහ": "17000",
        "දහ අට දාහ": "18000",
        "දහ නම දාහ": "19000",
        "විසි එක් දාහ": "21000",
        "විසිදාහ": "20000",
        "තිස්දාහ": "30000",
        "හතලිස්දාහ": "40000",
        "ලක්ෂය": "100000",
        "ලක්\u200dෂය": "100000",
        "එක් ලක්ෂ එක": "100001",
        "දස ලක්ෂය": "1000000",
        "මිලියනය": "1000000",
        # Omniglot prints the lakh conjunct with a zero-width joiner in this
        # fused spelling; keep that source form as a targeted numeric alias.
        "දසලක්\u200dෂය": "1000000",
        "විසි ලක්ෂය": "2000000",
        "මිලියන දෙක": "2000000",
        "කෝටිය": "10000000",
        "මිලියන දහය": "10000000",
        "එක් කෝටි දස ලක්ෂය": "11000000",
        "දහනමදාහ": "19000",
        # The phrasebook attests separated ``දාසය දාහ`` (16,000), while
        # Omniglot's fused spelling is ``දසයදාහ``. Do not infer a third fused
        # spelling by combining those independently listed variants.
        "දාසයදාහ": "දාසයදාහ",
        "සිය කෝටිය": "1000000000",
        "බිලියනය": "1000000000",
        "මාගේ පොත දෙක": "මාගේ පොත 2",
        "දෙක, තුන": "2, 3",
        "දෙක සහ තුන": "2 සහ 3",
        "එක, දෙක": "1, 2",
        "දෙක, එක": "2, 1",
        "එක සහ දෙක": "1 සහ 2",
        "දෙක සහ එක": "2 සහ 1",
        "දෙක, එක පොත": "2, එක පොත",
        "එක පොත": "එක පොත",
        "රුපියල් දෙක": "රුපියල් දෙක",
        "ලක්\u200dෂය රුපියල්": "ලක්\u200dෂය රුපියල්",
        "ඍණ පහ": "ඍණ පහ",
        "තුන දශම පහ": "තුන දශම පහ",
        "තුන වෙනි": "තුන වෙනි",
        # The sinhala-numwords ordinal examples attach ``වෙනි`` to the final
        # number word. Keep the preceding scale groups intact rather than
        # converting only a cardinal prefix.
        "එක් දහස් එක්වෙනි": "එක් දහස් එක්වෙනි",
        "එක් ලක්ෂ එක්වෙනි": "එක් ලක්ෂ එක්වෙනි",
        "දෙක සියයට": "දෙක සියයට",
        "සියයට දෙක": "සියයට දෙක",
        "දෙක අඩක්": "දෙක අඩක්",
        "පස්වරු තුන": "පස්වරු තුන",
        "පෙරවරු දහය": "පෙරවරු දහය",
        "මාර්තු පහ": "මාර්තු පහ",
        "දෙක තුන": "දෙක තුන",
        "දහස් දහස්": "දහස් දහස්",
        "එක් දහස් කෝටි": "එක් දහස් කෝටි",
        # The source attests separated hundreds only for the listed
        # coefficients; ``දස`` is not a validated "ten hundred" form.
        "දස සිය": "දස සිය",
        "දස සීය": "දස සීය",
        "දස සිය දහස්": "දස සිය දහස්",
        "දස සිය ලක්ෂ": "දස සිය ලක්ෂ",
        "1.5 -2 2024-10-22": "1.5 -2 2024-10-22",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    decomposed = unicodedata.normalize("NFD", "පහළොව")
    assert normalize(decomposed) == "15"


def test_tamil_forward_parser_handles_modern_and_traditional_cardinals() -> None:
    """Check Tamil forms against grammar, tables, and independent lexical data."""
    from hyperion.text_norm.tamil_number_normalizer import (
        TamilWordToDigitsNumberNormalizer,
    )

    normalize = TamilWordToDigitsNumberNormalizer()
    examples = {
        # Independently listed standard forms from Omniglot and AI4Bharat.
        "பூஜ்ஜியம்": "0",
        "சுழியம்": "0",
        "இரண்டு": "2",
        "மூன்று": "3",
        "நான்கு": "4",
        "ஐந்து": "5",
        "ஆறு": "6",
        "ஏழு": "7",
        "எட்டு": "8",
        "ஒன்பது": "9",
        "பத்து": "10",
        "பதினொன்று": "11",
        "பன்னிரண்டு": "12",
        # Omniglot lists பதின்மூன்று; the paired renderer uses பதிமூன்று.
        "பதின்மூன்று": "13",
        "பதினான்கு": "14",
        "பதினைந்து": "15",
        "பதினாறு": "16",
        "பதினேழு": "17",
        "பதினெட்டு": "18",
        "பத்தொன்பது": "19",
        "இருபது": "20",
        "இருபத்து ஒன்று": "21",
        "இருபத்தி இரண்டு": "22",
        "இருபத்தி மூன்று": "23",
        "இருபத்தி நான்கு": "24",
        "இருபத்தி ஐந்து": "25",
        "இருபத்தி ஆறு": "26",
        "இருபத்தி ஏழு": "27",
        "இருபத்தி எட்டு": "28",
        "இருபத்தி ஒன்பது": "29",
        "முப்பது": "30",
        "முப்பத்தி ஒன்று": "31",
        "முப்பத்தி இரண்டு": "32",
        "முப்பத்தி மூன்று": "33",
        "முப்பத்தி நான்கு": "34",
        "முப்பத்தி ஐந்து": "35",
        "முப்பத்தி ஆறு": "36",
        "முப்பத்தி ஏழு": "37",
        "முப்பத்து எட்டு": "38",
        "முப்பத்தி ஒன்பது": "39",
        "நாற்பது": "40",
        "ஐம்பது": "50",
        "தொண்ணூறு": "90",
        "தொண்ணூற்று ஒன்பது": "99",
        "நூறு": "100",
        "தொள்ளாயிரம்\u200c": "900",
        "நூற்று ஒன்று": "101",
        "இருநூறு": "200",
        "தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது": "999",
        "ஆயிரம்": "1000",
        "ஆயிரத்து": "ஆயிரத்து",
        "ஆயிரத்துத்": "ஆயிரத்துத்",
        "இரண்டாயிரம்": "2000",
        "மூன்றாயிரம்": "3000",
        "மூவாயிரம்": "3000",
        "இரண்டாயிரத்து": "இரண்டாயிரத்து",
        "பத்தாயிரம்": "10000",
        "ஆயிரத்து ஒன்று": "1001",
        # Tamil grammar examples include fused two-thousand and the
        # sandhi linker in 1,984.
        "இரண்டாயிரத்து நான்கு": "2004",
        "ஆயிரத்துத் தொள்ளாயிரத்து எண்பத்து நான்கு": "1984",
        "இரண்டு ஆயிரத்து ஐநூறு": "2500",
        "ஒரு இலட்சம்": "100000",
        "நூறு முதல்": "நூறு முதல்",
        "இரண்டாயிரம் இரண்டாவது": "இரண்டாயிரம் இரண்டாவது",
        "ஒரு லட்சம் மூன்றாவது": "ஒரு லட்சம் மூன்றாவது",
        "ஒரு இலட்சத்து": "ஒரு இலட்சத்து",
        "இலட்சத்து": "இலட்சத்து",
        "ஒரு இலட்சத்து ஐந்து": "100005",
        "பத்து இலட்சம்": "1000000",
        "ஒரு கோடி": "10000000",
        "கோடியே": "கோடியே",
        "ஒரு கோடியே": "ஒரு கோடியே",
        "ஒரு கோடியே ஐம்பது இலட்சம்": "15000000",
        # Source-listed colloquial and compact alternatives.
        "ரெண்டு": "2",
        "மூணு": "3",
        "நாலு": "4",
        "அஞ்சு": "5",
        "ஒம்போது": "9",
        "இருபத்தொன்று": "21",
        "முப்பத்தொன்று": "31",
        "நாற்பத்தொன்று": "41",
        "நாப்பத்தி ஒண்ணு": "41",
        "அம்பது": "50",
        "நூத்தி ஒன்று": "101",
        "நூறாயிரம்": "100000",
        # Tamil Virtual Academy documents these traditional coefficient forms
        # before நூறாயிரம், including compact sandhi variants.
        "ஒரு நூறாயிரம்": "100000",
        "இரு நூறாயிரம்": "200000",
        "இரண்டு நூறாயிரம்": "200000",
        "முந்நூறாயிரம்": "300000",
        "மூன்று நூறாயிரம்": "300000",
        "நானூறாயிரம்": "400000",
        "நான்கு நூறாயிரம்": "400000",
        "ஐந்நூறாயிரம்": "500000",
        "ஐந்து நூறாயிரம்": "500000",
        "அறுநூறாயிரம்": "600000",
        "ஆறு நூறாயிரம்": "600000",
        "எண்ணூறாயிரம்": "800000",
        "எழுநூறாயிரம்": "700000",
        "எட்டு நூறாயிரம்": "800000",
        "ஒன்பது நூறாயிரம்": "900000",
        "ஒன்பதினூறாயிரம்": "900000",
        "ஏழ் நூறாயிரம்": "ஏழ் நூறாயிரம்",
        "ஏழு நூறாயிரம்": "ஏழு நூறாயிரம்",
        "பத்து நூறாயிரம்": "1000000",
        "மெய்யிரம்": "1000000",
        "எனக்கு இருபத்து ஒன்று புத்தகங்கள் உள்ளன": ("எனக்கு 21 புத்தகங்கள் உள்ளன"),
        "இரண்டு, மூன்று": "2, 3",
        "இரண்டு மற்றும் மூன்று": "2 மற்றும் 3",
        "ஒன்று": "ஒன்று",
        "ஒரு புத்தகம்": "ஒரு புத்தகம்",
        "இரண்டு மூன்று": "இரண்டு மூன்று",
        "ரூபாய் இரண்டு": "ரூபாய் இரண்டு",
        "இரண்டு ரூபாய்": "இரண்டு ரூபாய்",
        "இரண்டு புள்ளி ஐந்து": "இரண்டு புள்ளி ஐந்து",
        "மைனஸ் இரண்டு": "மைனஸ் இரண்டு",
        "இரண்டு சதவீதம்": "இரண்டு சதவீதம்",
        "மூன்று ஆம்": "மூன்று ஆம்",
        "இரண்டு அரை": "இரண்டு அரை",
        "மார்ச் ஐந்து": "மார்ச் ஐந்து",
        "மூன்று மணி": "மூன்று மணி",
        "ஆயிரம் ஆயிரம்": "ஆயிரம் ஆயிரம்",
        "நூறு கோடி": "1000000000",
        "1.5 -2 2024-01-02": "1.5 -2 2024-01-02",
        "֏இரண்டு": "֏இரண்டு",
        "இரண்டு∑": "இரண்டு∑",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert normalize("மைனஸ். மூன்று") == "மைனஸ். 3"
    assert normalize("மூன்று. மைனஸ்") == "3. மைனஸ்"


def test_italian_forward_parser_uses_compounds_and_scale_context() -> None:
    """Check Italian forms independently documented in num2words source/tests."""
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianWordToDigitsNumberNormalizer,
    )

    normalizer = ItalianWordToDigitsNumberNormalizer()
    cases = {
        "zero": "0",
        "ventuno": "21",
        "ventotto": "28",
        "centottanta": "180",
        "millecinque": "1005",
        "duemilacinque": "2005",
        "un milione": "1000000",
        "due milioni e cinque": "2000005",
        "due milioni e centomila": "2100000",
        "novecentonovantanove milioni e novecentonovantanovemilanovecentonovantanove": "999999999",
        "due milioni, cinque": "due milioni, cinque",
        "due milioni, cinque amici": "due milioni, cinque amici",
        "֏due": "֏due",
        "due∑": "due∑",
        "uno, due": "1, 2",
        "un libro e due penne": "un libro e 2 penne",
        "una volta": "una volta",
        "uno studente": "uno studente",
        "uno zio": "uno zio",
        "uno psicologo": "uno psicologo",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected

    # Treccani documents million-scale cardinals followed by ``e`` and a
    # lower cardinal residual, including ``due milioni e centomila``.
    upper_bound = "novecentonovantanove milioni e novantanove"
    assert normalizer.max_value == 999_999_999
    assert normalizer(upper_bound) == "999000099"
    unsupported_above_bound = "un miliardo"
    assert normalizer(unsupported_above_bound) == unsupported_above_bound


def test_italian_forward_parser_preserves_dates_times_fractions_and_ordinals() -> None:
    """Keep unsupported Italian numeric constructions from partial conversion."""
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianWordToDigitsNumberNormalizer,
    )

    normalize = ItalianWordToDigitsNumberNormalizer()
    unsupported = (
        "il due gennaio duemilaventicinque",
        "il due gennaio del duemilaventicinque",
        "il due luglio",
        "alle due",
        "alle due e dieci",
        "sono le due e dieci",
        "alle due e un quarto",
        "dalle due alle tre",
        "due ore e trenta minuti",
        "due e mezzo",
        "un milione e",
        "un milione e cane",
        "mille e sei",
        "mille e cinque",
        "cento primo",
        "centesimo primo",
    )
    for expression in unsupported:
        assert normalize(expression) == expression, expression

    for arithmetic in (
        "due più tre",
        "due meno tre",
        "due per tre",
        "sei diviso due",
        "due più tre uguale cinque",
        "due più tre è uguale a cinque",
        "due è uguale a cinque",
        "due per cento",
        "due + tre = cinque",
        "due×tre",
        "sei/due=tre",
        "−due",
        "֏due",
        "due∑",
        "due €",
        "€due",
        "due%",
    ):
        assert normalize(arithmetic) == arithmetic, arithmetic

    assert normalize("alle due porte") == "alle 2 porte"
    assert normalize("due libri e tre penne") == "2 libri e 3 penne"
    assert normalize("due per ogni persona") == "2 per ogni persona"


def test_portuguese_forward_parser_uses_explicit_locale_aware_grammar() -> None:
    """Check Portuguese composition and locale-specific scale values.

    Canonical forms and locale scale distinctions follow the established
    European and Brazilian ``num2words`` implementations.
    """
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseWordToDigitsNumberNormalizer,
    )

    european = PortugueseWordToDigitsNumberNormalizer()
    brazilian = PortugueseWordToDigitsNumberNormalizer(dialect="pt-BR")
    cases = {
        "zero": "0",
        "catorze": "14",
        "quatorze": "14",
        "dezasseis": "16",
        "dezesseis": "16",
        "dezanove": "19",
        "vinte e um": "21",
        "cento e vinte e um": "121",
        "cem": "100",
        "duzentas e trinta e quatro": "234",
        "mil e um": "1001",
        "dois mil trezentos e quarenta e cinco": "2345",
        "um milhão e cinco": "1000005",
        # Incomplete scale constructions must not convert only their suffix.
        "milhão e cinco": "milhão e cinco",
        "dois milhão e cinco": "dois milhão e cinco",
        "um bilião e cinco": "um bilião e cinco",
        "dois biliões e cinco": "dois biliões e cinco",
        "dois milhões trezentos mil e quatro": "2300004",
        "novecentos e noventa e nove milhões": "999000000",
        "mil milhões": "1000000000",
        "novecentos e noventa e nove mil milhões": "999000000000",
        (
            "novecentos e noventa e nove mil milhões "
            "novecentos e noventa e nove milhões "
            "novecentos e noventa e nove mil "
            "novecentos e noventa e nove"
        ): "999999999999",
    }
    for words, digits in cases.items():
        assert european(words) == digits, words

    assert brazilian("um bilhão") == "1000000000"
    assert brazilian("dois bilhões e três") == "2000000003"
    assert european("um bilhão") == "um bilhão"
    assert european("um bilião") == "um bilião"
    assert brazilian("mil milhões") == "1000000000"

    for words in (
        "um",
        "uma casa",
        "um mil",
        "um mil e um",
        "cento",
        "cento pessoas",
        "cem e um",
        "três biliões",
        "milhão",
        "dois milhão",
    ):
        assert european(words) == words
    for normalizer in (european, brazilian):
        for unsupported_symbol_expression in (
            "€ dois",
            "dois €",
            "$dois",
            "₽ dois",
            "dois%",
            "dois %",
            "− dois",
            "dois +",
            "dois٪",
        ):
            assert normalizer(unsupported_symbol_expression) == (
                unsupported_symbol_expression
            )
    assert brazilian("dois bilhão") == "dois bilhão"
    assert european("dois mil milhões três") == "2000000003"
    assert european("vinte e dois cães") == "22 cães"
    assert european("duas mil pessoas") == "2000 pessoas"
    assert european("duzentas mil casas") == "200000 casas"
    assert european("duzentos milhões de pessoas") == "200000000 de pessoas"
    assert european("duzentos mil milhões de pessoas") == "200000000000 de pessoas"
    assert european("janeiro de. dois") == "janeiro de. 2"
    # Speaking Brazilian independently gives spoken year phrases introduced
    # by ``no ano de``; Ciberdúvidas also attests ``ano de mil e oitocentos``
    # and the construction without ``de`` for ``ano dois mil``.
    for date_year in (
        "Estamos no ano de dois mil e vinte e seis.",
        "Eu me mudei para os Estados Unidos no ano de dois mil e treze.",
        "ano de mil e oitocentos",
        "ano dois mil",
    ):
        assert european(date_year) == date_year
    assert european("dois anos") == "2 anos"
    assert european("às. duas") == "às. 2"
    assert european("são. três") == "são. 3"
    for malformed_scale in (
        "duas milhões",
        "duzentas milhões",
        "duas bilhões",
        "duzentos bilhões",
    ):
        assert european(malformed_scale) == malformed_scale
    assert brazilian("duzentos bilhões de pessoas") == "200000000000 de pessoas"
    assert brazilian("duas bilhões") == "duas bilhões"
    assert european("dois livros e três gatos") == "2 livros e 3 gatos"
    assert european("dois e três") == "2 e 3"
    assert european("vinte e três") == "23"
    # Aulete's Portuguese ordinal table includes forms that can follow a
    # cardinal-looking prefix; leave the unsupported ordinal phrase whole.
    for ordinal_phrase in (
        "vinte primeiro",
        "cem primeiro",
        "mil décimo primeiro",
        "cem vigésimo",
        "duzentos centésimo",
    ):
        assert european(ordinal_phrase) == ordinal_phrase
    assert european("vinte. primeiro") == "20. primeiro"
    assert european("às três pessoas") == "às 3 pessoas"
    assert european("vinte, dois") == "20, 2"
    assert european("um milhão, cinco") == "1000000, 5"
    assert european("menos vinte") == "menos vinte"
    for unsupported in (
        "às três",
        "são três",
        "são três horas",
        "três horas e vinte",
        "às duas e dez",
        "às quatro menos vinte",
        "às vinte para as quatro",
        "três da tarde",
        "três de maio",
        "maio de dois mil e vinte e cinco",
        "dois e meio",
        "dois meios",
        "dois mil e",
        "um milhão e",
        "mil milhões e",
    ):
        assert european(unsupported) == unsupported, unsupported
    assert european("uma milhão") == "uma milhão"
    assert brazilian("uma bilhão") == "uma bilhão"
    assert brazilian("dois bilhões e") == "dois bilhões e"


def test_catalan_forward_parser_handles_compounds_gender_and_long_scales() -> None:
    """Check Catalan cardinal forms from IEC, CPNL, and government references."""
    from hyperion.text_norm.catalan_number_normalizer import (
        CatalanDigitsToWordsNumberNormalizer,
        CatalanWordToDigitsNumberNormalizer,
    )

    normalize = CatalanWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "onze": "11",
        "dinou": "19",
        "vint-i-un": "21",
        "vint-i-una": "21",
        "vint i tres": "23",
        "trenta-un": "31",
        "dos i tres": "2 i 3",
        "trenta i tres": "30 i 3",
        "quaranta-quatre": "44",
        "cent": "100",
        "cent un": "101",
        "cent vint-i-un": "121",
        "dos-cents": "200",
        "dues-centes trenta-dues": "232",
        "mil": "1000",
        "un mil": "un mil",  # Exactly 1,000 is bare mil.
        "una mil": "una mil",
        "dues mil": "2000",  # Feminine agreement with the counted noun.
        "vint-i-una mil persones": "21000 persones",
        "dues-centes mil": "200000",
        "cent mil": "100000",
        "trenta-cinc mil quatre-cents vint-i-dos": "35422",
        "un milió": "1000000",
        "dos milions tres-cents mil": "2300000",
        "mil milions": "1000000000",
        "un bilió": "1000000000000",
        "mil bilions": "1000000000000000",
        "un trilió": "1000000000000000000",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    reverse = CatalanDigitsToWordsNumberNormalizer()
    for value in range(1000):
        if value == 1:  # standalone ``un`` is ambiguous with the article
            continue
        assert normalize(reverse(str(value))) == str(value), value

    for text in (
        "un",
        "una casa",
        "trenta-i-tres",
        "un milió, cinc",
        "dos, tres",
        "cent zero",
        "dos trilions",
    ):
        expected = {
            "un milió, cinc": "1000000, 5",
            "dos, tres": "2, 3",
        }.get(text, text)
        assert normalize(text) == expected, text

    for unsupported in (
        "menys vint",
        "vint coma cinc",
        "vint euros",
        "vint per cent",
        "vint de maig",
        "vint hores",
        "vint-i-unè",
        "una milió",
        "dues milions",
        "vint-i-una milions",
        "dues-centes milions",
    ):
        assert normalize(unsupported) == unsupported

    assert normalize("Una casa i vint-i-una persones.") == "Una casa i 21 persones."


def test_albanian_forward_parser_uses_composition_and_preserves_articles() -> None:
    """Check Albanian cardinals sourced from Peace Corps and grammar references."""
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
        AlbanianWordToDigitsNumberNormalizer,
    )

    normalize = AlbanianWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "dy": "2",
        "tri": "3",
        "dhjetë": "10",
        "njëmbëdhjetë": "11",
        "pesëmbëdhjetë": "15",
        "nëntëmbëdhjetë": "19",
        "njëzet": "20",
        "njëzetë": "20",
        "njëzet e një": "21",
        "njëzet e tri": "23",
        "tridhjetë e pesë": "35",
        "dyzetë": "40",
        "njëqind": "100",
        "një qind": "100",
        "njëqind e një": "101",
        "një qind e tre": "103",
        "dyqind e tridhjetë e dy": "232",
        "një mijë": "1000",
        "një mijë e një": "1001",
        "njëqind e tre mijë": "103000",
        "dhjetë milion": "10000000",
        "dy milionë": "2000000",
        "dy miliard": "2000000000",
        "dy miliardë": "2000000000",
        "dy miliard e një milion e një mijë e një": "2001001001",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    # Round-trip every canonical form through the reverse renderer as a
    # supplementary grammar consistency check, except the ambiguous article.
    reverse = AlbanianDigitsToWordsNumberNormalizer()
    for value in range(1000):
        if value == 1:
            continue
        assert normalize(reverse(str(value))) == str(value), value

    assert normalize("një") == "një"
    assert normalize("Një libër dhe një kafe.") == "Një libër dhe një kafe."
    assert normalize("Kam dy libra dhe tre lapsa.") == "Kam 2 libra dhe 3 lapsa."
    for unsupported in (
        "minus njëzet",
        "njëzet presje pesë",
        "një presje pesë",
        "njëzet lekë",
        "njëzet përqind",
        "njëzet janar",
        "njëzet minuta",
        "njëzet e dy e tre",
        "njëzet%",
        "֏njëzet",
        "njëzet∑",
    ):
        assert normalize(unsupported) == unsupported


def test_dutch_forward_parser_uses_compounds_and_preserves_article() -> None:
    """Check sourced Dutch forms, scale spacing, and article ambiguity.

    The larger written examples follow E-ANS 7.4 and Onze Taal's
    ``getallen uitschrijven`` guide; upstream num2words tests provide additional
    independent vectors for the compact and scale forms.
    """
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchWordToDigitsNumberNormalizer,
    )

    normalizer = DutchWordToDigitsNumberNormalizer()
    cases = {
        "nul": "0",
        "een": "een",
        "twee": "2",
        "zeventien": "17",
        "dertig": "30",
        "een boek en twee appels": "een boek en 2 appels",
        "tweeëntachtig": "82",
        unicodedata.normalize("NFD", "tweeëntachtig"): "82",
        "eenentwintig": "21",
        "honderdacht": "108",
        "zeshonderdachtenzeventig": "678",
        "honderddertien": "113",
        "duizenddertien": "1013",
        "duizend een": "1001",
        "duizend en een": "1001",
        "duizend en drie": "1003",
        "tweeduizend en drie": "2003",
        "tweeduizend tweeëntwintig": "2022",
        "twee miljoen": "2000000",
        "een miljoen een": "1000001",
        "een miljoen duizend een": "1001001",
        "twee miljoen drie": "2000003",
        "zeventien miljoen drieënvijftigduizend negenhonderdtachtig": "17053980",
        # A lower remainder may follow a million, but a second million or an
        # unfinished adjacent numeral run must not be summed or partly read.
        "een miljoen twee miljoen": "een miljoen twee miljoen",
        "twee miljoen drie miljoen": "twee miljoen drie miljoen",
        "een miljoen drie vier": "een miljoen drie vier",
        "een miljoen drie duizend": "een miljoen drie duizend",
        "twee, drie": "2, 3",
        "twee drie": "twee drie",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected
    assert normalizer("duizend-en-een") == "duizend-en-een"


def test_indonesian_forward_parser_uses_place_value_grammar() -> None:
    """Check Indonesian cardinal rules against EYD V and grammar examples."""
    from hyperion.text_norm.indonesian_number_normalizer import (
        IndonesianWordToDigitsNumberNormalizer,
    )

    normalizer = IndonesianWordToDigitsNumberNormalizer()
    cases = {
        "nol": "0",
        "satu": "1",
        "dua": "2",
        "sebelas": "11",
        "tujuh belas": "17",
        "dua puluh satu": "21",
        "sembilan puluh sembilan": "99",
        "seratus": "100",
        "seratus satu": "101",
        "seratus lima belas": "115",
        "dua ratus empat puluh delapan": "248",
        "sembilan ratus sembilan puluh sembilan": "999",
        "seribu": "1000",
        "seribu satu": "1001",
        "dua ribu dua": "2002",
        "seribu seratus": "1100",
        "dua puluh satu ribu empat ratus lima puluh": "21450",
        "dua ratus delapan ribu empat puluh lima": "208045",
        "sembilan ratus sembilan puluh sembilan ribu sembilan ratus sembilan puluh sembilan": "999999",
        "sembilan puluh juta rupiah": "sembilan puluh juta rupiah",
        "sejuta": "1000000",
        "satu juta": "1000000",
        "sejuta dua ratus": "1000200",
        "sejuta dua juta": "sejuta dua juta",
        "dua juta tiga juta": "dua juta tiga juta",
        "satu miliar": "1000000000",
        "lima puluh lima miliar": "55000000000",
        "seratus miliar": "100000000000",
        "sembilan ratus sembilan puluh sembilan miliar sembilan ratus sembilan puluh sembilan juta sembilan ratus sembilan puluh sembilan ribu sembilan ratus sembilan puluh sembilan": "999999999999",
        "tujuh triliun": "tujuh triliun",
        "sembilan ratus sembilan puluh sembilan juta sembilan ratus sembilan puluh sembilan ribu sembilan ratus sembilan puluh sembilan": "999999999",
        "dua tiga": "dua tiga",
        "dua puluh dua": "22",
        "dua ribu, tiga": "2000, 3",
        "satu belas": "satu belas",
        "dua ratus nol": "dua ratus nol",
        "seribu nol": "seribu nol",
        "seribu juta": "seribu juta",
        "kosong": "kosong",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected

    for unsupported in (
        "dua koma lima",
        "dua per tiga",
        "tiga perempat",
        # EYD V §9 permits ordinal phrases in words; don't rewrite a
        # cardinal-looking prefix and leave the ordinal suffix behind.
        "seratus pertama",
        "dua belas pertama",
        "dua puluh kedua",
        "seribu kesepuluh",
        "minus dua",
        "negatif dua",
        "dua puluh persen",
        "dua rupiah lima puluh sen",
        "dua dolar lima puluh sen",
        "sembilan ratus ribu lima ratus rupiah lima puluh sen",
        "ke dua",
        "pukul dua",
        "jam dua",
        "dua jam tiga puluh menit",
        "tiga belas Oktober dua ribu dua puluh satu",
        # Balai Bahasa notes that speakers commonly say ``kosong`` in phone
        # numbers, but prescribes ``nol`` for the digit 0. Spoken digit
        # sequences are out of scope and must not be partially converted.
        "nomor ponsel kosong delapan satu dua enam lima sembilan kosong empat lima lima empat",
        "kosong delapan satu dua",
    ):
        assert normalizer(unsupported) == unsupported


def test_word_parsers_preserve_unsupported_number_contexts() -> None:
    """Keep decimals, fractions, signs, rates, and currency phrases intact."""
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.french_number_normalizer import (
        FrenchWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.german_number_normalizer import (
        GermanWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.polish_number_normalizer import (
        PolishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.russian_number_normalizer import (
        RussianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishWordToDigitsNumberNormalizer,
    )

    cases = (
        (
            SpanishWordToDigitsNumberNormalizer(),
            {
                "dos coma cinco": "dos coma cinco",
                "dos punto cinco": "dos punto cinco",
                "dos por ciento": "dos por ciento",
                "menos dos": "menos dos",
                "dos euros cincuenta céntimos": "dos euros cincuenta céntimos",
                "dos tercios": "dos tercios",
                "treinta y dos": "32",
            },
        ),
        (
            FrenchWordToDigitsNumberNormalizer(),
            {
                "deux virgule cinq": "deux virgule cinq",
                "deux pour cent": "deux pour cent",
                "moins deux": "moins deux",
                "deux euros cinquante centimes": "deux euros cinquante centimes",
                "deux tiers": "deux tiers",
                "le deux janvier deux mille vingt-quatre": "le deux janvier deux mille vingt-quatre",
                "à deux heures quinze": "à deux heures quinze",
                "deux heures quinze minutes": "deux heures quinze minutes",
                "cent unième": "cent unième",
                "deux centième": "deux centième",
                "quatre-vingt-dixième": "quatre-vingt-dixième",
                "trente-deux": "32",
            },
        ),
        (
            PortugueseWordToDigitsNumberNormalizer(),
            {
                "dois vírgula cinco": "dois vírgula cinco",
                "dois por cento": "dois por cento",
                "menos dois": "menos dois",
                "dois euros cinquenta cêntimos": "dois euros cinquenta cêntimos",
                "dois terços": "dois terços",
                "trinta e dois": "32",
            },
        ),
        (
            RussianWordToDigitsNumberNormalizer(),
            {
                "два целых пять": "два целых пять",
                "два процента": "два процента",
                "минус два": "минус два",
                "два рубля пятьдесят копеек": "два рубля пятьдесят копеек",
                "две трети": "две трети",
                "тридцать два": "32",
            },
        ),
        (
            GermanWordToDigitsNumberNormalizer(),
            {
                "zwei Komma fünf": "zwei Komma fünf",
                "zwei Prozent": "zwei Prozent",
                "minus zwei": "minus zwei",
                "zwei Euro fünfzig Cent": "zwei Euro fünfzig Cent",
                "zwei Drittel": "zwei Drittel",
                "zweiunddreißig": "32",
            },
        ),
        (
            DutchWordToDigitsNumberNormalizer(),
            {
                "twee komma vijf": "twee komma vijf",
                "twee procent": "twee procent",
                "min twee": "min twee",
                "twee euro vijftig cent": "twee euro vijftig cent",
                "twee derde": "twee derde",
                "tweeëndertig": "32",
            },
        ),
        (
            ItalianWordToDigitsNumberNormalizer(),
            {
                "due virgola cinque": "due virgola cinque",
                "due per cento": "due per cento",
                "meno due": "meno due",
                "due euro cinquanta centesimi": "due euro cinquanta centesimi",
                "due terzi": "due terzi",
                "trentadue": "32",
            },
        ),
        (
            PolishWordToDigitsNumberNormalizer(),
            {
                "dwa przecinek pięć": "dwa przecinek pięć",
                "dwa procent": "dwa procent",
                "minus dwa": "minus dwa",
                "dwa złote pięćdziesiąt groszy": "dwa złote pięćdziesiąt groszy",
                "dwie trzecie": "dwie trzecie",
                "trzydzieści dwa": "32",
            },
        ),
        (
            SwedishWordToDigitsNumberNormalizer(),
            {
                "två komma fem": "två komma fem",
                "två procent": "två procent",
                "minus två": "minus två",
                "två euro femtio cent": "två euro femtio cent",
                "två tredjedelar": "två tredjedelar",
                "trettiotvå": "32",
            },
        ),
    )
    for normalizer, examples in cases:
        for source, expected in examples.items():
            assert normalizer(source) == expected, source


def test_context_words_with_numeric_meanings_remain_valid_inside_cardinals() -> None:
    """Do not let unsupported-context guards mask number-word meanings."""
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseWordToDigitsNumberNormalizer,
    )

    cases = (
        (PortugueseWordToDigitsNumberNormalizer(), "cento e vinte", "120"),
        (SpanishWordToDigitsNumberNormalizer(), "ciento veinte", "120"),
        (ItalianWordToDigitsNumberNormalizer(), "centodue", "102"),
        (VietnameseWordToDigitsNumberNormalizer(), "một trăm năm mươi mốt", "151"),
    )
    for normalize, source, expected in cases:
        assert normalize(source) == expected, (type(normalize).__name__, source)


def test_russian_forward_parser_uses_independently_sourced_cardinals() -> None:
    """Check Russian examples from Russky.info, Cornell, and num2words.

    Russky.info lists cardinal forms and example sentences; num2words' Russian
    regression suite supplies the independently authored billion-scale value.
    Cornell lists тысяча as the cardinal form for 1,000.
    """
    from hyperion.text_norm.russian_number_normalizer import (
        RussianWordToDigitsNumberNormalizer,
    )

    normalize = RussianWordToDigitsNumberNormalizer()
    examples = {
        "ноль": "0",
        "нуль": "0",
        "тысяча": "1000",
        "тысяча двести": "1200",
        "миллион": "1000000",
        "миллиард": "1000000000",
        "один": "один",  # Single one forms have numeric/determiner ambiguity.
        "одна": "одна",  # Preserve the equally ambiguous feminine form.
        "одно": "одно",  # Preserve the equally ambiguous neuter form.
        "одно окно": "одно окно",  # Number/determiner readings are ambiguous.
        "двадцать одно окно": "21 окно",
        "одиннадцать": "11",
        "двадцать пять": "25",
        "сорок четыре": "44",
        "триста пятьдесят семь": "357",
        "восемьсот девяносто один": "891",
        "Школьники посадили двадцать яблонь и одиннадцать вишен.": (
            "Школьники посадили 20 яблонь и 11 вишен."
        ),
        "один миллиард двести тридцать четыре миллиона пятьсот "
        "шестьдесят семь тысяч восемьсот девяносто": "1234567890",
        "первый день": "первый день",
        # Russian compound ordinals inflect only their final component;
        # do not partially convert the cardinal-looking prefix.
        "двадцать пятого мая": "двадцать пятого мая",
        "двадцать четвертого мая": "двадцать четвертого мая",
        "двадцать четвёртого мая": "двадцать четвёртого мая",
        "тридцать первого января": "тридцать первого января",
        "двадцать третий век": "двадцать третий век",
        "двадцать три": "23",
        "сто двадцать пятое место": "сто двадцать пятое место",
        "сто двадцать четвёртое место": "сто двадцать четвёртое место",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_russian_scale_coefficients_follow_scale_gender() -> None:
    """Russian thousand is feminine; million and billion are masculine."""
    from hyperion.text_norm.russian_number_normalizer import (
        RussianWordToDigitsNumberNormalizer,
    )

    normalize = RussianWordToDigitsNumberNormalizer()
    valid = {
        "одна тысяча": "1000",
        "две тысячи": "2000",
        "двадцать одна тысяча": "21000",
        "двадцать две тысячи": "22000",
        "один миллион": "1000000",
        "два миллиона": "2000000",
        "двадцать один миллион": "21000000",
        "двадцать два миллиона": "22000000",
        "один миллиард": "1000000000",
        "два миллиарда": "2000000000",
    }
    for source, expected in valid.items():
        assert normalize(source) == expected, source

    invalid = (
        "один тысяча",
        "два тысячи",
        "двадцать один тысяча",
        "двадцать одна миллион",
        "одно миллион",
        "две миллиона",
        "два миллиардами",
        "тысячи",
        "миллионы",
        "миллиардов",
    )
    for source in invalid:
        assert normalize(source) == source, source


def test_vietnamese_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Vietnamese cardinal rules against the Vietnamese Compendium."""
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseWordToDigitsNumberNormalizer,
    )

    northern = VietnameseWordToDigitsNumberNormalizer()
    southern = VietnameseWordToDigitsNumberNormalizer(dialect="south")
    central = VietnameseWordToDigitsNumberNormalizer(dialect="vie-vnm-central-vietnam")
    cases = {
        "không": "0",
        "một": "1",
        "mười": "10",
        "mười lăm": "15",
        "năm mươi lăm": "55",
        "hai mươi mốt": "21",
        "bốn mươi tư": "44",
        "bốn mươi bốn": "44",
        "hai trăm linh bảy": "207",
        "hai trăm lẻ bảy": "207",
        "một ngàn ba trăm linh một": "1301",
        "một ngàn ba trăm lẻ một": "1301",
        "một ngàn không trăm năm mươi mốt": "1051",
        "một ngàn linh một": "1001",
        "một ngàn lẻ một": "1001",
        "một trăm nghìn": "100000",
        "một trăm ngàn": "100000",
        # MSU Basic Vietnamese documents vạn-based large numbers alongside
        # nghìn/ngàn. Normalize the whole construction instead of consuming
        # only the chunks around an unrecognized scale.
        "ba vạn bốn ngàn hai trăm": "34200",
        "ba triệu chín ngàn": "3009000",
        "một trăm người": "100 người",
        "bảy trăm hai mươi một ngàn ba trăm bốn mươi sáu": "721346",
        "tám trăm ba mươi hai ngàn sáu trăm bốn mươi lăm": "832645",
        "có hai mươi mốt người": "có 21 người",
        "có năm người": "có 5 người",
        "ba năm": "3 năm",
        "hai mươi năm": "20 năm",
        "năm năm rồi": "5 năm rồi",
        "hai, năm": "2, 5",
        "hai mươi mốt, ba mươi hai": "21, 32",
    }
    for source, expected in cases.items():
        assert northern(source) == expected
        assert southern(source) == expected
        assert central(source) == expected

    unsupported = (
        "hai ba",
        "một trăm năm",
        "hai trăm năm",
        "một trăm hai",
        "hai ngàn ngàn",
        "ba phẩy năm",
        "âm năm",
        "thứ ba",
        "một phần hai",
        "ba phần trăm",
        "năm nay",
        "năm",
        "năm hai nghìn không trăm hai mươi lăm",
        "năm 2025",
        "năm đô la",
    )
    for source in unsupported:
        assert northern(source) == source


def test_hindi_forward_parser_uses_irregular_table_and_indian_scales() -> None:
    """Check Hindi forms against University of Minnesota and DLI tables."""
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiWordToDigitsNumberNormalizer,
    )

    normalizer = HindiWordToDigitsNumberNormalizer()
    cases = {
        "शून्य": "0",
        "एक": "एक",
        "छः": "6",
        "छह": "6",
        "छै": "6",
        "पांच": "5",
        # University of Minnesota Grammar Notes 8.3 lists these spellings;
        # DLI independently lists the canonical alternatives for these values.
        "अड़तीस": "38",
        "ब्यालीस": "42",
        "तियालीस": "43",
        "चवालीस": "44",
        "अड़तालीस": "48",
        "सतावन": "57",
        "अठावन": "58",
        "सरसठ": "67",
        "उन्यासी": "79",
        "सतासी": "87",
        "पंचानवे": "95",
        "सतानवे": "97",
        "ग्यारह": "11",
        "इक्कीस": "21",
        "उनतीस": "29",
        "चौंतीस": "34",
        "इक्यावन": "51",
        "निन्यानवे": "99",
        "सौ": "100",
        "हज़ार": "1000",
        "हजार": "1000",
        "लाख": "100000",
        "करोड़": "10000000",
        "खरब": "100000000000",
        "एक सौ": "100",
        "एक हज़ार लोगों ने मदद की": "1000 लोगों ने मदद की",
        "तीन सौ पचास": "350",
        "पाँच सौ अठहत्तर": "578",
        "उन्नीस सौ अट्ठाईस": "1928",
        "ब्यालीस सौ बारह": "4212",
        "एक हज़ार": "1000",
        "एक लाख": "100000",
        "दस लाख": "1000000",
        "एक करोड़": "10000000",
        "एक अरब": "1000000000",
        "एक खरब": "100000000000",
        "दस खरब": "1000000000000",
        "नौ लाख छत्तीस हज़ार एक सौ सैंतालीस": "936147",
        "मेरे पास इक्कीस किताबें हैं": "मेरे पास 21 किताबें हैं",
        "एक आदमी घर आया": "एक आदमी घर आया",
        "एक, दो": "1, 2",
        "एक और दो": "1 और 2",
        "दो, एक": "2, 1",
        "दो और एक": "2 और 1",
        "दो, एक किताब": "2, एक किताब",
        "दो और एक किताब": "2 और एक किताब",
        "एक सौ पहला": "एक सौ पहला",
        "दो हजार दूसरा": "दो हजार दूसरा",
        "एक लाख तीसरा": "एक लाख तीसरा",
        "एक सौ पाँचवाँ": "एक सौ पाँचवाँ",
        "दो हजार पहले": "दो हजार पहले",
        "दो गाँव": "2 गाँव",
        "पाँच दिन और दो मिनट": "5 दिन और 2 मिनट",
        # McGregor's Hindi grammar and Teach Yourself Hindi introduce spoken
        # years with ``सन``/``सन्``; preserve the sourced full year examples.
        "आज पाँच जुलाई सन् उन्नीस सौ निन्यानवे है।": "आज पाँच जुलाई सन् उन्नीस सौ निन्यानवे है।",
        "सन् उन्नीस सौ इकसठ की सत्रह मई को": "सन् उन्नीस सौ इकसठ की सत्रह मई को",
        "वर्ष दो हजार पच्चीस": "वर्ष दो हजार पच्चीस",
        "संवत दो हजार चार": "संवत दो हजार चार",
        # Year labels are prefix contexts, so counted durations remain cardinals.
        "दो साल बाद": "2 साल बाद",
        "दो वर्ष बाद": "2 वर्ष बाद",
        "मई. तीन": "मई. 3",
        "तीन. मई": "3. मई",
        "दो जोड़. तीन": "2 जोड़. 3",
        "दो. जोड़ तीन": "2. जोड़ 3",
        "एक, दो": "1, 2",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected

    unsupported = (
        "एक दो",
        "दो सौ सौ",
        "एक सौ शून्य",
        "एक हज़ार शून्य",
        "एक लाख लाख",
        "सौ खरब",
        "तीन मई",
        "पाँच बजे",
        "एक दशमलव पाँच",
        "एक बटा दो",
        "एक और आधा",
        "साढ़े तीन",
        "साढ़े तीन किलो",
        "दो साढ़े तीन",
        "पचास प्रतिशत",
        "पाँच रुपये",
        "दस लाख और पाँच हजार रुपये",
        "दो लाख और पाँच हज़ार रुपये",
        "माइनस पाँच",
        "− पाँच",
        "पचास%",
        "₹ पाँच",
        "पाँच €",
        "पाँच+",
        "दो गुणा तीन",
        "दो गुना तीन",
        "दो भाग तीन",
        "दो बराबर दो",
        "दो गुणा तीन बराबर छह",
        "दो जोड़ दो बराबर चार",
        "दो जमा तीन बराबर पांच",
        "दो में से एक",
        "दोनों",
        "पाँचों",
        "एक2",
        "2एक",
    )
    for source in unsupported:
        assert normalizer(source) == source


def test_hindi_forward_parser_matches_dli_cardinal_table_zero_to_ninety_nine() -> None:
    """Validate Hindi lexical forms against the independently authored DLI table."""
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiWordToDigitsNumberNormalizer,
    )

    normalizer = HindiWordToDigitsNumberNormalizer()
    dli_cardinals = (
        "शून्य",
        "एक",
        "दो",
        "तीन",
        "चार",
        "पाँच",
        "छः",
        "सात",
        "आठ",
        "नौ",
        "दस",
        "ग्यारह",
        "बारह",
        "तेरह",
        "चौदह",
        "पंद्रह",
        "सोलह",
        "सत्रह",
        "अठारह",
        "उन्नीस",
        "बीस",
        "इक्कीस",
        "बाईस",
        "तेईस",
        "चौबीस",
        "पच्चीस",
        "छब्बीस",
        "सत्ताईस",
        "अट्ठाईस",
        "उनतीस",
        "तीस",
        "इकतीस",
        "बत्तीस",
        "तैंतीस",
        "चौंतीस",
        "पैंतीस",
        "छत्तीस",
        "सैंतीस",
        "अड़तीस",
        "उनतालीस",
        "चालीस",
        "इकतालीस",
        "ब्यालीस",
        "तैंतालीस",
        "चवालीस",
        "पैंतालीस",
        "छियालीस",
        "सैंतालीस",
        "अड़तालीस",
        "उनचास",
        "पचास",
        "इक्यावन",
        "बावन",
        "तिरपन",
        "चौवन",
        "पचपन",
        "छप्पन",
        "सत्तावन",
        "अठावन",
        "उनसठ",
        "साठ",
        "इकसठ",
        "बासठ",
        "तिरसठ",
        "चौंसठ",
        "पैंसठ",
        "छियासठ",
        "सरसठ",
        "अड़सठ",
        "उनहत्तर",
        "सत्तर",
        "इकहत्तर",
        "बहत्तर",
        "तिहत्तर",
        "चौहत्तर",
        "पचहत्तर",
        "छिहत्तर",
        "सतहत्तर",
        "अठहत्तर",
        "उन्यासी",
        "अस्सी",
        "इक्यासी",
        "बयासी",
        "तिरासी",
        "चौरासी",
        "पचासी",
        "छियासी",
        "सत्तासी",
        "अठासी",
        "नवासी",
        "नब्बे",
        "इक्यानवे",
        "बानवे",
        "तिरानवे",
        "चौरानवे",
        "पचानवे",
        "छियानवे",
        "सत्तानवे",
        "अठानवे",
        "निन्यानवे",
    )
    for value, words in enumerate(dli_cardinals):
        # ``एक`` is also an indefinite determiner, so its isolated form is
        # preserved; list and multiword numeral contexts are tested above.
        expected = words if value == 1 else str(value)
        assert normalizer(words) == expected, (value, words)

    # A lone multiplication word is also a common multiplier construction,
    # while a cardinal followed by ``भाग`` without another operand is safe.
    assert normalizer("दो गुना तेज") == "दो गुना तेज"
    assert normalizer("दो भाग") == "2 भाग"


def test_japanese_forward_parser_uses_four_digit_kanji_scales() -> None:
    """Check Japanese kanji numerals against Tae Kim's numeric-system guide."""
    from hyperion.text_norm.japanese_number_normalizer import (
        JapaneseWordToDigitsNumberNormalizer,
    )

    normalizer = JapaneseWordToDigitsNumberNormalizer()
    cases = {
        "零": "0",
        "〇": "0",
        "十": "10",
        "百": "100",
        "千": "1000",
        "三百": "300",
        "六百": "600",
        "八百": "800",
        "三千": "3000",
        "八千": "8000",
        "二百三十万九千四百三十一": "2309431",
        "五万三千": "53000",
        "一兆": "1000000000000",
        "一京": "10000000000000000",
        "二千三": "2003",
        "二千三百四十五": "2345",
        "一億二万": "100020000",
        "本が二十一冊あります": "本が21冊あります",
        "二人です": "2人です",
        "二十一歳です": "21歳です",
        "二、三": "2、3",
        "三百以上": "300以上",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected

    unsupported = (
        "一二三",
        "第二十一章",
        "二人目",
        "三回目",
        "二〇二四年",
        "二月",
        "二十一日",
        "三時",
        "四分の一",
        "二十点五",
        "三十パーセント",
        "二十円",
        "x二十三",
        "二十三x",
        "マイナス五",
        "百姓",
        "十字架",
        # These lexical compounds end in 一 but are not numeric expressions.
        "統一",
        "統一された表記",
        "唯一の方法",
        "均一な品質",
        "同一人物",
        "画一的な教育",
        "逐一報告する",
        "唯一無二の存在",
        "万が一",
        "万が一のとき",
        "一々説明する",
        "三々五々",
        "一石二鳥",
        "万",
        "億",
        "兆",
        "零万",
        "〇億",
        "一万万",
        "一万零",
        "一万〇",
        "一万二億",
        "百京",
        "一2",
        "2一",
    )
    for source in unsupported:
        assert normalizer(source) == source


def test_norwegian_forward_parser_recognizes_bokmal_and_nynorsk() -> None:
    """Check both Norwegian written standards and sourced counting variants."""
    from hyperion.text_norm.norwegian_number_normalizer import (
        NorwegianDigitsToWordsNumberNormalizer,
        NorwegianWordToDigitsNumberNormalizer,
    )

    bokmal = NorwegianWordToDigitsNumberNormalizer("nob")
    nynorsk = NorwegianWordToDigitsNumberNormalizer("nno")
    assert NorwegianDigitsToWordsNumberNormalizer("nob")("1 21") == "én tjueen"
    assert NorwegianDigitsToWordsNumberNormalizer("nno")("1 21") == "éin tjueein"
    for dialect, forward in (("nob", bokmal), ("nno", nynorsk)):
        reverse = NorwegianDigitsToWordsNumberNormalizer(dialect)
        for value in range(1000):
            assert forward(reverse(str(value))) == str(value), (dialect, value)

    cases = {
        "null": "0",
        "én": "1",
        "éin": "1",
        "to": "2",
        "elleve": "11",
        "tjue": "20",
        "tjueen": "21",
        "tjueein": "21",
        "trettisju": "37",
        "førtito": "42",
        "sju og seksti": "67",
        "én og tyve": "21",
        "ein og tjue": "21",
        "enogtyve": "21",
        "einogtjue": "21",
        "hundre": "100",
        "ett hundre": "100",
        "eitt hundre": "100",
        "hundre og én": "101",
        "to hundre og femti": "250",
        "tolv hundre": "1200",
        "tolv hundre og tolv": "1212",
        "ett tusen": "1000",
        "eitt tusen og éin": "1001",
        "tusen": "1000",
        "hundre tusen": "100000",
        "en million": "1000000",
        "ein million": "1000000",
        "to millioner": "2000000",
        "to millionar": "2000000",
        "en milliard": "1000000000",
        "ein milliard": "1000000000",
        "ni hundre og nittini milliarder ni hundre og nittini millioner ni hundre og nittini tusen ni hundre og nittini": "999999999999",
        "jeg har tjueein bøker": "jeg har 21 bøker",
        "én, to": "1, 2",
        "to seiere på rad": "2 seiere på rad",
        "tre før pause": "3 før pause",
        "ti før. to": "ti før. 2",
    }
    for source, expected in cases.items():
        assert bokmal(source) == expected
        assert nynorsk(source) == expected
    assert bokmal("minus. tre") == "minus. 3"
    assert nynorsk("minus. tre") == "minus. 3"
    assert bokmal("tre. minus") == "3. minus"
    assert nynorsk("tre. minus") == "3. minus"
    assert bokmal("minus tre") == "minus tre"
    assert nynorsk("Dei vann to sigrar på rad.") == "Dei vann 2 sigrar på rad."

    unsupported = (
        "en bok",
        "ein bok",
        "ett hus",
        "eitt hus",
        "én og to",
        "tusen takk",
        "tjueen juni",
        "klokka ti",
        "ti på to",
        "fem over to",
        "fem på halv to",
        "én komma fem",
        "minus fem",
        "-fem",
        "+fem",
        "én2",
        "2én",
        "tretti kroner",
        "første",
        "to hundre fem",
        "hundre hundre",
        "hundreogén",
        "to hundre hundre",
        "hundre og null",
        "to hundre og null",
        "to millioner millioner",
        "ett tusen milliarder",
    )
    for source in unsupported:
        assert bokmal(source) == source


def test_malay_forward_parser_uses_malay_cardinal_grammar() -> None:
    """Check Malay cardinal forms against Universiti Malaya and DBP examples."""
    from hyperion.text_norm.malay_number_normalizer import (
        MalayWordToDigitsNumberNormalizer,
    )

    normalizer = MalayWordToDigitsNumberNormalizer()
    cases = {
        "sifar": "0",
        "angka kosong": "angka 0",
        "nombor kosong": "nombor 0",
        "dail nombor kosong": "dail nombor 0",
        "kosong": "kosong",
        "bilik kosong": "bilik kosong",
        "satu": "1",
        "sebelas": "11",
        "lima belas": "15",
        "dua puluh": "20",
        "lima puluh": "50",
        "dua puluh satu": "21",
        "sembilan puluh sembilan": "99",
        "seratus": "100",
        "satu ratus": "100",
        "seratus satu": "101",
        "lima ratus": "500",
        "empat ribu sembilan ratus dua puluh lima": "4925",
        "satu ribu satu ratus": "1100",
        "dua ratus lima puluh ribu": "250000",
        "seribu sembilan ratus sembilan puluh lapan": "1998",
        "sejuta": "1000000",
        "satu juta": "1000000",
        "satu juta tiga ratus lapan puluh ribu empat": "1380004",
        "sembilan ratus sembilan puluh sembilan juta sembilan ratus sembilan puluh sembilan ribu sembilan ratus sembilan puluh sembilan": "999999999",
        "penduduk dua puluh satu orang": "penduduk 21 orang",
        "dua puluh satu, dua puluh dua": "21, 22",
        "dua puluh satu dua puluh dua": "dua puluh satu dua puluh dua",
        "dua ratus sifar": "dua ratus sifar",
        "seribu juta": "seribu juta",
        "dua juta tiga juta": "dua juta tiga juta",
        "sifar ribu": "sifar ribu",
        "satu juta tiga ratus juta": "satu juta tiga ratus juta",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected


def test_malay_forward_parser_preserves_unsupported_number_contexts() -> None:
    """Do not partially convert Malay decimals, signs, amounts, or dates."""
    from hyperion.text_norm.malay_number_normalizer import (
        MalayWordToDigitsNumberNormalizer,
    )

    normalize = MalayWordToDigitsNumberNormalizer()
    unsupported = (
        "dua perpuluhan lima",
        "dua titik lima",
        "negatif dua",
        "tolak dua",
        "dua peratus",
        "dua ringgit lima puluh sen",
        "RM dua puluh",
        "ke dua",
        "dua puluh pertama",
        "dua per tiga",
        "dua setengah",
        "pukul dua",
        "dua jam tiga puluh minit",
        "dua puluh lima Januari dua ribu dua puluh lima",
    )
    for text in unsupported:
        assert normalize(text) == text

    assert normalize("dua puluh tiga orang") == "23 orang"
    assert normalize("dua puluh satu, dua puluh dua") == "21, 22"


def test_malay_digits_to_words_supports_explicit_indonesian_rupiah() -> None:
    """Render explicit IDR markers with rupiah and sen subunits."""
    from hyperion.text_norm.malay_number_normalizer import (
        MalayDigitsToWordsNumberNormalizer,
    )

    normalize = MalayDigitsToWordsNumberNormalizer()
    cases = {
        "IDR 1": "satu rupiah",
        "5 IDR": "lima rupiah",
        "IDR 1,000": "seribu rupiah",
        "IDR 1.00": "satu rupiah",
        "IDR 1.50": "satu rupiah lima puluh sen",
        "IDR 0.01": "satu sen",
        "−IDR 0.50": "negatif lima puluh sen",
        "IDR 0,50": "IDR 0,50",
        "USD 5": "USD 5",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected


def test_afrikaans_forward_parser_preserves_unsupported_number_contexts() -> None:
    """Keep unsupported Afrikaans decimals, amounts, fractions, and times whole."""
    from hyperion.text_norm.afrikaans_number_normalizer import (
        AfrikaansWordToDigitsNumberNormalizer,
    )

    normalize = AfrikaansWordToDigitsNumberNormalizer()
    unsupported = (
        "twee komma vyf",
        "twee punt vyf",
        "minus twee",
        "negatief twee",
        "plus twee",
        "twee persent",
        "twee rand vyftig sent",
        "R twee rand",
        "twee derdes",
        "een halwe",
        "twee honderdste",
        "om twee uur",
        "twee uur dertig minute",
        "vyf Mei tweeduisend vyf en twintig",
        "vyf-en-twintigste Mei",
    )
    for text in unsupported:
        assert normalize(text) == text

    assert normalize("twee-en-twintig boeke") == "22 boeke"
    assert normalize("een-en-twintig, twee-en-twintig") == "21, 22"


def test_turkish_forward_parser_accepts_standard_separated_cardinals() -> None:
    """Check Turkish cardinal spelling and preserve fused lexical items."""
    from hyperion.text_norm.turkish_number_normalizer import (
        TurkishWordToDigitsNumberNormalizer,
    )

    normalizer = TurkishWordToDigitsNumberNormalizer()
    cases = {
        "sıfır": "0",
        "SIFIR": "0",
        "bir": "bir",
        "İKİ YÜZ": "200",
        "on bir": "11",
        "on dört gün": "14 gün",
        "yirmi beş": "25",
        "kırk dokuz": "49",
        "yüz": "yüz",
        # Turkish omits ``bir`` before yüz/bin, but requires it with million.
        "bir yüz": "bir yüz",
        "iki yüz": "200",
        "yüz kitap": "100 kitap",
        "yüz soru": "100 soru",
        "üç yüz altmış beş": "365",
        "bin iki yüz elli bir": "1251",
        "bir bin": "bir bin",
        "bir bin bir": "bir bin bir",
        "iki bin kırk beş": "2045",
        "bir milyon iki yüz bin üç": "1200003",
        "sekiz trilyon dört yüz on iki milyar": "8412000000000",
        "bir milyon bin": "1001000",
        "bir katrilyon": "1000000000000000",
        "bir kentilyon": "1000000000000000000",
        "bir trilyon bir": "1000000000001",
        "kırk dört": "44",
        "iki yüz kırk dört": "244",
        "yirmi bir": "21",
        # TDK lists the fused spelling as the name of a card game.
        "yirmibir": "yirmibir",
        "ikiyüzkırkdört": "ikiyüzkırkdört",
        "birkaç": "birkaç",
        "iki üç": "iki üç",
        "iki yüz sıfır": "iki yüz sıfır",
        "iki milyon üç milyar": "iki milyon üç milyar",
        "milyon": "milyon",
        "bir kitap ve iki defter": "bir kitap ve 2 defter",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected


def test_turkish_forward_parser_preserves_unsupported_number_contexts() -> None:
    """Do not partially consume Turkish numeric expressions outside cardinal scope."""
    from hyperion.text_norm.turkish_number_normalizer import (
        TurkishWordToDigitsNumberNormalizer,
    )

    normalizer = TurkishWordToDigitsNumberNormalizer()
    cases = {
        "eksi iki": "eksi iki",
        "negatif iki": "negatif iki",
        "iki virgül beş": "iki virgül beş",
        "iki tam virgül beş": "iki tam virgül beş",
        "üçte iki": "üçte iki",
        "dörtte üç": "dörtte üç",
        "iki onda üç": "iki onda üç",
        "yüzde iki": "yüzde iki",
        "iki yüzde": "iki yüzde",
        "iki lira elli kuruş": "iki lira elli kuruş",
        "iki Ocak": "iki Ocak",
        "saat iki": "saat iki",
        "iki saat otuz dakika": "iki saat otuz dakika",
        "iki bölü üç": "iki bölü üç",
        "yirmi birinci gün": "yirmi birinci gün",
        "iki yüzüncü yıl": "iki yüzüncü yıl",
        "yirmi birincide": "yirmi birincide",
        "yirmi birincisi": "yirmi birincisi",
        "yirmi birincinin": "yirmi birincinin",
        "yirmi birincilerde": "yirmi birincilerde",
        "otuz ikinciden": "otuz ikinciden",
        "iki yüzüncüde": "iki yüzüncüde",
        "yirmi bir yaşında": "21 yaşında",
        "iki elma ve üç armut": "2 elma ve 3 armut",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected


def test_chinese_forward_parser_handles_compact_cardinals_and_boundaries() -> None:
    """Check Mandarin forms against MIT OCW and ChinGram examples."""
    from hyperion.text_norm.chinese_number_normalizer import (
        ChineseWordToDigitsNumberNormalizer,
    )

    normalizer = ChineseWordToDigitsNumberNormalizer()
    cases = {
        "零": "0",
        "一": "1",
        "十": "10",
        "十一": "11",
        "十九": "19",
        "二十": "20",
        "二十一": "21",
        "一百零五": "105",
        "九百零二": "902",
        "两百一十九": "219",
        "两千零二十八": "2028",
        # ChinGram §Numerals documents standalone shortened forms such as
        # 两千五 for 2,500 when the final 百 unit is omitted.
        "两千五": "2500",
        "两千五。": "2500。",
        "两千零五": "2005",
        "一千二百零一": "1201",
        "一万一千零四十五": "11045",
        "四万五千九百零四": "45904",
        "一百万零九": "1000009",
        "一百万零三百": "1000300",
        "八百五十万零八百": "8500800",
        "一千一百五十万": "11500000",
        "一亿四千万": "140000000",
        "十三亿四千万": "1340000000",
        "一亿五千三百万零二百一十九": "153000219",
        "我有二十一本书": "我有21本书",
        "两本书": "2本书",
        "两百": "200",
        "两万": "20000",
        "两千五本书": "两千五本书",
        "两千五元": "两千五元",
        "三个人": "3个人",
        "三心二意": "三心二意",
        "丢三落四。": "丢三落四。",
        "第十二本书": "第十二本书",
        "二〇二四年": "二〇二四年",
        "三月": "三月",
        "三点五": "三点五",
        "百分之三": "百分之三",
        "负三": "负三",
        "x二十三": "x二十三",
        "二十三x": "二十三x",
        "人民币三元": "人民币三元",
        "一百二": "一百二",
        "一千零一百": "一千零一百",
        "一亿一万": "一亿一万",
        "一万零": "一万零",
        "一二三": "一二三",
        "二十多": "二十多",
        "零一": "零一",
        "我有二十一。": "我有二十一。",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected

    assert normalizer("一万零一") == "10001"
    assert normalizer("一亿零一") == "100000001"
    assert normalizer("一亿零一千") == "100001000"
    for mixed in ("一12", "12一", "十二12", "12十二"):
        assert normalizer(mixed) == mixed
    assert normalizer("二十一。") == "21。"
    assert normalizer("一万亿") == "一万亿"
    assert normalizer("1000000000000") == "1000000000000"


def test_afrikaans_forward_parser_accepts_spaced_or_hyphenated_conjunctions() -> None:
    """Check both VivA-attested spellings for unit-en-tens cardinals."""
    from hyperion.text_norm.afrikaans_number_normalizer import (
        AfrikaansWordToDigitsNumberNormalizer,
    )

    normalizer = AfrikaansWordToDigitsNumberNormalizer()
    cases = {
        "nul": "0",
        "een": "1",
        "twaalf": "12",
        "dertien": "13",
        "twintig": "20",
        "tagtig": "80",
        "een-en-twintig": "21",
        "een en twintig": "21",
        "twee-en-dertig": "32",
        "twee en dertig": "32",
        "drie honderd vyf-en-sestig": "365",
        "duisend vyf-en-twintig": "1025",
        "twee duisend vyf-en-twintig": "2025",
        "een miljoen": "1000000",
        "'n miljoen": "1000000",
        "een miljard": "1000000000",
        "twee miljard een miljoen": "2001000000",
        "vyf en twintig": "25",
        "vyf-en twintig": "vyf-en twintig",
        "vyf en-twintig": "vyf en-twintig",
        "vyf-en-twintig": "25",
        "ag-en-tagtig": "88",
        "ag honderd": "800",
        "ag": "ag",
        "ag asseblief": "ag asseblief",
        "een appel": "1 appel",
        "nul duisend": "nul duisend",
        "'n appel": "'n appel",
        "twee miljoen drie miljoen": "twee miljoen drie miljoen",
        "een miljoen twee miljard": "een miljoen twee miljard",
        "een-en-twintig, drie-en-veertig": "21, 43",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected


def test_marathi_forward_parser_uses_explicit_sourced_grammar() -> None:
    """Check Marathi lexical forms, scale composition, and ambiguous one."""
    from hyperion.text_norm.marathi_number_normalizer import (
        MarathiWordToDigitsNumberNormalizer,
    )

    normalize = MarathiWordToDigitsNumberNormalizer()
    # Lexical forms are attested in the Learn Marathi 1–100 chart; the
    # composition examples are independently listed in its contextual section
    # and the BMM Marathi Shala number chart.
    cases = {
        "शून्य": "0",
        "पाच": "5",
        "अकरा": "11",
        "एकोणीस": "19",
        "एकवीस": "21",
        "तेत्तीस": "33",
        "सत्तातीस": "37",
        "एकचाळीस": "41",
        "पंच्याहत्तर": "75",
        "सत्तासष्ट": "67",
        "नव्याण्णव": "99",
        "शंभर": "100",
        "तीनशे साठ": "360",
        "एक हजार": "1000",
        "दोन हजार चौदा": "2014",
        "दहा हजार": "10000",
        "एक लाख": "100000",
        "दहा लाख": "1000000",
        "एक कोटी": "10000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # Omniglot lists irregular ordinals and -वा forms through 20; preserve a
    # preceding cardinal instead of rewriting only the prefix of an ordinal.
    for ordinal in (
        "एकशे पहिला",
        "दोन लाख पाचवा",
        "दोन हजार सहावा",
        "दोन लाख एकोणीसावा",
        "एकशे विसावा",
        "दोन लाख पाचव्या",
    ):
        assert normalize(ordinal) == ordinal, ordinal

    assert normalize("एक पुस्तक आणि दोन दिवस") == "एक पुस्तक आणि 2 दिवस"
    assert normalize("दोन सेवा") == "2 सेवा"
    # The sourced conjunction grammar describes आणि/किंवा as coordinating
    # equal elements; a clear numeric list disambiguates एक from its article use.
    assert normalize("एक, दोन") == "1, 2"
    assert normalize("दोन, एक") == "2, 1"
    assert normalize("एक आणि दोन") == "1 आणि 2"
    assert normalize("दोन आणि एक") == "2 आणि 1"
    assert normalize("एक किंवा दोन") == "1 किंवा 2"
    assert normalize("एक. दोन") == "एक. 2"
    assert normalize("दोन, एक पुस्तक") == "2, एक पुस्तक"
    assert normalize("दोन आणि एक पुस्तक") == "2 आणि एक पुस्तक"
    assert normalize("आज पंधरा मे आहे") == "आज पंधरा मे आहे"
    assert normalize("आज पंधरा तारीख आहे") == "आज पंधरा तारीख आहे"
    assert normalize("वीस तारखेला शनिवार होता") == "वीस तारखेला शनिवार होता"
    assert normalize("सन दोन हजार चौदा") == "सन दोन हजार चौदा"
    assert normalize("दोन हजार चौदा सन") == "दोन हजार चौदा सन"
    assert normalize("दोन वर्ष") == "2 वर्ष"
    assert normalize("दोन तीन") == "दोन तीन"
    assert normalize("एक लाख, दोन हजार") == "100000, 2000"
    assert normalize("दोन कोटी") == "दोन कोटी"
    assert normalize("दोनशे तीनशे") == "दोनशे तीनशे"
    assert normalize("एक दशांश पाच") == "एक दशांश पाच"
    assert normalize("दशांश. एक हजार") == "दशांश. 1000"
    assert normalize("टक्के. एक हजार") == "टक्के. 1000"
    assert normalize("शून्य हजार") == "शून्य हजार"
    assert normalize("शून्य लाख") == "शून्य लाख"


def test_khmer_forward_parser_uses_explicit_compact_cardinal_grammar() -> None:
    """Check Khmer decimal cardinals and preserve nonnumeric Khmer text."""
    from hyperion.text_norm.khmer_number_normalizer import (
        KhmerWordToDigitsNumberNormalizer,
    )

    normalize = KhmerWordToDigitsNumberNormalizer()
    cases = {
        "សូន្យ": "0",
        "ប្រាំមួយ": "6",
        "ដប់មួយ": "11",
        "ដប់ប្រាំមួយ": "16",
        "ម្ភៃមួយ": "21",
        "ម្ភៃ\u200bមួយ": "21",  # Source table inserts Khmer's zero-width separator.
        "សាមសិប": "30",
        "កៅសិប": "90",
        "មួយរយ": "100",
        "ពីររយសាមសិបបួន": "234",
        "មួយពាន់": "1000",
        "មួយម៉ឺន": "10000",
        "មួយសែន": "100000",
        "មួយលាន": "1000000",
        "មួយកោដិ": "មួយកោដិ",  # Can mean ten million or one billion regionally.
        "មួយដណ្ដប់": "11",
        "ប៉ែតមួយ": "81",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ខ្ញុំមាន មួយ និង ពីរ") == "ខ្ញុំមាន មួយ និង 2"
    assert normalize("ខ្ញុំមានមួយក្បាល") == "ខ្ញុំមានមួយក្បាល"
    assert normalize("ម្ភៃ\u200bសៀវភៅ") == "ម្ភៃ\u200bសៀវភៅ"
    assert normalize("ម្ភៃ\u200b\u200bមួយ") == "ម្ភៃ\u200b\u200bមួយ"
    assert normalize("មួយរយពីររយ") == "មួយរយពីររយ"
    for malformed in ("ពីររយសូន្យ", "មួយពាន់សូន្យ", "មួយលានសូន្យ"):
        assert normalize(malformed) == malformed
    assert normalize("ទីមួយ") == "ទីមួយ"
    assert normalize("ដប់លាន") == "10000000"
    for mixed in ("ពីរ12", "12ពីរ", "ដប់ពីរ12", "12ដប់ពីរ"):
        assert normalize(mixed) == mixed
    for mixed in (
        "xម្ភៃបី",
        "ម្ភៃបីx",
        "漢ម្ភៃបី",
        "ម្ភៃបី漢",
        "ម្ភៃបី\u0301",
    ):
        assert normalize(mixed) == mixed


def test_kannada_forward_parser_uses_explicit_cardinal_grammar() -> None:
    """Check Kannada lexical forms, scale linkers, ambiguity, and fractions."""
    from hyperion.text_norm.kannada_number_normalizer import (
        KannadaWordToDigitsNumberNormalizer,
    )

    normalize = KannadaWordToDigitsNumberNormalizer()
    cases = {
        "ಸೊನ್ನೆ": "0",
        "ಎರಡು": "2",
        "ನಾಕು": "4",
        "ನಾಲಕ್ಕು": "4",
        "ಯೋಳು": "7",
        "ನಾಕು ಸಾವಿರ": "4000",
        "ಹನ್ನೊಂದು": "11",
        "ಇಪ್ಪತ್ತು": "20",
        "ಇಪ್ಪತ್ತ್ಮೂರು": "23",
        "ಇಪ್ಪತ್ತ ಮೂರು": "23",
        "ನಲವತ್ತೊಂದು": "41",
        "ಎಂಬತ್ತ್ಮೂರು": "83",
        "ತೊಂಬತ್ತೊಂಬತ್ತು": "99",
        "ನೂರು": "100",
        "ನೂರ ಒಂದು": "101",
        "ನೂರ ಸೊನ್ನೆ": "ನೂರ ಸೊನ್ನೆ",
        "ನೂರ ಇಪ್ಪತ್ತೆರಡು": "122",
        "ಒಂದು ಸಾವಿರದ ಇನ್ನೂರ ಹನ್ನೊಂದು": "1211",
        "ಒಂದು ಸಾವಿರದ ಸೊನ್ನೆ": "ಒಂದು ಸಾವಿರದ ಸೊನ್ನೆ",
        "ಒಂದು ಲಕ್ಷ": "100000",
        "ಹತ್ತು ಲಕ್ಷ": "1000000",
        "ನಾಲ್ಕು ಕೋಟಿ": "40000000",
        "ಹತ್ತು ಕೋಟಿ ಒಂದು": "100000001",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ಒಂದು") == "ಒಂದು"
    assert normalize("ಒಂದು ಹಣ್ಣು ಮತ್ತು ಎರಡು ಪುಸ್ತಕಗಳು") == (
        "ಒಂದು ಹಣ್ಣು ಮತ್ತು 2 ಪುಸ್ತಕಗಳು"
    )
    assert normalize("ಮೂರೂವರೆ ಸಾವಿರ") == "ಮೂರೂವರೆ ಸಾವಿರ"
    assert normalize("ಅರ್ಧ. ಸಾವಿರ") == "ಅರ್ಧ. 1000"
    assert normalize("ಎರಡೂಕಾಲು ಲಕ್ಷ") == "ಎರಡೂಕಾಲು ಲಕ್ಷ"
    assert normalize("ಸಾವಿರ ಲಕ್ಷ") == "ಸಾವಿರ ಲಕ್ಷ"
    assert normalize("ಒಂದು ಸಾವಿರದ") == "ಒಂದು ಸಾವಿರದ"
    assert normalize("ಒಂದು, ಎರಡು") == "ಒಂದು, 2"
    assert normalize("ಒಂದು ಕೋಟಿ ಕೋಟಿ") == "ಒಂದು ಕೋಟಿ ಕೋಟಿ"
    assert normalize("ನೂರು ಕೋಟಿ") == "ನೂರು ಕೋಟಿ"


def test_telugu_forward_parser_uses_explicit_cardinal_grammar() -> None:
    """Check sourced Telugu cardinals, scale composition, and safe boundaries."""
    from hyperion.text_norm.telugu_number_normalizer import (
        TeluguWordToDigitsNumberNormalizer,
    )

    normalize = TeluguWordToDigitsNumberNormalizer()
    cases = {
        "సున్నా": "0",
        "ఒకటి": "1",
        "అయిదు": "5",
        "పదకొండు": "11",
        "పన్నెండు": "12",
        "ఇరవై ఏడు": "27",
        "ముప్పై నాలుగు": "34",
        "తొంభై తొమ్మిది": "99",
        "రెండు వందలు": "200",
        "మూడు వందల ఇరవై నాలుగు": "324",
        "రెండు వేలు": "2000",
        "మూడు వేల ఐదు వందల నలభై ఏడు": "3547",
        "ఒక లక్ష": "100000",
        "పది లక్షలు": "1000000",
        "ఒక కోటి యాభై లక్షలు": "15000000",
        "వంద మొదటి": "వంద మొదటి",
        "రెండు వేల రెండవ": "రెండు వేల రెండవ",
        "ఒక లక్ష మూడవ": "ఒక లక్ష మూడవ",
        "రెండు వేల ఆరవ": "రెండు వేల ఆరవ",
        "మూడు వందల పదవ": "మూడు వందల పదవ",
        "రెండు లక్షల ఇరువదవ": "రెండు లక్షల ఇరువదవ",
        "రెండు వేల మంది": "2000 మంది",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("ఒక పుస్తకం") == "ఒక పుస్తకం"
    assert normalize("ఒకటి, రెండు") == "1, 2"
    assert normalize("మూడు రెండు") == "మూడు రెండు"
    assert normalize("ఒకటిన్నర") == "ఒకటిన్నర"
    assert normalize("ఒకటిన్నర. వెయ్యి") == "ఒకటిన్నర. 1000"
    assert normalize("మూడున్నర వేల") == "మూడున్నర వేల"
    assert normalize("ఇరవై ఏడు") == "27"
    assert normalize("పధ్నాలుగు") == "14"
    assert normalize("రెండు లక్షలు") == "200000"
    assert normalize("ఒక కోట్లు") == "ఒక కోట్లు"
    assert normalize("ఒక లక్షలు") == "ఒక లక్షలు"
    assert normalize("రెండు లక్ష") == "రెండు లక్ష"
    assert normalize("రెండు కోటి") == "రెండు కోటి"
    assert normalize("ఒక వందలు") == "ఒక వందలు"
    assert normalize("ఒక లక్షల ఐదు") == "ఒక లక్షల ఐదు"
    assert normalize("ఒక లక్షా") == "ఒక లక్షా"
    assert normalize("ఒక వేల") == "ఒక వేల"
    assert normalize("వేల") == "వేల"
    assert normalize("మూడు వేలు ఐదు") == "మూడు వేలు ఐదు"
    assert normalize("మూడు వేల") == "మూడు వేల"


def test_sindhi_forward_parser_uses_sourced_finite_phrases() -> None:
    """Recognize sourced Sindhi entries without inventing scale composition."""
    from hyperion.text_norm.sindhi_number_normalizer import (
        SindhiWordToDigitsNumberNormalizer,
    )

    normalize = SindhiWordToDigitsNumberNormalizer()
    cases = {
        "ٻڙي": "0",
        "ھڪ": "ھڪ",
        "هِڪِڙو": "هِڪِڙو",
        "هِڪِڙو, ٻه": "1, 2",
        "ٻه": "2",
        "ٽي": "3",
        "ڇھه": "6",
        "ا\u200cٺ": "8",  # Sindhi Language Authority's exact listed spelling.
        "ڏھه": "10",
        "يارنهن": "11",
        "يارھن": "11",
        "ٻارھن": "12",
        "تيرھن": "13",
        "چوڏھن": "14",
        "پنڌرھن": "15",
        "سورھن": "16",
        "سترھن": "17",
        "ارڙھن": "18",
        "اُڻويھه": "19",
        "ويھه": "20",
        "ايڪيهه": "21",
        "اُڻيتاليهه": "39",
        "ٽيھه": "30",
        "چاليھه": "40",
        "پنجاھه": "50",
        "نوَي": "90",
        "نوي": "90",
        "سؤ": "100",
        "سَو": "100",
        "هِڪُ سؤ هِڪُ": "101",
        "ھڪ سؤ ھڪ": "101",
        "سؤ ڏهه": "110",
        "ايڪو سؤ": "101",
        "ٻِڙو سؤ": "102",
        "ٻِروتر سؤ": "102",
        "ڏهوتر سؤ": "110",
        "ويهوتر سؤ": "120",
        "نويوتر سؤ": "180",
        "هزار": "1000",
        "ھزار": "1000",
        "ڏھه ھزار": "10000",
        "لک": "100000",
        "ڏهه لک": "1000000",
        "ڪروڙ": "10000000",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert normalize("هِڪُ") == "هِڪُ"
    assert normalize("هِڪُ گهر") == "هِڪُ گهر"
    assert normalize("ھڪ") == "ھڪ"
    assert normalize("ھڪ گهر") == "ھڪ گهر"
    assert normalize("هِڪُ سؤ هِڪُ") == "101"
    assert normalize("ھڪ سؤ ھڪ") == "101"
    assert normalize("ٻِڙو") == "ٻِڙو"
    assert normalize("ٻه سؤ") == "ٻه سؤ"
    # The grammar classifies ``ٻه سوَ`` as a collective meaning “two
    # hundreds”, not as a bare cardinal 200.
    assert normalize("ٻه سوَ") == "ٻه سوَ"
    assert normalize("سؤ ڏهه نو") == "سؤ ڏهه نو"
    assert normalize("ٻه، ٽي") == "2، 3"
    assert normalize("هِڪُ، ٻه") == "1، 2"
    assert normalize("ٻه، هِڪُ") == "2، 1"
    assert normalize("ٻه، هِڪُ گهر") == "2، هِڪُ گهر"
    assert normalize("ھڪ، ٻه") == "1، 2"
    assert normalize("ٻه، ھڪ") == "2، 1"
    assert normalize("ٻه، ھڪ گهر") == "2، ھڪ گهر"
    assert normalize("ڏهه لک ٻه") == "ڏهه لک ٻه"
    # Ordinals, fractions, and currency expressions are outside the parser's
    # cardinal scope; preserve the full phrase instead of converting its
    # cardinal prefix/suffix alone.
    for phrase in (
        "ٻه هزار ٻِئو",
        "ٽي لک چوٿون",
        "ٻه هزار پيهريون",
        "اڌُ ٻه",
        "ٻه اڌُ",
        "ٻه چوٿائي",
        "ٻه روپيا",
        "رُپين ٻه",
        "ٻه جنوري",
        "جنوري ٻه",
        "ٻه تاريخ",
        "وقت ٻه",
        "ٻه وڳي",
    ):
        assert normalize(phrase) == phrase


def test_thai_forward_parser_uses_place_value_grammar_and_safe_boundaries() -> None:
    """Check sourced Thai cardinal grammar and preserve unsupported contexts."""
    from hyperion.text_norm.thai_number_normalizer import (
        ThaiWordToDigitsNumberNormalizer,
    )

    normalize = ThaiWordToDigitsNumberNormalizer()
    cases = {
        "ศูนย์": "0",
        "หนึ่ง": "1",
        "เก้า": "9",
        "สิบ": "10",
        "สิบเอ็ด": "11",
        "สิบสอง": "12",
        "ยี่สิบ": "20",
        "ยี่สิบเอ็ด": "21",
        "ยี่สิบห้า": "25",
        "เก้าสิบเก้า": "99",
        "หนึ่งร้อย": "100",
        "ร้อยเอ็ด": "101",
        "หนึ่งร้อยเอ็ด": "101",
        "สองร้อย": "200",
        "หนึ่งพัน": "1000",
        "พันเอ็ด": "1001",
        "หนึ่งพันเอ็ด": "1001",
        "หนึ่งหมื่น": "10000",
        "หนึ่งแสน": "100000",
        "หนึ่งล้าน": "1000000",
        "หนึ่งล้านเอ็ด": "1000001",
        "หนึ่งพันล้าน": "1000000000",
        "สองพันห้าร้อยเอ็ด": "2501",
        "ห้าร้อยเอ็ดล้านเจ็ดแสนสี่หมื่นหนึ่งพันสองร้อยยี่สิบสอง": "501741222",
        "ห้าสิบหกล้านล้านเอ็ด": "56000000000001",
        # The Royal Institute gives a larger recursively grouped example,
        # with descending powers of ล้าน separated by number groups.
        "เก้าสิบสี่ล้านห้าแสนหกหมื่นเจ็ดพันห้าร้อยเอ็ดล้านหกแสนห้าหมื่นสี่พันสามร้อยหก": (
            "94567501654306"
        ),
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # The Royal Institute specifies เอ็ด for a final one in multi-digit
    # values (including 101, 1,001, and values over a million).
    for noncanonical in ("หนึ่งร้อยหนึ่ง", "หนึ่งพันหนึ่ง", "หนึ่งล้านหนึ่ง"):
        assert normalize(noncanonical) == noncanonical

    assert normalize("หนังสือสามเล่ม") == "หนังสือ3เล่ม"
    # SEAsite's Thai classifier lesson gives บุหรี่ + สอง + ซอง for
    # "two packs of cigarettes"; preserve ซอง while converting its numeral.
    assert normalize("บุหรี่สองซอง") == "บุหรี่2ซอง"
    assert normalize("สองวัน") == "2วัน"
    assert normalize("ห้าวัน") == "5วัน"
    # Honkasalo (2024), §4.2 gives occurrence-classifier phrases สองครั้ง
    # and สามครั้ง as two and three times.
    assert normalize("ทำสองครั้ง") == "ทำ2ครั้ง"
    assert normalize("สามครั้ง") == "3ครั้ง"
    # ครึ่ง forms a half or mixed-number expression, including after a
    # classifier (หนึ่งวันครึ่ง) and in a half-hour clock expression.
    for half_expression in (
        "หนึ่งครึ่ง",
        "หนึ่งวันครึ่ง",
        "สองครั้งครึ่ง",
        "ตีหนึ่งครึ่ง",
    ):
        assert normalize(half_expression) == half_expression
    assert normalize("วันที่สอง") == "วันที่สอง"
    # Iwasaki and Ingkaphirom describe the Thai date pattern as day + month
    # + optional year, and use ปี before a calendar year. Dates and year labels
    # are outside cardinal conversion, including spelled-out year values.
    for date_or_year in (
        "ปีสองพันห้าร้อยหกสิบเจ็ด",
        "ปี สองพันห้าร้อยหกสิบเจ็ด",
        "พ.ศ. สองพันห้าร้อยหกสิบเจ็ด",
        "พุทธศักราชสองพันห้าร้อยหกสิบเจ็ด",
        "ค.ศ. สองพันยี่สิบสี่",
        "วันที่สิบสี่ตุลาคมสองพันห้าร้อยสิบหก",
        "วันที่สิบสี่ ตุลาคม สองพันห้าร้อยสิบหก",
    ):
        assert normalize(date_or_year) == date_or_year
    # ปี is a postposed classifier in age expressions; ปีละ introduces a
    # rate, so neither construction is a calendar-year prefix.
    assert normalize("อายุยี่สิบปี") == "อายุ20ปี"
    assert normalize("ปีละสองครั้ง") == "ปีละ2ครั้ง"
    assert normalize("หนึ่งและสอง") == "1และ2"
    assert normalize("ที่หนึ่ง") == "ที่หนึ่ง"
    assert normalize("ที่ หนึ่ง") == "ที่ หนึ่ง"
    assert normalize("รถคันที่ สอง") == "รถคันที่ สอง"
    assert normalize("ที่. สอง") == "ที่. 2"
    assert normalize("หนึ่งเดียว") == "หนึ่งเดียว"
    assert normalize("หนึ่งabc") == "หนึ่งabc"
    # Keep Thai numerals from being partially consumed inside a mixed-script
    # token while allowing Thai nouns directly before their numeral.
    for mixed_prefix in ("xสอง", "漢สอง", "e\u0301สอง"):
        assert normalize(mixed_prefix) == mixed_prefix
    assert normalize("หนังสือสามเล่ม") == "หนังสือ3เล่ม"
    assert normalize("หนังสือสามเล่มx") == "หนังสือสามเล่มx"
    assert normalize("ยี่สิบสามสิบ") == "ยี่สิบสามสิบ"
    assert normalize("หนึ่งจุดห้า") == "หนึ่งจุดห้า"
    assert normalize("หนึ่งส่วนสอง") == "หนึ่งส่วนสอง"
    assert normalize("หนึ่ง จุด ห้า") == "หนึ่ง จุด ห้า"
    # Spoken arithmetic is outside cardinal normalization. Protect both
    # operands around Thai operator words, including spaced forms.
    for arithmetic in (
        "หนึ่งบวกสอง",
        "หนึ่ง บวก สอง",
        "หนึ่งลบสอง",
        "หนึ่ง ลบ สอง",
        "หนึ่งคูณสอง",
        "หนึ่ง คูณ สอง",
        "หนึ่งหารสอง",
        "หนึ่ง หาร สอง",
        "หนึ่งบวกสองเท่ากับสาม",
        "หนึ่ง บวก สอง เท่ากับ สาม",
    ):
        assert normalize(arithmetic) == arithmetic
    for mixed in ("ยี่สิบ2", "2ยี่สิบ", "ยี่สิบ٢", "٢ยี่สิบ", "ยี่สิบ²", "²ยี่สิบ"):
        assert normalize(mixed) == mixed
    assert normalize("ลบยี่สิบเอ็ด") == "ลบยี่สิบเอ็ด"
    assert normalize("ลบ ยี่สิบเอ็ด") == "ลบ ยี่สิบเอ็ด"
    assert normalize("ศูนย์ล้าน") == "ศูนย์ล้าน"
    assert normalize("ศูนย์ล้านหนึ่ง") == "ศูนย์ล้านหนึ่ง"
    assert normalize("หนึ่งล้านศูนย์") == "หนึ่งล้านศูนย์"
    assert normalize("ห้าสิบหกล้านล้านสอง") == "56000000000002"
    above_limit = (
        "เก้าสิบสี่ล้านห้าแสนหกหมื่นเจ็ดพันห้าร้อยเอ็ดล้าน"
        "หกแสนห้าหมื่นสี่พันสามร้อยเจ็ด"
    )
    assert normalize(above_limit) == above_limit
    assert normalize("94567501654307") == "94567501654307"


def test_lao_forward_parser_uses_sourced_examples_and_preserves_unsupported() -> None:
    """Check Lao forms documented by Lao Lessons and NIU/SEAsite."""
    from hyperion.text_norm.lao_number_normalizer import LaoWordToDigitsNumberNormalizer

    normalize = LaoWordToDigitsNumberNormalizer()
    cases = {
        "ສູນ": "0",
        "ໜຶ່ງ": "1",
        "ຫນຶ່ງ": "1",
        "ສິບເອັດ": "11",
        "ຊາວ\u200bເອັດ": "21",
        "ສາມສິບ": "30",
        "ຫ້າ\u200bສິບ\u200bຫ້າ": "55",
        "ຮ້ອຍຫນຶ່ງ": "100",
        "ໜຶ່ງຮ້ອຍ": "100",
        "ລ້ອຍໜຶ່ງ": "100",
        "ພັນເອັດ": "1001",
        "ເຈັດພັນສາມ\u200bລ້ອຍສີ່\u200bສິບ\u200bເກົ້າ": "7349",
        "ສິບ\u200bພັນ": "10000",
        "ໝື່ນ": "10000",
        "ແສນ": "100000",
        "ລ້ອຍພັນ": "100000",
        "ຮ້ອຍພັນ": "100000",
        "ລ້ານ": "1000000",
        "ຫນຶ່ງລ້ານ": "1000000",
        # Tokyo University of Foreign Studies, Lao Lesson 11, independently
        # gives these multi-place cardinal examples and exceptional 22/561/4821.
        "ສອງຮ້ອຍສິບສາມ": "213",
        "ຫົກຮ້ອຍເຈັດສິບຫ້າ": "675",
        "ຫ້າພັນແປດຮ້ອຍເກົ້າສິບສີ່": "5894",
        "ພັນໜຶ່ງ": "1000",
        "ເກົ້າໝື່ນແປດພັນເຈັດລ້ອຍຫົກສິບຫ້າ": "98765",
        "ຊາວສອງ": "22",
        "ຫ້າລ້ອຍຫົກສິບເອັດ": "561",
        "ສີ່ພັນແປດລ້ອຍຊາວເອັດ": "4821",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    # SEAsite Grammar Notes 17 gives this noun + number + classifier pattern.
    assert normalize("ອ້າຍສອງຄົນ") == "ອ້າຍ2ຄົນ"
    assert normalize("abcສອງຄົນ") == "abcສອງຄົນ"
    assert normalize("ຂ້ອຍມີສອງຄົນ") == "ຂ້ອຍມີ2ຄົນ"
    assert normalize("ຢາງລຶບສາມອັນ") == "ຢາງລຶບ3ອັນ"
    assert normalize("ໄປສອງເທື່ອ") == "ໄປ2ເທື່ອ"
    assert normalize("ຕັ່ງອີ້ຫ້າໜ່ວຍ") == "ຕັ່ງອີ້5ໜ່ວຍ"
    # Tokyo University of Foreign Studies, Lao Lesson 11 §5 lists these
    # counters; Omniglot additionally illustrates pairs, vehicles, trees,
    # documents, and flat objects.
    sourced_counters = (
        "ຄົນ",
        "ຄັນ",
        "ຄູ່",
        "ສະບັບ",
        "ໂຕ",
        "ອັນ",
        "ກົກ",
        "ເສັ້ນ",
        "ຫົວ",
        "ມັດ",
        "ເທື່ອ",
        "ຊະນິດ",
        "ຢ່າງ",
        "ກ້າວ",
        "ຫນ່ວຍ",
        "ໜ່ວຍ",
        "ໃບ",
    )
    for counter in sourced_counters:
        assert normalize(f"ສອງ{counter}") == f"2{counter}", counter
    assert normalize("ສອງ ແລະ ສາມ") == "2 ແລະ 3"
    for unsupported in (
        "ຊາວໜຶ່ງ",
        "ສາມສິບໜຶ່ງ",
        "ໜຶ່ງຮ້ອຍໜຶ່ງ",
        "ໜຶ່ງພັນໜຶ່ງ",
        # A standalone scale cannot be assumed to be an implicit addend in a
        # larger descending-scale phrase without a sourced composition.
        "ແສນໝື່ນ",
        "ແສນພັນ",
        "ໝື່ນພັນ",
        "ພັນຮ້ອຍ",
        "ທີ່ໜຶ່ງ",
        # Grammar Notes 13 §2 gives these as Western-calendar month names.
        "ເດືອນໜຶ່ງຝະຫຼັ່ງ",
        "ເດືອນ ສອງ ຝະຫຼັ່ງ",
        "ລົບສອງ",
        "ຫນຶ່ງຈຸດຫ້າ",
        "ສອງ ຈຸດ ຫ້າ",
        "ສອງສ່ວນສາມ",
        "ສອງກີບ",
    ):
        assert normalize(unsupported) == unsupported
    for mixed in (
        "ຊາວ2",
        "2ຊາວ",
        "ຊາວ٢",
        "٢ຊາວ",
        "ຊາວ²",
        "²ຊາວ",
        "ສອງ\u0301",
        "ສອງ\u0301ຄົນ",
        "xຊາວສາມ",
        "漢ຊາວສາມ",
        "ສອງຄົນx",
        "ສອງຄົນ漢",
    ):
        assert normalize(mixed) == mixed
    assert normalize("สิบเปอร์เซ็นต์") == "สิบเปอร์เซ็นต์"
    assert normalize("หนึ่งบาท") == "หนึ่งบาท"
    assert normalize("ยี่สิบเอ็ด บาท") == "ยี่สิบเอ็ด บาท"
    assert normalize("สิบ นาที") == "สิบ นาที"
    assert normalize("หนึ่ง.ห้า") == "หนึ่ง.ห้า"
    assert normalize("หนึ่ง/สอง/สาม") == "หนึ่ง/สอง/สาม"
    assert normalize("ลบหนึ่ง") == "ลบหนึ่ง"
    assert normalize("-หนึ่ง") == "-หนึ่ง"
    assert normalize("หนึ่ง%") == "หนึ่ง%"
    assert normalize("$หนึ่ง") == "$หนึ่ง"
    assert normalize("หนึ่งล้านล้าน") == "หนึ่งล้านล้าน"
    assert normalize(
        "เก้าสิบสี่ล้านห้าแสนหกหมื่นเจ็ดพันห้าร้อยเอ็ดล้านหกแสนห้าหมื่นสี่พันสามร้อยหก"
    ) == (
        "เก้าสิบสี่ล้านห้าแสนหกหมื่นเจ็ดพันห้าร้อยเอ็ดล้านหกแสนห้าหมื่นสี่พันสามร้อยหก"
    )


def _get_forward_class(module: object) -> type:
    """Find the module's words-to-digits converter.

    Args:
        module: Imported language number-normalizer module.

    Returns:
        Its uniquely declared forward normalizer class.
    """
    classes = [
        cls
        for cls in vars(module).values()
        if isinstance(cls, type)
        and cls.__module__ == module.__name__
        and cls
        not in {
            CharacterToDigitsNumberNormalizer,
            WordTokenToDigitsNumberNormalizer,
            WordToDigitsNumberNormalizer,
        }
        and cls.__name__.endswith("NumberNormalizer")
        and not cls.__name__.endswith("DigitsToWordsNumberNormalizer")
    ]
    assert len(classes) == 1, module.__name__
    return classes[0]


def test_spanish_forward_parser_uses_explicit_grammar_and_preserves_boundaries() -> (
    None
):
    """Check sourced Spanish forms, alternatives, and nonnumeric boundaries."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishWordToDigitsNumberNormalizer,
    )

    normalize = SpanishWordToDigitsNumberNormalizer()
    examples = {
        "cero": "0",
        "dieciséis": "16",
        "veintiún": "21",
        "treinta y dos": "32",
        "treinta y una": "31",
        "ciento uno": "101",
        "ciento una": "101",
        "ciento": "100",  # RAE lists ``cien`` and ``ciento`` for 100.
        "Tengo ciento.": "Tengo 100.",
        "ciento personas": "ciento personas",  # Before a noun, use ``cien``.
        "ciento, dos": "100, 2",  # Punctuation separates numeric items.
        "cien personas": "100 personas",
        "doscientas treinta y cinco": "235",
        "mil uno": "1001",
        "mil personas": "1000 personas",
        "dos mil gatos": "2000 gatos",
        "veintiún mil personas": "21000 personas",
        "treinta y un mil personas": "31000 personas",
        "un millón doscientos mil tres": "1200003",
        "un millón de personas": "1000000 de personas",
        "dos millones de personas": "2000000 de personas",
        "dos millones y cinco": "2000000 y 5",
        "dos mil y tres": "2000 y 3",
        "mil millones": "1000000000",
        "un millardo": "1000000000",
        "dos millardos": "2000000000",
        "novecientos noventa y nueve millardos": "999000000000",
        "novecientos noventa y nueve mil millones": "999000000000",
        "novecientos noventa y nueve mil millones novecientos noventa y nueve millones novecientos noventa y nueve mil novecientos noventa y nueve": "999999999999",
        "veinte. y uno": "20. y 1",
        "enero de. dos mil": "enero de. 2000",
        "a las. dos": "a las. 2",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    # A coordinating conjunction separates independent cardinals; do not add
    # the values or consume the second expression as part of the first.
    assert normalize("dos y tres") == "2 y 3"
    for mixed in ("uno2", "2uno", "uno²", "²uno"):
        assert normalize(mixed) == mixed

    assert normalize("Tengo dos gatos, y tres perros.") == "Tengo 2 gatos, y 3 perros."
    assert normalize("un libro y una casa") == "un libro y una casa"
    assert normalize("uno dos") == "uno dos"
    assert normalize("1,25 negativo doce") == "1,25 negativo doce"
    assert normalize("ciento cero") == "ciento cero"
    for unsupported in ("dos €", "€ dos", "dos %", "− dos", "dos +"):
        assert normalize(unsupported) == unsupported
    for unsupported in (
        "dos de enero",
        "veintiuno de enero de dos mil veinticinco",
        "a las dos",
        "son las dos en punto",
        "a las dos y media",
        "a las dos y diez",
        "son las tres y veinte",
        "las seis menos diez",
        "a las cuatro menos cuarto",
        "a las dos treinta",
        "a la una y diez",
        "es la una y diez",
        "dos horas treinta minutos",
        "dos y medio",
        "uno de cada tres",
        "dos de cada cinco",
        "uno y otro",
        "millón",
        "millones",
        "millón y cinco",
        "dos millón y cinco",
        "un mil",
        "uno mil",
        "una mil",
        "un mil millones",
        "veintiuno mil",
        "veintiuna mil",
        "treinta y uno mil",
        "ciento veintiuno mil",
        "veintiuno mil millones",
        "veintiuna mil millones",
        "treinta y uno mil millones",
        "millones de personas",
        "dos millardo",
        "dos millardos tres millones",
        "mil millardos",
        "dos billones",
        "mil billones",
        "un mil de botellas",
        "un ciento",
        "un ciento de huevos",
        "un millar",
        "un millar de personas",
        "dos mil pesos",
        "dos cientos",
        "cien uno",
        "veinte y uno",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("un ciento de huevos y dos más") == "un ciento de huevos y 2 más"
    assert normalize("un millar de personas, dos más") == "un millar de personas, 2 más"
    assert normalize("las dos") == "las dos"
    assert normalize("las dos manzanas") == "las 2 manzanas"
    assert normalize("a las dos manzanas") == "a las 2 manzanas"


def test_spanish_digits_to_words_handles_negative_decimal_and_percent() -> None:
    """Use Spanish decimal wording and retain ambiguous numeric notation.

    Decimal separator policy follows RAE-ASALE, *Ortografía de la lengua
    española* (2010), §2.1.1.2, which permits comma and point as decimal marks.
    Since this normalizer currently has no locale argument, a lone period and
    one three-digit group is ambiguous and is preserved.
    """
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "menos dos",
        "−12,30": "menos doce coma tres cero",
        "0,05": "cero coma cero cinco",
        "1,5": "uno coma cinco",
        "50%": "cincuenta por ciento",
        "-2,05%": "menos dos coma cero cinco por ciento",
        "1.234,50": "mil doscientos treinta y cuatro coma cinco cero",
        "1.234.567": "un millón doscientos treinta y cuatro mil quinientos sesenta y siete",
        "En total: 2,5%.": "En total: dos coma cinco por ciento.",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for ambiguous_or_unsupported in (
        "1.234",
        "2024-01-02",
        "5-2",
        "$12",
        "01",
    ):
        assert normalize(ambiguous_or_unsupported) == ambiguous_or_unsupported
    assert normalize("1e3") == "uno por diez elevado a tres"
    assert normalize("1.05") == "uno coma cero cinco"


def test_spanish_digits_to_words_converts_supported_ordinal_abbreviations() -> None:
    """Convert sourced Spanish ordinal abbreviations without reading degrees."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "1.º": "primero",
        "1.ª": "primera",
        "1.er": "primer",
        "3.er": "tercer",
        "11.er": "decimoprimer",
        "13.er": "decimotercer",
        "21.º": "vigésimo primero",
        "23.er": "vigésimo tercer",
        "42.ª": "cuadragésima segunda",
        "99.º": "nonagésimo noveno",
        "1.os": "primeros",
        "1.as": "primeras",
        "74.os": "septuagésimos cuartos",
        "74.as": "septuagésimas cuartas",
        "5.ª edición": "quinta edición",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "12.er",  # There is no apocopated -er form for duodécimo.
        "100.º",  # Large ordinal composition is not implemented.
        "100.os",
        "01.º",
        "-1.º",
        "1°",  # Degree sign, not an ordinal abbreviation.
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert SpanishTextNormalizer()("Llegó en el 1.er lugar.") == (
        "llegó en el primer lugar"
    )
    assert SpanishTextNormalizer()("Llegaron los 74.os invitados.") == (
        "llegaron los septuagésimos cuartos invitados"
    )


def test_spanish_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Render explicit EUR amounts with Spanish gender and apocope rules."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "1 €": "un euro",
        "12€": "doce euros",
        "EUR 0,01": "un céntimo",
        "12,50 EUR": "doce euros con cincuenta céntimos",
        "21,01 €": "veintiún euros con un céntimo",
        "31,21 EUR": "treinta y un euros con veintiún céntimos",
        "−1.234,05 €": "menos mil doscientos treinta y cuatro euros con cinco céntimos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("USD 12") == "doce dólares estadounidenses"

    for unsupported in ("$12", "¥12", "€1,234"):
        assert normalize(unsupported) == unsupported

    assert SpanishTextNormalizer()("Costó 12,50 EUR.") == (
        "costó doce euros con cincuenta céntimos"
    )


def test_spanish_digits_to_words_renders_belizean_and_philippine_pesos() -> None:
    """Render additional currencies from CLDR's Spanish country locales."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "BZD 1": "un dólar beliceño",
        "2,500 BZD": "2,500 BZD",  # comma is ambiguous with Spanish decimals
        "BZD 1.25": "un dólar beliceño con veinticinco centavos",
        "BRL 3": "tres reales brasileños",
        "PHP 1": "un peso filipino",
        "PHP 25": "veinticinco pesos filipinos",
        "PHP 1,25": "un peso filipino con veinticinco centavos",
        "−PHP 2": "menos dos pesos filipinos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_spanish_argentine_peso_amounts_render_centavos() -> None:
    """Render explicit ARS decimals with the sourced 100-centavo unit."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "ARS 1.50": "un peso argentino con cincuenta centavos",
        "ARS 1,05": "un peso argentino con cinco centavos",
        "ARS 0.01": "un centavo de peso argentino",
        "ARS 0,5": "cincuenta centavos de peso argentino",
        "−ARS 2.01": "menos dos pesos argentinos con un centavo",
        "1,000.25 ARS": "mil pesos argentinos con veinticinco centavos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("ARS 1,234", "ARS 1.234", "ARS 1.2345", "$1.50"):
        assert normalize(unsupported) == unsupported

    for unsupported in ("$12",):
        assert normalize(unsupported) == unsupported


def test_spanish_dollar_symbol_uses_configured_country_locale() -> None:
    """Resolve ``$`` only when the configured country identifies its currency."""
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer
    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    examples = (
        ("spa-arg", "$1", "un peso argentino"),
        ("spa-blz", "$1", "un dólar beliceño"),
        ("spa-chl", "$1", "un peso chileno"),
        ("spa-col", "$1", "un peso colombiano"),
        ("spa-cub", "$1", "un peso cubano"),
        ("spa-dom", "$1", "un peso dominicano"),
        ("spa-mex", "$12", "doce pesos mexicanos"),
        ("spa-pri", "$1", "un dólar estadounidense"),
        ("spa-usa", "$1", "un dólar estadounidense"),
        (
            "es-MX",
            "−$1.05",
            "menos un peso mexicano con cinco centavos",
        ),
        ("spa-arg", "$2", "dos pesos argentinos"),
        (
            "spa-arg",
            "−$1,05",
            "menos un peso argentino con cinco centavos",
        ),
        ("es-US", "$5", "cinco dólares estadounidenses"),
    )
    for dialect, source, expected in examples:
        assert SpanishDigitsToWordsNumberNormalizer(dialect=dialect)(source) == expected

    assert SpanishDigitsToWordsNumberNormalizer()("$12") == "$12"
    assert SpanishDigitsToWordsNumberNormalizer(dialect="spa-esp")("$12") == "$12"
    assert SpanishDigitsToWordsNumberNormalizer(dialect="spa-arg")("$1.50") == (
        "un peso argentino con cincuenta centavos"
    )
    assert SpanishTextNormalizer(dialect="spa-mex")("Costó $12.50.") == (
        "costó doce pesos mexicanos con cincuenta centavos"
    )
    assert SpanishTextNormalizer(dialect="spa-arg")("Costó $1,05.") == (
        "costó un peso argentino con cinco centavos"
    )
    assert TextNormalizerFactory.create("spa", dialect="spa-mex")("Costó $12.50.") == (
        "costó doce pesos mexicanos con cincuenta centavos"
    )


def test_dutch_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Render explicit EUR with Dutch invariant measure nouns."""
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer

    normalize = DutchDigitsToWordsNumberNormalizer()
    examples = {
        "€ 1": "een euro",
        "EUR 0,01": "nul euro en een cent",
        "12,50 EUR": "twaalf euro en vijftig cent",
        "€ 1.234,05": "duizendtweehonderdvierendertig euro en vijf cent",
        "−€ 0,05": "min nul euro en vijf cent",
        "EUR 2 miljoen": "twee miljoen euro",
        "2 miljoen EUR": "twee miljoen euro",
        "€ 1,5 miljoen": "een miljoen vijfhonderdduizend euro",
        "2,5 miljoen euro": "twee miljoen vijfhonderdduizend euro",
        "EUR 1,234 miljoen": "een miljoen tweehonderdvierendertigduizend euro",
        "EUR 0,0000001 miljoen": "nul euro en tien cent",
        "+EUR 1 miljoen": "plus een miljoen euro",
        "−1,5 miljard EUR": "min een miljard vijfhonderd miljoen euro",
        "EUR 01 miljoen": "EUR 01 miljoen",
        "EUR 2,5 miljoenen": "EUR 2,5 miljoenen",
        "EUR 2 billion": "EUR 2 billion",
        "EUR 1000 miljard": "EUR 1000 miljard",
        "EUR 1,000000001 miljoen": "EUR 1,000000001 miljoen",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("$12,50", "EUR 12,345"):
        assert normalize(unsupported) == unsupported

    assert DutchTextNormalizer()("Dat kost € 12,50.") == (
        "dat kost twaalf euro en vijftig cent"
    )
    assert DutchTextNormalizer()("Het kost EUR 2 miljoen.") == (
        "het kost twee miljoen euro"
    )


def test_dutch_digits_to_words_renders_dutch_caribbean_currency_codes() -> None:
    """Render explicit currencies used in Dutch-speaking Caribbean territories."""
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer

    normalize = DutchDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "een Amerikaanse dollar",
        "USD 2": "twee Amerikaanse dollars",
        "USD 0,50": "nul Amerikaanse dollars en vijftig cent",
        "−USD 3,05": "min drie Amerikaanse dollars en vijf cent",
        "12,50 USD": "twaalf Amerikaanse dollars en vijftig cent",
        "AWG 1": "een Arubaanse florin",
        "AWG 12,50": "twaalf Arubaanse florins en vijftig cent",
        "XCG 1": "een Caribische gulden",
        "XCG 2,50": "twee Caribische gulden en vijftig cent",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "$12,50",
        "USD 1,234",
        "AWG 01,50",
        "XCG 1.50",
    ):
        assert normalize(unsupported) == unsupported, unsupported
    assert normalize("+USD 1") == "plus een Amerikaanse dollar"

    assert DutchTextNormalizer()("USD 12,50") == (
        "twaalf Amerikaanse dollars en vijftig cent"
    )


def test_catalan_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Render explicit EUR with Catalan euro and centim wording."""
    from hyperion.text_norm.catalan_number_normalizer import (
        CatalanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.catalan_text_normalizer import CatalanTextNormalizer

    normalize = CatalanDigitsToWordsNumberNormalizer()
    examples = {
        "€1": "un euro",
        "EUR 0,01": "un cèntim",
        "12,50 EUR": "dotze euros amb cinquanta cèntims",
        "€ 1.234,05": "mil dos-cents trenta-quatre euros amb cinc cèntims",
        "−€0,05": "menys cinc cèntims",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("$12", "USD 12,50", "EUR 12,345"):
        assert normalize(unsupported) == unsupported

    assert CatalanTextNormalizer()("Costa 12,50 EUR.") == (
        "costa dotze euros amb cinquanta cèntims"
    )


def test_basque_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Use government-sourced Basque monetary number examples."""
    from hyperion.text_norm.basque_number_normalizer import (
        BasqueDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.basque_text_normalizer import BasqueTextNormalizer

    normalize = BasqueDigitsToWordsNumberNormalizer()
    examples = {
        "27 €": "hogeita zazpi euro",
        "27,25 €": "hogeita zazpi euro eta hogeita bost zentimo",
        "312,46 EUR": "hirurehun eta hamabi euro eta berrogeita sei zentimo",
        "4.911,34 €": "lau mila bederatziehun eta hamaika euro eta hogeita hamalau zentimo",
        "−€1,50": "minus euro bat eta berrogeita hamar zentimo",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("$12", "USD 12,50", "EUR 12,345"):
        assert normalize(unsupported) == unsupported

    assert BasqueTextNormalizer()("27,25 €.") == (
        "hogeita zazpi euro eta hogeita bost zentimo"
    )


def test_galician_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Use Xunta monetary examples and Galician masculine forms."""
    from hyperion.text_norm.galician_number_normalizer import (
        GalicianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.galician_text_normalizer import GalicianTextNormalizer

    normalize = GalicianDigitsToWordsNumberNormalizer()
    examples = {
        "€1": "un euro",
        "EUR 0,01": "un céntimo",
        "2,35 €": "dous euros e trinta e cinco céntimos",
        "−1.234,05 EUR": "menos mil douscentos trinta e catro euros e cinco céntimos",
        "21,01 €": "vinte e un euros e un céntimo",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("$12", "USD 12,50", "EUR 12,345"):
        assert normalize(unsupported) == unsupported

    assert GalicianTextNormalizer()("Custa 2,35 €.") == (
        "custa dous euros e trinta e cinco céntimos"
    )


def test_galician_digits_to_words_renders_decimals_signs_and_percentages() -> None:
    from hyperion.text_norm.galician_number_normalizer import (
        GalicianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.galician_text_normalizer import GalicianTextNormalizer

    normalize = GalicianDigitsToWordsNumberNormalizer()
    examples = {
        "1,5": "un coma cinco",
        "1.5": "un coma cinco",
        "0,05": "cero coma cero cinco",
        "-2,5": "menos dous coma cinco",
        "−2.5": "menos dous coma cinco",
        "20%": "vinte por cento",
        "20,5%": "vinte coma cinco por cento",
        "−0,5%": "menos cero coma cinco por cento",
        "1 234": "mil douscentos trinta e catro",
        "1.234,5": "mil douscentos trinta e catro coma cinco",
        "1 234,05": "mil douscentos trinta e catro coma cero cinco",
        "1,5e3": "un coma cinco multiplicado por dez elevado a tres",
        "1.5E+3": "un coma cinco multiplicado por dez elevado a tres",
        "2,5×10^-3": "dous coma cinco multiplicado por dez elevado a menos tres",
        "-1,25e−4": (
            "menos un coma dous cinco multiplicado por dez elevado a menos catro"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unchanged in (
        "1,234",
        "1.234",
        "+2,5",
        "2024-01-02",
        "12:30",
        "1e+",
        "+1e3",
        "1e0003",
        "1.5e1000000000000",
    ):
        assert normalize(unchanged) == unchanged

    normalize_text = GalicianTextNormalizer()
    assert normalize_text("A temperatura é −2,5 e subiu un 20%.") == (
        "a temperatura é menos dous coma cinco e subiu un vinte por cento"
    )
    assert normalize_text("1.234,5") == "mil douscentos trinta e catro coma cinco"
    assert normalize_text("2,5×10^-3") == (
        "dous coma cinco multiplicado por dez elevado a menos tres"
    )


def test_finnish_digits_to_words_renders_explicit_euro_amounts() -> None:
    """Use Finnish partitive forms and Kielikello's full-price example."""
    from hyperion.text_norm.finnish_number_normalizer import (
        FinnishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.finnish_text_normalizer import FinnishTextNormalizer

    normalize = FinnishDigitsToWordsNumberNormalizer()
    examples = {
        "€1": "yksi euro",
        "EUR 0,01": "yksi sentti",
        "42,50 €": "neljäkymmentäkaksi euroa viisikymmentä senttiä",
        "1,01 EUR": "yksi euro yksi sentti",
        "−€1.234,05": "miinus tuhatkaksisataakolmekymmentäneljä euroa viisi senttiä",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("$12", "USD 12,50", "EUR 12,345"):
        assert normalize(unsupported) == unsupported

    assert FinnishTextNormalizer()("Hinta on 42,50 €.") == (
        "hinta on neljäkymmentäkaksi euroa viisikymmentä senttiä"
    )


def test_french_and_german_digits_to_words_decimal_sign_and_percent() -> None:
    """Check locale syntax and sourced pronunciation policies for both languages."""
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )

    french = FrenchDigitsToWordsNumberNormalizer()
    french_examples = {
        "−12,30": "moins douze virgule trois zéro",
        "0,05": "zéro virgule zéro cinq",
        "5,1%": "cinq virgule un pour cent",
        "1\u202f234,05": "mille deux cent trente-quatre virgule zéro cinq",
    }
    for source, expected in french_examples.items():
        assert french(source) == expected, source
    assert french("3,14") == "trois virgule quatorze"
    assert french("1,50 €") == "un euro et cinquante centimes"
    assert french("EUR 0,01") == "zéro euro et un centime"
    assert french("EUR 0,00") == "zéro euro"
    assert french("−€0,05") == "moins zéro euro et cinq centimes"
    assert french("€1,234") == "€1,234"
    assert french("1e3") == "un fois dix puissance trois"

    german = GermanDigitsToWordsNumberNormalizer()
    german_examples = {
        "−12,30": "minus zwölf komma drei null",
        "0,05": "null komma null fünf",
        "5,1%": "fünf komma eins Prozent",
        "1.234,50": "eintausendzweihundertvierunddreißig komma fünf null",
    }
    for source, expected in german_examples.items():
        assert german(source) == expected, source
    assert german("742,85") == "siebenhundertzweiundvierzig komma fünfundachtzig"
    assert german("1.234,56 €") == (
        "eintausendzweihundertvierunddreißig Euro und sechsundfünfzig Cent"
    )
    assert german("EUR 0,01") == "ein Cent"
    assert german("−€0,05") == "minus fünf Cent"
    assert german("€1,234") == "€1,234"
    assert german("1e3") == "eins mal zehn hoch drei"

    for normalizer in (french, german):
        for unsupported in (
            "2024-01-02",
            "5-2",
            "$12",
            "01",
        ):
            assert normalizer(unsupported) == unsupported

    from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer
    from hyperion.text_norm.german_text_normalizer import GermanTextNormalizer
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer

    assert SpanishTextNormalizer()("−12,30%") == (
        "menos doce coma tres cero por ciento"
    )
    assert FrenchTextNormalizer()("−12,30 %") == (
        "moins douze virgule trois zéro pour cent"
    )
    assert FrenchTextNormalizer()("Prix: €1,50") == (
        "prix un euro et cinquante centimes"
    )
    assert GermanTextNormalizer()("−12,30 %") == "minus zwölf komma drei null prozent"
    assert GermanTextNormalizer()("Preis: €1,234.56") == "preis €1,234.56"


def test_italian_portuguese_and_dutch_decimal_sign_and_percent() -> None:
    """Check the shared parser with three independently configured renderers."""
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    italian = ItalianDigitsToWordsNumberNormalizer()
    assert italian("−12,30") == "meno dodici virgola tre zero"
    assert italian("0,05") == "zero virgola zero cinque"
    assert italian("5,1%") == "cinque virgola uno per cento"
    assert italian("23,42") == "ventitré virgola quarantadue"
    assert italian("1.234,56") == "milleduecentotrentaquattro virgola cinquantasei"
    assert italian("19,015") == "diciannove virgola zero uno cinque"
    assert italian("1000000000") == "un miliardo"
    assert italian("999999999999") == (
        "novecentonovantanove miliardi, novecentonovantanove milioni, "
        "novecentonovantanovemilanovecentonovantanove"
    )
    for source, expected in {
        "€1,50": "un euro e cinquanta centesimi",
        "EUR 0,05": "cinque centesimi",
        "1.234,56 EUR": "milleduecentotrentaquattro euro e cinquantasei centesimi",
        "−€0,01": "meno un centesimo",
        "€1,234": "€1,234",
        "EUR 12.50": "EUR 12.50",
        "+€4,00": "più quattro euro",
    }.items():
        assert italian(source) == expected, source

    portuguese = PortugueseDigitsToWordsNumberNormalizer()
    assert portuguese("−12,30") == "menos doze vírgula três zero"
    assert portuguese("0,05") == "zero vírgula zero cinco"
    assert portuguese("5,1%") == "cinco vírgula um por cento"
    assert portuguese("1.234,56") == (
        "mil e duzentos e trinta e quatro vírgula cinquenta e seis"
    )
    assert portuguese("3,14") == "três vírgula catorze"
    for source, expected in {
        "12,50 €": "doze euros e cinquenta cêntimos",
        "EUR 0,05": "cinco cêntimos",
        "−€0,01": "menos um cêntimo",
        "€1,234": "€1,234",
        "R$12,50": "doze reais e cinquenta centavos",
    }.items():
        assert portuguese(source) == expected, source
    brazilian_portuguese = PortugueseDigitsToWordsNumberNormalizer("pt-BR")
    assert brazilian_portuguese("€12,50") == ("doze euros e cinquenta centavos de euro")

    dutch = DutchDigitsToWordsNumberNormalizer()
    assert dutch("−12,30") == "min twaalf komma drie nul"
    assert dutch("0,05") == "nul komma nul vijf"
    assert dutch("5,1%") == "vijf komma een procent"
    assert dutch("1.234,56") == "duizendtweehonderdvierendertig komma zesenvijftig"
    assert dutch("1,56") == "een komma zesenvijftig"
    assert dutch("1000000000") == "een miljard"
    assert dutch("999999999999") == (
        "negenhonderdnegenennegentig miljard negenhonderdnegenennegentig "
        "miljoen negenhonderdnegenennegentigduizendnegenhonderdnegenennegentig"
    )

    assert italian("12€") == "dodici euro"
    assert portuguese("12€") == "doze euros"
    assert dutch("12€") == "twaalf euro"
    assert italian("1e3") == "uno per dieci elevato a tre"
    assert portuguese("1e3") == "um vezes dez elevado a três"
    assert dutch("1e3") == "een maal tien tot de macht drie"
    for normalizer in (italian, portuguese, dutch):
        for unsupported in ("5-2", "$12", "01"):
            assert normalizer(unsupported) == unsupported

    from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer
    from hyperion.text_norm.italian_text_normalizer import ItalianTextNormalizer
    from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer

    assert ItalianTextNormalizer()("−12,30%") == (
        "meno dodici virgola tre zero per cento"
    )
    assert ItalianTextNormalizer()("Prezzo: €12,50") == (
        "prezzo dodici euro e cinquanta centesimi"
    )
    assert PortugueseTextNormalizer(dialect="pt-BR")("−12,30%") == (
        "menos doze vírgula três zero por cento"
    )
    assert PortugueseTextNormalizer()("Preço: €12,50") == (
        "preço doze euros e cinquenta cêntimos"
    )
    assert PortugueseTextNormalizer(dialect="pt-BR")("Preço: €12,50") == (
        "preço doze euros e cinquenta centavos de euro"
    )
    assert DutchTextNormalizer()("−12,30%") == "min twaalf komma drie nul procent"


def test_yoruba_forward_parser_recognizes_sourced_postnominal_cardinals() -> None:
    """Check University of Texas examples and keep bare ``kan`` ambiguous."""
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaWordToDigitsNumberNormalizer,
    )

    normalize = YorubaWordToDigitsNumberNormalizer()
    # COERLL, Yorùbá Yé Mi, ch. 2, p. 66, independently lists these forms in
    # its complete 0–40 table. Preserve their orthographic distinctions by
    # mapping only these numeric aliases.
    coerll_zero_to_forty = {
        "òdo": "0",
        "eéjì": "2",
        "ẹ̀ta": "3",
        "ẹ̀rin": "4",
        "aárùnún": "5",
        "ẹ̀fà": "6",
        "eéje": "7",
        "ẹ̀jọ": "8",
        "ẹ̀sànán": "9",
        "ẹ̀wàá": "10",
        "oókànlá": "11",
        "eéjìlá": "12",
        "ẹ̀tàlá": "13",
        "ẹ̀rìnlá": "14",
        "aárùnúndínlógún": "15",
        "ẹ̀rìndínlógún": "16",
        "ẹ̀tàdínlógún": "17",
        "eéjìdínlógún": "18",
        "oókàndínlógún": "19",
        "ogún": "20",
        "oókànlélógún": "21",
        "eéjìlélógún": "22",
        "ẹ̀tàlélógún": "23",
        "ẹ̀rìnlélógún": "24",
        "aárùnúndínlọgbọ̀n": "25",
        "ẹ̀rìndínlọgbọ̀n": "26",
        "ẹ̀tàdínlọgbọ̀n": "27",
        "eéjìdínlọgbọ̀n": "28",
        "oókàndínlọgbọ̀n": "29",
        "ọgbọ̀n": "30",
        "oókànlélọgbọ̀n": "31",
        "eéjìlélọgbọ̀n": "32",
        "ẹ̀tàlélọgbọ̀n": "33",
        "ẹ̀rìnlélọgbọ̀n": "34",
        "aárùnúndínlógójì": "35",
        "ẹ̀rìndínlógójì": "36",
        "ẹ̀tàdínlógójì": "37",
        "eéjìdínlógójì": "38",
        "oókàndínlógójì": "39",
        "ogójì": "40",
    }
    for words, digits in coerll_zero_to_forty.items():
        assert normalize(words) == digits, words
    # The table's isolated ``oókan`` means one, but bare one forms are
    # contextually ambiguous in transcripts and remain unchanged.
    assert normalize("oókan") == "oókan"

    examples = {
        "òdo": "0",  # COERLL Yorùbá Yé Mi, ch. 3, p. 73.
        "ogún": "20",
        "ogójì": "40",
        "àádọ́ta": "50",
        "ọgọ́rùn-ún": "100",
        # COERLL, Yorùbá Yé Mi, ch. 3, p. 73 lists 41–49 explicitly,
        # including the shift from additive to subtractive forms.
        "oókànlélógójì": "41",
        "eéjìlélógójì": "42",
        "ẹ̀tàlélógójì": "43",
        "ẹ̀rìnlélógójì": "44",
        # COERLL, Yorùbá Yé Mi, ch. 3, p. 73, also indexes 44 as
        # ``ẹ̀ẹ́rìnlélógójì``; canonicalize the sourced counting-form variant.
        "ẹ̀ẹ́rìnlélógójì": "44",
        "aárùnúndínláàádọ́ta": "45",
        "ẹ̀rìndínláàádọ́ta": "46",
        "ẹ̀tàdínláàádọ́ta": "47",
        "eéjìdínláàádọ́ta": "48",
        "oókàndínláàádọ́ta": "49",
        "Ìwé mẹ́ta ni ó wà lóríi tábìlì": "Ìwé 3 ni ó wà lóríi tábìlì",
        "àga méjì": "àga 2",
        "ìwé mẹ́tàlá": "ìwé 13",
        "ọmọ mẹ́tàdínlógún": "ọmọ 17",
        "àga kan": "àga 1",
        # Akinadé & Ọdẹ́jọbí (2014), Table 12. These exercise the cited
        # computational model's finite examples; they do not imply that each
        # generated phrase is common in contemporary speech.
        "ọgọ́sán ó lé méjì": "182",
        "ọgọ́sán ó lé méje": "187",
        "irinwó ó dín márùndínlógójí": "365",
        "ẹgbẹ̀ta ó dín márùn-ún": "595",
        "ọ̀tàlélẹgbẹ̀ta ó lé mẹfà": "666",
        "òjìdínlẹ́gbẹ̀rin": "760",
        "ẹ̀ẹ̀dẹ́gbẹ̀rin ó lé mẹ́tàdínlọ́gọ́rin": "777",
        "ẹgbẹ̀rin ó lé márùndínlógún": "815",
        "òjìlélẹ́gbẹ̀rin": "840",
        "ẹ̀ẹ̀dẹ́gbẹ̀rún ó lé márùn-ún": "905",
        "òjìlélẹ́gbẹ̀fà ó lé méje": "1247",
        "ọgbọ̀n ọ̀kẹ́": "600000",
        # Akinadé & Ọdẹ́jọbí (2014), §2.3: source-attested alternative
        # additive and compact expressions for 220, plus multiplicative 40k.
        "igba ó lé ogún": "220",
        "okòólérúgba": "220",
        "ọ̀kẹ́ méjì": "40000",
        # Akinadé & Ọdẹ́jọbí (2014), Figure 20, gives this complete
        # multiplicative/subtractive/additive parse for 19,669. This is a
        # finite sourced recognition example, not a claim that all forms
        # generated by their model are common contemporary usage.
        "ọ̀kẹ́ kan ó dín òjìlélọ̀dúnrún ó lé mẹ́sàn-án": "19669",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    # COERLL, Yorùbá Yé Mi, ch. 10, lists ordinal kẹta and explains that the
    # initial /i/ is deleted in this attributive position.
    assert normalize("ọ̀kẹ́ kan kẹta") == "ọ̀kẹ́ kan kẹta"

    decomposed_compound = unicodedata.normalize("NFD", "eéjìdínlógún")
    assert normalize(decomposed_compound) == "18"
    # Tone and underdot marks are meaningful; an unmarked spelling is not an
    # implicit alias for the sourced, marked form.
    assert normalize("eji") == "eji"

    assert normalize("kan") == "kan"
    assert normalize("ìwé. kan") == "ìwé. kan"
    assert normalize("ọ̀kan") == "ọ̀kan"
    assert normalize("oókan") == "oókan"
    # Settemilalingue gives ``Ọ̀kan ni`` for naming one; COERLL, ch. 2,
    # pp. 67–68, uses ``oókan`` for one in arithmetic examples.
    assert normalize("Ọ̀kan ni") == "1 ni"
    assert normalize("Oókan àti oókan jẹ́ eéjì.") == "1 àti 1 jẹ́ 2."
    # A source-listed verb phrase can be written without tone marks in ASR
    # output; do not mistake its verb ``kan`` for post-nominal “one”.
    assert normalize("Má ṣe fọwọ kan!") == "Má ṣe fọwọ kan!"
    assert normalize("Má ṣe fọwọ kan ilẹ̀!") == "Má ṣe fọwọ kan ilẹ̀!"
    # Slash-separated cardinal words can be ratios or fractions, which this
    # normalizer does not interpret. Preserve both operands rather than
    # partially converting the unsupported expression.
    assert normalize("mẹ́ta / mẹ́rin") == "mẹ́ta / mẹ́rin"
    decomposed_zero = unicodedata.normalize("NFD", "òdo")
    assert normalize(decomposed_zero) == "0"


def test_french_forward_parser_uses_explicit_grammar_and_preserves_boundaries() -> None:
    """Check sourced French forms, hyphenation, and ambiguous articles."""
    from hyperion.text_norm.french_number_normalizer import (
        FrenchWordToDigitsNumberNormalizer,
    )

    normalize = FrenchWordToDigitsNumberNormalizer()
    examples = {
        "zéro": "0",
        "seize": "16",
        "dix-sept": "17",
        "vingt et un": "21",
        "quatre-vingt-un": "81",
        "cent-trois": "103",
        "soixante et onze": "71",
        "soixante-dix-sept": "77",
        "soixante-dix-huit": "78",
        "soixante-dix-neuf": "79",
        "septante": "70",
        "septante et un": "71",
        "septante-deux": "72",
        "septante-huit": "78",
        "huitante-deux": "82",
        "huitante et un": "81",
        "octante": "80",
        "nonante": "90",
        "nonante et un": "91",
        "nonante-cinq": "95",
        "nonante-sept": "97",
        "quatre-vingt-dix-sept": "97",
        "huit cent nonante-sept": "897",
        "deux cent": "200",
        "deux cents": "200",
        "deux cent vingt et un": "221",
        "mille trois": "1003",
        "quatre-mille-deux-cent-vingt-et-un": "4221",
        "un million deux cent mille trois": "1200003",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    for malformed in ("huitante-un", "quatre cent huitante-un"):
        assert normalize(malformed) == malformed

    assert normalize("Un chat et deux chiens.") == "Un chat et 2 chiens."
    assert normalize("Il a soixante-dix-sept ans.") == "Il a 77 ans."
    assert normalize("deux livres") == "2 livres"
    assert normalize("j'ai lu deux livres") == "j'ai lu 2 livres"
    assert normalize("une maison") == "une maison"
    assert normalize("un deux") == "un deux"
    assert normalize("janvier. deux") == "janvier. 2"
    assert normalize("janvier, deux") == "janvier, deux"
    assert normalize("million") == "million"
    assert normalize("millions") == "millions"
    assert normalize("cent zéro") == "cent zéro"
    assert normalize("vingt et deux") == "vingt et deux"
    for malformed_plural in (
        "cents",
        "cents un",
        "deux cents un",
        "deux cents vingt",
        "quatre-vingts-un",
        "quatre-vingts dix-sept",
    ):
        assert normalize(malformed_plural) == malformed_plural
    for noun_count_expression in (
        "un cent",
        "une cent",
        "un cent de personnes",
        "un cent deux",
        "un mille",
        "une mille",
        "un mille de personnes",
        "un mille deux",
    ):
        assert normalize(noun_count_expression) == noun_count_expression
    assert normalize("cent deux") == "102"
    assert normalize("mille deux") == "1002"
    # The OQLF lists ``les trois quarts`` as a fraction; do not normalize only
    # its numerator when the fractional construction is outside our scope.
    assert normalize("les trois quarts") == "les trois quarts"
    assert normalize("trois quarts de la population") == "trois quarts de la population"
    # The Académie française says ``cent`` and ``vingt`` lose plural -s
    # before another number, including ``mille``; plural is valid before the
    # scale noun ``million``.
    assert normalize("deux cent mille") == "200000"
    assert normalize("quatre-vingt mille") == "80000"
    assert normalize("deux cents millions") == "200000000"
    assert normalize("quatre-vingts millions") == "80000000"
    assert normalize("deux cents mille") == "deux cents mille"
    assert normalize("quatre-vingts mille") == "quatre-vingts mille"
    # Arithmetic is outside cardinal conversion; preserve every operand.
    for unsupported in (
        "deux plus trois égale cinq",
        "dix moins trois font sept",
        "deux fois trois font six",
        "six divisé par deux égale trois",
        "deux + trois",
        "֏deux",
        "deux∑",
        "− deux",
        "deux €",
        "deux %",
        "deux livres sterling",
        "deux livres cinquante",
        "deux livres cinquante pence",
        "deux livres sterling cinquante",
        "deux yuans cinquante",
        "deux yens cinquante",
        "deux pesos cinquante",
        "deux roubles cinquante",
        "deux roupies cinquante",
        "deux dinars cinquante",
        "deux francs suisses cinquante",
        "un milliard",
        "deux milliards",
        "un milliard deux",
        "deux billions trois cent mille",
        "un trillion",
        "dix quadrillions",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("deux livres. cinquante") == "2 livres. 50"


def test_german_forward_parser_uses_explicit_compounds_and_preserves_articles() -> None:
    """Check sourced German compounds, scales, and article ambiguity."""
    from hyperion.text_norm.german_number_normalizer import (
        GermanWordToDigitsNumberNormalizer,
    )

    normalize = GermanWordToDigitsNumberNormalizer()
    examples = {
        "null": "0",
        "elf": "11",
        "dreißig": "30",
        "einundzwanzig": "21",
        "vierunddreißig": "34",
        "fünfundsiebzig": "75",
        "einhundert": "100",
        "dreihundertfünfundvierzig": "345",
        # LEO §2.1.2.9.1.f allows optional ``und`` before a final ``eins``.
        "hundertundeins": "101",
        "zweihundertundeins": "201",
        "elfhundert": "1100",
        "zwölfhundert": "1200",
        "neunzehnhundertfünfundsechzig": "1965",
        "eintausend": "1000",
        "tausendundeins": "1001",
        "zweitausendundeins": "2001",
        "zweitausenddreihundertfünfundvierzig": "2345",
        "eine Million": "1000000",
        "zwei Millionen": "2000000",
        "eine Milliarde": "1000000000",
        "zwei Milliarden": "2000000000",
        "neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig": "999999999999",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("Ein Hund hat zwei Katzen.") == "Ein Hund hat 2 Katzen."
    assert normalize("ein zwei") == "ein zwei"
    assert normalize("ein") == "ein"
    for unsupported_hundred_compound in (
        "zehnhundert",
        "zwanzighundert",
        "elfhunderttausend",
    ):
        assert normalize(unsupported_hundred_compound) == unsupported_hundred_compound
    assert normalize("einhundert null") == "einhundert null"
    # Duden gives spelled clock readings such as ``zwei Uhr`` and ``halb
    # acht``. Keep clock and duration expressions intact, but normalize
    # independent cardinal expressions separated by ordinary text/conjunctions.
    for unsupported_time in (
        "um zwei Uhr",
        "es ist zwölf Uhr",
        "halb acht",
        "fünf vor acht",
        "viertel nach acht",
        "fünf Minuten später",
        "zwei Stunden und fünf Minuten",
        "vor fünf Tagen",
    ):
        assert normalize(unsupported_time) == unsupported_time
    assert normalize("fünf. vor. acht") == "5. vor. 8"
    assert normalize("acht. nach. fünf") == "8. nach. 5"
    for unsupported_arithmetic in (
        "zwei plus drei ist gleich fünf",
        "zehn minus drei gleich sieben",
        "zwei mal drei ist gleich sechs",
        "sechs geteilt durch zwei ist gleich drei",
        "zwei + drei",
        "− zwei",
        "zwei €",
        "zwei %",
    ):
        assert normalize(unsupported_arithmetic) == unsupported_arithmetic
    assert normalize("zwei Bücher und drei Stifte") == "2 Bücher und 3 Stifte"
    assert normalize("zwei und drei") == "2 und 3"
    for malformed_scale in (
        "ein Million",
        "zwei Million",
        "Million",
        "Millionen",
        "zwei Milliarde",
        "ein Milliarden",
    ):
        assert normalize(malformed_scale) == malformed_scale


def test_bengali_forward_parser_uses_lakh_crore_cardinal_grammar() -> None:
    """Check independently documented Bengali forms and scale composition."""
    from hyperion.text_norm.bengali_number_normalizer import (
        BengaliWordToDigitsNumberNormalizer,
    )

    normalize = BengaliWordToDigitsNumberNormalizer()
    examples = {
        "শূন্য": "0",
        "এক": "এক",  # Also a determiner without a numeric context.
        "দুই": "2",
        "তিন": "3",
        "পাঁচ": "5",
        "ছয়": "6",
        "এগারো": "11",
        "চৌদ্দ": "14",
        "আঠারো": "18",
        "ঊনিশ": "19",
        "বিশ": "20",
        "একুশ": "21",
        "আঠাশ": "28",
        "ত্রিশ": "30",
        "ঊনচল্লিশ": "39",
        "চল্লিশ": "40",
        "পঞ্চাশ": "50",
        "ষাট": "60",
        "সত্তর": "70",
        "আশি": "80",
        "নব্বই": "90",
        "একশো": "100",
        "একশ": "100",
        "দুইশো": "200",
        "দুইশ": "200",
        "তিনশ": "300",
        "নয়শ নয়": "909",
        "একশত": "100",
        "এক শত": "100",
        "দুই শত": "200",
        "তিন শত বত্রিশ": "332",
        "তিনশো পাঁচ": "305",
        "একশো শূন্য": "একশো শূন্য",
        "তিনশো শূন্য": "তিনশো শূন্য",
        "শত": "শত",
        "এক শত শূন্য": "এক শত শূন্য",
        "এক হাজার": "1000",
        "এক হাজার শূন্য": "এক হাজার শূন্য",
        "এক লাখ": "100000",
        "এক লক্ষ": "100000",
        "দশ লাখ": "1000000",
        "এক কোটি": "10000000",
        "বারো লাখ চৌত্রিশ হাজার পাঁচশো সাতষট্টি": "1234567",
        "একশো কোটি": "একশো কোটি",  # Beyond this class's 99-crore limit.
        "নিরানব্বই কোটি নিরানব্বই লাখ নিরানব্বই হাজার নয়শ নিরানব্বই": ("999999999"),
        "দুই জন এসেছেন।": "2 জন এসেছেন।",
        "দুজন লোক এসেছেন।": "2জন লোক এসেছেন।",
        "দু জন লোক এসেছেন।": "2 জন লোক এসেছেন।",
        "দুটা বই": "2টা বই",
        "দুটি বই": "2টি বই",
        "দুখানা মুখ": "2খানা মুখ",
        # The cited FSI hyphens label classifier morphemes; they do not
        # establish these as hyphenated Bengali spellings.
        "দু-টা": "দু-টা",
        "দু-টি": "দু-টি",
        "দু-জন": "দু-জন",
        "দু": "দু",  # The short form is accepted only before a classifier.
        "দু বই": "দু বই",
        "দু হাজার": "দু হাজার",
        "দুই শত জন এসেছেন।": "200 জন এসেছেন।",
        "দুই শতজন এসেছেন।": "200জন এসেছেন।",
        "তিনটি বই": "3টি বই",
        "একটি বই": "একটি বই",  # Can mean either "one book" or "a book".
        "একজন লোক": "একজন লোক",  # The same numeral-classifier ambiguity applies.
        "এক বই": "এক বই",
        "কুড়ি": "20",
        "কুড়ি": "20",  # Decomposed Unicode spelling canonicalizes to the same alias.
        "প্রথম দিন": "প্রথম দিন",
        "দুই, তিন": "2, 3",
        "একশো প্রথম": "একশো প্রথম",
        "দুই লাখ দ্বিতীয়": "দুই লাখ দ্বিতীয়",
        "দুই হাজার তৃতীয়": "দুই হাজার তৃতীয়",
        "এক কোটি দশম": "এক কোটি দশম",
        "একশো পঞ্চম": "একশো পঞ্চম",
        "একশো বই": "100 বই",
        "মার্চ. পাঁচ": "মার্চ. 5",
        "দুই তিন": "দুই তিন",  # Adjacent independent cardinals are ambiguous.
        "এক হাজার দুই লাখ": "এক হাজার দুই লাখ",  # Ascending scale order is invalid.
        "পাঁচ দশমিক তিন": "পাঁচ দশমিক তিন",
        "পাঁচ শতাংশ": "পাঁচ শতাংশ",
        "এক হাজার টাকা": "এক হাজার টাকা",
        "দুই + তিন": "দুই + তিন",
        "দুই+তিন=পাঁচ": "দুই+তিন=পাঁচ",
        "দুই যোগ তিন সমান পাঁচ": "দুই যোগ তিন সমান পাঁচ",
        "দুই বিয়োগ তিন": "দুই বিয়োগ তিন",
        "দুই গুণ তিন": "দুই গুণ তিন",
        "মাইনাস দুই": "মাইনাস দুই",
        "ঋণাত্মক দুই": "ঋণাত্মক দুই",
        "দুই/তিন": "দুই/তিন",
        "দুই%": "দুই%",
        "₹দুই": "₹দুই",
        "₽দুই": "₽দুই",
        "দুই₽": "দুই₽",
        "֏দুই": "֏দুই",
        "দুই∑": "দুই∑",
        "দুই٪": "দুই٪",
        "দুই ও তিন": "2 ও 3",
        "দুই মার্চ": "দুই মার্চ",
        "জানুয়ারি দুই": "জানুয়ারি দুই",
        "দুই হাজার চব্বিশ সালের দুই মার্চ": "দুই হাজার চব্বিশ সালের দুই মার্চ",
        "দুই হাজার চব্বিশ সন": "দুই হাজার চব্বিশ সন",
        "সন দুই হাজার চব্বিশ": "সন দুই হাজার চব্বিশ",
        "দুই তারিখে": "দুই তারিখে",
        "পাঁচটা বাজে": "পাঁচটা বাজে",
        "সাড়ে পাঁচটা": "সাড়ে পাঁচটা",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words


def test_bengali_forward_parser_matches_omniglot_cardinal_forms() -> None:
    """Check Bengali lexical forms and hundreds listed in Omniglot's table."""
    from hyperion.text_norm.bengali_number_normalizer import (
        BengaliWordToDigitsNumberNormalizer,
    )

    normalize = BengaliWordToDigitsNumberNormalizer()
    omniglot_zero_to_fifty = (
        "শুন্য",
        "এক",
        "দুই",
        "তিন",
        "চার",
        "পাঁচ",
        "ছয়",
        "সাত",
        "আট",
        "নয়",
        "দশ",
        "এগারো",
        "বারো",
        "তেরো",
        "চৌদ্দ",
        "পনেরো",
        "ষোল",
        "সতেরো",
        "আঠারো",
        "ঊনিশ",
        "বিশ",
        "একুশ",
        "বাইশ",
        "তেইশ",
        "চব্বিশ",
        "পঁচিশ",
        "ছাব্বিশ",
        "সাতাশ",
        "আঠাশ",
        "ঊনত্রিশ",
        "ত্রিশ",
        "একত্রিশ",
        "বত্রিশ",
        "তেত্রিশ",
        "চৌত্রিশ",
        "পঁয়ত্রিশ",
        "ছত্রিশ",
        "সাইত্রিশ",
        "আটত্রিশ",
        "ঊনচল্লিশ",
        "চল্লিশ",
        "একচল্লিশ",
        "বিয়াল্লিশ",
        "তেতাল্লিশ",
        "চুয়াল্লিশ",
        "পঁয়তাল্লিশ",
        "ছেচল্লিশ",
        "সাতচল্লিশ",
        "আটচল্লিশ",
        "ঊনপঞ্চাশ",
        "পঞ্চাশ",
    )
    for value, words in enumerate(omniglot_zero_to_fifty):
        expected = "এক" if value == 1 else str(value)
        assert normalize(words) == expected, (value, words)

    for value, words in (
        (60, "ষাট"),
        (70, "সত্তর"),
        (80, "আশি"),
        (90, "নব্বই"),
        (100, "একশো"),
        (200, "দুইশো"),
        (300, "তিনশো"),
        (400, "চারশো"),
        (500, "পাঁচশো"),
        (600, "ছয়শো"),
        (700, "সাতশো"),
        (800, "আটশো"),
        (900, "নয়শো"),
    ):
        assert normalize(words) == str(value), (value, words)


def test_greek_forward_parser_uses_sourced_cardinals_and_sentence_boundaries() -> None:
    """Check Greek cardinal agreement, scales, and sentence-local context.

    Cardinal examples follow the Modern Greek numerals grammar and the Greek
    national school grammar's number tables. Those sources distinguish
    cardinal, ordinal, gender, thousand, million, and billion forms.
    """
    from hyperion.text_norm.greek_number_normalizer import (
        GreekWordToDigitsNumberNormalizer,
    )

    normalize = GreekWordToDigitsNumberNormalizer()
    cases = {
        "μηδέν": "0",
        "δύο": "2",
        "τρία παιδιά": "3 παιδιά",
        "τέσσερα βιβλία": "4 βιβλία",
        "δεκατρία": "13",
        "δεκαεννιά": "19",
        "είκοσι ένα": "21",
        "τριάντα εφτά": "37",
        "ενενήντα εννιά": "99",
        "εκατό": "100",
        "εκατόν τριάντα ένα": "131",
        "διακόσια τριάντα δύο": "232",
        "χίλια πεντακόσια τριάντα οχτώ": "1538",
        "δύο χιλιάδες πεντακόσια": "2500",
        "τριακόσιες πενήντα χιλιάδες": "350000",
        "ένα εκατομμύριο διακόσιες χιλιάδες": "1200000",
        "δύο εκατομμύρια": "2000000",
        "τρία δισεκατομμύρια": "3000000000",
        "δύο + τρία": "δύο + τρία",
        "πρώτος": "πρώτος",
        "μείον δύο": "μείον δύο",
        "δύο. η ώρα": "2. η ώρα",
        "μείον. δύο": "μείον. 2",
        "Ιανουαρίου. δύο": "Ιανουαρίου. 2",
        "μείον, δύο": "μείον, δύο",
        "δύο. Ιανουαρίου": "2. Ιανουαρίου",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source


def test_forward_parsers_preserve_unicode_currency_and_math_symbols() -> None:
    """Do not partially convert unsupported expressions around Unicode symbols."""
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.chinese_number_normalizer import (
        ChineseWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.czech_number_normalizer import (
        CzechWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.danish_number_normalizer import (
        DanishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.french_number_normalizer import (
        FrenchWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.german_number_normalizer import (
        GermanWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.greek_number_normalizer import (
        GreekWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.japanese_number_normalizer import (
        JapaneseWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.khmer_number_normalizer import (
        KhmerWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.korean_number_normalizer import (
        KoreanWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.lao_number_normalizer import LaoWordToDigitsNumberNormalizer
    from hyperion.text_norm.latin_number_normalizer import (
        LatinWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.lithuanian_number_normalizer import (
        LithuanianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.luxembourgish_number_normalizer import (
        LuxembourgishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.polish_number_normalizer import (
        PolishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.romanian_number_normalizer import (
        RomanianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.russian_number_normalizer import (
        RussianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.serbian_number_normalizer import (
        SerbianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.sinhala_number_normalizer import (
        SinhalaWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.slovak_number_normalizer import (
        SlovakWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.thai_number_normalizer import (
        ThaiWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.tibetan_number_normalizer import (
        TibetanWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.ukrainian_number_normalizer import (
        UkrainianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.urdu_number_normalizer import (
        UrduWordToDigitsNumberNormalizer,
    )

    cases = (
        (BashkirWordToDigitsNumberNormalizer(), "ике"),
        (ChineseWordToDigitsNumberNormalizer(), "三", "3"),
        (CzechWordToDigitsNumberNormalizer(), "dva"),
        (DanishWordToDigitsNumberNormalizer(), "to"),
        (FrenchWordToDigitsNumberNormalizer(), "deux"),
        (GermanWordToDigitsNumberNormalizer(), "zwei"),
        (GreekWordToDigitsNumberNormalizer(), "δύο"),
        (JapaneseWordToDigitsNumberNormalizer(), "二"),
        (KhmerWordToDigitsNumberNormalizer(), "ពីរ"),
        (LatinWordToDigitsNumberNormalizer(), "viginti duo", "22"),
        (LaoWordToDigitsNumberNormalizer(), "ສອງ"),
        # Bare 이 is also the common demonstrative determiner.
        (KoreanWordToDigitsNumberNormalizer(), "이", "이"),
        (LithuanianWordToDigitsNumberNormalizer(), "du"),
        (LuxembourgishWordToDigitsNumberNormalizer(), "zwee"),
        (MacedonianWordToDigitsNumberNormalizer(), "два"),
        (PolishWordToDigitsNumberNormalizer(), "dwa"),
        (RomanianWordToDigitsNumberNormalizer(), "doi"),
        (RussianWordToDigitsNumberNormalizer(), "два"),
        (SerbianWordToDigitsNumberNormalizer(), "два"),
        (SinhalaWordToDigitsNumberNormalizer(), "දෙක"),
        (SlovakWordToDigitsNumberNormalizer(), "dva"),
        (SpanishWordToDigitsNumberNormalizer(), "dos"),
        (ThaiWordToDigitsNumberNormalizer(), "สอง"),
        (TibetanWordToDigitsNumberNormalizer(), "གཉིས"),
        (UkrainianWordToDigitsNumberNormalizer(), "два"),
        (UrduWordToDigitsNumberNormalizer(), "دو"),
    )
    for case in cases:
        normalize, word = case[:2]
        expected = case[2] if len(case) == 3 else "2"
        assert normalize(word) == expected, type(normalize)
        for expression in (f"֏{word}", f"{word}∑"):
            assert normalize(expression) == expression, (type(normalize), expression)


def test_burmese_forward_parser_uses_attested_forms_and_symbol_boundaries() -> None:
    """Check Omniglot and Cornyn cardinals, classifiers, and unsupported spans."""
    from hyperion.text_norm.burmese_number_normalizer import (
        BurmeseWordToDigitsNumberNormalizer,
    )

    normalize = BurmeseWordToDigitsNumberNormalizer()
    examples = {
        "သုည": "0",
        "ဆယ်": "10",
        "တစ်ဆယ်တစ်": "11",
        "တစ်ဆယ်နှစ်": "12",
        "ဆယ့်တစ်": "11",
        "နှစ်ဆယ်": "20",
        "နှစ်ဆယ့်တစ်": "21",
        "နှစ်ဆယ့်နှစ်": "22",
        # Cornyn §134 gives these representative unit-plus-tens forms.
        "ငါးဆယ့်ခုနစ်": "57",
        "ခြောက်ဆယ့်ရှစ်": "68",
        "ခုနစ်ဆယ့်ကိုး": "79",
        "ရှစ်ဆယ့်တစ်": "81",
        "ကိုးဆယ့်နှစ်": "92",
        "ခြောက်ဆယ့်": "60",
        "ရာ": "100",
        "ရာ သုည": "ရာ သုည",
        # Burmese numerals, "Ten to a million" gives the spelling contrast
        # in 300/301 and the complete 1,234,567 place-value expression.
        # Cornyn §136 independently lists these hundreds-plus-remainder forms.
        "တစ်ရာ့တစ်": "101",
        "နှစ်ရာ့နှစ်": "202",
        "သုံးရာ့ သုံးဆယ်": "330",
        "ငါးရာ့ ငါးဆယ့် ငါး": "555",
        "ခြောက်ရာ့ ခုနစ်ဆယ့် ရှစ်": "678",
        "သုံးရာ": "300",
        "သုံးရာ့တစ်": "301",
        "တစ်သန်း နှစ်သိန်း သုံးသောင်း လေးထောင့် ငါးရာ့ ခြောက်ဆယ့် ခုနစ်": "1234567",
        "ငါးရာ့": "500",
        # Units with classifier ခု are independently listed by Cornyn §141;
        # spelling stays the same while the classifier disambiguates a count.
        "တစ်ခု": "1ခု",
        "နှစ်ယောက်မြောက်": "နှစ်ယောက်မြောက်",
        "နှစ်ယောက် မြောက်သောသား": "နှစ်ယောက် မြောက်သောသား",
        "သုံးခုမြောက်သောအရာ": "သုံးခုမြောက်သောအရာ",
        "တစ်သောင်း": "10000",
        "တစ်သိန်း": "100000",
        "တစ်သန်း": "1000000",
        # AsiaPearl's Burmese number guide independently lists 1.5M and 1.8M
        # as teen coefficients before သိန်း, and places သိန်း before 20+.
        "ဆယ့်ငါးသိန်း": "1500000",
        "ဆယ့်ရှစ်သိန်း": "1800000",
        "သိန်းနှစ်ဆယ်": "2000000",
        "သိန်းလေးဆယ်": "4000000",
        "ဆယ့်ငါးသောင်း": "ဆယ့်ငါးသောင်း",
        "ဆယ့်ငါးထောင်": "ဆယ့်ငါးထောင်",
        "သိန်းတစ်ရာ": "သိန်းတစ်ရာ",
        # Cornyn §138 independently lists 1,001, 1,100, 1,101, and 1,944,
        # including the low-tone thousand form followed by a remainder.
        "တစ်ထောင်တစ်": "1001",
        "ထောင်တစ်": "1001",
        "တစ်ထောင်ရာ": "1100",
        "ထောင်ရာ": "1100",
        "တစ်ထောင်တစ်ရာ့တစ်": "1101",
        "တစ်ထောင်ကိုးရာ့လေးဆယ့်လေး": "1944",
        "ထောင့်တစ်": "1001",
        "သုံးခု": "3ခု",
        "လေးခု": "4ခု",
        "ငါးခု": "5ခု",
        "ခြောက်ခု": "6ခု",
        "ခုနစ်ခု": "7ခု",
        "ရှစ်ခု": "8ခု",
        "ကိုးခု": "9ခု",
        "နှစ်ယောက်": "2ယောက်",
        "နှစ်ခွက်": "2ခွက်",
        "နှစ်ခု": "2ခု",
        # Cornyn §97 explicitly gives ``ခွက် နှစ်လုံး`` (“two cups”).
        "ခွက် နှစ်လုံး": "ခွက် 2လုံး",
        # Do not rewrite a Burmese numeral fragment inside an alphanumeric
        # token from another script.
        "abcသုံးခု": "abcသုံးခု",
        "နှစ်ဆယ့်သုံးx": "နှစ်ဆယ့်သုံးx",
        "နှစ်ဆယ့်သုံး漢": "နှစ်ဆယ့်သုံး漢",
        "နှစ်ဆယ့်သုံး\u0301": "နှစ်ဆယ့်သုံး\u0301",
        "နှစ်ခုx": "နှစ်ခုx",
        "နှစ်ခု漢": "နှစ်ခု漢",
        "နှစ်ခု\u0301": "နှစ်ခု\u0301",
        "֏နှစ်ခု": "֏နှစ်ခု",
        "နှစ်ခု∑": "နှစ်ခု∑",
        "နှစ် ဒသမ သုံး": "နှစ် ဒသမ သုံး",
        "နှစ် ကျပ်": "နှစ် ကျပ်",
        "နှစ် ရာခိုင်နှုန်း": "နှစ် ရာခိုင်နှုန်း",
        "လေး နာရီ": "လေး နာရီ",
        "ဆယ့်ငါး မိနစ်": "ဆယ့်ငါး မိနစ်",
        "နှစ် နှစ်ကြာရင်": "နှစ် နှစ်ကြာရင်",
        # A failed numeric construction must not allow a trailing number word
        # to be converted out of the same whitespace-separated expression.
        "သုံးရာ့ သုည": "သုံးရာ့ သုည",
        # A nonnumeric word ends that malformed run; later counts are separate.
        "သုံးရာ့ မိသားစု နှစ်ခု": "သုံးရာ့ မိသားစု 2ခု",
        "ဇန်နဝါရီ ဆယ့်သုံး": "ဇန်နဝါရီ ဆယ့်သုံး",
        "ဆယ့်သုံး ဇန်နဝါရီ": "ဆယ့်သုံး ဇန်နဝါရီ",
        "တစ်": "တစ်",
        "တစ်ဆယ်သုံး": "တစ်ဆယ်သုံး",
        "နှစ်": "နှစ်",
        "သုံး": "သုံး",
        "ခုနစ်": "ခုနစ်",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for mixed in ("ဆယ်2", "2ဆယ်", "ဆယ်٢", "٢ဆယ်", "ဆယ်²", "²ဆယ်"):
        assert normalize(mixed) == mixed

    assert normalize("ငါးရာ့\n တစ်သောင်း") == "500\n 10000"


def test_assamese_forward_parser_uses_assamese_cardinal_grammar() -> None:
    """Check Assamese lexical forms, fused thousand, and lakh/crore scales."""
    from hyperion.text_norm.assamese_number_normalizer import (
        AssameseWordToDigitsNumberNormalizer,
    )

    normalize = AssameseWordToDigitsNumberNormalizer()
    examples = {
        "শূন্য": "0",
        "শূণ্য": "0",
        "এক": "এক",  # Also an indefinite determiner.
        "দুই": "2",
        "তিনি": "3",
        "ন": "ন",  # Also used as a negative prefix.
        "ন হাজাৰ": "9000",
        "তেইশ": "23",
        "সাতচল্লিশ": "47",
        "দহ": "10",
        "এঘাৰ": "11",
        "চৈধ্য": "14",
        "ঊনৈছ": "19",
        "বিছ": "20",
        "একৈছ": "21",
        "উনত্ৰিছ": "29",
        "ত্ৰিছ": "30",
        "ঊনচল্লিছ": "39",
        "চল্লিছ": "40",
        "ঊনপঞ্চাছ": "49",
        "পঞ্চাছ": "50",
        "উন্নষাঠী": "59",
        "ষাঠি": "60",
        "ঊনসত্তৰ": "69",
        "সত্তৰ": "70",
        "ঊনাশী": "79",
        "আশী": "80",
        "ঊননবৈ": "89",
        "নব্বৈ": "90",
        "নিৰান্নব্বৈ": "99",
        "এশ": "100",
        "দুশ": "200",
        "পাঁচশ": "500",
        "নশ নিৰান্নব্বৈ": "999",
        "এশ শূন্য": "এশ শূন্য",
        "দুশ শূন্য": "দুশ শূন্য",
        "এহাজাৰ": "1000",
        "এহাজাৰ শূন্য": "এহাজাৰ শূন্য",
        "এহাজাৰ এক": "1001",
        "এক হাজাৰ": "1000",  # Also attested in Assamese prose.
        "এক হাজাৰ শূন্য": "এক হাজাৰ শূন্য",
        "দুই হাজাৰ": "2000",
        # Omniglot lists these exact alternative scales, but not productive
        # multiplier grammar, so only the one forms are accepted.
        "এক অযুত": "10000",
        "এক নিযুত": "1000000",
        "দুই অযুত": "দুই অযুত",
        "দুই নিযুত": "দুই নিযুত",
        "এক লাখ": "100000",
        "দহ লাখ": "1000000",
        "এক কোটি": "10000000",
        "এশ কোটি": "এশ কোটি",  # Above the parser's 99-crore limit.
        "এক কোটি দুই লাখ": "10200000",
        "তেওঁৰ দুটা ঘৰ আছে।": "তেওঁৰ দুটা ঘৰ আছে।",  # Classifier compounds stay intact.
        "প্ৰথম দিন": "প্ৰথম দিন",
        "এশ প্ৰথম": "এশ প্ৰথম",
        "দুই হাজাৰ দ্বিতীয়": "দুই হাজাৰ দ্বিতীয়",
        "দুই লাখ তৃতীয়": "দুই লাখ তৃতীয়",
        "দুই হাজাৰ মানুহ": "2000 মানুহ",
        "দুই, তিনি": "2, 3",
        "দুই তিনি": "দুই তিনি",  # Adjacent independent numbers are ambiguous.
        "পাঁচ দশমিক তিনি": "পাঁচ দশমিক তিনি",
        "পাঁচ শতাংশ": "পাঁচ শতাংশ",
        "এক হাজাৰ টকা": "এক হাজাৰ টকা",
        "এক হাজাৰ ভতৰা": "1000 ভতৰা",
        "এক হাজাৰ দুশ সাতচল্লিশ জন": "1247 জন",
        "এক হাজাৰ তিনিশ তেইশজন": "এক হাজাৰ তিনিশ তেইশজন",
        "এক, দুই": "1, 2",
        "দুই, এক": "2, 1",
        "দুই, এক মানুহ": "2, এক মানুহ",
        "তেৰ জানুৱাৰী": "তেৰ জানুৱাৰী",
        "দুই বহাগ": "দুই বহাগ",
        "দুই চ’ত": "দুই চ’ত",
        "চ’ত দুই": "চ’ত দুই",
        "দুই তাৰিখে": "দুই তাৰিখে",
        "দুই হাজাৰ চৌব্বিছ চনত": "দুই হাজাৰ চৌব্বিছ চনত",
        "দুই বছৰ পাছত": "2 বছৰ পাছত",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words


def test_assamese_forward_parser_matches_omniglot_cardinal_table() -> None:
    """Validate Assamese lexical forms against Omniglot's 0–99 table."""
    from hyperion.text_norm.assamese_number_normalizer import (
        AssameseWordToDigitsNumberNormalizer,
    )

    normalize = AssameseWordToDigitsNumberNormalizer()
    omniglot_cardinals = (
        "শূণ্য",
        "এক",
        "দুই",
        "তিনি",
        "চাৰি",
        "পাঁচ",
        "ছয়",
        "সাত",
        "আঠ",
        "ন",
        "দহ",
        "এঘাৰ",
        "বাৰ",
        "তেৰ",
        "চৈধ্য",
        "পোন্ধৰ",
        "ষোল্ল",
        "সোতৰ",
        "ওঁঠৰ",
        "ঊনৈছ",
        "বিছ",
        "একৈছ",
        "বাইছ",
        "তেইছ",
        "চৌব্বিছ",
        "পঁচিছ",
        "ছাব্বিছ",
        "সাতাইছ",
        "আঁঠাইছ",
        "উনত্ৰিছ",
        "ত্ৰিছ",
        "একত্ৰিছ",
        "বত্ৰিছ",
        "তেত্ৰিছ",
        "চৌত্ৰিছ",
        "পয়ত্ৰিছ",
        "ছয়ত্ৰিছ",
        "সাতত্ৰিছ",
        "আঠত্ৰিছ",
        "ঊনচল্লিছ",
        "চল্লিছ",
        "একচল্লিছ",
        "বিয়ালিছ",
        "তিয়াল্লিছ",
        "চৌচল্লিছ",
        "পঞ্চল্লিছ",
        "ছয়চল্লিছ",
        "সাতচল্লিছ",
        "আঠচল্লিছ",
        "ঊনপঞ্চাছ",
        "পঞ্চাছ",
        "একাৱন্ন",
        "বাৱন্ন",
        "তেৱন্ন",
        "চৌৱন্ন",
        "পঁচপন্ন",
        "ছাপন্ন",
        "সাতাৱন্ন",
        "আঠাৱন্ন",
        "উন্নষাঠী",
        "ষাঠি",
        "এষষ্ঠি",
        "বাষষ্ঠি",
        "তেষষ্ঠি",
        "চৌষষ্ঠি",
        "পঁষষ্ঠি",
        "ছয়ষষ্ঠি",
        "সাতষষ্ঠি",
        "আঠষষ্ঠি",
        "ঊনসত্তৰ",
        "সত্তৰ",
        "এসত্তৰ",
        "বাসত্তৰ",
        "তেসত্তৰ",
        "চৌসত্তৰ",
        "পঁসত্তৰ",
        "ছয়সত্তৰ",
        "সাতসত্তৰ",
        "আঠসত্তৰ",
        "ঊনাশী",
        "আশী",
        "একাশী",
        "বিয়াশী",
        "তিৰাশী",
        "চৌৰাশী",
        "পঁচাশী",
        "ছিয়াশী",
        "সাতাশী",
        "আঠাশী",
        "ঊননবৈ",
        "নব্বৈ",
        "একান্নব্বৈ",
        "বিয়ান্নব্বৈ",
        "তিৰান্নব্বৈ",
        "চৌৰান্নব্বৈ",
        "পঁচানব্বৈ",
        "ছয়ান্নব্বৈ",
        "সাতান্নব্বৈ",
        "আঠান্নব্বৈ",
        "নিৰান্নব্বৈ",
    )
    for value, words in enumerate(omniglot_cardinals):
        expected = words if value in {1, 9} else str(value)
        assert normalize(words) == expected, (value, words)


def test_bulgarian_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Bulgarian cardinal forms and scale composition from grammar sources.

    The Sofia University numeral guide gives the examples through five
    billion below, including both conjunction patterns and colloquial variants.
    These expected values are taken directly from that guide rather than
    generated from the paired reverse normalizer.
    """
    from hyperion.text_norm.bulgarian_number_normalizer import (
        BulgarianWordToDigitsNumberNormalizer,
    )

    normalize = BulgarianWordToDigitsNumberNormalizer()
    examples = {
        "нула": "0",
        "едно": "едно",  # Standalone one is gender/context dependent.
        "двама мъже": "2 мъже",  # Masculine-person numeral from the grammar.
        "трима бизнесмени": "3 бизнесмени",
        "четирима": "4",
        "петима": "5",
        "единайсет": "11",
        "дванайсет": "12",
        "двайсет и едно": "21",
        "двайсет едно": "двайсет едно",  # The numeral conjunction is required.
        "трийсет": "30",
        "шейсет": "60",
        "двеста и пет": "205",
        "двеста пет": "двеста пет",  # Do not omit the hundred linker.
        "триста и осемнадесет": "318",
        "четиристотин и двадесет": "420",
        "петстотин тридесет и шест": "536",
        "петстотин и тридесет и шест": "петстотин и тридесет и шест",
        "деветстотин деветдесет и девет": "999",
        "хиляда и едно": "1001",
        "две хиляди и пет": "2005",
        "три хиляди и петнадесет": "3015",
        "пет хиляди сто двадесет и седем": "5127",
        "двайсет хиляди и пет": "20005",
        "трийсет хиляди и осемнайсет": "30018",
        "шестдесет и две хиляди осемстотин деветдесет и две": "62892",
        "един милион": "1000000",
        "три милиона": "3000000",
        "един милиард": "1000000000",
        "пет милиарда": "5000000000",
        "Взех двадесет и едно.": "Взех 21.",
        "една втора": "една втора",  # Fractions are outside cardinal support.
        "две трети": "две трети",  # Do not convert a fractional numerator.
        "три четвърти": "три четвърти",
        "две плюс две": "две плюс две",  # Arithmetic is not evaluated.
        "минус три": "минус три",
        "нула цяло и пет": "нула цяло и пет",  # Spoken decimal.
        "три точка пет": "три точка пет",
        "три запетая пет": "три запетая пет",
        "пет лева": "пет лева",  # Currency is outside cardinal support.
        "двадесет процента": "двадесет процента",
        "девет часа": "девет часа",  # Clock expressions are unsupported.
        "пет май": "пет май",  # Day/month date form.
        "първи ден": "първи ден",  # Ordinals are outside cardinal support.
        "едно, две": "едно, 2",  # Ambiguous one remains unchanged.
        "три, четири": "3, 4",  # Punctuation separates cardinals.
        "сто милион": "сто милион",  # Invalid scale agreement is preserved.
        "трима милиона": "трима милиона",  # Personal form is not a scale coefficient.
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words


def test_polish_forward_parser_uses_sourced_nominative_cardinals() -> None:
    """Check Polish cardinal examples and masculine scale agreement.

    The lexical and composition examples come from polski.info's cardinal
    table. The 1,234,567,890 phrase is an independently authored num2words
    test vector. Neither expected result is generated by this repository's
    reverse normalizer.
    """
    from hyperion.text_norm.polish_number_normalizer import (
        PolishWordToDigitsNumberNormalizer,
    )

    normalize = PolishWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "dziewięćdziesiąt": "90",
        "sto": "sto",  # Also a noun meaning one hundred.
        "sto jeden": "101",
        "sto dziesięć": "110",
        "sto piętnaście": "115",
        "sto dwadzieścia trzy": "123",
        "dwieście": "200",
        "czterysta": "400",
        "tysiąc": "1000",
        "tysiąc jeden": "1001",
        "dwa tysiące dwanaście": "2012",
        (
            "miliard dwieście trzydzieści cztery miliony pięćset "
            "sześćdziesiąt siedem tysięcy osiemset dziewięćdziesiąt"
        ): "1234567890",
        "Wynik to dwadzieścia jeden.": "Wynik to 21.",
        "dwa złote": "dwa złote",  # Currency grammar is not implemented.
        "pierwszy dzień": "pierwszy dzień",  # Ordinals are not cardinals.
        # Polski.info lists compound ordinals such as 101, 211, 321, and
        # 1,001. Their cardinal-looking prefixes must not be converted alone.
        "sto pierwszy": "sto pierwszy",
        "dwieście jedenasty": "dwieście jedenasty",
        "trzysta dwudziesty pierwszy": "trzysta dwudziesty pierwszy",
        "tysiąc pierwszy": "tysiąc pierwszy",
        "tysiąc osiemset pierwszy": "tysiąc osiemset pierwszy",
        "dwa tysiące dwudziestym trzecim": "dwa tysiące dwudziestym trzecim",
        # Unrecognized numeric contexts must remain complete expressions.
        "dwa plus dwa równa się cztery": "dwa plus dwa równa się cztery",
        "dwadzieścia minus pięć": "dwadzieścia minus pięć",
        "dwa razy trzy": "dwa razy trzy",
        "dwa podzielone przez trzy": "dwa podzielone przez trzy",
        "dwadzieścia trzy przecinek cztery": "dwadzieścia trzy przecinek cztery",
        "dwadzieścia %": "dwadzieścia %",
        "− pięć": "− pięć",
        # Polish full dates use an ordinal day and a genitive month; the year
        # must not be partially rewritten as a cardinal.
        "dwudziesty siódmy kwietnia dwa tysiące dwunastego roku": "dwudziesty siódmy kwietnia dwa tysiące dwunastego roku",
        "osiemnastego maja tysiąc dziewięćset osiemdziesiątego dziewiątego roku": "osiemnastego maja tysiąc dziewięćset osiemdziesiątego dziewiątego roku",
        "dwie godziny": "dwie godziny",
        # Mixed whole-and-a-half expressions are fractional constructions,
        # outside this cardinal-integer parser's supported scope.
        "dwa i pół": "dwa i pół",
        "dwie i pół": "dwie i pół",
        "trzy i pół miliona": "trzy i pół miliona",
        # A sentence boundary prevents the mixed-number guard from spanning it.
        "dwa. i pół": "2. i pół",
        "jedna tysiąc": "jedna tysiąc",  # Wrong gender for a scale noun.
        "jedno milion": "jedno milion",
        "dwie tysiące": "dwie tysiące",
        "dwa, trzy": "2, 3",  # Punctuation separates independent numbers.
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words


def test_croatian_forward_parser_uses_sourced_cardinal_composition() -> None:
    """Check Croatian gender variants, conjunctions, and scale forms.

    The base vocabulary and compound examples come from the cited Croatian
    Grammar cardinal-number pages; plural scale forms are cross-checked against
    Unicode CLDR's Croatian plural categories. Expected values are independent
    of this repository's reverse renderer.
    """
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianWordToDigitsNumberNormalizer,
    )

    normalize = CroatianWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "jedan": "jedan",  # Also an adjective/determiner.
        "dva": "2",
        "dvije": "2",  # Feminine form of two.
        "četrnaest": "14",
        "šesnaest": "16",
        "četrdeset": "40",
        "pedeset": "50",
        "šezdeset": "60",
        "devedeset": "90",
        "sto": "sto",  # Also a count noun.
        "dvjesto": "200",
        "dvjesta": "200",  # Sourced alternative.
        "tristo": "300",
        "petsto": "500",
        "sto pet": "105",
        "sto dvadeset tri": "123",
        "dvadeset jedan": "21",
        "dvadeset i jedan": "21",  # Optional conjunction before the final unit.
        # Marković independently gives both conjunction variants for these
        # compounds, with ``i`` joining only their final components.
        "tisuću devetsto osamdeset četiri": "1984",
        "tisuću devetsto osamdeset i četiri": "1984",
        "dvije tisuće jedanaest": "2011",
        "dvije tisuće i jedanaest": "2011",
        "tisuću": "1000",
        "dvadeset pet tisuća": "25000",
        "milijun": "1000000",
        "dvadeset jedan milijun": "21000000",
        "jedanaest milijuna": "11000000",
        "jedanaest milijun": "jedanaest milijun",  # Wrong plural category.
        "dvije milijarde": "2000000000",
        "dvadeset jedna milijarda": "21000000000",
        "jedanaest milijardi": "11000000000",
        (
            "milijarda dvjesto trideset četiri milijuna petsto "
            "šezdeset sedam tisuća osamsto devedeset"
        ): "1234567890",
        "Platili smo tristo pedeset eura.": "Platili smo tristo pedeset eura.",
        "dva i tri": "dva i tri",  # Independent cardinals joined by i.
        "dvije tisuće i dvadeset jedan": "dvije tisuće i dvadeset jedan",
        "prvi dan": "prvi dan",  # Ordinals remain outside cardinal support.
        "sto milijun": "sto milijun",  # Invalid scale form is preserved.
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianDigitsToWordsNumberNormalizer,
    )

    reverse = CroatianDigitsToWordsNumberNormalizer()
    assert reverse("21000000") == "dvadeset jedan milijun"
    assert reverse("11000000") == "jedanaest milijuna"
    assert reverse("21000000000") == "dvadeset jedna milijarda"
    assert reverse("11000000000") == "jedanaest milijardi"


def test_croatian_reverse_normalizer_supports_bosnian_convertible_marks() -> None:
    """Render explicitly marked BAM/KM using Croatian forms and agreement."""
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianDigitsToWordsNumberNormalizer,
    )

    normalize = CroatianDigitsToWordsNumberNormalizer()
    examples = {
        "BAM 1": "jedna konvertibilna marka",
        "2 KM": "dvije konvertibilne marke",
        "2 km": "2 km",  # Preserve the SI kilometre abbreviation.
        "5 BAM": "pet konvertibilnih maraka",
        "KM 21": "dvadeset jedna konvertibilna marka",
        "KM 22": "dvadeset dvije konvertibilne marke",
        "BAM 1,01": "jedna konvertibilna marka i jedan fening",
        "2,50 KM": "dvije konvertibilne marke i pedeset feninga",
        "KM 0,50": "nula konvertibilnih maraka i pedeset feninga",
        "−BAM 3,02": "minus tri konvertibilne marke i dva feninga",
        "+KM 1": "plus jedna konvertibilna marka",
        "−KM 0,00": "−KM 0,00",  # Preserve signed zero.
        "BAM 1,001": "BAM 1,001",  # Ambiguous/invalid fractional precision.
        "BAM 01": "BAM 01",  # Preserve identifier-like leading zeroes.
        "BAM 1.00": "BAM 1.00",  # Period is not the Croatian decimal mark.
        "KM 1.234,56": (
            "tisuću dvjesto trideset četiri konvertibilne marke "
            "i pedeset šest feninga"
        ),
        "1 + 2 KM": "1 + 2 KM",  # Do not partially convert arithmetic.
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_romanian_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Romanian gender, linker, and scale rules from grammar sources.

    Examples come from Romanalia's Romanian cardinal-number rules and The
    Languages' independently published hundreds/thousands lesson. They are
    written directly here rather than generated from the paired renderer.
    """
    from hyperion.text_norm.romanian_number_normalizer import (
        RomanianWordToDigitsNumberNormalizer,
    )

    normalize = RomanianWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "unu": "1",
        "doi": "2",
        "două": "2",
        "trei": "3",
        "zece": "10",
        "unsprezece": "11",
        "doisprezece": "12",
        "douăsprezece": "12",
        "douăzeci": "20",
        "douăzeci și unu": "21",
        "douăzeci și una": "21",
        "douăzeci și două": "22",
        "treizeci și trei": "33",
        "douăzeci și trei de cărți": "23 de cărți",
        "o sută": "100",
        "două sute": "200",
        "o sută cinci": "105",
        "o sută douăzeci": "120",
        "cinci sute douăzeci și trei": "523",
        "o mie": "1000",
        "două mii": "2000",
        "douăsprezece mii": "12000",
        "douăzeci și una de mii": "21000",
        "treizeci și două de mii": "32000",
        "o mie două sute treizeci și patru": "1234",
        "o sută cinci de cărți": "105 de cărți",
        "o sută douăzeci de cărți": "120 de cărți",
        # ``de`` before a counted noun may not split one cardinal into
        # independently converted pieces.
        "o sută de douăzeci": "o sută de douăzeci",
        "douăzeci de trei": "douăzeci de trei",
        "o mie de două sute": "o mie de două sute",
        "doi sute": "doi sute",
        "doi mii": "doi mii",
        "doisprezece mii": "doisprezece mii",
        "douăzeci și doi de mii": "douăzeci și doi de mii",
        "un milion": "1000000",
        "două milioane": "2000000",
        "un miliard": "1000000000",
        "Au cumpărat douăzeci și una de cărți.": "Au cumpărat 21 de cărți.",
        "cinci lei": "cinci lei",  # Currency forms are not normalized.
        "douăzeci și trei martie": "douăzeci și trei martie",  # Date.
        "zece virgulă cinci": "zece virgulă cinci",  # Decimal.
        "minus cinci": "minus cinci",  # Signed cardinal.
        "două treimi": "două treimi",  # Named fraction.
        "doi pe trei": "doi pe trei",  # Spoken fraction.
        "doi supra trei": "doi supra trei",  # Mathematical fraction reading.
        "douăzeci și trei de cărți, patru cai": "23 de cărți, 4 cai",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words
    assert normalize("doi de. lei") == "2 de. lei"
    assert normalize("doi la. sută") == "2 la. sută"
    # Preserve the incomplete tens-and-linker fragment, while treating the
    # cardinal in the following sentence independently.
    assert normalize("douăzeci și. cinci") == "douăzeci și. 5"


def test_czech_forward_parser_uses_sourced_cardinal_grammar() -> None:
    """Check Czech cardinal composition and unsupported currency boundaries.

    Cardinal examples come from Czech Essential Grammar §6.1. The currency
    examples in the same section establish that the counted noun belongs to a
    larger quantity phrase, which this integer-only parser must preserve.
    """
    from hyperion.text_norm.czech_number_normalizer import (
        CzechDigitsToWordsNumberNormalizer,
        CzechWordToDigitsNumberNormalizer,
    )

    normalize = CzechWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "jedenáct": "11",
        "dvacet": "20",
        "dvacet jedna": "21",
        "dvacet dva": "22",
        "dvacet devět": "29",
        "dvě stě": "200",
        "tři sta": "300",
        "čtyři sta": "400",
        "pět set": "500",
        "sto pět": "105",
        "sedm set padesát tři": "753",
        "devět set devadesát devět": "999",
        "tisíc": "1000",
        "dva tisíce": "2000",
        "dvě tisíce": "dvě tisíce",  # Tisíc is masculine.
        "pět tisíc": "5000",
        "dvě stě padesát tisíc": "250000",
        "dva miliony": "2000000",
        "dvě miliony": "dvě miliony",  # Milion is masculine.
        "pět milionů": "5000000",
        "dvě miliardy": "2000000000",
        "dva miliardy": "dva miliardy",  # Miliarda is feminine.
        "pět miliard": "5000000000",
        "Jedna koruna stojí pět korun.": "Jedna koruna stojí pět korun.",
        "dva dolary": "dva dolary",
        "pět liber": "pět liber",
        "dvě eura": "dvě eura",
        # Czech grammar §6.9 describes cardinal words in spoken clock
        # expressions; §6.11 describes fractions, percentages, decimals, and
        # arithmetic. These are outside this cardinal-integer parser's scope.
        "v deset": "v deset",
        "v pět": "v pět",
        "devět hodin": "devět hodin",
        "za pět minut osm": "za pět minut osm",
        "dvě třetiny": "dvě třetiny",
        "tři čtvrtiny": "tři čtvrtiny",
        "dvacet procent": "dvacet procent",
        "tři celé jedna": "tři celé jedna",
        "devět celých dvě": "devět celých dvě",
        "dvanáct minus sedm": "dvanáct minus sedm",
        "sedm krát čtyři": "sedm krát čtyři",
        "tři plus deset": "tři plus deset",
        "pět €": "pět €",
        "dvacet %": "dvacet %",
        "− pět": "− pět",
        "prvního května": "prvního května",
        "třicátého ledna": "třicátého ledna",
        "dvacet jedna, dvacet dva": "21, 22",
        # Compound ordinal examples follow the Czech ordinal formation rule:
        # hundreds and thousands remain cardinal while following tens/units
        # are ordinal (Czech grammar, ordinal numerals, §§11 and 2.4.2).
        "dvě stě první": "dvě stě první",
        "pět set dvacátý první": "pět set dvacátý první",
        "tisíc devět set devadesátý devátý": "tisíc devět set devadesátý devátý",
        "pět set dvacet jedna": "521",  # Cardinal control.
        "dva a tři": "dva a tři",
        "jeden": "jeden",  # Ambiguous without numeric context.
        "sto": "sto",  # Also the counted noun for a hundred.
        "první den": "první den",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    # Miliarda is feminine; two agrees as dvě in the standalone scale phrase.
    assert CzechDigitsToWordsNumberNormalizer()("2000000000") == "dvě miliardy"


def test_slovak_forward_parser_uses_sources_and_preserves_unsupported_contexts() -> (
    None
):
    """Check Slovak cardinals and protect distinct numeric constructions.

    Cardinal forms and arithmetic examples follow slovake.eu's Slovak grammar
    tables. Decimal readings follow the Slovak National Corpus language advice.
    """
    from hyperion.text_norm.slovak_number_normalizer import (
        SlovakWordToDigitsNumberNormalizer,
    )

    normalize = SlovakWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "jeden muž": "jeden muž",  # A single noun-count is ambiguous.
        "dva domy": "2 domy",
        "dve ženy": "2 ženy",
        "dvaja muži": "2 muži",
        "traja muži": "3 muži",
        "štyria muži": "4 muži",
        "piati muži": "5 muži",
        "tri": "3",
        "štyri": "4",
        "päť": "5",
        "devätnásť": "19",
        "dvadsaťjeden": "21",
        "dvadsaťdva": "22",
        # The Slovak Academy source says compounds ending in 1/2 use the
        # masculine numeral regardless of the counted noun's gender.
        "dvadsaťdva žien": "22 žien",
        "dvadsaťdve ženy": "dvadsaťdve ženy",
        "deväťdesiatdeväť": "99",
        "sto": "100",
        # Jarošová §2.4.1 independently lists fused forms for 122 and 322.
        "stodvadsaťdva": "122",
        "tristodvadsaťdva": "322",
        "tisíc": "1000",
        "V roku tisícdeväťstoosemdesiatpäť.": "V roku 1985.",
        "V roku dvetisícštyri.": "V roku 2004.",
        # The Slovak Academy documents both joined and separated spelling of
        # scale groups in compound cardinals (Jarošová 2021, §2.3.1).
        "dvetisíc tristo dvadsaťdva": "2322",
        "osemtisíc dvesto dva": "8202",
        "dvetisícdvadsaťdva tristo": "dvetisícdvadsaťdva tristo",
        # These high-magnitude forms are independently authored num2words
        # regression vectors; they exercise every implemented scale through
        # kvintilión without relying on this package's reverse renderer.
        (
            "dvestopätnásť kvintiliónov štyristošesťdesiatjeden kvadriliárd "
            "štyristosedem kvadriliónov osemstodeväťdesiatdva triliárd "
            "tridsaťdeväť triliónov dve biliardy stopäťdesiatsedem biliónov "
            "stoosemdesiatdeväť miliárd osemstoosemdesiattri miliónov "
            "deväťstojedentisícšesťstosedemdesiatšesť"
        ): "215461407892039002157189883901676",
        (
            "sedemstodevätnásť kvintiliónov deväťdesiatštyri kvadriliárd "
            "dvestotridsaťštyri kvadriliónov šesťstodeväťdesiattri triliárd "
            "šesťstošesťdesiattri triliónov tridsaťštyri biliárd "
            "osemstodvadsaťdva biliónov osemstodvadsaťštyri miliárd "
            "tristoosemdesiatštyri miliónov "
            "dvestodvadsaťtisícdvestodeväťdesiatjeden"
        ): "719094234693663034822824384220291",
        # Slovake.eu lists these as arithmetic operands; preserve the entire
        # construction rather than only converting one side.
        "dvadsaťdva mínus štyri sa rovná osemnásť": "dvadsaťdva mínus štyri sa rovná osemnásť",
        "osem plus šesť sa rovná štrnásť": "osem plus šesť sa rovná štrnásť",
        "štyri krát šesť sa rovná dvadsaťštyri": "štyri krát šesť sa rovná dvadsaťštyri",
        "päťdesiatštyri deleno deväť sa rovná šesť": "päťdesiatštyri deleno deväť sa rovná šesť",
        # Spoken decimals and fractional quantities are outside this parser.
        "nula celých päť desatín": "nula celých päť desatín",
        "dve celé a tri desatiny": "dve celé a tri desatiny",
        "päťdesiatpäť celých a päť desatín percenta": "päťdesiatpäť celých a päť desatín percenta",
        # The month genitive keeps the year within the unsupported date phrase.
        "dvadsiateho druhého januára dvetisícdesať": "dvadsiateho druhého januára dvetisícdesať",
        # Higher compound ordinals retain cardinal hundreds/thousands before
        # their ordinal ending; Slovak Academy examples establish these forms.
        "sto druhý": "sto druhý",
        "tisíc druhý": "tisíc druhý",
        "osemtisíc dvesto prvý": "osemtisíc dvesto prvý",
        "osemtisíc dvesto prvého": "osemtisíc dvesto prvého",
        "dvadsať prvý": "dvadsať prvý",
        "tisíc dva": "1002",  # Cardinal control.
        "päť €": "päť €",
        "päťdesiatpäť percenta": "päťdesiatpäť percenta",
        "dva a pol": "dva a pol",
        "dvadsať %": "dvadsať %",
        "− päť": "− päť",
        "dva, tri": "2, 3",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words


def test_shona_digits_to_words_renders_attested_usd_amounts() -> None:
    """Render Shona dollar amounts only for independently attested values."""
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    expected = {
        1: "dhora rimwe",
        2: "madhora maviri",
        3: "madhora matatu",
        4: "madhora mana",
        5: "madhora mashanu",
        6: "madhora matanhatu",
        7: "madhora manomwe",
        8: "madhora masere",
        9: "madhora mapfumbamwe",
        10: "madhora gumi",
        12: "madhora gumi nemaviri",
        15: "madhora gumi nemashanu",
        30: "madhora makumi matatu",
        35: "madhora makumi matatu nemashanu",
        40: "madhora makumi mana",
        85: "madhora makumi masere nemashanu",
        100: "zana remadhora",
        195: "madhora zana nemakumi mapfumbamwe nemashanu",
        200: "mazana maviri emadhora",
        250: "mazana maviri nemakumi mashanu emadhora",
        300: "mazana matatu emadhora",
    }
    for amount, words in expected.items():
        assert normalize(f"USD {amount}") == words
        assert normalize(f"{amount} USD") == words

    # Independent Shona source examples include four cents and the land
    # booklet's 50–60 cents and US$25c–US$30c prices. Keep these forms finite.
    expected_cents = {
        "USD 0.04": "masendi mana",
        "USD 0.25": "masendi makumi maviri neshanu",
        "USD 0.30": "masendi makumi matatu",
        "USD 0.50": "masendi makumi mashanu",
        "USD 0.60": "masendi makumi matanhatu",
        "US$25c": "masendi makumi maviri neshanu",
        "US$30c": "masendi makumi matatu",
        "−US$25c": "mainasi masendi makumi maviri neshanu",
    }
    for amount, words in expected_cents.items():
        assert normalize(amount) == words

    # The Reserve Bank assigns code ZWG to the official currency name ZiG.
    # Keep that official marker while speaking supported whole-unit values;
    # Shona sources do not yet validate a major-unit-plus-cents construction.
    expected_zig = {
        "ZWG 5": "shanu ZiG",
        "5 ZWG": "shanu ZiG",
        "ZiG 20": "makumi maviri ZiG",
        "−ZWG 5": "mainasi shanu ZiG",
        "ZWG −5": "mainasi shanu ZiG",
        "ZWG 5.50": "shanu chimiso shanu ziro ZWG",
    }
    for amount, words in expected_zig.items():
        assert normalize(amount) == words

    for unsupported in (
        "USD 0",
        "USD 0.05",
        "USD 0,30",
        "USD 11",
        "USD 1.50",
        "US$25",
        "US$50c",
        "-US$-25c",
        "$5",
        "ZWG +5",
        "ZWG 1000001",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("USD -1") == "mainasi dhora rimwe"

    from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer

    assert ShonaTextNormalizer()("Mutengo waiva US$25c.") == (
        "mutengo waiva masendi makumi maviri neshanu"
    )
    assert ShonaTextNormalizer()("ZWG 5") == "shanu ZiG"
