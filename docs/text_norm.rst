Text Normalization API
======================

``hyperion.text_norm`` provides reusable normalization for speech transcripts,
ASR targets, and text-based evaluation. Normalization policy is task-specific:
record the normalizer configuration with any metric result that depends on it.

Configuration export and diagnostics
------------------------------------

``BasicTextNormalizer``, every registered language normalizer, and
``MultilingualTextNormalizer`` expose ``get_config()``. It returns copied,
JSON-compatible constructor arguments only; it does not include the class name,
implementation version, runtime cache, or per-call data. Reconstruct an
instance by passing the returned arguments to its known class:

.. code-block:: python

   config = normalizer.get_config()
   restored = EnglishTextNormalizer(**config)

Applications that need to select the class dynamically should keep that
metadata in a separate envelope, for example ``{"class_name":
type(normalizer).__name__, "config": config}``, and resolve the class through
``TextNormalizerFactory`` rather than importing arbitrary names. Package and
resource versions should also be recorded separately: constructor arguments
cannot guarantee identical output after normalization code or external
resources change. A language normalizer whose full constructor policy is not
implemented for export raises ``NotImplementedError``. A class also raises
``ValueError`` when its runtime text configuration can no longer be represented
by its constructor arguments.

``normalize_with_diagnostics(text)`` returns a ``NormalizationResult`` with
``text`` and ordered ``events``. Call ``to_dict()`` on the result or an event
to obtain JSON-compatible data. Each event contains ``category``, ``stage``,
``rule``, ``original``, ``replacement``, ``input_span``, and ``reason``.
``input_span`` is a zero-based, half-open ``(start, end)`` span in the original
Python string; it is ``None`` when provenance cannot be established reliably.
The current implementation can report exact spans for configured annotation
matches. Most later-stage events have no span because Unicode, text, or number
conversion may already have changed offsets.

Implemented categories include ``removed_content`` for configured removals,
``annotation_replacement_applied`` for configured canonical annotation
mapping, ``character_mapping_applied`` for configured transliterations,
``potentially_ambiguous_replacement_applied`` for selected English replacement
and spelling rules, ``ambiguous_expression_preserved`` for the limited English
apostrophe-contraction and conservative abbreviation detectors, and
``unsupported_numeric_expression_preserved`` for numeric rejection paths
instrumented in the English number normalizers. Numeric reporting is not
exhaustive: an empty event list does not prove that every expression was
understood or unambiguous. Diagnostics are currently implemented for the
basic, English, and registered non-English text normalizers. Multilingual
normalization delegates to the selected cached normalizer. Ordinary calls do
not retain diagnostic state. Number diagnostics remain limited to decisions
reported by the selected number-normalizer implementation.

For training preparation, selected event categories can be used to flag a
sample for review without rejecting it automatically:

.. code-block:: python

   result = normalizer.normalize_with_diagnostics(text)
   review_categories = {
       "ambiguous_expression_preserved",
       "unsupported_numeric_expression_preserved",
   }
   if any(event.category in review_categories for event in result.events):
       flag_sample(...)

Apply the same normalization configuration independently to reference and
hypothesis text for WER/CER. For ASR or TTS preparation, save the constructor
configuration with the trained artifact and reuse it at inference. Pronunciation
dictionaries and grapheme-to-phoneme conversion remain separately configured
stages; this API does not serialize them.

All text normalizers accept ``normalize_apostrophes=True`` by default. This
replaces U+2019 (``’``) with the ASCII apostrophe (``'``) before
language-specific processing. Set it to ``False`` to preserve that character
where the selected language normalizer does not otherwise remove it. The
multilingual normalizer and its CLI options pass this setting to each cached
language normalizer.

All text normalizers also accept ``lowercase=True`` by default. Set it to
``False`` to disable configured lowercasing. Language-specific conversions can
still emit canonical forms; the Latin normalizer retains case until it has
checked uppercase Roman numerals.

``LatinTextNormalizer`` also accepts ``ordinal=False`` and
``roman_numerals=True``. When enabled, ``roman_numerals`` converts unambiguous
uppercase Roman numeral tokens to canonical cardinal words; set it to ``False``
to leave those tokens as ordinary text. ``ordinal=True`` instead spells
supported Arabic-digit integers as masculine nominative Classical Latin
ordinals and disables Roman numeral conversion.

The ``remove_bracketed_content`` and ``remove_parenthesized_content`` options
default to ``True``. They remove annotations such as ``[laughter]``,
``<noise>``, or ``(coughing)`` that may appear in transcripts but are not spoken
words. This can make ASR references and hypotheses comparable without scoring
annotation conventions as word errors. Set either option to ``False`` when
bracketed or parenthesized text is meaningful transcript content.

Dataset-specific annotation policies can be configured with the
``annotation_replacements`` mapping. Its keys are complete, literal,
case-sensitive annotation strings, and its values are the desired output.
An empty value removes a match; mapping an annotation to itself explicitly
preserves it. The mapping defaults to ``None`` and is copied when a normalizer
is constructed. Aliases should be listed explicitly, since the normalizer does
not guess spellings or meanings.

The input is Unicode-normalized before matching, using the selected form (or
NFKD when ``remove_diacritics=True``). Mapping keys are not normalized behind
the scenes, so write them in the form that appears after input normalization.
Matching is literal and case-sensitive; if multiple keys match at the same
position, the longest key wins. Replacement values are not matched again.
Configured output fragments are protected from case, spelling, filler,
number, annotation, punctuation, symbol, and diacritic processing. They are
restored with word boundaries before final whitespace cleanup and optional
character splitting.

Explicit mappings take precedence over generic bracket and parenthesis
removal for matched annotations. Unmapped content follows the existing
``remove_bracketed_content`` and ``remove_parenthesized_content`` settings.
If a mapped annotation is inside a larger annotation that generic removal
deletes, removing the enclosing annotation also removes the mapped one.
Disabling generic removal does not protect unmapped brackets from punctuation
cleanup.

For example, a dataset can remove known noise labels and map event aliases to a
canonical token:

.. code-block:: python

   annotation_replacements = {
       "[noise]": "",
       "[laughing]": "<laugh>",
       "(laughter)": "<laugh>",
       "{breath}": "<breath>",
   }
   normalizer = EnglishTextNormalizer(
       annotation_replacements=annotation_replacements,
   )

The same option is available through the factory CLI as a typed mapping. On
the command line, provide one JSON object:

.. code-block:: console

   --annotation-replacements '{"[noise]": "", "[laughter]": "<laugh>"}'

In a YAML configuration file, use a normal YAML mapping:

.. code-block:: yaml

   annotation_replacements:
     "[noise]": ""
     "[laughter]": "<laugh>"
     "(laughing)": "<laugh>"
     "{breath}": "<breath>"

An ASR dataset can map event aliases to tokens supported by that model's
vocabulary. A TTS dataset can use control tokens only when the target model
supports them. These policies are dataset- and model-specific; the normalizer
does not define a universal event-token inventory. For WER/CER, apply the same
configured mapping independently to references and hypotheses.

For a dataset where these labels are not part of the transcript target, remove
only the labels confirmed for that dataset:

.. code-block:: python

   annotation_replacements = {
       "[noise]": "",
       "[inaudible]": "",
       "(laughter)": "",
   }

For an ASR model whose vocabulary includes event tokens, aliases can share a
canonical token:

.. code-block:: python

   annotation_replacements = {
       "[laughing]": "<|laugh|>",
       "[laughter]": "<|laugh|>",
   }

For a TTS model that accepts control tokens, a dataset can preserve or map
events to those controls:

.. code-block:: python

   annotation_replacements = {
       "[breathing]": "<breath>",
       "[laughter]": "<laugh>",
   }

Use these example outputs only when the selected model supports them.

English task defaults for CLI configuration
------------------------------------------

``EnglishTextNormalizer.add_wer_class_args(parser, prefix=None)``,
``add_asr_class_args(parser, prefix=None)``, and
``add_tts_class_args(parser, prefix=None)`` register the complete constructor
argument inventory with ``jsonargparse``. Select one helper for each parser
namespace. An optional prefix embeds a child parser through ``ActionParser``,
following the same pattern as ``TextNormalizerFactory.add_class_args``. The
section option also accepts a mapping or configuration-file path.

The WER preset matches the existing constructor defaults. The ASR preset
preserves spoken forms while producing lowercase text with expanded numerals.
The TTS preset preserves the written input's pronunciation and formatting cues,
and leaves numeral interpretation configurable for the model's frontend.

.. list-table:: Defaults that differ by task
   :header-rows: 1

   * - Option
     - WER
     - ASR targets
     - TTS training/inference
   * - ``unicode_normalization``
     - NFKC
     - NFC
     - NFC
   * - ``lowercase``
     - True
     - True
     - False
   * - ``remove_punctuation`` / ``remove_symbols``
     - True / True
     - True / True
     - False / False
   * - ``preserve_punctuation``
     - Empty
     - ASCII apostrophe
     - Empty (all punctuation retained)
   * - ``remove_fillers``
     - True
     - False
     - False
   * - ``remove_bracketed_content`` / ``remove_parenthesized_content``
     - True / True
     - False / False
     - False / False
   * - Five replacement-category switches and ``normalize_spellings``
     - True
     - False
     - False
   * - Contraction / abbreviation expansion modes
     - legacy / legacy
     - conservative / conservative
     - conservative / conservative
   * - ``standardize_numbers_digits_to_words`` (digits to words)
     - True
     - True
     - False

All presets keep ``standardize_numbers_words_to_digits=False``, ``remove_diacritics=False``,
``split_chars=False``, ``normalize_apostrophes=True``, and
``annotation_replacements=None``. The replacement master switch
``use_replacers`` stays enabled, so enabling an individual category works
directly in the ASR and TTS presets. Their categories are disabled by default.
Every argument can be overridden from CLI or YAML. To select word-to-digit
conversion for WER or ASR, disable ``standardize_numbers_digits_to_words`` and enable
``standardize_numbers_words_to_digits``; constructor validation still rejects both directions
being enabled together.
These directional names replace the older ``standardize_numbers`` and
``standardize_numbers_rev`` config keys; update existing YAML and CLI configs.

.. code-block:: python

   from jsonargparse import ArgumentParser
   from hyperion.text_norm import EnglishTextNormalizer

   parser = ArgumentParser()
   EnglishTextNormalizer.add_asr_class_args(parser, prefix="text_normalizer")
   args = parser.parse_args()
   normalizer = EnglishTextNormalizer(**args.text_normalizer.as_dict())

For example, ``--text_normalizer.expand-contractions`` enables conservative
contraction expansion in this ASR parser. Dataset annotations still require
an explicit policy: with the ASR defaults, bracket punctuation is removed
but its enclosed words remain. TTS preserves both. Configure annotation
mappings or deletion switches for the dataset. Preserve case and punctuation
for an ASR model that predicts them, and configure TTS number expansion to
match its training frontend. Save the resulting ``get_config()`` alongside
the model and use the same TTS configuration for training and inference.

Core normalizers
----------------

.. autoclass:: hyperion.text_norm.BasicTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.TextNormalizerFactory
   :no-index:
   :members: create, add_class_args

.. autoclass:: hyperion.text_norm.MultilingualTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.BasqueTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.BulgarianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.AfrikaansTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.AzerbaijaniTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.CatalanTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.ChineseTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.CzechTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.DanishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.EnglishTextNormalizer
   :no-index:
   :members: __call__, add_wer_class_args, add_asr_class_args, add_tts_class_args

.. autoclass:: hyperion.text_norm.EstonianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.FinnishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.SpanishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.SwedishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.SwahiliTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.SlovenianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.SlovakTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.FrenchTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.GeorgianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.GalicianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.HungarianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.HindiTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.GermanTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.ItalianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.LithuanianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.LatvianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.JapaneseTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.KazakhTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.KoreanTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.LatinTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.DutchTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.NorwegianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.IndonesianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.MalayTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.PortugueseTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.PolishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.RussianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.RomanianTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.VietnameseTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.ThaiTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.TurkishTextNormalizer
   :no-index:
   :members: __call__

.. autoclass:: hyperion.text_norm.UkrainianTextNormalizer
   :no-index:
   :members: __call__

``BasicTextNormalizer`` handles Unicode, punctuation/symbol removal,
diacritics, bracketed text, whitespace, and optional grapheme splitting.
``EnglishTextNormalizer`` adds English-oriented behavior. Apply the same
normalizer to references and hypotheses before computing text metrics.

The shared ``unicode_normalization`` option accepts ``none``, ``NFC``,
``NFKD``, or ``NFKC`` and defaults to ``NFKC``. When
``remove_diacritics=True``, the normalizer uses ``NFKD`` regardless of this
option, then removes combining marks. The option is available through the
factory CLI as ``--unicode-normalization``.

Each language-specific normalizer class provides the static methods
``language()`` and ``language_alpha3()`` for its human-readable language name
and ISO 639-3 code. This lets callers select a class from language metadata
before constructing it. A method returns a string for one supported language
or a list when the class supports multiple languages. Norwegian Bokmål and
Nynorsk have separate classes: ``NobTextNormalizer`` reports
``Norwegian Bokmål`` / ``nob``, and ``NnoTextNormalizer`` reports
``Norwegian Nynorsk`` / ``nno``. The older ``NorwegianTextNormalizer`` accepts
a dialect when instantiated and reports both supported languages. Locale tags
such as Common Voice's ``nb-NO`` and ``nn-NO`` belong to dataset metadata and
are not arguments to these methods. The generic
``BasicTextNormalizer`` has no language metadata and raises
``NotImplementedError`` if either method is called.

Use ``TextNormalizerFactory.create(language, dialect=None,
dialect_detail=None, **kwargs)`` to instantiate a normalizer by ISO 639-3
code. It also accepts recognized ISO language codes, language names, and
locale tags as ``language``. ``dialect`` is reserved for a
``languagecode-countrycode`` locale from dataset metadata; for example,
``TextNormalizerFactory.create("nor", dialect="nn-NO")`` selects
``NnoTextNormalizer``. ``TextNormalizerFactory.create("por", dialect="pt-BR")``
selects Brazilian Portuguese number forms. Use ``dialect_detail`` for a
language-specific description that is not a locale, such as
``TextNormalizerFactory.create("vie", dialect_detail="south")`` for Southern
Vietnamese number words or ``dialect_detail="vie-vnm-central-vietnam"`` for
the Central canonical scoring convention. A supplied detail takes precedence over a locale when
selecting regional number forms. A Norwegian
``no``/``nor`` input without a locale defaults to Bokmål. The factory's
``add_class_args`` method adds the language, locale, language-specific detail,
and shared text and number policy options to a ``jsonargparse`` CLI parser.
Language-specific replacement categories are available through the common
interface. A category has an effect only when that language class has
documented rules for it; these options do not copy English lexical rules into
other languages.

``MultilingualTextNormalizer`` accepts the common text-normalization and
numeric-direction options and caches language normalizers on demand. Call it with the transcript,
language, and optional locale and language-specific detail, for example
``normalizer("Olá 21", "por", dialect="pt-BR")``. Its bounded least-recently
used cache distinguishes language, locale-selected policies, and detail
variants. It defaults to 16 normalizers; set ``max_normalizers`` to change the
limit. Language-specific output settings can be supplied once through
``normalizer_options`` keyed by language code, for example
``MultilingualTextNormalizer(normalizer_options={"srp": {"script": "latin"},
"cym": {"system": "vigesimal"}, "uzb": {"script": "cyrillic"}})``.
Those settings apply deterministically whenever that language normalizer is
created, so references and hypotheses use the same configured script, register,
gender, or number system. They cannot override shared text or numeric options.
The common replacement controls are category switches: only language classes
with language-specific rules apply them. ``normalize_spellings`` does not apply
English spelling mappings to other languages.

Registered language normalizers expose the same common constructor options,
``get_config()``, ``normalize_with_diagnostics()``, and static
``add_wer_class_args()``, ``add_asr_class_args()``, and
``add_tts_class_args()`` helpers. The helpers accept ``parser`` and an optional
``prefix`` and use Hyperion's nested ``ActionParser`` convention. Language
specific constructor settings remain available through the same interface.
WER, ASR, and TTS argument helpers select different cleanup defaults; they do
not make one normalization policy suitable for every dataset or model.

Non-English filler inventories and lexical replacements remain
language-specific. Shared replacement switches are no-ops in a language when
there is no validated rule for that category. Common preservation controls
include bracket and parenthesis removal, annotation mappings, URL/email/version
protection, literal tokens, markup policy, selected invisible characters,
whitespace modes, and Unicode grapheme splitting. Markup preservation returns
the complete input unchanged; it does not parse or normalize SSML.

Numbers and spelling
--------------------

English normalization first applies the configured Unicode form without
removing characters, then applies English substitutions and number conversion.
Punctuation, symbols, and diacritics are removed afterward according to their
options. The number normalizer identifies numeric output spans so that
expressions such as ``$12``, ``3.5``, and ``50%`` retain their numeric syntax
while surrounding punctuation is cleaned. This also applies when number
conversion is disabled. Whitespace normalization and grapheme splitting run
last. Number conversion respects punctuation boundaries, so ``twelve dollars.``
can become ``$12.`` before the final period is removed. Existing limits on
English number conversion still apply; changing the pipeline does not extend
the supported ranges or expression types.

Numeric grouping commas are removed only for valid English groups, such as
``1,234``. Ambiguous forms such as ``1,2`` and composite forms such as dates
and times retain their syntax. The reverse English number converter expands
unsigned integers and ordinals through 999,999,999,999 using the English
short scale (a billion is 1,000,000,000), plus its lookup-table decades. For
example, ``1234567`` becomes ``one million two hundred thirty four thousand
five hundred sixty seven``. Larger ordinals, standalone explicit plus signs,
and unlisted currencies remain unsupported. Unsupported values retain their
currency and percentage notation instead of expanding only the unit.
Leading-zero integer parts are preserved, including currencies and decimals.
Exact ``100`` and ``1000`` expand to ``one hundred`` and ``one thousand``,
including within decimals and scientific notation. The legacy ``70 000`` to
``seventy thousand`` conversion is retained.

Ordinal conversion includes compound forms: ``21st`` becomes ``twenty first``,
``123rd`` becomes ``one hundred twenty third``, ``100th`` becomes ``one
hundredth``, and ``1000th`` becomes ``one thousandth``. Suffixes must agree
with the value, including the teen exception (``11th``, ``12th``, ``13th``).
Malformed forms such as ``21th``, leading-zero forms such as ``021st``, and
values above 999,999,999,999 are preserved. Negative ordinals remain unsupported.

English currency expansion supports ``$``, ``€``, and ``£`` before or after an
amount, including intervening spaces. Singular and plural names are selected
from the amount: ``€1`` becomes ``one euro``, ``€12`` becomes ``twelve euros``,
and ``£1`` becomes ``one pound``. Unsigned decimals use ``point`` followed by
individual digits, preserving trailing zeros: ``1.250`` becomes ``one point two
five zero`` and ``12.5%`` becomes ``twelve point five percent``. Leading decimal
points are supported: ``.5`` becomes ``zero point five``.

Currency amounts with one or two fractional digits use minor units:
``$1.25`` becomes ``one dollar and twenty five cents``, ``€1.25`` becomes
``one euro and twenty five cents``, and ``£1.25`` becomes ``one pound and twenty
five pence``. A single penny or cent uses the singular form. Zero major units
are omitted when minor units are nonzero, and zero minor units are omitted:
``£0.01`` becomes ``one penny`` and ``£1.00`` becomes ``one pound``. Amounts
with more than two fractional digits use ``point`` and the major currency
name without rounding, such as ``£1.025`` becoming ``one point zero two five
pounds``. Decimal conversion requires an integer part within the supported
0–999,999,999,999 range (an omitted integer part means zero); unsupported decimals,
leading-zero integer sequences, ambiguous grouping, and explicit plus signs
are preserved.

Negative integers, decimals, percentages, and supported currency amounts use
``minus`` for either ``-`` or Unicode ``−``: ``-12`` becomes ``minus twelve``,
``−1.25`` becomes ``minus one point two five``, and ``-12.5%`` becomes
``minus twelve point five percent``. Both ``-$1.25`` and ``$-1.25`` become
``minus one dollar and twenty five cents``. The sign must be attached to the
amount (or its currency symbol). Unsupported values, such as ``-1000000000000``, and
composite expressions, such as dates and ranges, retain their numeric syntax.

Scientific notation is supported in both directions. ``1.2e-6``, ``1.2E-6``,
``1.2 × 10^-6``, ``1.2 x 10^-6``, and ``1.2*10**-6`` render as ``one point two
times ten to the power of minus six``. The forward converter emits ``1.2e-6``
from that phrase and recognizes ``three times ten to the fifth`` as ``3e5``.
Powers are not evaluated, no floating-point arithmetic is used, and mantissa
fractional zeros are retained. Scientific mantissas and integer exponents use
the supported reverse integer range. Leading zeros in mantissas are preserved;
padding in exponents is accepted, so ``1e03`` renders as ``one times ten to
the power of three``. Signs before spoken scientific currency amounts are
retained: ``minus $2 times ten to the third`` becomes ``-$2e3``.
Currency and percentage units can accompany scientific notation. Superscript
exponents and arbitrary mathematical expressions are not supported.

Additional currency support includes the following ISO codes, accepted before
or after the amount. Most codes are case-insensitive; ``TRY`` and ``RUB``
require uppercase because lowercase ``try`` and ``rub`` are English verbs:

* ``JPY``, ``CNY``, ``INR``, ``KRW``, ``RUB``, ``CHF``, ``TRY``.
* ``CAD``, ``AUD``, ``NZD``, ``SGD``, ``HKD``.
* ``BRL``, ``MXN``, ``ZAR``, ``AED``, ``SAR``.

``USD``, ``EUR``, and ``GBP`` alias the existing dollar, euro, and pound forms.
Symbols ``₹``, ``₩``, ``₽``, ``₺``, and ``¥`` are recognized, as are qualified
symbols such as ``C$``, ``A$``, ``HK$``, and ``R$``. Plain ``$`` retains dollar
semantics and plain ``¥`` means yen; use ``CNY`` for yuan. Currency is never
inferred from the transcript's language. Names follow `Unicode CLDR English
currency data <https://github.com/unicode-org/cldr/blob/main/common/main/en.xml>`_.

For example, ``CAD12.50`` becomes ``twelve canadian dollars and fifty cents``;
``CHF12.5`` becomes ``twelve point five swiss francs`` and ``₹12`` becomes
``twelve rupees``. Cents are supported for USD, EUR, CAD, AUD, NZD, SGD, and HKD;
pence is supported for GBP. Other supported currencies use decimal ``point``
pronunciation rather than inventing minor-unit names, without rounding.
The forward converter recognizes these major-unit phrases, matching cents or
pence expressions, and standalone pence: ``one pound and twenty five pence``
becomes ``£1.25``, and ``one penny`` becomes ``£0.01``. Names that would not
identify a currency, such as bare ``pesos`` or ``francs``, are not assigned an
ISO code. Standalone ``cents`` retains the legacy ``¢`` representation.

Explicit uppercase ``TRY`` and ``RUB`` amounts are converted to their symbols
before the English text normalizer lowercases text. For example, ``TRY 12``
means ``twelve turkish lira``, while ``try 12`` means ``try twelve``. This step
is skipped when both number conversion options are disabled. Uppercase codes
are a scoring convention; a fully uppercase transcript can still leave the
speaker's intent ambiguous. Symbols and explicit currency names are unaffected.

Scaled currency literals retain their unit after the complete value:
``$1.5 million`` becomes ``one million five hundred thousand dollars`` and
``1.5 million GBP`` becomes ``one million five hundred thousand pounds``.
Compact forms such as ``$1.5million`` and ``1.5millionGBP`` are supported.
Scaling shifts decimal digits without floats or rounding. Out-of-range scaled
amounts such as ``$2 trillion`` remain unexpanded. Conflicting units are not
used to infer a replacement currency. Repeated currency words do not duplicate
symbols or discard signs: ``minus $12 dollars`` becomes ``-$12`` in forward
conversion, while ``$12 euros`` keeps both units instead of becoming ``€12``.

The forward converter combines smaller digit groups after an explicit
magnitude: ``one hundred 23`` becomes ``123``, ``one hundred 23rd`` becomes
``123rd``, and ``two million 350 thousand`` becomes ``2350000``. This rule does
not consume leading-zero integer groups. Consecutive magnitudes retain their
full coefficient: ``ten hundred thousand`` becomes ``1000000``. Fractional
groups retain their zeros:
``one point 05`` becomes ``1.05`` and ``one point zero 05`` becomes ``1.005``.
A decimal literal following ``point`` is not joined into a malformed number:
``one point 0.05`` does not become ``1.0.05``. Recognized Unicode decimal digits
are rendered as ASCII in forward numeric output; protected leading-zero forms
and unsupported expressions retain their glyphs.

Both directions recognize standalone cent symbols: ``¢25`` becomes ``twenty
five cents``, and ``minus twenty five cents`` becomes ``-¢25``. The forward
converter canonicalizes minus-sign variants and currency placement:
``$-1.25`` and ``−$1.25`` become ``-$1.25``. Supported two-decimal currencies
use two fractional digits when the fractional part is nonzero, so ``$1.5``
and ``one dollar and fifty cents`` both become ``$1.50``. Zero minor units
are omitted; ``£1.00`` becomes ``£1``. Higher precision is not rounded.
Ordinary decimals retain their fractional zeros, and leading decimal points
are made explicit: ``point five`` and ``.5`` both become ``0.5``.

An integer major-unit amount followed by 0–99 minor units can be formatted
as a decimal: ``one dollar and five cents`` becomes ``$1.05``. Separate
amounts are not added: ``$1 and 105 cents`` becomes ``$1 and ¢105``, and
``CAD1.50 and five cents`` becomes ``CAD1.50 and ¢5``. Standalone pence uses
unit conversion: ``one hundred pence`` becomes ``£1``. Cents are never treated
as pence: ``ten pounds and five cents`` remains ``£10 and ¢5``.
Fractional minor-unit quantities are kept separate
rather than partially consumed: ``one dollar and .5 cents`` becomes
``$1 and ¢0.5``. Leading-zero minor-unit digit strings remain unconverted,
including ``005 pence`` and the ``005`` in ``one dollar and 005 cents``.
Hyphenated tens and the supported ``and a half`` form are processed before
specialized currency and scientific rules.
The zero variants ``o`` and ``oh`` require a numeric context, so ``one oh one``
becomes ``101`` while ``oh hello`` and ``an o ring`` retain their words.

Sub-unit amounts retain their currency when bare ``cents`` would lose that
information: ``€0.10`` becomes ``zero euros and ten cents``, and ``CAD0.01``
becomes ``zero canadian dollars and one cent``. Dollar cents and pound pence
retain the shorter forms ``ten cents`` and ``ten pence``.

An explicit additive zero after a magnitude does not append a digit:
``one hundred and zero`` becomes ``100``, while digit sequences such as
``one zero zero`` and fractional zeros in ``one point zero zero`` retain
their existing interpretation.

Unsupported numeric forms are recognized as complete spans before word-based
rules run. Forms such as ``1,2 dollars``, ``2024-01-02 dollars``, ``--12``,
``12%%``, ``1e--3``, ``12..5``, ``1e3..4``, and ``₿12`` are preserved without
converting a trailing component. Existing text-normalizer options such as
lowercasing still apply.
The converters are deterministic scoring conventions, not general mathematical
or linguistic parsers. Dates, times, ranges, most fractions, negative ordinals,
standalone explicit plus signs in the reverse direction, and unlisted currency
units remain unsupported. Word meanings such as pounds as mass versus money
or ``one`` as a pronoun still depend on context the normalizers cannot infer.

The pipeline is deterministic for a fixed configuration but is not guaranteed
to be idempotent; apply it once to each reference and hypothesis. Unicode
normalization precedes annotation detection, nested annotations are removed as
whole spans, and removed annotations leave word boundaries intact. Diacritic
removal filters Unicode nonspacing marks (``Mn``) and applies the explicit
Latin-letter mapping; it is not a complete transliteration policy for all scripts.

The base number normalizer uses private-use placeholders absent from the input
to preserve unsupported expressions. Keep the original-expression list returned
by ``protect_unsupported_numbers`` and pass that same object to
``restore_protected_numbers``; it carries marker metadata. The restorer also
accepts plain lists with the older marker format.
For non-English normalizers, common ISO 4217 amounts written with currency
codes (for example, ``USD 12`` or ``12 EUR``) are preserved as numeric text
unless that language normalizer explicitly supports the currency and amount
form. For example, Hindi supports explicit ``₹``/``INR`` rupee amounts,
Romanian supports explicitly coded ``RON``/``MDL`` amounts, Danish accepts
explicit ``DKK`` amounts while preserving ambiguous ``kr.`` forms, and Turkish
supports explicit ``TRY``/``TL``/``₺`` and ``EUR``/``€`` amounts; Japanese
supports integer JPY amounts and preserves unsupported JPY decimals and
ambiguous ``¥`` markers. Other
additions include Indonesian rupiah, Malaysian ringgit, Brunei dollar,
Singapore dollar, and Vietnamese đồng. These are explicit currency rules, not
defaults inferred from language; see the language coverage matrix for each
renderer’s exact limits. The generic protection itself does not add currency
conversion support. The maintained code set follows the ISO
4217 list published by the official maintenance agency,
`SIX <https://www.six-group.com/en/products-services/financial-information/market-reference-data/data-standards.html>`_.
Digit-to-words normalizers also preserve arithmetic expressions attached to
recognized ISO currency codes or Unicode currency symbols as whole spans. For
example, ``EUR 1+2`` remains unchanged rather than converting only its first
amount. This is preservation behavior; it does not evaluate arithmetic or add
currency rendering support. Calendar-like hyphenated expressions remain
protected atomically when they occur after a currency identifier.
Yiddish also supports explicit whole EUR, CHF, RUB, GBP, and ILS amounts and
USD/US$ amounts with up to two fractional digits. Faroese supports DKK amounts
only when the major and minor values are present in its independently sourced
number table; ambiguous ``kr`` symbols require an explicit Faroese locale.
Their coverage matrix entries describe additional preservation limits.

English contraction spacing is repaired after Unicode, apostrophe, case, and
annotation normalization, immediately before contraction expansion. Known pairs
such as ``I 'm``, ``we ' re``, and ``do n't`` are joined. The spacing method
preserves ordinary quotations, unknown stem/suffix pairs, and line breaks;
it also leaves a quoted suffix such as ``'m'`` alone. This is a conservative
spacing repair, not a general quotation or possessive parser. The existing
contraction expansion rules still apply afterward, with apostrophe suffixes
required to be attached to a preceding letter so quoted suffixes are preserved.

Set ``use_replacers=False`` to disable the English regex substitution dictionary,
including contraction expansion, title expansion, and common word replacements.
It defaults to ``True`` and is also available through the factory CLI as
``--no_use-replacers`` and through ``MultilingualTextNormalizer``. The option
is ignored for other languages. Contraction spacing repair, configured spelling
normalization, and the configured filler, number, and character cleanup policies
continue to apply independently.

English dictionary substitutions can also be controlled by category. The
factory CLI and ``EnglishTextNormalizer`` accept these options, each defaulting
to ``True``:

* ``expand_contractions`` expands forms such as ``can't`` to ``can not``.
* ``expand_abbreviations`` expands titles such as ``Dr.`` and ``Mr.``.
* ``normalize_colloquialisms`` maps forms such as ``gonna`` and ``wanna`` to
  their existing canonical forms.
* ``canonicalize_word_forms`` maps forms such as ``okay`` to ``ok`` and
  ``wi-fi`` to ``wifi``.
* ``normalize_filler_spellings`` maps supported variants such as ``umm`` to
  ``hmm``.

``use_replacers=False`` overrides all five category switches, even if an
individual switch is true. The category switches only select which existing
rules run; all enabled rules retain their original relative order. Filler
spelling normalization is independent of ``remove_fillers``: it can canonicalize
a filler without deleting it, and filler deletion can still remove a configured
token when spelling normalization is off. Contraction-spacing repair remains a
separate stage and still runs when ``use_replacers=False``. These options do not
control number conversion or British-to-American spelling conversion.

For example, enable digit expansion while disabling English replacement rules
for ASR target text:

.. code-block:: python

   normalizer = EnglishTextNormalizer(
       standardize_numbers_digits_to_words=True,
       expand_contractions=False,
       expand_abbreviations=False,
       normalize_colloquialisms=False,
       canonicalize_word_forms=False,
       normalize_filler_spellings=False,
   )

Set ``use_replacers=False`` as well when the contraction-spacing repair should
remain the only contraction-related preprocessing step.

English spelling conversion is controlled separately by
``normalize_spellings``. It defaults to ``True`` and applies the existing
British-to-American mapping, including ``colour`` to ``color``. It is not a
general spelling corrector. Set it to ``False`` to preserve spelling forms that
might otherwise be collapsed when comparing references and hypotheses for WER;
use the same setting for both texts. This option is independent of
``use_replacers`` and all five replacement categories. For example:

.. code-block:: python

   normalizer = EnglishTextNormalizer(normalize_spellings=False)

The factory CLI exposes the setting as ``--normalize-spellings`` (default
enabled) and ``--no_normalize-spellings``. ``TextNormalizerFactory`` ignores it
for non-English classes, and ``MultilingualTextNormalizer`` retains it for each
English normalizer it creates.

English contraction and abbreviation rules also have independent modes:
``contraction_expansion_mode`` and ``abbreviation_expansion_mode`` each accept
``legacy`` or ``conservative`` and default to ``legacy``. Legacy mode preserves
the historical expansion rules. Conservative mode uses an explicit, limited
set of rules. It expands supported ``n't``, ``'re``, ``'ll``, ``'ve``, and
``'m`` forms only on recognized stems, ``let's`` and ``y'all``, plus selected
pronoun/wh-word ``'s been``, ``'d been``, ``'d gone``, and ``'d done``
constructions. It leaves ambiguous ``'s`` and general ``'d`` forms,
possessives, ``'s gone``, ``'s got``, ``ain't``, ``han't``, and ``ma'am``
intact. It preserves malformed suffixes such as ``John're`` instead of
treating every letter-plus-suffix sequence as a contraction.
``y'all`` has a stable second-person plural meaning; ``ma'am`` remains in its
own address form instead of being changed to ``madam``.
For abbreviations, it expands dotted ``Mr.`` and ``Mrs.`` only when followed by
a name token. It leaves forms such as ``St.`` and ``Dr.`` intact because they
can also refer to a street, and leaves ``Gen.``, ``Rep.``, and ``Assoc.``
unexpanded because their roles depend on context. Conservative mode uses
explicit rules; it does not perform full English grammatical analysis.

The existing ``expand_contractions`` and ``expand_abbreviations`` switches
still decide whether their categories run. ``use_replacers=False`` disables
both categories regardless of mode. The two modes are independent, so one can
use legacy contraction expansion with conservative abbreviation expansion.
Contraction-spacing repair still runs separately. Conservative expansion
preserves ambiguous text only at the expansion stage; configured punctuation
cleanup can still remove its apostrophe or period. Preserve punctuation when
the original form must remain visible.

.. code-block:: python

   normalizer = EnglishTextNormalizer(
       contraction_expansion_mode="conservative",
       abbreviation_expansion_mode="conservative",
       remove_punctuation=False,
   )

Choose ASR training and TTS normalization to match the data and intended model
behavior. For WER, apply the same configuration independently to references
and hypotheses. Conservative modes reduce unsupported assumptions, but they do
not resolve every grammatical ambiguity.

The factory CLI exposes the modes through ``--contraction-expansion-mode`` and
``--abbreviation-expansion-mode`` with choices ``legacy`` and ``conservative``.
The multilingual wrapper retains both settings for cached English instances.
The full rule-by-rule inventory, conservative boundaries, examples, and task
configuration guidance are documented in :doc:`english_text_normalizer_rules`.

``BasicTextNormalizer`` provides a shared ``remove_fillers(text)`` method,
controlled by the constructor's ``remove_fillers`` option. The switch is stored
as ``remove_fillers_enabled`` so it does not shadow the method. The shared
fallback ``fillers`` tuple contains ``hmm`` and ``uh``; English overrides it
with ``hmm``, ``uh``, ``ah``, and ``eh``. These are explicit transcript tokens,
not a universal inventory for every language. Matching is case-insensitive,
uses Unicode word boundaries, and treats entries literally. Subclasses can
override ``fillers`` with their own validated forms.

Filler removal defaults to disabled in the base class and remains enabled by
default in English. Both the factory and multilingual normalizer accept
``remove_fillers=None`` to retain each class's default, or a boolean to override
it. The factory CLI uses ``--remove-fillers`` and ``--no_remove-fillers``.
Language normalizers using the combined Unicode-cleanup helper inherit the
shared filler pass; English calls it after its substitutions and before number
conversion.

Punctuation and symbol removal can retain selected literal Unicode characters
through ``preserve_punctuation`` and ``preserve_symbols``. These strings are
allowlists of individual code points: punctuation must have a Unicode category
beginning with ``P`` and symbols one beginning with ``S``. For example, with
punctuation removal enabled, ``preserve_punctuation="'-"`` retains apostrophes
and hyphens while other punctuation is replaced by spaces. Set
``preserve_symbols="$€£+"`` to retain those symbols while removing other
symbols. The options default to empty strings, preserving existing behavior.

An allowlist only affects its category when the corresponding removal switch is
enabled; setting ``remove_punctuation=False`` or ``remove_symbols=False`` keeps
the full category. Allowlist matching happens at character cleanup time, after
Unicode normalization and earlier text transformations. For example, NFKC can
turn fullwidth punctuation into ASCII punctuation, so preserve the ASCII result.
The allowlists do not undo contraction expansion, annotation removal, or number
conversion. Numeric-expression protections already used by the language
normalizers remain in effect independently of these options. Use the same
settings for references and hypotheses when calculating WER.

.. code-block:: python

   normalizer = EnglishTextNormalizer(
       expand_contractions=False,
       remove_punctuation=True,
       preserve_punctuation="'",
   )

   sentence_normalizer = EnglishTextNormalizer(
       remove_punctuation=True,
       preserve_punctuation=".!?",
   )

Preserving punctuation alone does not make the pipeline suitable for every TTS
model; configure its other text policies for the target dataset and model.

``BaseNumberNormalizer`` provides a shared scientific-percentage token pattern
and a builder for protecting currency-attached scientific percentages. These
helpers recognize candidate syntax only; each language's validator decides
whether its decimal marks, signs, mantissa, exponent, and currency attachment
are supported, and its renderer supplies language-specific wording.

.. autoclass:: hyperion.text_norm.BaseNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.WordToDigitsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.DigitsToWordsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.WordTokenToDigitsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.CharacterToDigitsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.english_number_normalizers.EnglishWordToDigitsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.english_number_normalizers.EnglishDigitsToWordsNumberNormalizer
   :no-index:

.. autoclass:: hyperion.text_norm.spelling_normalizer.SpellingNormalizer
   :no-index:

Language-specific text normalizers currently exist for English, Afrikaans,
Basque, Bulgarian, Chinese, Czech, Galician, Georgian, Hungarian, Japanese, Polish, Romanian,
Russian, Slovenian, Spanish, Swedish, Swahili, Ukrainian,
French, German, Italian, Dutch, Danish, Catalan, Indonesian, Malay, Finnish,
Norwegian, Portuguese, Vietnamese, Thai, and Turkish. The
Portuguese number converter accepts locale or dialect identifiers such as
``pt-BR`` and ``por-bra``; absent a dialect, it uses European Portuguese.
The Spanish number converter also accepts a country locale (for example,
``spa-mex`` or ``es-MX``). It uses that locale to resolve ``$`` only when the
country maps to a supported national dollar currency; without a locale or when
the symbol is ambiguous, it preserves ``$``. See the language support matrix
for the supported countries and amount precision.
The Vietnamese number converter accepts regional details and defaults to
Northern forms. For Common Voice's ``vie-vnm`` locale, ``vie-vnm-hanoi`` maps
to Northern forms and ``vie-vnm-southern-vietnam`` / ``vie-vnm-saigon`` map to
Southern forms. ``vie-vnm-central-vietnam`` uses ``lẻ`` with standard
``nghìn`` as a limited canonical scoring convention; it does not claim complete
Central Vietnamese dialect coverage.
The Thai converter parses compact standard cardinals through a bounded
999,999,999,999 range and recognizes numerals before selected classifiers.
Its forward parser preserves ordinal, decimal, fraction, sign, currency, time,
percentage, malformed, and out-of-range expressions; the independently
validated range and examples are listed in :doc:`text_norm_language_support`.
The Norwegian number converter accepts Bokmål or Nynorsk dialect identifiers
and defaults to Bokmål.
The Chinese number converter emits Simplified Chinese numeral characters and
uses the mainland four-digit ``万``/``亿`` grouping.
The Swedish converter canonicalizes number expressions such as ``tjugoen`` to
``tjugoett``; it leaves standalone ``en`` unchanged because it may be an article.
The Galician converter uses masculine forms and canonicalizes feminine variants
inside recognized number phrases, while preserving standalone ambiguous words.
Non-English number normalizers support language-specific subsets of numeric
forms. Several now handle signs, decimals, percentages, and explicitly marked
local currencies in addition to cardinals; many still preserve some or all of
those forms. Scientific notation, dates, times, ordinals, and grouped values
are supported only where the language coverage matrix explicitly says so.
Unsupported expressions remain intact, and the matrix records each validated
range, notation policy, currency, source, and known limitation in
:doc:`text_norm_language_support`. For other
Whisper languages, use ``BasicTextNormalizer`` until a sourced
language-specific policy is available;
it preserves numbers rather than applying another language's rules.

Each language number module also provides a forward converter named
``<Language>WordToDigitsNumberNormalizer`` that maps supported number words back to digits.
The paired digit-to-words class is named
``<Language>DigitsToWordsNumberNormalizer``. Forward converters use the same language
options as their paired class, including script, dialect, and register where
available. They recognize canonical cardinal forms and documented aliases;
unsupported number types remain outside their conversion scope.
Non-English text normalizers use the same explicit number-direction options as
English. ``standardize_numbers_words_to_digits=True`` selects words-to-digits conversion;
``standardize_numbers_digits_to_words=True`` selects digits-to-words conversion. The
defaults are false and true, respectively, and enabling both is an error.
Disable both to leave number expressions to ordinary text cleanup. The former
unconditional words-to-digits then digits-to-words chain is no longer the
default. Number-word variants that previously became equivalent through that
chain require ``canonicalize_number_words=True`` when the language's number
normalizer implements its explicit canonicalization API. This option is
disabled by default because isolated number words can also be ordinary words.
Number parsing, protection, and unsupported-expression decisions remain in the
number layer; the text layer does not add a second numeric grammar.
Language-specific forward parsers can derive from
``WordTokenToDigitsNumberNormalizer`` to share Unicode-safe span replacement
while implementing their own lexical and composition rules.

Apply the same normalizer independently to references and hypotheses before
computing text metrics. Record the normalizer and its language support scope
with the evaluation protocol.

See also
--------

* :doc:`metrics`
* :doc:`documentation-policy`
