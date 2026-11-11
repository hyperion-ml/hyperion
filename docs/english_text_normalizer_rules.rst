English Replacement Rule Audit
===============================

This page audits the ordered built-in ``EnglishTextNormalizer.replacers``
inventory. It distinguishes deterministic formatting from task-dependent
canonicalization and from interpretations that need grammatical context.
The source expressions below are Python regular expressions. They are applied
after Unicode normalization, optional apostrophe normalization, lowercasing
when enabled, and annotation removal. Thus built-in rules do not use original
letter case. Periods are still present at this stage, although many legacy
abbreviation expressions do not require one.

Conservative contraction behavior is based on a limited set of standard
contractions. English grammar references describe ``'d`` as representing both
``had`` and ``would`` and ``'s`` as representing ``is`` or ``has``; those
alternatives cannot safely be selected from the suffix alone. See `Cambridge
English Grammar Today: contractions <https://dictionary.cambridge.org/grammar/british-grammar/contractions/>`_.
Abbreviations in names depend on their syntactic use: the `Government of
Canada's title guidance <https://our-languages.canada.ca/en/writing-tips-plus/abbreviations-titles-with-personal-names>`_
limits professional and official title abbreviations to specified name
contexts, and `Union College's style guide <https://www.union.edu/communications/communications-policies/style-guide/writing-union/abbreviations>`_
also distinguishes titles before names from the same words used alone. These
sources support conservative boundaries, not perfect automatic recognition.

Complete ordered inventory
---------------------------

``legacy`` mode keeps the replacements and their order below. ``conservative``
mode narrows only the contraction and abbreviation categories. The other
category switches continue to control their own rules in either mode.

.. list-table:: Built-in rules
   :header-rows: 1
   :widths: 36 22 18 24

   * - Source expression
     - Replacement
     - Policy
     - Conservative interpretation and examples
   * - ``\b(hm+)\b|\b(mhm)\b|\b(mm+)\b|\b(m+h)\b|\b(hm+)\b|\b(um+)\b|\b(uhm+)\b``
     - ``hmm``
     - Filler spelling
     - Task-dependent; maps ``umm`` to ``hmm``. Disable ``normalize_filler_spellings`` to preserve the form.
   * - ``\b(a+h+)\b|\b(ha+)\b``
     - ``ah``
     - Filler spelling
     - Task-dependent; maps ``ahhh`` or ``ha`` to ``ah``. Disable the filler spelling category to preserve it.
   * - ``\b(o+h+)\b|\b(h+o+)\b``
     - ``oh``
     - Filler spelling
     - Task-dependent; maps repeated spellings such as ``oooh`` to ``oh``.
   * - ``\b(u+h+)\b|\b(h+u+)\b|\b(h+u+h+)\b``
     - ``uh``
     - Filler spelling
     - Task-dependent; maps variants such as ``uhh`` to ``uh``.
   * - ``\b(wi\sfi)\b``
     - ``wifi``
     - Word form
     - Canonical spelling convention; ``wi fi`` becomes ``wifi``. Disable ``canonicalize_word_forms`` to preserve the spacing.
   * - ``\b(goin)\b``
     - ``going``
     - Colloquial
     - Changes a reduced spoken form; disable ``normalize_colloquialisms`` to preserve ``goin``.
   * - ``\bwi-fi\b``
     - ``wifi``
     - Word form
     - Canonical spelling convention; the literal hyphen is required. Disable ``canonicalize_word_forms`` to preserve it.
   * - ``\bwon't\b``
     - ``will not``
     - Contraction
     - Conservative mode expands this recognized form. The rule is word-bounded and does not need a period.
   * - ``\bshan't\b``
     - ``shall not``
     - Contraction
     - Conservative mode expands this recognized form; usage is regional and less common than ``won't``.
   * - ``\bhan't\b``
     - ``has not``
     - Contraction
     - Preserved in conservative mode because it is dialectal and can be unfamiliar or differently interpreted.
   * - ``\bcan't\b``
     - ``can not``
     - Contraction
     - Conservative mode expands this recognized form. The output convention is ``can not``, matching the established inventory.
   * - ``\blet's\b``
     - ``let us``
     - Contraction
     - Conservative mode expands the conventional ``let us`` contraction. It changes the written form and can affect TTS pronunciation.
   * - ``\bain't\b``
     - ``aint``
     - Contraction
     - Legacy mode removes the apostrophe only. Conservative mode preserves ``ain't`` because its expansion is dialect- and context-dependent.
   * - ``\by'all\b``
     - ``you all``
     - Contraction
     - Conservative mode expands this conventional second-person plural form. Preserve it for dialect-sensitive TTS by disabling contraction expansion.
   * - ``\bwanna\b``
     - ``want to``
     - Colloquial
     - Not a grammatical contraction rule in conservative mode; expansion can change pronunciation. Disable its category to preserve ``wanna``.
   * - ``\bgotta\b``
     - ``got to``
     - Colloquial
     - Not expanded in conservative mode; context and pronunciation can differ. Disable its category to preserve ``gotta``.
   * - ``\bgonna\b``
     - ``going to``
     - Colloquial
     - Not expanded in conservative mode; this can change a TTS target's pronunciation. Disable its category to preserve ``gonna``.
   * - ``\bi'ma\b``
     - ``i am going to``
     - Colloquial
     - Not expanded in conservative mode; informal construction and pronunciation are retained by disabling the colloquial category.
   * - ``\bimma\b``
     - ``i am going to``
     - Colloquial
     - Not expanded in conservative mode; informal construction and pronunciation are retained by disabling the colloquial category.
   * - ``\bwoulda\b``
     - ``would have``
     - Colloquial
     - Not expanded in conservative mode. It represents reduced speech and may not match a spelling target.
   * - ``\bcoulda\b``
     - ``could have``
     - Colloquial
     - Not expanded in conservative mode. It represents reduced speech and may not match a spelling target.
   * - ``\bshoulda\b``
     - ``should have``
     - Colloquial
     - Not expanded in conservative mode. It represents reduced speech and may not match a spelling target.
   * - ``\bma'am\b``
     - ``madam``
     - Contraction
     - Preserved in conservative mode; expanding it changes a conventional address form and can change pronunciation.
   * - ``\bokay\b``
     - ``ok``
     - Word form
     - Task-dependent spelling canonicalization. Disable ``canonicalize_word_forms`` to distinguish ``okay`` from ``ok``.
   * - ``\bsetup\b``
     - ``set up``
     - Word form
     - Ambiguous grammatical change: ``a setup`` is a noun, while ``set up`` is a verb phrase. Disable ``canonicalize_word_forms`` to preserve both.
   * - ``\beveryday\b``
     - ``every day``
     - Word form
     - Ambiguous grammatical change: ``everyday clothes`` is an adjective phrase, while ``every day`` is an adverbial phrase. Disable ``canonicalize_word_forms`` to preserve the distinction.
   * - ``\bmr\b``
     - ``mister``
     - Abbreviation
     - Legacy mode expands with or without a period and without a following name. Conservative mode requires ``Mr.`` plus a following name-like token; this remains a heuristic.
   * - ``\bmrs\b``
     - ``missus``
     - Abbreviation
     - Legacy mode expands with or without a period and without a following name. Conservative mode requires ``Mrs.`` plus a following name-like token; this remains a heuristic.
   * - ``\bst\b``
     - ``saint``
     - Abbreviation
     - Legacy mode expands without resolving ``Saint`` versus ``Street``. Conservative mode preserves it.
   * - ``\bdr\b``
     - ``doctor``
     - Abbreviation
     - Legacy mode expands regardless of whether the token is a title or a road abbreviation. Conservative mode preserves it.
   * - ``\bprof\b``
     - ``professor``
     - Abbreviation
     - Legacy mode expands without requiring a person's name. Conservative mode preserves it.
   * - ``\bcapt\b``
     - ``captain``
     - Abbreviation
     - Legacy mode expands without confirming a title context. Conservative mode preserves it.
   * - ``\bgov\b``
     - ``governor``
     - Abbreviation
     - Legacy mode expands without confirming a title context. Conservative mode preserves it.
   * - ``\bald\b``
     - ``alderman``
     - Abbreviation
     - Legacy mode expands an ambiguous token. Conservative mode preserves it.
   * - ``\bgen\b``
     - ``general``
     - Abbreviation
     - Legacy mode expands an abbreviation that can identify a rank or a general word. Conservative mode preserves it.
   * - ``\bsen\b``
     - ``senator``
     - Abbreviation
     - Legacy mode expands without a name or office context. Conservative mode preserves it.
   * - ``\brep\b``
     - ``representative``
     - Abbreviation
     - Legacy mode expands an abbreviation that can have other meanings. Conservative mode preserves it.
   * - ``\bpres\b``
     - ``president``
     - Abbreviation
     - Legacy mode expands without a title context. Conservative mode preserves it.
   * - ``\brev\b``
     - ``reverend``
     - Abbreviation
     - Legacy mode expands without requiring a personal name. Conservative mode preserves it.
   * - ``\bhon\b``
     - ``honorable``
     - Abbreviation
     - Legacy mode expands without requiring the formal title context. Conservative mode preserves it.
   * - ``\basst\b``
     - ``assistant``
     - Abbreviation
     - Legacy mode expands without confirming that this is a title. Conservative mode preserves it.
   * - ``\bassoc\b``
     - ``associate``
     - Abbreviation
     - Legacy mode expands without context. Conservative mode preserves it.
   * - ``\blt\b``
     - ``lieutenant``
     - Abbreviation
     - Legacy mode expands without confirming a rank context. Conservative mode preserves it.
   * - ``\bcol\b``
     - ``colonel``
     - Abbreviation
     - Legacy mode expands without confirming a rank context. Conservative mode preserves it.
   * - ``\bjr\b``
     - ``junior``
     - Abbreviation
     - Legacy mode expands even when ``Jr.`` is not a suffix on a personal name. Conservative mode preserves it.
   * - ``\bsr\b``
     - ``senior``
     - Abbreviation
     - Legacy mode expands even when ``Sr.`` is not a suffix on a personal name. Conservative mode preserves it.
   * - ``\besq\b``
     - ``esquire``
     - Abbreviation
     - Legacy mode expands without confirming a personal-name suffix. Conservative mode preserves it.
   * - ``(?<=[A-Za-z])'d been\b``
     - `` had been``
     - Contraction
     - Legacy mode selects ``had``. Conservative mode accepts recognized pronoun/wh-word stems; general ``'d`` remains ambiguous.
   * - ``(?<=[A-Za-z])'s been\b``
     - `` has been``
     - Contraction
     - Legacy mode selects ``has``. Conservative mode accepts recognized pronoun/wh-word stems; it preserves standalone ambiguous ``'s``.
   * - ``(?<=[A-Za-z])'d gone\b``
     - `` had gone``
     - Contraction
     - Legacy mode selects ``had``. Conservative mode accepts recognized pronoun/wh-word stems, where the following participle supports ``had``.
   * - ``(?<=[A-Za-z])'s gone\b``
     - `` has gone``
     - Contraction
     - Legacy mode selects ``has``. Conservative mode preserves this because ``is gone`` and ``has gone`` are both possible.
   * - ``(?<=[A-Za-z])'d done\b``
     - `` had done``
     - Contraction
     - Legacy mode selects ``had``. Conservative mode accepts recognized pronoun/wh-word stems, where the following participle supports ``had``.
   * - ``(?<=[A-Za-z])'s got\b``
     - `` has got``
     - Contraction
     - Legacy mode selects ``has``. Conservative mode preserves it because the phrase is dialectal and the auxiliary reading is not reliable from this rule alone.
   * - ``(?<=[A-Za-z])n't\b``
     - `` not``
     - Contraction
     - Legacy mode expands any matching letter stem. Conservative mode limits it to recognized auxiliaries and ``ca``, ``wo``, and ``sha``; it preserves ``ain't`` and ``han't``.
   * - ``(?<=[A-Za-z])'re\b``
     - `` are``
     - Contraction
     - Legacy mode expands any matching letter stem. Conservative mode limits it to recognized pronoun/wh-word stems; ``John're`` remains unchanged.
   * - ``\b(he|she|it|that|there|here|what|who|where|how|when)'s\b``
     - ``\1 is``
     - Contraction
     - Legacy mode chooses ``is``. Conservative mode preserves general ``'s`` because it can mean ``is``, ``has``, or possession; e.g. preserve ``he's ready``.
   * - ``(?<=[A-Za-z])'d\b``
     - `` would``
     - Contraction
     - Legacy mode chooses ``would``. Conservative mode preserves general ``'d`` because grammar references identify both ``had`` and ``would``; e.g. preserve ``she'd leave``.
   * - ``(?<=[A-Za-z])'ll\b``
     - `` will``
     - Contraction
     - Legacy mode expands any letter stem. Conservative mode limits it to recognized pronoun/wh-word stems; a fabricated form such as ``John'll`` is preserved.
   * - ``(?<=[A-Za-z])'ve\b``
     - `` have``
     - Contraction
     - Legacy mode expands any letter stem. Conservative mode limits it to recognized pronoun and modal stems; a fabricated form such as ``company've`` is preserved.
   * - ``(?<=[A-Za-z])'m\b``
     - `` am``
     - Contraction
     - Legacy mode expands any letter stem. Conservative mode limits it to ``I'm``.
   * - ``ain't`` (literal rule after the generic suffix rules)
     - ``ain not``
     - Contraction
     - Shadowed for ordinary input: the earlier ``\\bain't\\b`` rule has already changed this token to ``aint``. Retained in the historical inventory; conservative mode skips it and preserves ``ain't``.

The current inventory has no ``US`` or ``U.S.`` expansion. Do not infer
``United States`` from an acronym: it may be an adjective, a country reference,
or a letter sequence with another pronunciation. ``Mr.``/``Mrs.`` conservative
matching is a token-shape heuristic, not name recognition. It rejects a missing
period and requires whitespace plus an alphabetic name-like token, which
avoids many identifiers and URLs, but cannot prove that the following token is
a person's name. ``St.`` remains unchanged because it can refer to a saint or
a street. Punctuation cleanup happens later and may remove periods and
apostrophes from preserved text unless the caller retains them.

Contraction spacing repair
--------------------------

``_normalize_contraction_spacing`` is a separate targeted pass. It repairs
supported forms such as ``I 'm``, ``we ' re``, and ``do n't`` before the
replacement inventory runs. It does not globally remove spaces around
apostrophes. Its stem and suffix lists are explicit; ``John ' s book``,
``say 'hello'``, a quoted ``'s``, unknown stem/suffix pairs, and line breaks do
not match. Expansion can be disabled while retaining the repair by setting
``expand_contractions=False``; set ``use_replacers=False`` to disable both
expansion and dictionary replacements, though the separate repair still runs.
With punctuation removal enabled, an unexpanded apostrophe can subsequently be
removed by character cleanup.

Conservative configuration by task
-----------------------------------

There is no separate global safe mode. To preserve colloquial forms and word
forms, disable their categories explicitly. For spoken-word-sensitive ASR
targets or TTS input, also disable filler spelling/deletion and spelling
canonicalization when those distinctions matter. The number normalizer remains
responsible for numeric expressions. These are starting examples; validate
them against the dataset and model's vocabulary and pronunciation conventions.

WER/CER scoring can use a chosen canonical convention, but apply exactly the
same configuration independently to each reference and hypothesis:

.. code-block:: python

   scoring_normalizer = EnglishTextNormalizer(
       contraction_expansion_mode="conservative",
       abbreviation_expansion_mode="conservative",
       normalize_colloquialisms=False,
       canonicalize_word_forms=False,
       normalize_filler_spellings=False,
       normalize_spellings=False,
       remove_punctuation=True,
   )

ASR training targets can preserve spoken contractions and colloquialisms while
still applying the configured numeric policy:

.. code-block:: python

   asr_target_normalizer = EnglishTextNormalizer(
       use_replacers=False,
       normalize_spellings=False,
       remove_fillers=False,
       remove_punctuation=True,
       preserve_punctuation="'",
   )

TTS input can retain pronunciation cues and capitalization. Whether numbers
should remain digits or be verbalized depends on how the TTS model was trained:

.. code-block:: python

   tts_normalizer = EnglishTextNormalizer(
       use_replacers=False,
       normalize_spellings=False,
       lowercase=False,
       remove_fillers=False,
       remove_punctuation=False,
       standardize_numbers_digits_to_words=False,
   )

The text normalizer does not infer numeric readings such as years, times,
``one twenty``, or words like ``point`` and ``minus``. Those readings and
unsupported-number preservation belong to the number normalizer. A text-level
replacement must not preempt that parsing; inspect numeric behavior separately
if a replacement changes a candidate number expression.
