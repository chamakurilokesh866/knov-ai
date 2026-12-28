# 22-language integration points (WiseNtry AI)

Where new language codes plug in. Templates/translations are
owned by the language workstream; this note only maps the
code touchpoints so codes land once, in one place.

Current registry: 15 codes in `rag/languages.py` `LANGUAGES`
(en, hi, te, ta, kn, ml, mr, bn, gu, pa, or, as, ur, sa, de).
22 scheduled Indian languages means adding the missing codes
(e.g. kok, mai, doi, brx, sat, ks, sd, ne — final list from the
language workstream) at these points, in this order:

1. **Registry (single source)** — `rag/languages.py` `LANGUAGES`
   dict: code -> {name, native, tts, script}. Everything else
   derives from it: `LANGUAGE_CODES`, `INDIAN_LANGUAGE_CODES`
   (all except en/de), `public_languages()` picker metadata,
   health `languages`/`language_options`, and the web API
   reply-language validation in `rag/web.py` (no web edit
   needed once the code is in the dict).
2. **Script detection** — `rag/languages.py` `_SCRIPT_RANGES`
   (unique Unicode block per script) plus shared-script
   disambiguation word lists (`_MARATHI_WORDS`,
   `_SANSKRIT_WORDS`, `_ASSAMESE_WORDS` pattern) for
   Devanagari/Bengali-Assamese/Arabic-script additions.
3. **Romanized detection** — `_TRANSLIT` keyword sets and
   `_LANGUAGE_ALIASES` / `_FUSED_FORMS` (mentioned-language
   parsing, e.g. "in Telugu"), so chat-style romanized input
   and explicit language requests resolve to the new code.
4. **Templates** — `_TEMPLATES`, `_ROMANIZED_TEMPLATES`,
   `_ABSTAIN`, `_ROMANIZED_ABSTAIN`, `_APOLOGIES` dicts keyed
   by code (language workstream supplies the strings; missing
   codes fall back to English today, so add code + templates
   together to avoid silent English replies).
5. **LID head** — `rag/lid.py` `SUPPORTED` frozenset and the
   trained head artefact; a code not in `SUPPORTED` still works
   via script/keyword detection, just without classifier
   confidence for romanized text.
6. **Voice/TTS** — `tts` locale in the registry entry feeds
   `tts_locale()`; verify the voice provider actually supports
   the locale before advertising it in the picker.
7. **OCR** — `rag/taskflow.py` `OCR_LANG_STRING` (Tesseract
   3-letter codes, e.g. `tel`, `hin`): add the matching code
   only if the server image ships that language pack, else
   health `ocr_languages` would overclaim.
8. **Research search language** — `rag/web.py` research path
   currently whitelists `("en", "hi", "te", "de")` for source
   search; extend per language only where the search backend
   returns usable results in that language.
9. **Deterministic answers** — `rag/offline_fallback.py`
   strict-format handlers are English-pattern based; new
   languages get provider answers until per-language patterns
   are added there (do not machine-translate the patterns
   without native review).
10. **Tests** — add the code to language detection/template
    tests (`tests/test_v9_team_languages.py`,
    `tests/test_indic_lid.py` patterns) with native-script and
    romanized samples.

Wordmark note: product name in UI/health text is WiseNtry AI
(Wise blue + Ntry teal, no space) regardless of reply language.
