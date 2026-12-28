# WiseNtry backend tools

WiseNtry includes **166 real backend tools** in seven categories. Every
catalog entry maps to a deterministic handler or a composed pipeline
in `rag/tools.py`; there are no placeholder buttons. The chat/RAG core
remains Python standard library. Three small dependencies are used
only by tools that genuinely need them:

| Dependency | Used for | If missing |
|---|---|---|
| `pypdf` | PDF page surgery, metadata, forms, encryption, extraction | PDF tools report `dependency_missing`; chat still works |
| `Pillow` | Raster image conversion and editing | Image tools report `dependency_missing`; chat still works |
| `segno` | QR-code generation | QR tool reports `dependency_missing`; chat still works |
| `uharfbuzz` | HarfBuzz shaping for multilingual Unicode PDFs (bundled Noto fonts in `rag/fonts`, SIL OFL) | PDF export falls back to Latin-1 Helvetica and says so in the footer |

Install them with:

```bash
pip install -r requirements.txt
```

## Chat task flow (server-side orchestration)

In chat the user just says what they want ("I need a PDF with my
images", "merge pdf", "OCR this image"). The server detects the
task, replies in the user's language asking for the files, waits
for confirmation ("Can I start?" — Start/Add files/Cancel buttons
or typing yes/start/avunu/ja/...), executes the backend pipeline,
and returns the result in chat with a download button. Calculator
tools still answer instantly. Tasks live in server memory only
(30-minute TTL, one active task per session, files never written
to disk). Endpoints: `POST /api/task/files`,
`POST /api/task/confirm`.

Multilanguage: friendly task replies in English, Hindi, Telugu,
Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi,
Odia, Urdu and German. Generated PDFs embed Noto fonts with
HarfBuzz shaping + ToUnicode, so Telugu/Hindi/Tamil/Kannada/
Malayalam/Bengali/Gujarati/Gurmukhi/Oriya/Urdu/German/English
render correctly and extract as real text. OCR uses Tesseract.js
in the browser with language data for all WiseNtry languages
(`eng+deu+hin+tel+tam+kan+mal+mar+ben+guj+pan+ori+urd+asm+san`);
the extracted text is cleaned, field-extracted and returned as a
Unicode PDF by the server. If a server `tesseract` binary with
language data is installed it is used instead (health reports
`server_ocr_languages` honestly).

## Categories

| Category | Count | Examples |
|---|---:|---|
| PDF & Documents | 40 | Merge, split, rotate, watermark, compress, encrypt, extract, DOCX/ZIP tools |
| Image | 27 | Convert, resize, crop, filters, palette, collage, favicon |
| Text | 26 | Summarize, keywords, readability, extract contacts, diff, flashcards |
| Data | 21 | CSV/JSON/XML/YAML/XLSX conversion, cleaning, group-by, charts |
| Code & Developer | 20 | Base64/URL/HTML codecs, hash, UUID, regex, JWT decode, QR |
| Web | 10 | URL tools, robots/sitemap/meta/link extraction, guarded public fetch |
| Productivity & Finance | 22 | Calculator, percentage, EMI, SIP, GST/VAT, BMI, dates, invoice |
| **Total** | **166** | |

## API

- `GET /api/tools` — catalog, categories, availability and limits.
- `POST /api/tools/route` — `{prompt, filenames}` → selected tool,
  extracted parameters, confidence score and reason. The confidence is
  a transparent keyword/file-type score, not a model probability.
- `POST /api/tools/run` — `{tool_id, prompt, text, secondary_text,
  files, params}`. Files are `{filename, mime, content_base64}`.
  Results return text, optional structured `data`, method, warnings
  and an optional downloadable file as base64.

Chat also routes explicit tool prompts. For example, “calculate 15%
of 200”, “summarize text: …” and “merge PDF” select a backend tool.
Ordinary how/what/why/explain questions stay in chat. If a selected
tool needs a file that was not supplied, WiseNtry says what is missing and
does not fabricate a result.

## Limits and safety

- Maximum 10 files, 10 MB per file, 20 MB total file bytes.
- Maximum 500,000 text characters and 8,000 prompt characters.
- Maximum 25 MB generated output, 500 PDF pages, 40 megapixels,
  100,000 CSV rows, 1,000 ZIP entries and 50 MB ZIP uncompressed.
- User filenames are sanitized and never used as server paths.
  Handlers process bytes in memory and do not write uploads to disk.
- ZIP paths that are absolute or contain `..` are rejected; repacking
  uses safe basenames only.
- Calculator input uses a safe arithmetic AST, never `eval`.
- Python syntax checking parses/compiles code but does not execute it.
- JWT decoding does **not** verify the signature.
- PDF “sign” is a visible stamp, not a cryptographic signature.
- PDF redaction draws an overlay; underlying text may remain
  extractable, and the result warns about this.
- Public URL fetch blocks non-HTTP(S), embedded credentials and
  private/local/reserved IPs, revalidates redirects, and caps size and
  time. DNS rebinding remains a residual risk for any URL-fetch tool;
  do not expose it to untrusted users without an egress proxy.

## UI

The Tools view is composer-first: describe the task, use the `+`
capability menu to add files or pick a category, see the selected tool
in the mode pill, or search the catalog with Ctrl/Cmd+K. Categories use
an SVG icon rail on desktop and a horizontal rail on mobile. Tools are
grouped rows; the selected-tool workspace accepts files, text, paired
text and JSON options. Results use document typography with quiet
copy/clear actions, a structured-result code header with copy/wrap,
and a download button when a file is produced.
