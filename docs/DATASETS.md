# Datasets registry

WiseNtry AI indexes everything in `data/corpus/` (curated documents)
and `data/datasets/` (records: CSV / JSON / JSONL / SQuAD JSON).
Drop a supported file into `data/datasets/`, restart the server (or
re-run training), and it is ingested automatically — no code change.
Check what was picked up with:

```bash
python -m rag datasets   # sources, record and chunk counts
python -m rag ingest     # same, with corpus/dataset split
python -m rag train      # retrain WiseNtry-1B incl. new QA data
```

## Shipped datasets (in this repo)

| File | Shape | Origin / licence |
|---|---|---|
| `data/datasets/world_qa.jsonl` | question/answer/source_hint (40 rows) | Synthetic sample QA written for this project; general knowledge, not legal advice. Also WiseNtry-1B training data. |
| `data/datasets/world_qa_2.jsonl` | question/answer/source_hint (60 rows) | Synthetic/authored sample QA written for this project covering mathematics, economics, psychology, Europe, India/Telangana, programming, German learning and study skills. WiseNtry-1B training data. |
| `data/datasets/data_science_qa.jsonl` | question/answer/source_hint (40 rows) | Synthetic/authored sample QA on Python, SQL, statistics, machine learning and data analysis. |
| `data/datasets/interview_qa.jsonl` | question/answer/source_hint (30 rows) | Synthetic/authored sample interview-preparation QA (STAR, technical, German interviews). |
| `data/datasets/math_qa.jsonl` | question/worked answer/source_hint (30 rows) | Synthetic/authored mathematics questions with worked answers. |
| `data/datasets/german_vocab_2.csv` | german/english/category/example (60 rows) | Synthetic sample A1-A2 vocabulary written for this project; terms de-duplicated against `german_work_vocab.csv`. |
| `data/datasets/werkstudent_faq.jsonl` | question/answer EN+DE (28 rows) | Synthetic sample FAQ written for this project. |
| `data/datasets/german_work_vocab.csv` | term/translation/example (56 rows) | Sample vocabulary written for this project. |
| `data/datasets/job_skills_dataset.csv` | role/skills rows | Sample rows written for this project. |
| `data/datasets/cv_keywords.json` | role -> keywords mapping | Sample mapping written for this project. |
| `data/eval/questions.json` | 80 eval questions + expected source (70 answerable, 10 out-of-corpus) | Author-labelled evaluation set (see `docs/ACCURACY.md`); also used for WiseNtry-1B threshold calibration. |

Shipped totals after the data expansion: 22 corpus documents +
10 datasets = 32 sources, 414 records, 643 chunks. New corpus
documents: `mathematics-and-logic.md`, `economics-and-business.md`,
`psychology-and-learning.md`, `geography-europe.md`,
`india-and-telangana.md`, `programming-and-data-science.md`,
`german-language-learning.md`, `study-skills-and-exams.md`.
All shipped QA/vocabulary rows are synthetic/authored sample data
written for this project (labelled in each file), not scraped or
real-user data. `tests/test_data_quality.py` guards against empty
documents, duplicate chunks/questions/vocabulary terms, missing
source hints, ungrounded QA answers and stale model counts.

## Kaggle: SQuAD (question answering)

- **Dataset:** SQuAD Dataset on Kaggle —
  <https://www.kaggle.com/datasets/ruhulaminsharif/squad-dataset>
- **Licence:** CC BY-SA 4.0. You may use and adapt it with
  attribution, and adaptations must be shared under the same
  licence. Keep that in mind before redistributing a corpus built
  from it; the SQuAD file itself is **not** committed to this repo.
- **Format:** SQuAD JSON
  (`{"data": [{"title": ..., "paragraphs": [{"context": ..., "qas":
  [{"question": ..., "answers": [{"text": ...}],
  "is_impossible": false}]}]}]}`). Ingestion detects the format by
  structure, not filename: unique contexts become citable documents
  and answerable QA pairs become question/answer records.
  Unanswerable (`is_impossible`) questions are used by
  `python -m rag train` as abstention-calibration examples.
- **Caps:** to keep the in-memory index small, ingestion takes the
  first 2,000 unique contexts and 5,000 QA pairs (deterministic file
  order; see `MAX_SQUAD_CONTEXTS` / `MAX_SQUAD_QA` in
  `rag/ingest.py`). Uploading a SQuAD file through the web UI uses
  smaller caps (500 contexts / 1,000 QA) plus the session size caps.

### Download with the Kaggle API

Downloading requires a free Kaggle account and an API key
(Kaggle → Settings → API → "Create New Token" downloads
`kaggle.json`). **Never commit `kaggle.json` or paste the key into
code, issues or chat** — keep it only in `~/.kaggle/`:

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Download + unzip straight into the datasets folder:
kaggle datasets download -d ruhulaminsharif/squad-dataset \
    -p data/datasets --unzip

python -m rag datasets   # verify the SQuAD file was ingested
python -m rag train      # optional: fold QA pairs into WiseNtry-1B
```

If the unzipped file lands in a subfolder, move the `.json` file
itself into `data/datasets/` (ingestion reads that folder only, not
subfolders).

## More datasets worth adding (search terms)

Only the SQuAD link above is pinned; for the rest, search Kaggle
(<https://www.kaggle.com/datasets>) with these terms and check the
licence on the dataset page before downloading — licences vary and
some resume datasets contain real people's personal data, which
should not be redistributed or indexed publicly:

- **Resume / CV:** search `resume dataset`, `cv dataset`,
  `resume screening`, `job description dataset`. Useful shapes:
  role -> required skills (like `cv_keywords.json`) and
  resume-text -> job-category rows. Prefer synthetic/anonymised
  sets; strip names, emails and phone numbers before indexing.
- **German QA:** search `german question answering`,
  `german squad`, `GermanQuAD` (a German SQuAD-style QA dataset by
  deepset; also available outside Kaggle). SQuAD-format files work
  as-is; other shapes may need converting to question/answer JSONL:
  one `{"question": ..., "answer": ...}` object per line.
- **German vocabulary / work terms:** search `german vocabulary`,
  `german english dictionary`, `berufsbezogenes deutsch`. CSV with
  term/translation/example columns ingests directly.

Whatever you add: keep the file in `data/datasets/`, note its
source and licence in this registry, run `python -m rag datasets`
to verify ingestion, `python -m rag eval` to check retrieval did
not regress, and `python -m rag train` to refresh WiseNtry-1B.
