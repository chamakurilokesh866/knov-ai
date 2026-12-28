# WiseNtry multimodal datasets - server tools, not LLM weight stuffing

Answer: Yes, more Kaggle datasets help - as specialist server-side tools routed by WiseNtry
(leaf classifier, crop tabular model, OCR extractor), validated + calibrated + abstaining.
Baking leaf images into the LLM makes it slower/less accurate; a 5-20MB classifier is
faster, measurable, replaceable. E2B multimodal fine-tune later can consume image-text
pairs generated from these tools, with tool output as ground truth.

Priority: P0 leaf (PlantVillage CC0 upstream + PlantDoc CC-BY field + Rice CC0),
crop recommendation (Apache-2.0), invoice OCR (CC-BY synthetic).
Reject commercial: NC/ND/Unknown/scraped-no-rights (e.g. Indian Food 2026 NC-SA,
Google-Images food sets despite Apache/CC0 labels - provenance conflict = quarantine).

Files: dataset_registry_v2.json, validate_registry.py, notebooks/ (4 priority, SMOKE first).
Promotion gates + server validation contract are in the registry JSON.
Licence must be pinned at download (slug+version+date+screenshot): PlantVillage copies
on Kaggle list conflicting licences vs upstream CC0.

## v3 expansion (2026-12-28) beyond plants
Registry v3: 28 datasets. New approved/pinned: GTSRB traffic sign (CC0/CC BY), DocLayNet layout
(CDLA-Permissive), Indian banknotes (CC BY, denomination only), ISL INCLUDE landmarks (MIT,
signer-held-out), Indian plates (CC0, detect/blur only), pothole (CC BY), Open Images subset
(animal/food/vehicle, per-image licence manifest), Arabic Food (CC0 eval-first).
Quarantine SA: Fruits-360, RDD2022 road damage. Rejected commercial: Food-101 (Foodspotting
rights), FUNSD (non-commercial), Animals10 (GPL/scraped), WildlifeReID (NC mixed).
Notebooks: traffic_sign, doc_layout, currency, isl_landmarks, plate_pothole, open_images_animals.

## v4 expansion (2026-12-28) many more categories
Registry v4: 70 datasets, 18 notebooks. New approved: PPE, industrial hazards, flood, wildfire, car damage, fish, Common Voice, ESC-10, PlotQA, UCI tabular, Fashion-MNIST(eval). Quarantine: D-Fire, weather, Open Products Facts(ODbL/SA), IoTKITs, Oxford Pet(SA), insect, COCO(per-image filter), SQuAD(SA), 14 text/pose/handwriting categories licence-verify. Rejected commercial: Stanford Cars, barcode-unknown, HomeObjects AGPL, Birds525 scraped, DeepFashion NC, ImageNet NC, ChartQA GPL, ESC-50 NC, iNaturalist default NC.

## v5 specific text/audio/handwriting (2026-12-28)
Registry v5: 83 datasets. Approved specific: IIIT Indic handwriting, Natural Earth, NSynth, GermanQuAD, CUAD, SMS spam, PhiUSIIL phishing, BillSum, MBPP, UCI heart/energy, IndicQA+MMLU eval-only. Quarantine: Kathbath, FSD50K filtered, GLDv2 filtered, BPCC, FEVER SA, GoEmotions, HierText SA. Rejected: MathWriting NC-SA, HaGRID, Yoga82 scraped, How2Sign NC, FigureQA NC, Samanantar NC, LIAR unknown.

## v6 document expansion (2026-12-28)
Registry v6: 143 datasets (83 -> 143, +60 document), 25 notebooks (+7 document). Approved/pinned: CORD receipts CC-BY, PubLayNet/PubTabNet CDLA (PMC per-article filter), DUDE CC-BY, ContractNLI/MAUD CC-BY, LEDGAR, InLegalNER MIT, FinQA/ConvFinQA/DocFinQA, EUR-Lex CC-BY, Gesetze im Internet, GovData DL-DE, data.gov.in GODL, UK OGL, GovReport, GT4HistOCR, TextOCR, peS2o ODC-By, OpenAlex CC0, Standard Ebooks CC0 (EU filter), PopResume synthetic.
Quarantine: TabFact/ToTTo/WikiTable SA, SROIE/Kleister/TableBank/D4LA/PRImA unknown, MIDV SA/conflict, OCR-D SA/per-library, IndicSTR12 scraped images, MLT/DocVQA/InfoVQA/MP-DocVQA unknown, PMC/arXiv/LibreTexts per-item, TAT-QA conflict, MultiEURLEX SA, Gutenberg/Indian Acts per-title.
Rejected commercial: XFUND NC-SA, DocILE NC research, M6Doc NC-ND, IAM/RIMES/Total-Text NC, Enron/SpamAssassin no licence+PII, iFixit/WikiHow NC-SA, SlideVQA eval-only, ILDC NC, OpenStax current NC-SA.
Notebooks: doc_receipt_table, doc_layout_v2, doc_qa_finance, doc_legal_contracts, doc_gov_de_in_eu, doc_ocr_historical_scene, doc_science_books. SMOKE-first, licence-gate, grouped splits, abstain <0.60. Not run/published.
