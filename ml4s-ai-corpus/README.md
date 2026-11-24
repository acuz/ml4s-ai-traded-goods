# Text corpus on AI hardware and data centres

Texts about the physical goods behind AI: chips, servers, cooling, power equipment, materials,
chip-making machines and devices with AI built in. Collected on 16 Nov 2026 for the ML4Science
project "AI-related goods in international trade" (CS-433, EPFL), to adapt or train an embedding
model and to serve as reference texts for an unsupervised classifier.

## What is here

| Source | Documents | Passages | Words | Content |
|---|---:|---:|---:|---|
| Wikipedia | 178 | 6,616 | 698,000 | Full articles on hardware, cooling, power, building, materials, chip manufacturing, AI-embedded devices |
| OpenAlex | 3,108 | 7,259 | 666,000 | Abstracts of journal and conference papers, 17 topics |
| arXiv | 2,332 | 4,816 | 417,000 | Abstracts of preprints, 15 topics |
| eu-LISA report | 76 pages | 327 | 31,000 | "Energy-Efficient Data Centres", 2026 |
| Waugh materials list | 185 | 185 | 2,000 | One-line descriptions of data-centre items |
| **Total** | **5,879** | **19,203** | **1.8 million** | |

## Files

- `corpus/corpus.jsonl`: one row per document.
- `corpus/passages.jsonl`: the same texts cut into passages of about 120 words at sentence ends.
  Use this file for embedding work; product descriptions are short, so short passages match them better.
- `data/<source>/`: the files as fetched, one folder per source.
- `scripts/`: the code that fetched and merged everything.

Every row has `id`, `source`, `topic`, `title`, `text`, `licence` and `hardware_terms`. Documents
also have `url`. `topic` is the search query group or article group the text came from, so you can
keep or drop whole themes (for example only `dc_cooling`, or everything except `ai_embedded`).

## Sources and licences

| Source | How it was collected | Licence |
|---|---|---|
| Wikipedia | 178 hand-picked article titles in 9 groups (`scripts/fetch_wikipedia.py`) | CC BY-SA 4.0 |
| arXiv | arXiv API, 15 abstract searches, up to 300 results each, sorted by relevance | arXiv metadata, CC0 1.0 |
| OpenAlex | OpenAlex API, 17 full-text searches, 200 results each, English, 2012 or later | OpenAlex data is CC0; the abstracts may be under publisher copyright. `is_open_access` marks the 2,772 open-access papers |
| eu-LISA report | PDF from eulisa.europa.eu, text extracted page by page | © eu-LISA, 2026. Reproduction authorised if the source is acknowledged |
| Waugh materials list | `data-input/enhanced_data_center_materials_v3.csv` from tradewartracker/ai-trade-index | MIT, Copyright (c) 2026 tradewartracker (notice in `data/waugh_materials/LICENSE`) |

The corpus is fine for training and analysis inside the project. Before putting it in a public
repository, drop the OpenAlex rows that are not open access and keep the Wikipedia attribution.

## Things to know before using it

- **The paper abstracts are noisy.** A search for "GPU deep learning" also returns papers about
  bioinformatics or scheduling software. `hardware_terms` counts how many words for physical goods
  (server, chiller, wafer, copper, ...) appear in the document. About 1,250 of the 5,440 abstracts
  have fewer than two; filtering on `hardware_terms >= 2` removes most off-topic papers. The count
  is not meaningful for the one-line Waugh items.
- **Wikipedia is closest to product language.** It says what a chiller or a busbar is and what it
  is made of. The abstracts are mostly about methods and measurements.
- **The corpus only covers AI-related goods.** A model also needs text about everything else
  (food, textiles, chemicals). The product descriptions in the project repository
  (`data/eurostat/CN.txt`, `data/descriptions/`) cover that side.
- **Waugh's list carries his framing.** It is about data-centre inputs and has no AI-embedded
  products. Its `ai_criticality` field is his rating, not a checked label.
- **OpenAlex is incomplete.** Without an API key the search is rate-limited, and the fetch stopped
  after 17 of 22 topics. Missing: on-device AI, robots, drones, smart cameras and AI trade. arXiv
  and Wikipedia cover the first four.

## Not included yet

These reports block scripted downloads or have no stable direct link. Download them in a browser,
save each as `data/reports/<name>/report.pdf`, and rerun the two commands below.

- LBNL, "2024 United States Data Center Energy Usage Report" (LBNL-2001637).
- JRC, "Energy Consumption in Data Centres and Broadband Communication Networks in the EU" (JRC135926), CC BY 4.0.
- IEA, "Energy and AI" (2025), CC BY 4.0.

## Rerunning

The fetch scripts use only the Python standard library. The report script needs `pypdf`
(installed in `.venv`).

```bash
python3 scripts/fetch_arxiv.py data/arxiv
python3 scripts/fetch_openalex.py data/openalex      # resumes with the topics that are missing
python3 scripts/fetch_wikipedia.py data/wikipedia    # resumes with the articles that are missing
.venv/bin/python scripts/extract_reports.py data/reports
python3 scripts/build_corpus.py data corpus
```

To add topics, edit the `QUERIES` or `TITLES` dictionary at the top of each fetch script.
A free OpenAlex API key (openalex.org/settings/api) removes the rate limit; add `api_key` to
the request parameters in `fetch_openalex.py`.

## Fine-tuned embedding model

`models/bge-small-ai-hardware/model` is `BAAI/bge-small-en-v1.5` fine-tuned on this corpus
(16 Nov 2026, 2 epochs, 11 minutes on an M1 Pro).

The model weights (87–127 MB each) are not in git; rerun the training command below to recreate
them. The small result files in `models/` (`eval*.txt`, `references_*.txt`) are included.

- **Training pairs:** 15,507 (title, passage) pairs. The loss (MultipleNegativesRankingLoss) pulls
  each title towards its own passage and away from the other passages in the batch. Abstracts with
  fewer than two hardware terms and the eu-LISA report are left out.
- **Held out:** 1 document in 20 (243 documents, 857 passages) is never seen in training.
- **Settings:** batch size 32, 192 tokens, learning rate 2e-5, seed 42. A batch of 64 ran a 16 GB
  laptop out of memory.

Results (`models/eval.txt`):

| Check | Original | Fine-tuned |
|---|---:|---:|
| Held-out retrieval, MRR@10 | 0.916 | 0.947 |
| Held-out retrieval, recall@10 | 0.839 | 0.940 |
| Product check, AUC High vs rest | 0.903 | 0.907 |
| Product check, AUC High vs Low | 0.922 | 0.931 |
| Product check, precision in top 655 | 0.395 | 0.395 |

The held-out retrieval asks the model to find a document's passages from its title. The product
check scores the 19,424 US import codes by similarity to Waugh's 185 data-centre items and compares
the ranking with Waugh's High labels, which are not ground truth. Fine-tuning helps on corpus text
and makes almost no difference on product codes. It is one training run, so the small product-check
gains may be noise.

```bash
.venv/bin/python scripts/finetune_embeddings.py corpus/passages.jsonl models/bge-small-ai-hardware
.venv/bin/python scripts/evaluate_embeddings.py models/bge-small-ai-hardware/heldout_pairs.jsonl \
    data/waugh_labels/hs10_classification_final_v3.csv data/waugh_materials/waugh_materials.jsonl \
    BAAI/bge-small-en-v1.5 models/bge-small-ai-hardware/model
```

## Corpus passages as reference texts

`scripts/compare_references.py` scores the US codes against corpus passages instead of Waugh's
185 items (17 Nov 2026). Precision in the top 655 against Waugh's High labels:

| Reference texts | Texts | Original model | Fine-tuned |
|---|---:|---:|---:|
| Waugh's 185 items | 185 | 0.395 | 0.395 |
| Wikipedia, data-centre groups | 5,076 | 0.411 | 0.437 |
| Wikipedia, all groups (adds AI-embedded devices) | 6,616 | 0.363 | 0.386 |
| Paper abstracts, >= 2 hardware terms | 9,563 | 0.357 | 0.348 |
| Whole corpus except Waugh | 16,506 | 0.362 | 0.391 |

Wikipedia's data-centre articles do best and put processors, GPUs, FPGAs and DRAM at the top, where
Waugh's list puts circuit breakers and relays. Adding the AI-embedded articles lowers the score
partly because Waugh rates devices such as smartphones Low. Full top-25 lists are in
`models/references_*.txt`.

```bash
.venv/bin/python scripts/compare_references.py data/waugh_labels/hs10_classification_final_v3.csv \
    corpus/passages.jsonl data/waugh_materials/waugh_materials.jsonl models/bge-small-ai-hardware/model \
    models/references_finetuned.txt
```

## Second base model: all-MiniLM-L6-v2

`models/minilm-ai-hardware/model` is `sentence-transformers/all-MiniLM-L6-v2` fine-tuned with the
same script, data and settings (20 Nov 2026, 5 minutes). Same held-out documents as the bge model.

| Check | bge original | bge fine-tuned | MiniLM original | MiniLM fine-tuned |
|---|---:|---:|---:|---:|
| Held-out retrieval, recall@10 | 0.839 | 0.940 | 0.868 | 0.927 |
| Precision in top 655, Waugh's items as reference | 0.395 | 0.395 | 0.374 | 0.347 |
| Precision in top 655, Wikipedia data-centre articles | 0.411 | **0.437** | 0.383 | 0.354 |

Fine-tuning helps both models on corpus text, but makes MiniLM worse on product codes. bge
fine-tuned with Wikipedia references remains the best combination. Each number is one run.

```bash
.venv/bin/python scripts/finetune_embeddings.py corpus/passages.jsonl models/minilm-ai-hardware \
    sentence-transformers/all-MiniLM-L6-v2
```
