# AI-related goods in international trade

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

Which traded goods embed or enable AI? There is no official list. This project labels the 9,793
product codes of the EU Combined Nomenclature (CN8, 2026) with a **category** (what kind of AI good)
and a **level** (how much of its value is AI-related):

1. Claude Opus labels samples of codes following a written codebook (the rules). These labels are the
   reference; three codebook versions are compared.
2. Two logistic regressions on sentence embeddings (MiniLM, BGE-base, and versions of both fine-tuned
   on AI-hardware texts) learn from those labels and label every code.
3. Clustering (UMAP + HDBSCAN) finds groups of AI-related codes without labels.

On 900 codes held out from every earlier choice, the final setup (BGE-base embeddings, codebook v5,
trained on all 3,100 labelled codes) reaches an AI-related F1 of 0.67 [0.54, 0.76] and a category
macro F1 of 0.61 [0.47, 0.71] against Opus.

The starting point is Waugh (2026), who labelled US 10-digit codes by their relevance to AI data
centres; we use his ratings only to decide which codes to sample. The data sources are described in
[data/README.md](data/README.md).

Report: [report/report.pdf](report/report.pdf) (source: [report/final_report_ieee.tex](report/final_report_ieee.tex), course template).

## Pipeline

Every step is one script in [scripts/](scripts/), run from the repository root. Each code gets a
**category** (1 to 7, where 7 is Not AI-related) and a **level** (None, Minor, Major, Dedicated);
Major and Dedicated together are "core AI".

```mermaid
flowchart LR
    CN[9,793 CN8 codes<br>data/eurostat/CN.txt] --> S[1 Sample<br>1,000 codes]
    S --> L[2 Label<br>Opus + codebook]
    L --> F[6 Final score<br>held-out codes]
    C --> F
    CN --> E[3 Embed<br>all codes]
    L --> C[4 Classify<br>2 logistic regressions]
    E --> C
    E --> K[5 Cluster<br>UMAP + HDBSCAN]
    L --> K
    C --> O[category + level<br>for every code]
```

| Step | Script | Input | Output | In git? |
|---|---|---|---|---|
| 1 Sample | `sample_random.py`, `sample_waugh_oversample.py`, `sample_model_oversample.py` | `data/eurostat/CN.txt`, Waugh's labels, our predictions | `outputs/samples/*.csv` | yes |
| 2 Label | `label_opus.py` (one run), `run_opus_all.py` (all runs) | a sample + a codebook | `outputs/labels/<sample>__<codebook>/` | yes |
| 3 Embed | `finetune_minilm.py` (optional), `embed_codes.py` | `CN.txt` (+ AI-hardware corpus for fine-tuning) | `models/`, `outputs/embeddings/` | embeddings yes, models on Google Drive |
| 4 Classify | `train_logistic.py`, `compare_model.py`, `compare_samples_common_test.py`, `pooled_cv.py` | embeddings + Opus labels | `outputs/logistic/`, `outputs/predictions/`, `outputs/common_test/`, `outputs/pooled_cv/` | yes |
| 5 Cluster | `cluster_codes.py` | embeddings + Opus labels | `outputs/clusters/<run>/` | yes |
| 6 Final score | `final_eval.py` | embeddings + all labels + held-out labels | `outputs/final_eval/<run>/` | yes |
| Extra: PCA | `generate_embedding.py`, `run_dimensional_reduction.py` | Opus labels | `src/outputs/embeddings/`, `src/outputs/pca/` | yes |

### Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
export ANTHROPIC_API_KEY=...        # only needed for step 2
```

### 1. Sample

Two samples of 1,000 codes. The random sample is unbiased but holds only 29 to 60 AI codes. The
oversample draws 40% from HS6 groups Waugh rated High, 30% from the rest of chapters 84, 85 and 90,
and 30% from everything else; a `weight` column scales results back to all 9,793 codes. Waugh's
ratings only decide what is drawn; they are never used as labels.

```bash
python scripts/sample_random.py              # outputs/samples/random_n1000_seed2026.csv
python scripts/sample_waugh_oversample.py    # outputs/samples/waugh_oversample_n1000_seed2026.csv
```

Two more samples of 1,000 (appendix A of the report) use the same 40/30/30 design, but the 40% comes
from our own best classifiers instead of Waugh: (A) codes BGE-base + v5 predicts AI-related, (B) the
800 codes the fine-tuned BGE + v6 rates most likely core AI. The predictions are made in step 4
(`--mode predict`).

```bash
python scripts/sample_model_oversample.py --target ai \
    --predictions outputs/predictions/bge-base-en-v1.5_tokdefault_seed0_waugh_oversample_n1000_seed2026__codebook_v5/labels_all_codes.csv \
    --out outputs/samples/bgebase_v5_ai_oversample_n1000_seed2026.csv
python scripts/sample_model_oversample.py --target core --top-k 800 \
    --predictions outputs/predictions/bge-ai-corpus_tokdefault_seed0_waugh_oversample_n1000_seed2026__codebook_v6/labels_all_codes.csv \
    --out outputs/samples/ftbge_v6_core_oversample_n1000_seed2026.csv
```

The held-out test sample (step 6) takes 900 codes from none of the four samples above, with the
Waugh design (all 118 remaining Waugh-High codes, then 391 + 391):

```bash
python scripts/sample_waugh_oversample.py --take-all-flagged --n 900 \
    --exclude outputs/samples/{random,waugh_oversample,bgebase_v5_ai_oversample,ftbge_v6_core_oversample}_n1000_seed2026.csv \
    --out outputs/samples/holdout_n900_seed2026.csv
```

### 2. Label with Opus

Claude Opus labels every sampled code with a codebook (the rules), through the Message Batches API.
The run is resumable and stores every raw answer in `raw_responses.jsonl`, the permanent record,
since Opus cannot be rerun identically.

```bash
python scripts/run_opus_all.py --dry-run     # check all prompts, no API calls
python scripts/run_opus_all.py               # random + Waugh samples x codebooks v3, v5, v6
python scripts/label_opus.py --sample outputs/samples/random_n1000_seed2026.csv \
    --codebook scripts/codebook_v7.md        # one sample with one codebook
```

Samples A and B were labelled with `label_opus.py` under v3, v5 and v6, the held-out sample under v5 only
(it is never used for any choice).

| Codebook | What changes |
|---|---|
| [v3](scripts/codebook_v3.md) | Baseline. Level follows the product as described; Dedicated only if the description names AI hardware |
| [v5](scripts/codebook_v5.md) | Level follows what most of the traded value is used for; Dedicated may be given to generic codes; four unclear cases settled |
| [v6](scripts/codebook_v6.md) | v5 with closed lists of AI-related goods and "if in doubt, None" |
| [v7](scripts/codebook_v7.md) | v6 with v3's Dedicated rule, because the value-based Dedicated was not reproducible (proposal, not run) |

Earlier drafts (v0, v1, v4) are kept in [notebooks/](notebooks/) to show how the rules developed.

Read `labels.csv` with `keep_default_na=False`, otherwise pandas turns the level `None` into a missing value.

### 3. Embed

The embeddings of all four models are in `outputs/embeddings/`, so steps 4 and 5 run without this step.
The fine-tuned models themselves (`models/`) are too large for git. **Download the checkpoints** from
[Google Drive](https://drive.google.com/drive/folders/1GQDEAY0geAVW9M7XXMg1b0pX3LfBnQzG) (`minilm-ai-corpus.zip`, 80 MB; `bge-ai-corpus.zip`, 377 MB) and unzip them into
`models/`:

```bash
mkdir -p models && cd models && unzip ~/Downloads/minilm-ai-corpus.zip && unzip ~/Downloads/bge-ai-corpus.zip && cd ..
python scripts/embed_codes.py --model models/minilm-ai-corpus      # loads like any sentence-transformers model
```

Or recreate them with `finetune_minilm.py` (it learns from AI-hardware texts in
[ml4s-ai-corpus/](ml4s-ai-corpus/), no labels; about 8 and 29 minutes on a laptop):

```bash
python scripts/embed_codes.py                                    # all-MiniLM-L6-v2
python scripts/embed_codes.py --model BAAI/bge-base-en-v1.5      # BGE-base

python scripts/finetune_minilm.py                                # -> models/minilm-ai-corpus
python scripts/embed_codes.py --model models/minilm-ai-corpus

python scripts/finetune_minilm.py --base-model BAAI/bge-base-en-v1.5 \
    --out models/bge-ai-corpus --batch-size 16 --max-tokens 192
python scripts/embed_codes.py --model models/bge-ai-corpus

python scripts/embed_codes.py --model models/minilm-ai-corpus --text description   # for clustering
```

Fine-tuning settings, pair counts and package versions are saved next to each model in
`training_info.json`.

### 4. Classify

Two logistic regressions (category and level) on the embeddings, evaluated with 5-fold
cross-validation that holds out whole HS4 headings. `--mode predict` labels all 9,793 codes.

```bash
for s in random_n1000_seed2026 waugh_oversample_n1000_seed2026; do
  for v in 3 5 6; do
    python scripts/train_logistic.py \
      --embeddings outputs/embeddings/all-MiniLM-L6-v2_tokdefault \
      --ref-file outputs/labels/${s}__codebook_v${v}/labels.csv
  done
done

# paired bootstrap: is model B significantly better than model A?
python scripts/compare_model.py <run A>/oof_predictions.csv <run B>/oof_predictions.csv
```

Repeat the loop with the other embedding folders (`bge-base-en-v1.5_tokdefault`,
`minilm-ai-corpus_tokdefault`, `bge-ai-corpus_tokdefault`) to get all 24 runs of the report.

Within-sample scores are not comparable across samples, because each sample is scored on its own
codes. `compare_samples_common_test.py` scores the classifiers of all four samples on the same codes
(all 3,100 labelled codes, 5 folds grouped by HS4; Tables 6 and 7 of the report):

```bash
python scripts/compare_samples_common_test.py      # outputs/common_test/scores.csv
```

Labels for all codes, used to draw samples A and B:

```bash
python scripts/train_logistic.py --mode predict --out outputs/predictions \
    --embeddings outputs/embeddings/bge-base-en-v1.5_tokdefault \
    --ref-file outputs/labels/waugh_oversample_n1000_seed2026__codebook_v5/labels.csv
```

#### Pooled development-set check

Run `python scripts/pooled_cv.py`. It uses the saved BGE-base embeddings,
the four v5 label files and `outputs/samples/holdout_n900_seed2026.csv`. The script keeps the
first valid label per CN8 in the same order as the final evaluation (random, Waugh, model A,
model B). It checks the 3,100 development codes against the 900 holdout IDs without loading
holdout labels.

Five outer folds hold out entire HS4 headings. Within each training fold, three grouped inner
folds select C separately for category and level by macro F1. See `outputs/pooled_cv/` for the
out-of-fold predictions, fold counts, selected C values, per-fold scores and pooled scores
with 95% percentile intervals from 1,000 HS4 bootstrap draws.

This is a supplementary check of the selected model on unseen headings within the enriched
development pool. Scores are unweighted because the four sampling designs differ. They do
not estimate performance across the full CN8 catalogue.

### 5. Cluster

Groups all codes without labels, then marks "AI regions" where most Opus-labelled codes are AI-related;
their unlabelled codes are candidates the classifiers may have missed. Open `clusters.html` for the map.

```bash
python scripts/cluster_codes.py --embeddings outputs/embeddings/minilm-ai-corpus_tokdefault_desc
```

### 6. Final score on held-out codes

The setup was fixed before this step: BGE-base embeddings, codebook v5, trained on all 3,100 labelled
codes of the four samples. It is scored once on the 900 held-out codes. "Weighted" uses the sample
weights to estimate the scores on all codes not labelled before.

```bash
python scripts/final_eval.py --embeddings outputs/embeddings/bge-base-en-v1.5_tokdefault \
    --train-labels outputs/labels/{random,waugh_oversample,bgebase_v5_ai_oversample,ftbge_v6_core_oversample}_n1000_seed2026__codebook_v5/labels.csv \
    --test-labels outputs/labels/holdout_n900_seed2026__codebook_v5/labels.csv
```

| Held-out scores (95% interval, HS4 bootstrap) | Unweighted | Weighted |
|---|---|---|
| AI-related F1 | 0.67 [0.54, 0.76] | 0.63 |
| Category macro F1 | 0.61 [0.47, 0.71] | 0.71 |
| Exact label | 0.94 | 0.98 |

The held-out set has only 3 core-AI codes, so core-AI F1 is not estimated there; the pooled check
above gives 0.45 [0.21, 0.67].

## Repository layout

```
data/            input data (Eurostat CN list, Waugh's US labels); see data/README.md
scripts/         the pipeline above and the codebooks used (codebook_v3, v5, v6; v7 proposed)
outputs/         samples, Opus labels, embeddings, classifier, clustering and final results
ml4s-ai-corpus/  AI-hardware texts used to fine-tune the embedding models (own README)
models/          fine-tuned embedding models (download from Google Drive, see step 3)
report/          report.pdf and its LaTeX source
src/outputs/     PCA experiment (appendix C): generate_embedding.py, run_dimensional_reduction.py
notebooks/       earlier codebook drafts (v0, v1, v4)
```

## Team

- Sanem Sarioglu (sanem.sarioglu@epfl.ch)
- Ozan Erdal (ozan.erdal@epfl.ch)
- Ana Zaric (ana.zaric@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
