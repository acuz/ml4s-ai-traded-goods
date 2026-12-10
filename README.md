# AI-related goods in international trade

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

Which traded goods embed or enable AI? The project classifies product codes of the EU Combined
Nomenclature (CN8) and of other fine-grained classifications by whether the goods embed or
enable AI. It looks at how stable that classification is across language models, prompts and
embeddings, and applies it to public trade data. New categories beyond AI / not AI are welcome.

A possible extension uses firm-level data: linking AI-enabled products on firm websites to product codes.

The baseline is Waugh (2026), who labelled US 10-digit import and export codes by their relevance to
AI data centres.

The data sources are described in [data/README.md](data/README.md).

The current results are in the report: [report/11_dec_final.tex](report/11_dec_final.tex).

## Pipeline

Every step is one script in [scripts/](scripts/), run from the repository root. Each code gets a
**category** (1 to 7, where 7 is Not AI-related) and a **level** (None, Minor, Major, Dedicated);
Major and Dedicated together are "core AI".

```mermaid
flowchart LR
    CN[9,793 CN8 codes<br>data/eurostat/CN.txt] --> S[1 Sample<br>1,000 codes]
    S --> L[2 Label<br>Opus + codebook]
    CN --> E[3 Embed<br>all codes]
    L --> C[4 Classify<br>2 logistic regressions]
    E --> C
    E --> K[5 Cluster<br>UMAP + HDBSCAN]
    L --> K
    C --> O[category + level<br>for every code]
```

| Step | Script | Input | Output | In git? |
|---|---|---|---|---|
| 1 Sample | `sample_random.py`, `sample_waugh_oversample.py` | `data/eurostat/CN.txt`, Waugh's labels | `outputs/samples/*.csv` | yes |
| 2 Label | `label_opus.py` (one run), `run_opus_all.py` (all runs) | a sample + a codebook | `outputs/labels/<sample>__<codebook>/` | yes |
| 3 Embed | `finetune_minilm.py` (optional), `embed_codes.py` | `CN.txt` (+ AI-hardware corpus for fine-tuning) | `models/`, `outputs/embeddings/` | embeddings yes, models no |
| 4 Classify | `train_logistic.py`, `compare_model.py` | embeddings + Opus labels | `outputs/logistic/<run>/` | yes |
| 5 Cluster | `cluster_codes.py` | embeddings + Opus labels | `outputs/clusters/<run>/` | yes |
| Extra: PCA | `generate_embedding.py`, `run_dimensional_reduction.py` | Opus labels | `src/outputs/embeddings/`, `src/outputs/pca/` | yes |

### Setup

```bash
python -m venv .venv && source .venv/bin/activate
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

### 2. Label with Opus

Claude Opus labels every sampled code with a codebook (the rules), through the Message Batches API.
The run is resumable and stores every raw answer in `raw_responses.jsonl`, the permanent record,
since Opus cannot be rerun identically.

```bash
python scripts/run_opus_all.py --dry-run     # check all prompts, no API calls
python scripts/run_opus_all.py               # 2 samples x codebooks v3, v5, v6
python scripts/label_opus.py --sample outputs/samples/random_n1000_seed2026.csv \
    --codebook scripts/codebook_v7.md        # one sample with one codebook
```

| Codebook | What changes |
|---|---|
| [v3](scripts/codebook_v3.md) | Baseline. Level follows the product as described; Dedicated only if the description names AI hardware |
| [v5](scripts/codebook_v5.md) | Level follows what most of the traded value is used for; Dedicated may be given to generic codes; four unclear cases settled |
| [v6](scripts/codebook_v6.md) | v5 with closed lists of AI-related goods and "if in doubt, None" |
| [v7](scripts/codebook_v7.md) | v6 with v3's Dedicated rule, because the value-based Dedicated was not reproducible (not run yet) |

Read `labels.csv` with `keep_default_na=False`, otherwise pandas turns the level `None` into a missing value.

### 3. Embed

The embeddings of all four models are in `outputs/embeddings/`, so steps 4 and 5 run without this step.
The fine-tuned models themselves (`models/`) are not in git: to re-embed with them, run `finetune_minilm.py`
first (it learns from AI-hardware texts in [ml4s-ai-corpus/](ml4s-ai-corpus/), no labels).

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

### 4. Classify

Two logistic regressions (category and level) on the embeddings, evaluated with 5-fold
cross-validation that holds out whole HS4 headings. `--mode predict` labels all 9,793 codes.

```bash
for s in random_n1000_seed2026 waugh_oversample_n1000_seed2026; do
  for v in 3 5 6; do
    python scripts/train_logistic.py --out outputs/logistic \
      --embeddings outputs/embeddings/all-MiniLM-L6-v2_tokdefault \
      --ref-file outputs/labels/${s}__codebook_v${v}/labels.csv
  done
done

# paired bootstrap: is model B significantly better than model A?
python scripts/compare_model.py <run A>/oof_predictions.csv <run B>/oof_predictions.csv
```

Repeat the loop with the other embedding folders (`bge-base-en-v1.5_tokdefault`,
`minilm-ai-corpus_tokdefault`, `bge-ai-corpus_tokdefault`) to get all 24 runs of the report.

### 5. Cluster

Groups all codes without labels, then marks "AI regions" where most Opus-labelled codes are AI-related;
their unlabelled codes are candidates the classifiers may have missed. Open `clusters.html` for the map.

```bash
python scripts/cluster_codes.py --embeddings outputs/embeddings/minilm-ai-corpus_tokdefault_desc
```

## Repository layout

```
data/            input data (Eurostat CN list, Waugh's US labels); see data/README.md
scripts/         the pipeline above and the codebooks (codebook_v*.md)
outputs/         samples, Opus labels, classifier and clustering results
ml4s-ai-corpus/  AI-hardware texts used to fine-tune the embedding models
report/          LaTeX report
src/outputs/     PCA experiment results
notebooks/       earlier exploration (500-code reference set, Qwen); not part of the pipeline
```

## Team

- Sanem Sarioglu (sanem.sarioglu@epfl.ch)
- Ozan Erdal (ozan.erdal@epfl.ch)
- Ana Zaric (ana.zaric@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
