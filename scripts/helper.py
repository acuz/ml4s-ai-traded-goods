# This is a helper file for the embedding script
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score
from pathlib import Path
from datetime import date
from datetime import datetime
import torch
import random
from sentence_transformers import SentenceTransformer
import hashlib
from sklearn.model_selection import StratifiedGroupKFold

"""
Defines the dataset paths, cross-validation settings,
bootstrap parameters, random seed and valid classification
categories and labels.
"""

REPO = Path(__file__).resolve().parent.parent
CN_FILE = REPO / "data" / "eurostat" / "CN.txt"
LABELS_FILE = "minilm_labels.csv"

VALID_ON = date(2026, 1, 1)            
N_FOLDS = 5
INNER_FOLDS = 3
C_GRID = [0.1, 1, 10, 100]
N_BOOT = 1000
SEED = 0

CATEGORIES = {1: "Semiconductors and compute", 2: "Chip manufacturing", 3: "Networking",
              4: "Data-centre infrastructure", 5: "Critical raw materials",
              6: "AI-embedded products", 7: "Not AI-related"}
LEVELS = ["None", "Minor", "Major", "Dedicated"]                 # ordered
VALID_LABELS = ([f"{c}-{l}" for c in (1, 2, 3) for l in ("Dedicated", "Major", "Minor")]
                + ["4-Minor", "5-Minor"]
                + [f"6-{l}" for l in ("Dedicated", "Major", "Minor")] + ["7-None"])

PAIRS = [(int(l.split("-")[0]), l.split("-")[1]) for l in VALID_LABELS]
CORE_PAIRS = np.array([lvl in ("Dedicated", "Major") for _, lvl in PAIRS])


# Setup functions
"""
Sets random seeds to ensure reproducibility.

Input:
    seed: Random seed (default: SEED).

Output:
    None. Sets seeds for Python, NumPy and PyTorch
"""
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

"""
Selects the available computing device.

Input:
    None.

Output:
    Device name: "cuda", "mps" or "cpu".
"""
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"




#CN code loading and text preparation
"""
Converts a date string into a Python date object.

Input:
    s: Date string in DD/MM/YYYY format.

Output:
    Python date object.
"""
def _d(s: str) -> date:
    return datetime.strptime(s, "%d/%m/%Y").date()

"""
Loads valid CN codes and their descriptions for a given date.
Separates CN8 codes from their parent headings.

Input:
    path: Path to the CN nomenclature file.
    valid_on: Date used to determine valid CN codes.

Output:
    df: DataFrame containing CN8 codes and descriptions.
    parents: Dictionary containing parent heading descriptions.
"""
def load_cn(path: Path, valid_on: date):
    codes, parents = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            c, vf, vt, desc = parts[:4]
            if not c.isdigit() or not (_d(vf) <= valid_on <= _d(vt)):
                continue
            desc = " ".join(desc.split())
            if len(c) == 8:
                codes.append((c, desc))
            elif len(c) in (2, 4, 6):
                parents[c] = desc
    df = pd.DataFrame(codes, columns=["cn8", "description"]).sort_values("cn8", ignore_index=True)
    return df, parents

"""
Retrieves the hierarchical parent descriptions of a CN8 code.

Input:
    cn8: CN8 code.
    parents: Dictionary of parent heading descriptions.

Output:
    String containing the parent descriptions.
"""
def parent_path(cn8: str, parents: dict) -> str:
    out = []
    for k in (2, 4, 6):
        p = parents.get(cn8[:k])
        if p and p not in out:
            out.append(p)
    return " > ".join(out)

"""
Combines the CN8 code, product description and parent headings
into a single text representation.

Input:
    row: Row containing the CN8 code, description and parent headings.

Output:
    Formatted text string.
"""
def product_text(row) -> str:
    return f"CN8 code: {row.cn8}\nDescription: {row.description}\nParent headings: {row.parents}"

"""
Loads CN8 codes, adds their parent descriptions and HS4 headings,
and builds the final text representation.

Input:
    cn_path: Path to the CN nomenclature file.
    valid_on: Date used to determine valid CN codes.

Output:
    DataFrame containing CN8 codes, descriptions, parent headings,
    HS4 headings and formatted text.
"""
def load_code(cn_path: Path, valid_on: date)-> pd.DataFrame:
    codes, parents= load_cn(cn_path, valid_on)
    codes["parents"]= codes.cn8.map(lambda x: parent_path(x, parents))
    codes["hs4"]= codes.cn8.str[:4]
    codes["text"] = [product_text(r) for r in codes.itertuples()]
    return codes



# Embedding functions
"""
Loads a SentenceTransformer model and optionally sets its
maximum token length and computing device.

Input:
    model_name: SentenceTransformer model identifier.
    max_tokens: Optional maximum sequence length.
    device: Optional computing device.

Output:
    Loaded SentenceTransformer model.
"""
def load_model(model_name: str, max_tokens=None, device=None):
    if device is not None:
        device = device 
    else:
        device = pick_device()
    model = SentenceTransformer(model_name, device=device)
    if max_tokens is not None: # otherwise keep models limit
        model.max_seq_length = max_tokens
    return model

"""
Generates normalized embeddings for a collection of texts.

Input:
    model_name: Loaded SentenceTransformer model.
    texts: Collection of input texts.
    batch_size: Number of texts processed per batch.

Output:
    NumPy array containing the generated embeddings.
"""
def embed_text(model_name, texts, batch_size= 64):
    return model_name.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)

"""
Reports token length statistics and the proportion of texts
exceeding the model's maximum token limit.

Input:
    model: Loaded SentenceTransformer model.
    texts: Collection of input texts.

Output:
    NumPy array containing the token length of each text.
    Prints truncation statistics to the terminal.
"""
def report_truncate(model, texts):
    limit= model.max_seq_length
    n_tok = np.array([len(model.tokenizer(t)["input_ids"]) for t in texts])
    print(f"token limit {limit}; word pieces per text: median {np.median(n_tok):.0f}, "
          f"99th percentile {np.percentile(n_tok, 99):.0f}; {(n_tok > limit).mean():.1%} of texts cut")



# Reference labels and cross-validation
"""
Loads and filters valid reference labels and matches them
with the corresponding CN8 codes.

Input:
    reference_file: Path to the reference label CSV.
    codes: DataFrame containing CN8 codes and formatted texts.

Output:
    ref: Filtered reference DataFrame.
    REF_SHA: Hash identifying the reference file.
"""
def load_references(reference_file, codes)-> pd.DataFrame:
    assert reference_file.exists(), f"{reference_file} does not exist"
    # keep_default_na=False: otherwise pandas reads the level "None" as a missing value
    ref_all = pd.read_csv(reference_file, dtype={"cn8": str, "hs4": str}, keep_default_na=False, na_values=[""])
    ref_all["cn8"] =ref_all["cn8"].str.zfill(8)
    ref_all["hs4"] = ref_all["cn8"].str[:4] 
    REF_SHA = hashlib.sha256(reference_file.read_bytes()).hexdigest()[:12]
    assert set(ref_all.level.dropna()) <= set(LEVELS), f"unexpected levels: {set(ref_all.level.dropna()) - set(LEVELS)}"

    ref = ref_all[ref_all.flag.isna() & ref_all.label.isin(VALID_LABELS)].copy()
    ref = ref.merge(codes[["cn8", "text"]], on="cn8", how="left").reset_index(drop=True)
    assert ref.text.notna().all(), "some reference codes are not in the CN8 list"
    ref["category"] = ref.category.astype(int)
    print(f"{reference_file} (sha {REF_SHA}): {len(ref_all)} codes, {len(ref)} with a valid Opus label, "
      f"{len(ref_all) - len(ref)} left out (flagged)")

    counts = ref.label.value_counts().reindex(VALID_LABELS).fillna(0).astype(int)
    print(counts.to_string())
    return ref, REF_SHA

"""
Creates group cross-validation folds using HS4 headings,
ensuring that codes from the same heading remain in the same fold.

Input:
    ref: Reference DataFrame.
    n_folds: Number of cross-validation folds.
    seed: Random seed.

Output:
    reference: Reference DataFrame with assigned fold numbers.
    fold_table: Distribution of labels, codes and HS4 headings per fold.
"""
def make_folds(ref, n_folds, seed):
    reference= ref.copy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    reference["fold"] = -1
    for k, (_, test_idx) in enumerate(sgkf.split(reference, reference.label, groups=reference.hs4)):
        reference.loc[test_idx, "fold"] = k
    assert reference.groupby("hs4").fold.nunique().max() == 1, "an HS4 heading is split across folds"

    fold_table = pd.crosstab(reference.label, reference.fold).reindex(VALID_LABELS).fillna(0).astype(int)
    fold_table.loc["codes"] = reference.groupby("fold").size()
    fold_table.loc["HS4 headings"] = reference.groupby("fold").hs4.nunique()
    return reference, fold_table



# Classification functions
"""
Trains a class-balanced logistic regression classifier.

Input:
    X: Training feature matrix.
    y: Training labels. 
    C: Regularisation parameter.

Output:
    Fitted LogisticRegression model.
"""
def fit_lr(X: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)

"""
Selects the optimal regularisation parameter using inner
cross-validation and macro F1.

Input:
    X: Training feature matrix.
    y: Training labels.
    groups: HS4 group identifiers.

Output:
    Best regularisation parameter C.
"""
def choose_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    # Inner cross-validation on the training codes only, grouped by HS4; picks C by macro F1.
    splits = list(GroupKFold(n_splits=INNER_FOLDS).split(X, y, groups))
    mean_f1 = {C: np.mean([f1_score(y[va], fit_lr(X[tr], y[tr], C).predict(X[va]), average="macro", zero_division=0)
                           for tr, va in splits]) for C in C_GRID}
    return max(mean_f1, key=mean_f1.get)

"""
Trains separate logistic regression classifiers for category
and level prediction, selecting C independently for each.

Input:
    X: Training embedding matrix.
    df: Training DataFrame containing category, level and HS4.

Output:
    Dictionary containing the fitted category and level classifiers.
"""
def fit_heads(X: np.ndarray, df: pd.DataFrame) -> dict:
    heads = {}
    for col in ("category", "level"):
        y = df[col].values
        heads[col] = fit_lr(X, y, choose_C(X, y, df.hs4.values))
    return heads

"""
Generates category and level prediction probabilities.

Input:
    heads: Dictionary containing fitted category and level classifiers.
    X: Embedding matrix to predict.

Output:
    P_cat: DataFrame containing category probabilities.
    P_lvl: DataFrame containing level probabilities.
"""
def head_probs(heads: dict, X: np.ndarray) -> tuple:
    # Probability of each category (columns 1-7) and each level; a class unseen in training gets 0.
    P_cat = pd.DataFrame(heads["category"].predict_proba(X), columns=heads["category"].classes_)
    P_lvl = pd.DataFrame(heads["level"].predict_proba(X), columns=heads["level"].classes_)
    return P_cat.reindex(columns=list(CATEGORIES), fill_value=0.0), P_lvl.reindex(columns=LEVELS, fill_value=0.0)

"""
Combines category and level probabilities to identify the most
probable valid category-level label combination.

Input:
    P_cat: Category probability DataFrame.
    P_lvl: Level probability DataFrame.

Output:
    DataFrame containing predicted labels, categories, levels,
    confidence scores and core-AI probabilities.
"""
def combine(P_cat: pd.DataFrame, P_lvl: pd.DataFrame) -> pd.DataFrame:
    # Best valid pair: P(category) x P(level) over  the 15 allowed labels.
    P = np.column_stack([P_cat[c].values * P_lvl[l].values for c, l in PAIRS])
    P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    best = P.argmax(axis=1)
    return pd.DataFrame({
        "label": np.array(VALID_LABELS)[best],
        "category": [PAIRS[i][0] for i in best],
        "level": [PAIRS[i][1] for i in best],
        "confidence": P.max(axis=1),
        "p_core": P[:, CORE_PAIRS].sum(axis=1),
        "head_category": P_cat.values.argmax(axis=1) + 1,# each head's own first choice, for the check below
        "head_level": np.array(LEVELS)[P_lvl.values.argmax(axis=1)],
    })




# Prediction and evaluation functions
"""
Generates out-of-fold predictions across the cross-validation folds.

Input:
    X_ref: Embedding matrix for the reference observations.
    ref: Reference DataFrame containing labels and fold assignments.
    n_fold: Number of cross-validation folds.

Output:
    oof: DataFrame containing out-of-fold predictions.
    chosen: DataFrame containing the selected C values for each fold.
"""
def out_of_fold(X_ref: np.ndarray, ref: pd.DataFrame, n_fold: int):
    parts, chosen = [], []
  
    for k in range(n_fold):
        tr, te = (ref.fold != k).values, (ref.fold == k).values
        heads = fit_heads(X_ref[tr], ref[tr])
        pred = combine(*head_probs(heads, X_ref[te]))
        pred.index = ref.index[te]
        parts.append(pred)
        chosen.append({"fold": k, "test codes": int(te.sum()), "C category": heads["category"].C, "C level": heads["level"].C})
    
    oof = pd.concat(parts).sort_index()
    return oof,  pd.DataFrame(chosen).set_index("fold")
    
"""
Evaluates predictions against the Opus reference labels.

Input:
    df: DataFrame containing reference labels and predicted labels.

Output:
    Dictionary containing exact label accuracy, AI F1,
    category macro F1, quadratic weighted kappa and core-AI F1.
"""
def score(df: pd.DataFrame) -> dict:
    worst = {l: ("Dedicated" if LEVELS.index(l) < 2 else "None") for l in LEVELS}
    q_level = df.q_level.fillna(df.level.map(worst))
    return {
        "exact label": (df.q_label == df.label).mean(),
        "AI F1": f1_score(df.label != "7-None", df.q_label != "7-None", zero_division=0),
        "category macro F1": f1_score(df.category, df.q_category.fillna(0).astype(int), labels=list(CATEGORIES),
                                      average="macro", zero_division=0),
        "level kappa (quadratic)": cohen_kappa_score(df.level, q_level, labels=LEVELS, weights="quadratic"),
        "core-AI F1": f1_score(df.level.isin(["Dedicated", "Major"]), df.q_level.isin(["Dedicated", "Major"]), zero_division=0),
    }

"""
Estimates confidence intervals for evaluation metrics using
bootstrap resampling of HS4 headings.

Input:
    df: Evaluation DataFrame containing reference and predicted labels.
    n: Number of bootstrap resamples.
    seed: Random seed.

Output:
    DataFrame containing the original scores and 95% confidence intervals.
"""
def bootstrap(df: pd.DataFrame, n: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = {h: g for h, g in df.groupby("hs4")}
    heads = list(groups)
    draws = [score(pd.concat([groups[h] for h in rng.choice(heads, size=len(heads))])) for _ in range(n)]
    d = pd.DataFrame(draws)
    return pd.DataFrame({"score": pd.Series(score(df)), "confidence interval low": d.quantile(0.025), "confidence interval high": d.quantile(0.975)})

"""
Combines reference labels with out-of-fold predictions and
calculates evaluation metrics with bootstrap confidence intervals.

Input:
    ref: Reference DataFrame.
    oof: DataFrame containing out-of-fold predictions.

Output:
    ev: Combined evaluation DataFrame.
    bootstrap_results: DataFrame containing scores and confidence intervals.
"""
def score_oof(ref: pd.DataFrame, oof: pd.DataFrame)-> pd.DataFrame:
    ev = ref[["cn8", "description",  "hs4", "fold", "weight", "label", "category", "level", "reason"]].join(
    oof[["label", "category", "level", "confidence", "p_core"]].add_prefix("q_"))
    return ev, bootstrap(ev)

#Prediction for all CN8 codes
"""
Applies trained classifiers to all CN8 embeddings to generate
predictions and identify codes included in the reference sample.

Input:
    heads: Dictionary containing fitted category and level classifiers.
    X: Embedding matrix for all CN8 codes.
    codes: DataFrame containing CN8 codes and descriptions.
    ref: Reference DataFrame.
    method: Identifier of the embedding or classification method.
    ref_sha: Hash identifying the reference file.

Output:
    DataFrame containing predicted labels, categories, levels,
    confidence scores, core-AI classifications and reference membership.
"""
def label_all(heads, X, codes, ref, method, ref_sha):
    assert len(X) == len(codes), f"{len(X)} embeddings but {len(codes)} codes"
    pred = combine(*head_probs(heads, X)).drop(columns=["head_category", "head_level"])
    pred.index = codes.index
    labels = codes[["cn8", "description", "parents", "hs4"]].join(pred)
    labels["core_ai"] = labels.level.isin(["Dedicated", "Major"])
    labels["in_reference_sample"] = labels.cn8.isin(ref.cn8)
    labels["method"], labels["reference_sha"] = method, ref_sha
    return labels




"""
Compares two sets of predictions using a paired bootstrap
over HS4 headings.

Input:
    ev_a: Evaluation DataFrame of Model A (baseline).
    ev_b: Evaluation DataFrame of Model B (model being tested).
    n: Number of bootstrap resamples.
    seed: Random seed.

Output:
    DataFrame containing performance differences (B - A),
    95% confidence intervals, the share of draws favouring Model B
    and a statistical significance indicator.
"""
def paired_diff(ev_a, ev_b, n=N_BOOT, seed=SEED):
    # Positive difference = B better than A. The same HS4 headings are drawn for both models.
    rng = np.random.default_rng(seed)
    ga = {h: g for h, g in ev_a.groupby("hs4")}
    gb = {h: g for h, g in ev_b.groupby("hs4" )}
    heads = list(ga)
    base = {k: score(ev_b)[k] - score(ev_a)[k] for k in score(ev_a)}
    draws = [] 
    for i in range(n):
        pick = rng.choice(heads, size=len(heads))
        sa = score(pd.concat([ga[h] for h in pick]))
        sb = score(pd.concat([gb[h] for h in pick]))
        draws.append({k: sb[k] - sa[k] for k in sa})
    d = pd.DataFrame(draws)
    out = pd.DataFrame({"difference": pd.Series(base),
                        "confidence interval low": d.quantile(0.025), "confidence interval high": d.quantile(0.975)})
    out["share of draws B > A"] = (d > 0).mean()
    out["significant"] = (out["confidence interval low"] > 0) | (out["confidence interval high"] < 0) # not 0 diff incuded
    return out
