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

## Constant part


REPO = Path("..").resolve()
CN_FILE = REPO / "data" / "eurostat" / "CN.txt"
REF_DIR = Path("../notebooks/outputs") / "reference"                # notebook 03's files (read only)
REF_FILE = "ml4s-ai-traded-goods/notebooks/outputs/reference/reference_labels.csv"
LABELS_FILE = "minilm_labels.csv"

VALID_ON = date(2026, 1, 1)                            # the 9,793 CN8 codes valid on this date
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


# Setup 
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Load the CN8 codes and build the input text
def _d(s: str) -> date:
    return datetime.strptime(s, "%d/%m/%Y").date()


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


def parent_path(cn8: str, parents: dict) -> str:
    out = []
    for k in (2, 4, 6):
        p = parents.get(cn8[:k])
        if p and p not in out:
            out.append(p)
    return " > ".join(out)


def product_text(row) -> str:
    return f"CN8 code: {row.cn8}\nDescription: {row.description}\nParent headings: {row.parents}"


#load code
def load_code(cn_path: Path, valid_on: date)-> pd.DataFrame:
    codes, parents= load_cn(cn_path, valid_on)
    codes["parents"]= codes.cn8.map(lambda x: parent_path(x, parents))
    codes["hs4"]= codes.cn8[:4]
    codes["text"] = [product_text(r) for r in codes.itertuples()]
    return codes


# load model
def load_model(model_name: str, max_tokens=None, device=None):
    if device is not None:
        device = device 
    else:
        device = pick_device()
    model = SentenceTransformer(model_name, device=device)
    if max_tokens is not None: # otherwise keep models limit
        model.max_seq_length = max_tokens
    return model

def embed_text(model_name, texts, batch_size= 64):
    return model_name.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)

def report_truncate(model, texts):
    limit= model.max_seq_length
    n_tok = np.array([len(model.tokenizer(t)["input_ids"]) for t in texts])
    print(f"token limit {limit}; word pieces per text: median {np.median(n_tok):.0f}, "
          f"99th percentile {np.percentile(n_tok, 99):.0f}; {(n_tok > limit).mean():.1%} of texts cut")


# load thereferences label for training part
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

# Cross-validation folds, grouped by HS4 heading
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

# Two classifier and the combined lables
def fit_lr(X: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)


def choose_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    # Inner cross-validation on the training codes only, grouped by HS4; picks C by macro F1.
    splits = list(GroupKFold(n_splits=INNER_FOLDS).split(X, y, groups))
    mean_f1 = {C: np.mean([f1_score(y[va], fit_lr(X[tr], y[tr], C).predict(X[va]), average="macro", zero_division=0)
                           for tr, va in splits]) for C in C_GRID}
    return max(mean_f1, key=mean_f1.get)


def fit_heads(X: np.ndarray, df: pd.DataFrame) -> dict:
    heads = {}
    for col in ("category", "level"):
        y = df[col].values
        heads[col] = fit_lr(X, y, choose_C(X, y, df.hs4.values))
    return heads


def head_probs(heads: dict, X: np.ndarray) -> tuple:
    # Probability of each category (columns 1-7) and each level; a class unseen in training gets 0.
    P_cat = pd.DataFrame(heads["category"].predict_proba(X), columns=heads["category"].classes_)
    P_lvl = pd.DataFrame(heads["level"].predict_proba(X), columns=heads["level"].classes_)
    return P_cat.reindex(columns=list(CATEGORIES), fill_value=0.0), P_lvl.reindex(columns=LEVELS, fill_value=0.0)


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


# Out of fold prediction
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
    

# Scoring against the Opus reference labels
def score(df: pd.DataFrame) -> dict:
    # Copied from notebook 04. df: Opus's label/category/level and the prediction's q_label/q_category/q_level.
    worst = {l: ("Dedicated" if LEVELS.index(l) < 2 else "None") for l in LEVELS}
    q_level = df.q_level.fillna(df.level.map(worst))
    return {
        "exact label": (df.q_label == df.label).mean(),
        "category macro F1": f1_score(df.category, df.q_category.fillna(0).astype(int), labels=list(CATEGORIES),
                                      average="macro", zero_division=0),
        "level kappa (quadratic)": cohen_kappa_score(df.level, q_level, labels=LEVELS, weights="quadratic"),
        "core-AI F1": f1_score(df.level.isin(["Dedicated", "Major"]), df.q_level.isin(["Dedicated", "Major"]), zero_division=0),
    }


def bootstrap(df: pd.DataFrame, n: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = {h: g for h, g in df.groupby("hs4")}
    heads = list(groups)
    draws = [score(pd.concat([groups[h] for h in rng.choice(heads, size=len(heads))])) for _ in range(n)]
    d = pd.DataFrame(draws)
    return pd.DataFrame({"score": pd.Series(score(df)), "confidence interval low": d.quantile(0.025), "confidence interval high": d.quantile(0.975)})


def score_oof(ref: pd.DataFrame, oof: pd.DataFrame)-> pd.DataFrame:
    ev = ref[["cn8", "description",  "hs4", "fold", "weight", "label", "category", "level", "reason"]].join(
    oof[["label", "category", "level", "confidence", "p_core"]].add_prefix("q_"))
    return ev, bootstrap(ev)


def label_all(heads, X, codes, ref, method, ref_sha):
    assert len(X) == len(codes), f"{len(X)} embeddings but {len(codes)} codes"
    pred = combine(*head_probs(heads, X)).drop(columns=["head_category", "head_level"])
    pred.index = codes.index
    labels = codes[["cn8", "description", "parents", "hs4"]].join(pred)
    labels["core_ai"] = labels.level.isin(["Dedicated", "Major"])
    labels["in_reference_sample"] = labels.cn8.isin(ref.cn8)
    labels["method"], labels["reference_sha"] = method, ref_sha
    return labels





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