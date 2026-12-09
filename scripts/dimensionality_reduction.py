
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
from helper import score
from helper import head_probs
from helper import combine
from helper import fit_heads
from helper import SEED
from helper import N_BOOT


#Evaluate PCA dimensionality reduction using out-of-fold predictions.
def evaluate_dimensionality(X,ref, dimensions=None,n_folds=5, seed=0 ):
    initial_dim = X.shape[1]

    if dimensions is None:
        dimensions = [256, 128, 64, 32, 16]
    dimensions = list(dict.fromkeys(dimensions))

    # None represents the original embedding baseline
    configurations = [None] + dimensions

    evaluations = {}
    chosen_C = {n: [] for n in configurations}

    for n in configurations:
        parts = []
        for k in range(n_folds):
            # Same train/test split as in the original experiment
            tr = (ref.fold != k).values
            te = (ref.fold == k).values
            Xtr = X[tr]
            Xte = X[te]
            # Fit PCA only on the training fold
            if n is not None:
                max_components = min( Xtr.shape[0], Xtr.shape[1])
                if n > max_components:
                    raise ValueError(
                        f"{n} components requested,but fold {k} "
                        f"supports at most {max_components}."
                    )

                pca = PCA(n_components=n, random_state=seed )
                Xtr = pca.fit_transform(Xtr)
                Xte = pca.transform(Xte)

            heads = fit_heads(Xtr, ref[tr])
            pred = combine(*head_probs(heads, Xte))
            pred.index = ref.index[te]
            parts.append(pred)
            chosen_C[n].append((heads["category"].C, heads["level"].C))

        oof = pd.concat(parts).sort_index()
        evaluations[n] = (ref[["cn8", "hs4", "label", "category", "level"]].join(oof[["label", "category", "level"]].add_prefix("q_")))

 
    results = pd.DataFrame({
        initial_dim if n is None else n: score(evaluations[n])
        for n in configurations
    }).T

    results.index.name = "components"
    return evaluations, results, chosen_C


def paired_diff(ev_a, ev_b, n=N_BOOT, seed=SEED):
    # Same HS4 headings drawn for both methods, so the  difference is paired.
    rng = np.random.default_rng(seed)
    ga = {h: g for h, g in ev_a.groupby("hs4")}
    gb = {h: g for h, g in ev_b.groupby("hs4")}
    heads = list(ga)
    diffs = [] 
    for i in range(n):
        pick = rng.choice(heads, size=len(heads), replace=True, )
        sa = score(pd.concat([ga[h] for h in pick]))
        sb = score(pd.concat([gb[h] for h in pick]))
        diffs.append({k: sb[k] - sa[k] for k in sa})
    d = pd.DataFrame(diffs)
    point = pd.Series({k: v -score(ev_a)[k] for k, v in score(ev_b).items()})
    return pd.DataFrame({"difference": point, "confidence interval low": d.quantile(0.025), "confidence interval high": d.quantile(0.975)})



def explained_variance(X, dimensions=None, seed=42):
    max_components = min(X.shape)

    if dimensions is None:
        dimensions = [
            n for n in [16, 32, 64, 128, 256, 384, 512]
            if n <= max_components
        ]

    pca = PCA(n_components=max(dimensions), random_state=seed).fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    return pd.DataFrame({
        "components": dimensions,
        "explained_variance": [
            cumulative[n - 1] for n in dimensions
        ]
    })

