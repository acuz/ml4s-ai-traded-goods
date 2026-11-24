import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def uncertainty_report(clf, X_test, y_true, name):
    proba = clf.predict_proba(X_test).max(axis=1)    
    pred = clf.predict(X_test)
    wrong = pred != np.asarray(y_true)

    print(f"=== {name} ===")
    print("Mean confidence when right:", proba[~wrong].mean().round(3))
    print("Mean confidence when wrong:", proba[wrong].mean().round(3))

    # Error rate by confidence band
    res = pd.DataFrame({"proba": proba, "wrong": wrong})
    res["band"] = pd.cut(res["proba"], [0, 0.5, 0.7, 0.9, 1.0])
    table = (res.groupby("band", observed=True)["wrong"]
               .agg(n_codes="count", error_rate="mean").round(3))
    print(table)

    # Histogram
    plt.figure(figsize=(6, 4))
    plt.hist([proba[~wrong], proba[wrong]], bins=20,
             label=["right", "wrong"], stacked=True)
    plt.xlabel("classifier confidence")
    plt.ylabel("number of codes")
    plt.title(name)
    plt.legend()
    plt.show()

    return pd.DataFrame({"proba": proba, "wrong": wrong}, index=y_true.index)