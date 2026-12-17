"""Descriptive controls. Cross-fitting the temperature does not undo checkpoint selection."""

import numpy as np
from scipy.special import softmax, log_softmax
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from audit import arr, load, meta, names, out
from src.metrics import fit_temperature_scaling, compute_ece


def calibration(rows):
    logits = arr(rows, "logits")
    q = arr(rows, "soft_target")
    y = np.rint(arr(rows, "gt_score_norm") - 1).astype(int)
    for key, soft in [("raw", None), ("soft", q), ("hard", None)]:
        z = logits.copy()
        if key != "raw":
            for i, j in KFold(5, shuffle=True, random_state=23).split(y):
                t = fit_temperature_scaling(logits[i], y[i], soft[i] if soft is not None else None)[0]
                z[j] /= t
        lp = log_softmax(z, axis=-1)
        print(
            key,
            "hard NLL, ECE, soft CE",
            np.round(
                [
                    -lp[np.arange(len(y)), y].mean(),
                    compute_ece(softmax(z, axis=1), y),
                    -(q * lp).sum(1).mean(),
                ],
                5,
            ),
        )


def kadid(p, y):
    files = [r["image"].split("/")[-1].split("_") for r in meta["KADID10K"]]
    refs, types = [np.array(x) for x in list(zip(*files))[:2]]
    a, b = np.triu_indices(len(p), 1)
    correct = 0.5 + 0.5 * np.sign((p[a] - p[b]) * (y[a] - y[b]))
    same = types[a] == types[b]
    ref = refs[a] == refs[b]
    print(
        "KADID pair accuracy all / same type / different / same ref and type / same ref different type"
    )
    for m in (np.ones_like(same), same, ~same, same & ref, ~same & ref):
        i = m & (y[a] != y[b])
        print(i.sum(), round(correct[i].mean(), 5), end=" | ")
    print()


def stratified(rows):
    # Match the exact per-bin acceptance counts induced by variance selection.
    p, v = arr(rows, "pred_score"), arr(rows, "variance")
    e2 = (p + 1 - arr(rows, "gt_score_norm")) ** 2
    k = round(0.8 * len(p))
    keep = np.zeros(len(p), bool)
    keep[np.argsort(v)[:k]] = True
    bins = np.array_split(p.argsort(), 20)
    avg = sum(e2[b].mean() * keep[b].sum() for b in bins) / k
    print(
        "direct RMSE full, var, matched-score sqrt(expected MSE), keep high scores",
        np.round(np.sqrt([e2.mean(), e2[keep].mean(), avg, e2[np.argsort(-p)[:k]].mean()]), 6),
    )


if __name__ == "__main__":
    for d in meta:
        for e, k in names.items():
            if k not in ("B1", "V2", "S1", "D1V", "D1S", "D3S", "D3V", "W50"):
                continue
            rows = load(out / e / "preds" / (d + ".jsonl"), d)
            p, y = arr(rows, "pred_score"), arr(rows, "gt_score")
            print(d, k)
            if d == "KONIQ":
                calibration(rows)
            if d == "KADID10K":
                kadid(p, y)
            stratified(rows)
            if k == "B1":
                base = p
            elif k in ("S1", "D1S", "D3S"):
                i = np.argsort(-arr(rows, "entropy"))[: round(0.2 * len(p))]
                blend = p.copy()
                blend[i] = (p[i] + base[i]) / 2
                print("20% entropy cascade", spearmanr(blend, y).statistic)
