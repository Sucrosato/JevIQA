"""Paired, within-dataset resampling and fixed-dataset randomized routing checks."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from audit import arr, load, meta, names, out

N = 2000
rng = np.random.default_rng(20261216)
pairs = [
    ("B1", "B0"),
    ("B3", "B1"),
    ("V2", "V1"),
    ("V1", "B2"),
    ("S1", "B3"),
    ("W50", "S1"),
    ("W50", "B1"),
    ("W50", "W25"),
    ("W50", "W75"),
    ("D1S", "S1"),
    ("D1V", "V2"),
    ("D3S", "D1S"),
    ("D3V", "D1V"),
    ("W50", "D1SW"),
    ("D3S+B1", "D1S+B1"),
    ("D3S+B1", "S1+B1"),
    ("D3S+B1", "W50"),
    ("TTA-S", "D3S"),
    ("TTA-V", "D3V"),
    ("TTA-S", "W50"),
]


def unit_rank(x):
    r = rankdata(x, axis=-1)
    r -= r.mean(-1, keepdims=True)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def draws(d):
    # KADID reference IDs and AGIQA numeric suffixes are resampled as blocks.
    # For AGIQA this is a sensitivity check, not a verified prompt mapping.
    files = [Path(m["image"]).stem for m in meta[d]]
    if d == "KADID10K":
        groups = [s.split("_")[0] for s in files]
    elif d == "AGIQA3K":
        groups = [s.rsplit("_", 1)[1] for s in files]
    else:
        groups = list(range(len(files)))
    _, inv = np.unique(groups, return_inverse=True)
    g = max(inv) + 1
    print(d, "groups", g)
    return rng.multinomial(g, np.full(g, 1 / g), size=N)[:, inv]


def weighted_rank(x, w):
    # Centered midranks with multiplicities w. Recompute ranks on every resample.
    _, code = np.unique(x, return_inverse=True)
    size = max(code) + 1
    ix = code + size * np.arange(len(w))[:, None]
    count = np.bincount(ix.ravel(), weights=w.ravel(), minlength=size * len(w)).reshape(len(w), size)
    ranks = (count.cumsum(1) - 0.5 * count)[:, code] - 0.5 * w.sum(1, keepdims=True)
    return ranks / np.sqrt((w * ranks**2).sum(1, keepdims=True))


def compare(d):
    y = arr(meta[d], "gt_score")
    c = {}
    routes = []
    for e, k in names.items():
        if k not in set(sum(pairs, ())) | {"D3V", "D3S", "B3"}:
            continue
        rows = load(out / e / "preds" / f"{d}.jsonl", d)
        p = c[k] = arr(rows, "pred_score")
        if k in ("D1S", "S1", "D3S", "B3"):
            c[k + "+B1"] = (p + c["B1"]) / 2
        if k in ("D3S", "D3V"):
            crop, flip = [
                arr(load(out / e / "preds_tta" / f"{d}_{v}.jsonl", d), "pred_score")
                for v in ("crop85_fwd", "hflip_rev")
            ]
            c["TTA-" + k[-1]] = (p + flip + crop) / 3
            routes.append((k + "-crop", p, (p + crop) / 2, arr(rows, "variance")))
            if k == "D3S":
                routes.append((k + "-B1", p, c[k + "+B1"], arr(rows, "entropy")))
    yr = unit_rank(y)
    scores = {k: unit_rank(p) @ yr for k, p in c.items()}
    w = draws(d)
    boot = {k: [] for k in c}
    for chunk in np.array_split(w, 40):
        r = weighted_rank(y, chunk) * chunk
        for k, p in c.items():
            boot[k].extend((r * weighted_rank(p, chunk)).sum(1))
    ii = np.repeat(np.arange(len(y)), w[0])
    for k, p in c.items():
        assert abs(unit_rank(y[ii]) @ unit_rank(p[ii]) - boot[k][0]) < 1e-10
    gates = {}
    n = len(y)
    count = round(0.2 * n)
    for name, p, mix, unc in routes:

        def gate(sig):
            q = p.copy()
            i = np.argsort(-sig)[:count]
            q[i] = mix[i]
            return unit_rank(q) @ yr

        # Uniform routing at exactly the same per-dataset budget.
        rand = []
        for _ in range(40):
            subset = np.argpartition(rng.random((N // 40, n)), count, axis=1)[:, :count]
            q = np.tile(p, (N // 40, 1))
            q[np.arange(len(q))[:, None], subset] = mix[subset]
            rand.extend(unit_rank(q) @ yr)
        gates[name] = [gate(unc), gate(-p), gate(-abs(p - 2)), *rand]
    return scores, boot, gates


if __name__ == "__main__":
    runs = [compare(d) for d in meta]
    print("model |", *meta, "| macro | OOD macro")
    for k in runs[0][0]:
        scores = np.array([x[0][k] for x in runs])
        print(k, np.round(scores, 6), round(scores.mean(), 6), round(scores[1:].mean(), 6))
    print("delta | macro [2.5%,97.5%] | per dataset [2.5%,97.5%]")
    for a, b in pairs:
        point = np.mean([s[a] - s[b] for s, _, _ in runs])
        diff = np.array([np.subtract(t[a], t[b]) for _, t, _ in runs])
        ci = lambda x: np.quantile(x, [0.025, 0.975]).round(6).tolist()
        print(a, "minus", b, round(point, 6), ci(diff.mean(0)), *[ci(x) for x in diff])
    print(
        "gate, dataset | uncertainty | low-score | near-2 | random mean, 95% range | fraction random >= gate"
    )
    for k in runs[0][-1]:
        values = np.array([r[k] for _, _, r in runs])
        for d, r in zip([*meta, "avg"], [*values, values.mean(0)]):
            rand = r[3:]
            print(k, d, np.round(r[:3], 6), round(rand.mean(), 6), ci(rand), (rand >= r[0]).mean())
