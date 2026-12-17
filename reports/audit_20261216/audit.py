"""Recheck the archived December runs from local predictions. Writes only to stdout."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax, xlogy
from scipy.stats import spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.metrics import compute_iqa_metrics, compute_order_bias_metrics, fit_4p_logistic
from scripts.summarize_results import ORDER

cfg = yaml.safe_load((ROOT / "configs/baseline_koniq.yaml").read_text())
data = Path(cfg["paths"]["deqa_root"])
out = ROOT / "outputs"
results = ROOT / "results"
meta = {s["name"]: json.loads((data / s["meta"]).read_text()) for s in cfg["datasets"]["eval"]}
train = json.loads((data / cfg["datasets"]["train"]["meta"]).read_text())
exps = [e for e in ORDER if not e.startswith(("D3_S2", "D2_A3"))]
names = dict(
    zip(
        exps,
        "B0 B1 B0p B2 B3 N0 N1 N2 N3 BI A1 A2 V1 V2 S1 W25 W50 W75 WQ D1S D1SW D1V D3V D3S D3SW".split(),
        strict=True,
    )
)
cache = {d: {} for d in meta}
checks = Counter()


def arr(rows, field):
    return np.array([r[field] for r in rows])


def data_checks():
    mos = json.loads((data / "KONIQ/metas/mos.json").read_text())
    used = set()
    hashes = set()
    for name, rows in {"train": train, **meta}.items():
        paths = [data / r["image"] for r in rows]
        if name in ("train", "KONIQ"):
            used.update(p.name for p in paths)
        digests = [sha256(p.read_bytes()).digest() for p in paths]
        print(
            name,
            len(paths),
            "duplicates",
            len(paths) - len(set(paths)),
            "same bytes within",
            len(paths) - len(set(digests)),
            "shared with previous",
            len(hashes.intersection(digests)),
        )
        hashes.update(digests)
    gap = set(mos) - used
    print(
        "unused KonIQ", len(gap), "accessible", sum((data / "KONIQ/images" / f).is_file() for f in gap)
    )
    q = arr(train, "level_probs")[:, ::-1].copy()
    print("train mass", q.sum(1).min(), q.sum(1).max())
    q /= q.sum(1, keepdims=True)
    y = arr(train, "gt_score_norm")
    mean = q @ np.arange(1, 6)
    var = q @ np.arange(1, 6) ** 2 - mean**2
    print(
        "target vs MOS Pearson",
        np.corrcoef(mean, y)[0, 1],
        "abs quantiles",
        np.quantile(abs(mean - y), [0.5, 0.9, 0.99, 1]),
        "rank",
        spearmanr(mean, y).statistic,
        "target var vs std_norm^2 rank",
        spearmanr(var, arr(train, "std_norm") ** 2).statistic,
    )
    print(
        "KonIQ full MOS limits vs those implied by normalized training scores",
        np.min([float(i["mos"]) for i in mos.values()]),
        np.max([float(i["mos"]) for i in mos.values()]),
        np.polyval(np.polyfit(y, arr(train, "gt_score"), 1), [1, 5]),
    )


def load(path, d):
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    for i, (r, m) in enumerate(zip(rows, meta[d], strict=True)):
        assert r["index"] == i and r["id"] == m["id"] and r.get("image", m["image"]) == m["image"], (
            path,
            i,
        )
        assert r["gt_score"] == m["gt_score"] and r["gt_score_norm"] == m["gt_score_norm"]
    p = softmax(arr(rows, "logits"), axis=1)
    s = p @ np.arange(5)
    for name, value in [
        ("probs", p),
        ("pred_score", s),
        ("variance", (p * (np.arange(5) - s[:, None]) ** 2).sum(1)),
        ("entropy", -xlogy(p, p).sum(1)),
    ]:
        err = abs(value - arr(rows, name)).max()
        assert err < 2e-6, (path, name, err)
    checks["rows"] += len(rows)
    checks["files"] += 1
    return rows


def verify():
    for exp, label in names.items():
        saved = json.loads((results / (exp + "_summary.json")).read_text())
        temp = None
        for d, metrics in saved["datasets"].items():
            rows = load(out / exp / "preds" / (d + ".jsonl"), d)
            actual = compute_iqa_metrics(rows, temperature=temp)
            if d == "KONIQ":
                temp = actual["Temp_T"]
                checks["NLL_worse"] += int(actual["Raw_NLL"] < actual["TS_NLL"])
                checks["ECE_worse"] += int(actual["Raw_ECE"] < actual["TS_ECE"])
            for k, v in actual.items():
                assert abs(v - metrics[k]) < 1e-6, (exp, d, k, v, metrics[k])
            checks["forward"] += 1
            c = cache[d]
            c[label] = arr(rows, "pred_score")
            for k in ("variance", "entropy"):
                c[label + k] = arr(rows, k)
            if d == "LIVE-WILD" and saved.get("order_bias_livew"):
                rev = load(out / exp / "preds" / (d + "_rev.jsonl"), d)
                bias = compute_order_bias_metrics(rows, rev)
                for k, v in bias.items():
                    assert abs(v - saved["order_bias_livew"][k]) < 1e-6
                c[label + "rev"] = arr(rev, "pred_score")
                checks["reverse"] += 1
            if label in ("D3S", "D3V"):
                for view in ("crop85_fwd", "hflip_rev"):
                    extra = load(out / exp / "preds_tta" / f"{d}_{view}.jsonl", d)
                    c[label + view] = arr(extra, "pred_score")
                    checks["extra"] += 1
        p = out / exp / "train_log.json"
        if p.exists():
            history = json.loads(p.read_text())["history"]
            val = [v["koniq_val"]["SRCC"] for v in history]
            print(
                label,
                "epochs",
                len(val),
                "selected",
                np.argmax(val) + 1,
                "best-last",
                max(val) - val[-1],
                "final eval-best",
                saved["datasets"]["KONIQ"]["SRCC"] - max(val),
            )
    print("checks passed", checks)


def risk():
    saved = json.loads((results / "D4A_selective_cascade_summary.json").read_text())["risk_coverage"]
    print(
        "risk columns: dataset, model, 4p RMSE all/80, direct RMSE all/80, direct Var-abs_err SRCC, Var-std SRCC, Var-pred SRCC, 4p skill, direct skill"
    )
    for d, c in cache.items():
        y = arr(meta[d], "gt_score_norm")
        for exp, reports in saved.items():
            k = names[exp]
            p, v = c[k], c[k + "variance"]
            idx = np.argsort(v)

            def measure(error):
                sq = error[idx] ** 2
                oracle = (np.sort(sq).cumsum() / np.arange(1, len(sq) + 1)).mean()
                aurc = (sq.cumsum() / np.arange(1, len(sq) + 1)).mean()
                return (
                    np.sqrt(sq.mean()),
                    np.sqrt(sq[: round(0.8 * len(y))].mean()),
                    (sq.mean() - aurc) / (sq.mean() - oracle),
                )

            full, keep, skill = measure(fit_4p_logistic(p, y) - y)
            for a, b in zip([full, keep, skill], ["full_rmse", "rmse80", "aurc_skill"]):
                assert abs(a - reports[d][b]) < 1e-6
            err = abs(p + 1 - y)
            raw, rawkeep, rawskill = measure(err)
            vals = [
                full,
                keep,
                raw,
                rawkeep,
                *[spearmanr(v, z).statistic for z in (err, arr(meta[d], "std_norm"), p)],
                skill,
                rawskill,
            ]
            print(d, k, *[f"{a:.5f}" for a in vals])


def subgroups():
    for d, c in cache.items():
        y = arr(meta[d], "gt_score")
        files = [Path(x["image"]).stem for x in meta[d]]
        if d == "LIVE-WILD":
            for k in ("V2", "S1", "D1V", "D1S", "D3V", "D3S"):
                diff = c[k] - c[k + "rev"]
                print(
                    k,
                    "order MAD, signed, centered MAD, fwd/rev SRCC",
                    *[
                        round(v, 6)
                        for v in (
                            abs(diff).mean(),
                            diff.mean(),
                            abs(diff - diff.mean()).mean(),
                            spearmanr(c[k], c[k + "rev"]).statistic,
                        )
                    ],
                )
        if d not in ("AGIQA3K", "KADID10K"):
            continue
        groups = np.array([s.rsplit("_", 1)[0] if d == "AGIQA3K" else s.split("_")[1] for s in files])
        keys = ("B1", "B3", "S1", "W50", "D1S", "D3S")
        print(d, "within group SRCC", keys)
        values = []
        for g in np.unique(groups):
            i = groups == g
            values.append([spearmanr(c[k][i], y[i]).statistic for k in keys])
            print(g, i.sum(), np.round(values[-1], 4))
        print("group macro", np.round(np.mean(values, 0), 4))


if __name__ == "__main__":
    data_checks()
    verify()
    risk()
    subgroups()
