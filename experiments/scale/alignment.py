"""고정된 3층/6층 DB 쌍으로 질의 변환만 적합한다. 지도 라벨은 평가에서만 사용."""

import argparse
import io
import json
from zipfile import ZipFile

import numpy as np
from load_sets import ROOT, SEED
from run import norm, weights, dump, OUT


def match(x, y, query, orthogonal=False):
    a, b = x.mean(0), y.mean(0)
    cross = (x - a).T @ (y - b)
    if orthogonal:
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        mat = u @ vt
    else:
        gram = (x - a).T @ (x - a)
        mat = np.linalg.solve(
            gram + 0.01 * np.mean(np.diag(gram)) * np.eye(x.shape[1]), cross
        )
    return norm((query - a) @ mat + b)


def measure(q, x, truth):
    ranked = np.argsort(-(q @ x.T), kind="stable", axis=1)[:, :100]
    hits = np.take_along_axis(truth, ranked, 1)
    return 100 * np.stack([hits[:, :k].sum(1) / truth.sum(1) for k in [10, 100]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(ROOT.parents[1]))
    from pathlib import Path

    project = Path(ap.parse_args().root)
    manifest = json.loads((project / "training/data/scale_manifest.json").read_bytes())
    g, q, f = [manifest[k] for k in ["gallery_ids", "validation_query_ids", "families"]]
    assert len(g) == 4000 and len(q) == 100 and not set(q) & set(g)
    truth = np.array([[f[u] == f[v] for v in g] for u in q])
    labs = np.array([f[i] for i in q])
    basis = np.load(ROOT / "basis.npy").astype(float)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(g))
    idx = order[:500]
    rest = np.sort(order[500:])
    shuffle = rng.permutation(len(g))
    rows = []
    OUT.mkdir(exist_ok=True)
    for model in ["F", "D", "DW"]:
        cache = {}
        for seed in range(42, 47):
            with ZipFile(project / f"results/{model}_{seed}.zip") as z:
                with np.load(io.BytesIO(z.read("out.npz"))) as raw:
                    a, b = [raw[k].astype("float64") for k in ["3", "6"]]
            for tag in ["prefix", "weight"]:
                x, y = [
                    norm(t[:, :32] if tag == "prefix" else t @ basis) for t in (a, b)
                ]
                x, u = x[: len(g)], x[len(g) :]
                y, v = y[: len(g)], y[len(g) :]
                tests = {
                    "3to3": (u, x),
                    "6to6": (v, y),
                    "3to6": (u, y),
                    "orthogonal": (match(x, y, u, True), y),
                    "ridge": (match(x, y, u), y),
                    "shuffled": (match(x, y[shuffle], u), y),
                    "ridge500": (match(x[idx], y[idx], u), y),
                }
                for section, sel in [("DB4000", np.arange(len(g))), ("held3500", rest)]:
                    valid = truth[:, sel].any(1)
                    for name, (query, db) in tests.items():
                        if section == "held3500" and name not in [
                            "3to3",
                            "6to6",
                            "3to6",
                            "ridge500",
                        ]:
                            continue
                        cache.setdefault((tag, section, name), []).append(
                            measure(query[valid], db[sel], truth[valid][:, sel])
                        )
        for section, sel in [("DB4000", np.arange(len(g))), ("held3500", rest)]:
            valid = truth[:, sel].any(1)
            w = weights(labs[valid])
            for (tag, key, name), vals in cache.items():
                if key != section:
                    continue
                a = np.stack(vals)
                delta = a - np.stack(cache[tag, section, "3to3"])
                for i, k in enumerate((10, 100)):
                    val = a[:, i].mean(1)
                    x = delta[:, i].mean(1)
                    h = 2.7764451052 * x.std(ddof=1) / np.sqrt(5)
                    ci = np.percentile(w @ delta[:, i].mean(0), [2.5, 97.5])
                    rows.append(
                        [
                            model,
                            section,
                            int(valid.sum()),
                            tag,
                            name,
                            k,
                            val.mean(),
                            val.std(ddof=1),
                            x.mean(),
                            x.mean() - h,
                            x.mean() + h,
                            *ci,
                            int((x > 0).sum()),
                            *val,
                        ]
                    )
        print(model, "complete", flush=True)
    dump(
        "alignment.csv",
        [
            "model",
            "db",
            "queries",
            "projection",
            "condition",
            "K",
            "mean",
            "sd",
            "delta_vs_3to3",
            "seed_low",
            "seed_high",
            "family_low",
            "family_high",
            "wins",
            42,
            43,
            44,
            45,
            46,
        ],
        rows,
    )


if __name__ == "__main__":
    main()
