"""시드와 질의를 짝지어 깊이별 검색 감소와 차이의 차이를 계산한다."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parents[1]
OUT = ROOT / "results"
MF = json.loads((P / "training/data/scale_manifest.json").read_bytes())
G, Q, F = MF["gallery_ids"], MF["validation_query_ids"], MF["families"]
seeds = range(42, 47)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_table(name):
    with (OUT / name).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def rank(v):
    u, i, n = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) * 0.5)[i]


def partial(a, b, controls):
    controls = np.column_stack([np.ones(len(a))] + [rank(x) for x in controls])

    def resid(v):
        z = rank(v)
        return z - controls @ np.linalg.lstsq(controls, z, rcond=None)[0]

    return np.corrcoef(resid(a), resid(b))[0, 1]


def resample():
    groups, ix = np.unique(
        [".".join(F[q].split(".")[:2]) for q in Q], return_inverse=True
    )
    n = len(groups)
    return (
        np.random.default_rng(20261213)
        .multinomial(n, np.full(n, 1 / n), size=20000)[:, ix]
        .astype(float)
    )


def paired(delta, w, mask):
    x = delta[:, mask]
    byseed = x.mean(1)
    margin = np.std(byseed, ddof=1) * 2.7764451052 / np.sqrt(5)
    den = w[:, mask].sum(1)
    boot = (w[:, mask] @ x.mean(0))[den > 0] / den[den > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        n=int(mask.sum()),
        delta=byseed.mean(),
        seed_low=byseed.mean() - margin,
        seed_high=byseed.mean() + margin,
        fold_low=lo,
        fold_high=hi,
        positive=int((byseed > 1e-9).sum()),
        **{f"seed{s}": v for s, v in zip(seeds, byseed)},
    )


def score(x, db, truth, fmatch):
    sim = unit(x) @ db.T
    ix = np.argpartition(-sim, [9, 10, 99, 100], axis=1)
    boundary = np.take_along_axis(sim, ix[:, [9, 10, 99, 100]], axis=1)
    ties = (boundary[:, 0] == boundary[:, 1]) | (boundary[:, 2] == boundary[:, 3])
    if ties.any():
        ix[ties] = np.argsort(-sim[ties], axis=1, kind="stable")
    hit = np.take_along_axis(truth, ix[:, :100], axis=1)
    return np.stack(
        [
            100 * hit[:, :10].sum(1) / truth.sum(1),
            100 * hit.sum(1) / truth.sum(1),
            10 * np.take_along_axis(fmatch, ix[:, :10], axis=1).sum(1),
        ]
    )


def main():
    assert len(Q) == 100 and len(G) == 4000 and not set(Q) & set(G)
    truth = np.array([[F[q] == F[g] for g in G] for q in Q])
    fold = np.array(
        [[F[q].rsplit(".", 2)[0] == F[g].rsplit(".", 2)[0] for g in G] for q in Q]
    )
    w = resample()
    db = {}
    prior = load_table("graph.csv")
    graph = [r for r in prior if r["tag"] == "clean"]
    assert [r["query"] for r in graph] == Q

    def col(k):
        return np.array([float(r[k]) for r in graph])

    types = [
        "clean",
        "random_fixed",
        "far_fixed",
        "matched_fixed",
        "random_degree",
        "far_degree",
        "allfar_fixed",
        "allrandom_fixed",
        "thirdfar_fixed",
        "thirdrandom_fixed",
    ]
    sets = {
        "all": np.ones(100, bool),
        "nonzero": np.array([not F[q].endswith(".0") for q in Q]),
        "short": col("n") < 100,
        "long": col("n") >= 100,
        "CO_low": col("co") < 0.125,
        "CO_high": col("co") >= 0.125,
        "connected": col("disconnected") == 0,
    }
    sets.update({k: np.array([F[q].startswith(k + ".") for q in Q]) for k in "abcdg"})
    groups = []
    for t in types:
        if t.endswith("degree"):
            continue
        rows = [r for r in prior if r["tag"] == t]
        groups.append(
            dict(
                method=t,
                **{
                    k: np.mean([float(r[k]) for r in rows])
                    for k in [
                        "edges",
                        "far_edges",
                        "removed",
                        "mean_hops",
                        "disconnected",
                        "efficiency",
                        "reach3",
                        "reach6",
                        "long_reach3",
                        "long_reach6",
                    ]
                },
            )
        )
    save("graph_summary.csv", groups)
    for seed in seeds:
        with ZipFile(P / "results" / f"DW_{seed}.zip") as z:
            with np.load(io.BytesIO(z.read("out.npz"))) as raw:
                for d in [3, 6]:
                    for dim in (32, 128):
                        db[seed, d, dim] = unit(
                            raw[str(d)][:4000, :dim].astype("float64")
                        )
    stats = {}
    trials = []
    for tag in types:
        reps = 1 if tag in ("clean", "allfar_fixed") else 5
        arr = np.empty((reps, 5, 2, 2, 3, 100))
        for trial in range(reps):
            with np.load(OUT / f"{tag}_{trial}.npz") as z:
                for si, s in enumerate(seeds):
                    for j, d in enumerate([3, 6]):
                        v = z[f"{s}_{d}"].astype(float)
                        for k, dim in enumerate([32, 128]):
                            arr[trial, si, j, k] = score(
                                v[:, :dim], db[s, d, dim], truth, fold
                            )
                            trials.append(
                                dict(
                                    method=tag,
                                    trial=trial,
                                    seed=s,
                                    depth=d,
                                    dim=dim,
                                    **dict(
                                        zip(
                                            ["R10", "R100", "samefold10_pct"],
                                            arr[trial, si, j, k].mean(1),
                                        )
                                    ),
                                )
                            )
        stats[tag] = arr.mean(axis=0)
        print(tag, stats[tag][:, :, 0, :2, :].mean((0, 3)).round(3), flush=True)
    save("trials.csv", trials)
    summary = []
    checks = []
    correlations = []
    for k, dim in enumerate([32, 128]):
        for j, metric in enumerate(["R10", "R100", "samefold10_pct"]):
            sub = {key: val[:, :, k, j, :] for key, val in stats.items()}
            gap = sub["clean"][:, 1] - sub["clean"][:, 0]
            for name, mask in sets.items():
                if mask.sum() < 1:
                    continue
                for tag, v in sub.items():
                    v = v[:, :, mask]
                    avg = v.mean((0, 2))
                    summary.append(
                        dict(
                            group=name,
                            n=int(mask.sum()),
                            dim=dim,
                            metric=metric,
                            condition=tag,
                            layer3=avg[0],
                            layer6=avg[1],
                            gap=avg[1] - avg[0],
                        )
                    )
            for method, random, target in [
                ("primary", "random_fixed", "far_fixed"),
                ("distance_match", "matched_fixed", "far_fixed"),
                ("degree_update", "random_degree", "far_degree"),
                ("third", "thirdrandom_fixed", "thirdfar_fixed"),
                ("all_far", "allrandom_fixed", "allfar_fixed"),
            ]:
                excess = sub[random] - sub[target]
                for key, diff in [
                    ("3", excess[:, 0]),
                    ("6", excess[:, 1]),
                    ("difference", excess[:, 0] - excess[:, 1]),
                ]:
                    for name in ["all", "nonzero", "connected"]:
                        checks.append(
                            dict(
                                method=method,
                                group=name,
                                dim=dim,
                                metric=metric,
                                estimate=key,
                                **paired(diff, w, sets[name]),
                            )
                        )
            for key in [
                "mean_hops",
                "reach3",
                "long_reach3",
                "efficiency",
                "co",
                "far_edges",
            ]:
                for group in ["all", "connected"]:
                    use = sets[group]
                    y = gap.mean(0)[use]
                    x = col(key)[use]
                    controls = [col("n")[use], truth.sum(1)[use]]
                    correlations.append(
                        dict(
                            metric=metric,
                            dim=dim,
                            group=group,
                            n=int(use.sum()),
                            variable=key,
                            spearman=partial(x, y, []),
                            adjusted=partial(x, y, controls),
                        )
                    )
    save("summary.csv", summary)
    save("tests.csv", checks)
    save("correlations.csv", correlations)
    np.savez_compressed(OUT / "query_scores.npz", **stats)


if __name__ == "__main__":
    main()
