"""같은 1위 후보의 SCOPe 계층별 일치율. fold 오답과 같은 fold 안의 family 오답을 구분한다."""

import csv
import io
import json
from zipfile import ZipFile
import numpy as np
from structural import ROOT, HOME, METHODS, prefix, csvout


def read(file):
    with file.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def main():
    m = json.loads((ROOT / "training/data/scale_manifest.json").read_bytes())
    q, g = m["validation_query_ids"], m["gallery_ids"]
    fam = np.array([m["families"][i] for i in g + q])
    n = len(g)
    levels = [prefix(fam, k) for k in (2, 3, 4)]
    groups, idx = np.unique(levels[0][n:], return_inverse=True)
    count = len(groups)
    w = np.random.default_rng(20261213).multinomial(
        count, np.full(count, 1 / count), size=20000
    )[:, idx]
    allrows = read(HOME / "queries.csv")
    res = {}
    choices = []
    for model in METHODS:
        for seed in range(42, 47):
            with ZipFile(ROOT / f"results/{model}_{seed}.zip") as z:
                with np.load(io.BytesIO(z.read("out.npz"))) as a:
                    for layer in (3, 6):
                        for d in (32, 128):
                            v = a[str(layer)][:, :d].astype(float)
                            v /= np.linalg.norm(v, axis=1, keepdims=True)
                            best = (v[n:] @ v[:n].T).argmax(axis=1)
                            hits = np.stack(
                                [lab[best] == lab[n:] for lab in levels], axis=1
                            )
                            subset = [
                                r
                                for r in allrows
                                if r["method"] == model
                                and int(r["seed"]) == seed
                                and int(r["layer"]) == layer
                                and int(r["dim"]) == d
                            ]
                            assert [r["query"] for r in subset] == q
                            assert np.array_equal(
                                hits[:, 0] * 100, [int(r["fold_hit"]) for r in subset]
                            )
                            for i, j in enumerate(best):
                                choices.append(
                                    dict(
                                        model=model,
                                        seed=seed,
                                        depth=layer,
                                        dim=d,
                                        query=q[i],
                                        candidate=g[j],
                                        query_label=fam[n + i],
                                        candidate_label=fam[j],
                                    )
                                )
                            res.setdefault((model, layer, d), []).append(
                                hits.astype(float) * 100
                            )
    csvout("top1_queries.csv", choices)
    rows = []
    for name, mask in [
        ("all", np.ones(len(q), bool)),
        ("nonzero", ~np.char.endswith(fam[n:], ".0")),
    ]:
        ww = w[:, mask]
        ww = ww / ww.sum(1, keepdims=True)
        for d in (32, 128):
            for m1, l1, m0, l0 in [
                ("DW", 3, "W", 3),
                ("D", 3, "F", 3),
                ("DW", 3, "DW", 6),
                ("DW", 3, "D", 3),
                ("DW", 3, "F", 3),
            ]:
                a, b = [
                    np.array(res[key])[:, mask] for key in [(m1, l1, d), (m0, l0, d)]
                ]
                for k, level in enumerate(
                    ["fold", "superfamily", "family", "fold_correct_family_wrong"]
                ):
                    x, y = [
                        u[:, :, k] if k < 3 else u[:, :, 0] - u[:, :, 2] for u in (a, b)
                    ]
                    delta = x - y
                    lo, hi = np.percentile(ww @ delta.mean(0), [2.5, 97.5])
                    rows.append(
                        dict(
                            subset=name,
                            dim=d,
                            models=f"{m1}{l1}-{m0}{l0}",
                            metric=level,
                            n=mask.sum(),
                            A=x.mean(),
                            B=y.mean(),
                            diff=delta.mean(),
                            fold_low=lo,
                            fold_high=hi,
                            wins=(delta.mean(1) > 0).sum(),
                        )
                    )
    csvout("top1.csv", rows)
    rows = []
    for metric in ["family_R10", "other_count"]:

        def scores(model):
            return (
                np.array(
                    [
                        float(x[metric])
                        for x in allrows
                        if x["method"] == model
                        and x["layer"] == "3"
                        and x["dim"] == "32"
                    ]
                )
                .reshape(5, 100)
                .mean(0)
            )

        delta = scores("DW") - scores("W")
        for name, first in [
            (
                "contact>=0.125",
                np.array([float(t["contact_order"]) for t in allrows[:100]]) >= 0.125,
            ),
            ("length<100", np.array([int(t["nres"]) for t in allrows[:100]]) < 100),
        ]:
            for check in (False, True):
                use = (
                    np.array([t["length_match"] == "True" for t in allrows[:100]])
                    if check
                    else np.ones(100, bool)
                )
                a1 = first & use
                a0 = ~first & use

                def boot(mask):
                    return (w[:, mask] @ delta[mask]) / np.maximum(w[:, mask].sum(1), 1)

                lo, hi = np.percentile(boot(a1) - boot(a0), [2.5, 97.5])
                rows.append(
                    dict(
                        metric=metric,
                        first_group=name,
                        matched_only=check,
                        n1=a1.sum(),
                        n0=a0.sum(),
                        gain1=delta[a1].mean(),
                        gain0=delta[a0].mean(),
                        diff=delta[a1].mean() - delta[a0].mean(),
                        fold_low=lo,
                        fold_high=hi,
                    )
                )
    csvout("subgroups.csv", rows)


if __name__ == "__main__":
    main()
