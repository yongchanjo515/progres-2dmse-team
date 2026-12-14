"""고정 검색 결과를 SCOPe 계층·도메인 길이·접촉 순서에 따라 비교한다."""

from pathlib import Path
from zipfile import ZipFile
import io
import csv
import json
import numpy as np

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
METHODS = ["F", "W", "D", "DW", "M"]


def prefix(v, k):
    return np.array([".".join(t.split(".")[:k]) for t in v])


def csvout(name, rows):
    with (HOME / name).open("w", encoding="utf-8-sig", newline="") as h:
        out = csv.DictWriter(h, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    m = json.loads((ROOT / "training/data/scale_manifest.json").read_bytes())
    qs = m["validation_query_ids"]
    db = m["gallery_ids"]
    n = len(db)
    ids = db + qs
    fam = np.array([m["families"][s] for s in ids])
    groups = {k: prefix(fam, k) for k in (2, 3, 4)}
    fold, sf, fa = [(v[n:, None] == v[None, :n]) for v in groups.values()]
    sizes = np.array([m["nres"][s] for s in ids])
    co = {
        s: (int(a), float(b))
        for s, a, b in map(
            str.split, (HOME / "contact_order.txt").read_text().splitlines()
        )
    }
    contacts = np.array([co[q][1] for q in qs])
    same_length = np.array([co[q][0] == m["nres"][q] for q in qs])
    labels = fam[n:]
    length = sizes[n:]
    assert not set(qs) & set(db)
    flags = {
        "all": np.ones(len(qs), bool),
        "nonzero": ~np.char.endswith(labels, ".0"),
        "length<100": length < 100,
        "length>=100": length >= 100,
        "CO<0.125": contacts < 0.125,
        "CO>=0.125": contacts >= 0.125,
        "matched_length": same_length,
    }
    for cat in "abcdg":
        flags[cat] = np.char.startswith(labels, cat + ".")
    for i in range(4):
        flags["CO" + str(i)] = np.digitize(contacts, [0.075, 0.125, 0.175]) == i
    comparison = []
    byquery = []
    agg = {}

    def metrics(z):
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
        scores = z[n:] @ z[:n].T
        order = np.argsort(-scores, axis=1, kind="stable")

        def sorted_mask(mask):
            return np.take_along_axis(mask, order, axis=1)

        b, s, f = map(sorted_mask, [fold, sf, fa])
        valid = np.logical_and.accumulate(b, axis=1)
        out = {}
        for key, target in [("family", f), ("sf_only", s & ~f), ("fold_only", b & ~s)]:
            denom = target.sum(1)
            out[key + "_roc1"] = np.divide(
                100 * (valid & target).sum(1),
                denom,
                out=np.full(len(qs), np.nan),
                where=denom > 0,
            )
        for key, mask in [
            ("family", f),
            ("sf_only", s & ~f),
            ("fold_only", b & ~s),
            ("other", ~b),
        ]:
            out[key + "_count"] = mask[:, :10].sum(1)
        out["family_R10"] = 100 * f[:, :10].sum(1) / f.sum(1)
        out["fold_hit"] = 100 * b[:, 0]
        out["length_gap"] = np.abs(sizes[order[:, :10]] - length[:, None]).mean(1)
        ix = order[~b & ((~b).cumsum(1) <= 10)].reshape(len(qs), 10)
        out["wrong_fold_gap"] = np.abs(sizes[ix] - length[:, None]).mean(1)
        return out

    for method in METHODS:
        for seed in range(42, 47):
            with ZipFile(ROOT / f"results/{method}_{seed}.zip") as zipfile:
                with np.load(io.BytesIO(zipfile.read("out.npz"))) as data:
                    for layer in ("3", "6"):
                        z = data[layer].astype(float)
                        for d in (32, 128):
                            result = metrics(z[:, :d])
                            for key, val in result.items():
                                agg.setdefault((method, int(layer), d, key), []).append(
                                    val
                                )
                            for i, q in enumerate(qs):
                                byquery.append(
                                    dict(
                                        method=method,
                                        seed=seed,
                                        layer=layer,
                                        dim=d,
                                        query=q,
                                        label=labels[i],
                                        nres=length[i],
                                        contact_order=contacts[i],
                                        length_match=same_length[i],
                                        **{k: v[i] for k, v in result.items()},
                                    )
                                )
    csvout("queries.csv", byquery)
    rng = np.random.default_rng(20261213)
    names, idx = np.unique(groups[2][n:], return_inverse=True)
    w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=20000)[
        :, idx
    ]
    for d in (32, 128):
        for group, mask in flags.items():
            for m1, l1, m0, l0 in [
                ("DW", 3, "W", 3),
                ("DW", 3, "F", 3),
                ("DW", 3, "D", 3),
                ("DW", 3, "DW", 6),
                ("D", 3, "F", 3),
                ("DW", 6, "W", 6),
            ]:
                for k in result:
                    x, y = [
                        np.stack(agg[mx, lx, d, k]) for mx, lx in [(m1, l1), (m0, l0)]
                    ]
                    use = mask & np.isfinite(x[0]) & np.isfinite(y[0])
                    if not use.any():
                        continue
                    a, b = x[:, use], y[:, use]
                    delta = (a - b).mean(1)
                    h = 2.776445 * delta.std(ddof=1) / np.sqrt(5)
                    valid_w = w[:, use]
                    denom = valid_w.sum(1)
                    nf = len(set(idx[use]))
                    lo, hi = ("", "")
                    if nf >= 10:
                        ratios = valid_w @ (a - b).mean(0)
                        lo, hi = np.percentile(
                            ratios[denom > 0] / denom[denom > 0], [2.5, 97.5]
                        )
                    comparison.append(
                        dict(
                            dim=d,
                            group=group,
                            comparison=f"{m1}{l1}-{m0}{l0}",
                            metric=k,
                            n=int(use.sum()),
                            folds=nf,
                            A=a.mean(),
                            B=b.mean(),
                            diff=delta.mean(),
                            seed_lo=delta.mean() - h,
                            seed_hi=delta.mean() + h,
                            fold_lo=lo,
                            fold_hi=hi,
                        )
                    )
    csvout("comparisons.csv", comparison)
    for r in comparison:
        if (
            r["dim"] == 32
            and r["group"] == "all"
            and r["comparison"] in ["DW3-W3", "DW3-DW6", "DW3-F3"]
        ):
            print(
                r["comparison"],
                r["metric"],
                r["n"],
                *[round(r[key], 3) for key in ["A", "B", "diff", "fold_lo", "fold_hi"]],
            )


if __name__ == "__main__":
    main()
