"""원본 공개 DB와 압축 DB를 비교한다. 질의와 DB에 같은 좌표 변환을 적용한다."""

import csv
import json
import numpy as np
from load_sets import assemble, ROOT, SEED, SOURCES

OUT = ROOT / "results"
DIMS = [8, 16, 24, 27, 32, 48, 64]
N = 20


def norm(X):
    lengths = np.linalg.norm(X, axis=1, keepdims=True)
    assert np.all(lengths > 0)
    return X / lengths


def rank(scores):
    order = np.argpartition(-scores, [99, 100], axis=1)[:, :101]
    indices = np.sort(order[:, :100], axis=1)
    levels = np.take_along_axis(scores, indices, axis=1)
    order2 = np.take_along_axis(
        indices, np.argsort(-levels, axis=1, kind="stable"), axis=1
    )
    values = np.take_along_axis(scores, order[:, 99:101], axis=1)
    tie = values[:, 0] == values[:, 1]
    if tie.any():
        order2[tie] = np.argsort(-scores[tie], axis=1, kind="stable")[:, :100]
    return order2


def dump(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(header)
        for row in rows:
            assert len(row) == len(header)
            w.writerow(
                [
                    round(float(x), 8) if isinstance(x, (np.floating, float)) else x
                    for x in row
                ]
            )


def setup():
    w = np.load(ROOT / "data/head_weight.npy").astype("float64")
    u = np.linalg.svd(w, full_matrices=False)[0]
    basis = np.load(ROOT / "basis64.npy")
    for d in DIMS:
        np.testing.assert_allclose(
            u[:, :d] @ u[:, :d].T, basis[:, :d] @ basis[:, :d].T, atol=2e-6
        )
    ref = np.load(ROOT / "basis.npy")
    assert np.allclose(basis[:, :32] @ basis[:, :32].T, ref @ ref.T, atol=1e-5)
    basis[:, :32] = ref
    np.testing.assert_allclose(basis.T @ basis, np.eye(64), atol=1e-5)
    return basis


def weights(groups):
    classes, i = np.unique(groups, return_inverse=True)
    m = len(classes)
    samples = np.random.default_rng(SEED).multinomial(m, np.full(m, 1 / m), size=20000)[
        :, i
    ]
    return samples / samples.sum(1, keepdims=True)


def main():
    OUT.mkdir(exist_ok=True)
    basis = setup()
    s40, s95, cath, sq, cq = assemble()
    lookup = {k: i for i, k in enumerate(s95[0])}
    sq95 = np.array([lookup[k] for k in s40[0][sq]])
    assert np.array_equal(s40[1][sq], s95[1][sq95])
    print(
        "common vector cosine min",
        np.sum(norm(s40[2][sq]) * norm(s95[2][sq95]), 1).min(),
    )
    rng = np.random.default_rng(SEED)
    orthos = [
        np.linalg.qr(rng.standard_normal((128, 32)))[0].astype("float32")
        for _ in range(N)
    ]
    choices = [np.sort(rng.choice(128, 32, replace=False)) for _ in range(N)]
    summary, perq, draws, cohorts = [], [], [], []
    for database, (ids, labels, raw, nres), qi in [
        (list(SOURCES)[0], s40, sq),
        ("scope95", s95, sq95),
        ("cath40", cath, cq),
        ("cath_excl_pdb", cath, cq),
    ]:
        x = norm(raw)
        outside = database == "cath_excl_pdb"
        exclude = np.zeros((len(qi), len(ids)), bool)
        if outside:
            pdb = np.array([s[:4].lower() for s in ids])
            exclude = pdb[qi, None] == pdb[None, :]
        else:
            exclude[np.arange(len(qi)), qi] = True
        fam = np.unique(labels, return_inverse=True)[1]
        positives = ((fam[qi, None] == fam[None, :]) & ~exclude).sum(1)
        keep = positives > 0
        qi, exclude, positives = qi[keep], exclude[keep], positives[keep]
        if not outside:
            assert len(qi) == 400
        print(
            database,
            raw.shape,
            "queries",
            len(qi),
            "groups",
            len(set(labels[qi])),
            flush=True,
        )
        w = weights(labels[qi])
        for j, i in enumerate(qi):
            cohorts.append(
                [
                    database,
                    ids[i],
                    labels[i],
                    nres[i],
                    len(x) - exclude[j].sum(),
                    positives[j],
                ]
            )

        def evaluate(v, baseline=None):
            v = np.ascontiguousarray(v)
            scores = v[qi] @ v.T
            scores[exclude] = -np.inf
            ranked = rank(scores)
            if baseline is None:
                np.testing.assert_array_equal(
                    ranked[:12],
                    np.argsort(-scores[:12], axis=1, kind="stable")[:, :100],
                )
                baseline = ranked
            assert not np.take_along_axis(exclude, ranked, axis=1).any()
            hits = fam[ranked] == fam[qi, None]
            overlap = np.array(
                [len(set(a[:10]) & set(b[:10])) for a, b in zip(ranked, baseline)]
            )
            data = (
                np.column_stack(
                    [
                        hits[:, :10].sum(1) / positives,
                        hits.sum(1) / positives,
                        overlap / 10,
                        overlap == 10,
                        ranked[:, 0] == baseline[:, 0],
                        hits[:, 0],
                    ]
                )
                * 100.0
            )
            return ranked, data

        ref, base = evaluate(x)

        def record(method, a):
            diff = a[:, :2] - base[:, :2]
            lo, hi = np.percentile(
                w @ np.column_stack([diff, a[:, 2]]), [2.5, 97.5], axis=0
            )
            row = [
                database,
                len(x),
                len(qi),
                method,
                *a.mean(0),
                *diff.mean(0),
                lo[0],
                hi[0],
                lo[1],
                hi[1],
                lo[2],
                hi[2],
            ]
            summary.append(row)
            for j, i in enumerate(qi):
                perq.append([database, method, ids[i], *a[j]])
            if method in [
                "original",
                "prefix32",
                "weight32",
                "svd32",
                "random_ortho",
                "random_cols",
            ]:
                print(method, np.round(row[4:], 3), flush=True)

        record("original", base)
        record("prefix32", evaluate(norm(x[:, :32]), ref)[1])
        for d in [32] if outside else DIMS:
            record("weight" + str(d), evaluate(norm(x @ basis[:, :d]), ref)[1])
        if outside:
            continue
        fit = np.delete(x, qi, axis=0).astype("float64")
        for mode in ("svd32", "pca32"):
            mu = fit.mean(0) if mode == "pca32" else np.zeros(128)
            _, vectors = np.linalg.eigh((fit - mu).T @ (fit - mu))
            record(
                mode,
                evaluate(
                    norm(
                        (x - mu.astype("float32")) @ vectors[:, -32:].astype("float32")
                    ),
                    ref,
                )[1],
            )
        for mode, selects in [("random_ortho", orthos), ("random_cols", choices)]:
            outcomes = []
            for j, sel in enumerate(selects):
                value = evaluate(
                    norm(x @ sel if mode == "random_ortho" else x[:, sel]), ref
                )[1]
                outcomes.append(value)
                draws.append([database, mode, j + 1, *value.mean(0)])
            record(mode, np.mean(outcomes, 0))
    cols = ["R10", "R100", "overlap10", "same_set10", "same_top1", "hit1"]
    dump(
        "summary.csv",
        [
            "database",
            "size",
            "queries",
            "method",
            *cols,
            "delta10",
            "delta100",
            "low10",
            "high10",
            "low100",
            "high100",
            "low_overlap",
            "high_overlap",
        ],
        summary,
    )
    dump(
        "queries.csv",
        ["database", "query", "label", "length", "searchable", "positives"],
        cohorts,
    )
    dump("per_query.csv", ["database", "method", "query", *cols], perq)
    dump("random_draws.csv", ["database", "method", "draw", *cols], draws)
    (OUT / "config.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                draws=N,
                source_md5=SOURCES,
                dimensions=DIMS,
                dtype="float32",
                numpy=np.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
