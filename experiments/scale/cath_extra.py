"""이전 400개 질의와 PDB 코드가 겹치지 않는 나머지 CATH 질의에 고정 방식 적용."""

import re
from collections import Counter
import numpy as np
from load_sets import assemble, split, ROOT, SEED
from run import OUT, rank, norm, dump


def clustered(a, labels):
    names, idx = np.unique(labels, return_inverse=True)
    n = len(names)
    counts = np.bincount(idx)
    sums = np.column_stack([np.bincount(idx, weights=col) for col in a.T])
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(100):
        w = rng.multinomial(n, np.full(n, 1 / n), size=200)
        vals.append((w @ sums) / (w @ counts)[:, None])
    return np.percentile(np.vstack(vals), [2.5, 97.5], axis=0)


def main():
    OUT.mkdir(exist_ok=True)
    s40, s95, (ids, labels, x, lengths), _, earlier = assemble()
    pdb = np.array([i[:4].lower() for i in ids])
    seen = {
        s[1:5].lower()
        for s in set(s40[0])
        | set(s95[0])
        | set(split("train_sid"))
        | set(split("val_unseen_sid"))
    }
    seen.update(pdb[earlier])
    assert all(re.fullmatch(r"\d+\.\d+\.\d+\.\d+", v) for v in labels)
    counts = Counter(labels)
    bypdb = Counter(zip(labels, pdb))
    selected = [
        i for i, code in enumerate(pdb) if code not in seen and counts[labels[i]] > 1
    ]
    qi = np.array([i for i in selected if counts[labels[i]] > bypdb[labels[i], pdb[i]]])
    assert not seen.intersection(pdb[qi])
    print(
        len(selected),
        "before, retained",
        len(qi),
        "queries",
        len(set(labels[qi])),
        "groups",
        len(set(pdb[qi])),
        "PDB codes",
        flush=True,
    )
    pid = np.unique(pdb, return_inverse=True)[1]
    lab = np.unique(labels, return_inverse=True)[1]
    x = norm(x)
    candidates = {
        "original": x,
        "prefix32": np.ascontiguousarray(norm(x[:, :32])),
        "weight32": norm(x @ np.load(ROOT / "basis.npy")),
    }
    stats = {k: [] for k in candidates}
    for start in range(0, len(qi), 128):
        s = qi[start : start + 128]
        exclude = pid[s, None] == pid[None, :]
        totals = ((lab[s, None] == lab[None, :]) & ~exclude).sum(1)
        for key, y in candidates.items():
            scores = y[s] @ y.T
            scores[exclude] = -np.inf
            order = rank(scores)
            assert (pid[order] != pid[s, None]).all() and totals.min() > 0
            if start == 0:
                np.testing.assert_array_equal(
                    order, np.argsort(-scores, axis=1, kind="stable")[:, :100]
                )
            if key == "original":
                ref = order
            hits = lab[order] == lab[s, None]
            overlap = np.array(
                [len(set(a[:10]) & set(b[:10])) for a, b in zip(order, ref)]
            )
            stats[key].append(
                100
                * np.stack(
                    [
                        hits[:, :10].sum(1) / totals,
                        hits.sum(1) / totals,
                        overlap / 10,
                        overlap == 10,
                        order[:, 0] == ref[:, 0],
                        hits[:, 0],
                    ],
                    1,
                )
            )
        if start % 4096 == 0:
            print("completed", start + len(s), flush=True)
    stats = {m: np.vstack(v) for m, v in stats.items()}
    rows = []
    detail = []
    for key, a in stats.items():
        diff = a[:, :2] - stats["original"][:, :2]
        lo, hi = clustered(np.column_stack([diff, a[:, 2]]), labels[qi])
        rows.append(
            [
                key,
                len(a),
                len(set(labels[qi])),
                len(set(pdb[qi])),
                *a.mean(0),
                *diff.mean(0),
                lo[0],
                hi[0],
                lo[1],
                hi[1],
                lo[2],
                hi[2],
            ]
        )
        print(rows[-1], flush=True)
        for i, r in zip(qi, a):
            detail.append(
                [
                    key,
                    ids[i],
                    labels[i],
                    lengths[i],
                    counts[labels[i]] - bypdb[labels[i], pdb[i]],
                    *r,
                ]
            )
    cols = ["R10", "R100", "overlap10", "same_set10", "same_top1", "hit1"]
    dump(
        "cath_extra.csv",
        [
            "method",
            "queries",
            "groups",
            "pdb_codes",
            *cols,
            "delta10",
            "delta100",
            "lo10",
            "hi10",
            "lo100",
            "hi100",
            "lo_overlap",
            "hi_overlap",
        ],
        rows,
    )
    dump(
        "cath_extra_queries.csv",
        ["method", "query", "label", "length", "positives", *cols],
        detail,
    )


if __name__ == "__main__":
    main()
