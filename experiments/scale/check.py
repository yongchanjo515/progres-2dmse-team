"""집계 결과, 질의 분리, 특이벡터 방향, 독립 전체 정렬을 대조한다."""

import csv
from collections import defaultdict
import numpy as np
from load_sets import assemble, split, SEED
from run import OUT, setup, norm, rank


def get(file):
    with (OUT / (file + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_tables(table, detail):
    group = defaultdict(list)
    for r in get(detail):
        group[(r.get("database", "extra"), r["method"])].append(r)
    for row in get(table):
        rows = group[(row.get("database", "extra"), row["method"])]
        assert len(rows) == int(row["queries"]) == len(set(r["query"] for r in rows))
        for metric in ["R10", "R100", "overlap10", "same_top1", "same_set10", "hit1"]:
            assert (
                abs(np.mean([float(t[metric]) for t in rows]) - float(row[metric]))
                < 1e-6
            )
    print(detail, len(group), "groups pass")


def main():
    check_tables("summary", "per_query")
    check_tables("cath_extra", "cath_extra_queries")
    basis = setup()[:, :32]
    a, b, c, qs, qc = assemble()
    seen = {
        d[1:5].lower()
        for d in set(a[0])
        | set(b[0])
        | set(split("train_sid"))
        | set(split("val_unseen_sid"))
    }
    original = set(c[0][qc])
    other = {r["query"] for r in get("cath_extra_queries")}
    assert len(original) == 400 and len(other) == 15827
    p1, p2 = [{v[:4].lower() for v in group} for group in (original, other)]
    assert not p1 & p2 and not (p1 | p2) & seen
    # 독립 비교용 안정 정렬. 같은 PDB 후보를 전부 마스킹한다.
    checked = {
        r["query"]: r for r in get("cath_extra_queries") if r["method"] == "weight32"
    }
    ids, f, x, _ = c
    indices = {sid: i for i, sid in enumerate(ids)}
    samples = np.random.default_rng(SEED + 1).choice(sorted(other), 100, replace=False)
    ix = np.array([indices[sid] for sid in samples])
    pdb = np.array([i[:4].lower() for i in ids])
    valid = pdb[ix, None] != pdb[None, :]
    scores = []
    for mat in [norm(x), norm(norm(x) @ basis)]:
        sim = mat[ix] @ mat.T
        sim[~valid] = -np.inf
        idx = np.argsort(-sim, kind="stable")[:, :100]
        assert np.array_equal(idx, rank(sim))
        scores.append(idx)
    labels = np.unique(f, return_inverse=True)[1]
    for i, sid in enumerate(samples):
        record = checked[sid]
        positive = (labels == labels[ix[i]]) & valid[i]
        assert int(record["positives"]) == positive.sum()
        for k in [10, 100]:
            assert (
                abs(
                    100 * positive[scores[1][i, :k]].sum() / positive.sum()
                    - float(record[f"R{k}"])
                )
                < 1e-6
            )
        assert len(set(scores[0][i, :10]) & set(scores[1][i, :10])) * 10 == float(
            record["overlap10"]
        )
    print("100 independent checks pass")
    for group in get("alignment"):
        vals = np.array([float(group[str(s)]) for s in range(42, 47)])
        assert abs(vals.mean() - float(group["mean"])) < 1e-6
    assert len(get("alignment")) == 132
    for row in get("sensitivity"):
        if row["d"] == "32" and row["storage_after_projection"] == "fp32":
            (r,) = [
                t
                for t in get("summary")
                if t["method"] == "weight32" and t["database"] == row["database"]
            ]
            assert all(row[k] == r[k] for k in ["R10", "R100", "overlap10"])
    print("all checks passed")


if __name__ == "__main__":
    main()
