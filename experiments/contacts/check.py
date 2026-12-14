"""원본 GPU의 후보 회수율과 새 CPU 결과 및 간선 제거 대조의 일치 여부를 검증한다."""

import io
import json
from zipfile import ZipFile
import numpy as np
from analyze import load_table, Q, G, F, P, OUT, unit, seeds


def main():
    graph = load_table("graph.csv")
    for tag in [
        "random_fixed",
        "matched_fixed",
        "allrandom_fixed",
        "thirdrandom_fixed",
    ]:
        target = {
            "allrandom_fixed": "allfar_fixed",
            "thirdrandom_fixed": "thirdfar_fixed",
        }.get(tag, "far_fixed")
        y = {
            (r["query"], int(r["trial"])): int(r["removed"])
            for r in graph
            if r["tag"] == target
        }
        rows = [r for r in graph if r["tag"] == tag]
        assert len(rows) == 500
        for r in rows:
            assert y[
                r["query"], int(r["trial"]) if tag != "allrandom_fixed" else 0
            ] == int(r["removed"])
    for log in ["forward_check.csv", "extra_check.csv"]:
        errors = [float(r["max_error"]) for r in load_table(log)]
        assert max(errors) < 2e-5
        print(log, max(errors))
    data = np.load(OUT / "query_scores.npz")
    truth = np.array([[F[q] == F[g] for g in G] for q in Q])
    assert len(data.files) == 10
    for i, seed in enumerate(seeds):
        with ZipFile(P / f"results/DW_{seed}.zip") as z:
            ref = json.loads(z.read("scores.json"))
            with np.load(io.BytesIO(z.read("out.npz"))) as raw:
                for j, depth in enumerate([3, 6]):
                    for k, dim in enumerate([32, 128]):
                        db = unit(raw[str(depth)][:4000, :dim].astype(float))
                        for tag in [
                            "clean",
                            "random_fixed",
                            "far_fixed",
                            "thirdfar_fixed",
                            "thirdrandom_fixed",
                        ]:
                            scores = []
                            for file in sorted(OUT.glob(f"{tag}_*.npz")):
                                with np.load(file) as obj:
                                    x = unit(
                                        obj[f"{seed}_{depth}"][:, :dim].astype(float)
                                    )
                                sim = x @ db.T
                                order = np.argsort(-sim, axis=1, kind="stable")[:, :100]
                                hits = np.take_along_axis(truth, order, axis=1)
                                scores.append(
                                    [
                                        100 * hits[:, :num].sum(1) / truth.sum(1)
                                        for num in (10, 100)
                                    ]
                                )
                            actual = np.mean(scores, axis=0)
                            np.testing.assert_allclose(
                                actual, data[tag][i, j, k, :2], atol=1e-7
                            )
                            if tag == "clean":
                                expected = ref[f"{depth}_{dim}"]
                                np.testing.assert_allclose(
                                    actual.mean(1),
                                    [expected["R10"], expected["R100"]],
                                    atol=1e-6,
                                    rtol=0,
                                )
    print("GPU baseline and stable ranking pass")
    for r in load_table("tests.csv"):
        a = np.array([float(r[f"seed{s}"]) for s in seeds])
        assert abs(a.mean() - float(r["delta"])) < 1e-7
    print("all checks passed")


if __name__ == "__main__":
    main()
