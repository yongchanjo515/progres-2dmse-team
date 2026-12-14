"""DB에만 적합한 32차원 선형 투영을 같은 검색 조건에서 비교한다."""

import io
import json
from pathlib import Path
import argparse
from zipfile import ZipFile

import numpy as np
from analyze_job import ROOT, TRAINING, OUTPUT, SEEDS, METHODS, intervals, save
from embedding_study import unit, SEED


def search(x, targets):
    n = targets.shape[1]
    x = unit(x)
    scores = x[n:] @ x[:n].T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    hits = np.take_along_axis(targets, top, axis=1)
    return np.array([100 * hits[:, :k].sum(1) / targets.sum(1) for k in (10, 100)]), top


def main():
    OUTPUT.mkdir(exist_ok=True)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=ROOT / "results/public.npz")
    args = p.parse_args()
    mf = json.loads((TRAINING / "data/scale_manifest.json").read_bytes())
    q, g, f = mf["validation_query_ids"], mf["gallery_ids"], mf["families"]
    labs = np.array([f[x] for x in q])
    truth = labs[:, None] == np.array([f[x] for x in g])[None, :]
    fam, ix = np.unique(labs, return_inverse=True)
    n = len(fam)
    sample = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=20000)[
        :, ix
    ]
    weights = sample / sample.sum(1, keepdims=True)
    projected = {}
    info = []
    overlap = []
    small = np.random.default_rng(SEED).choice(len(g), 1000, replace=False)
    for method in METHODS + (["public"] if args.public.is_file() else []):
        for seed in SEEDS if method != "public" else [0]:
            if method == "public":
                src = args.public
            else:
                with ZipFile(ROOT / f"results/{method}_{seed}.zip") as z:
                    src = io.BytesIO(z.read("out.npz"))
                    ref = json.loads(z.read("scores.json"))
            with np.load(src, allow_pickle=False) as a:
                for depth in (3, 6):
                    z = unit(a[str(depth)].astype("float64"))
                    db = z[: len(g)]
                    mu = db.mean(0)
                    _, basis = np.linalg.eigh(db.T @ db)
                    _, pca = np.linalg.eigh((db - mu).T @ (db - mu))
                    _, subbasis = np.linalg.eigh(db[small].T @ db[small])
                    cases = {
                        "full": z,
                        "prefix": z[:, :32],
                        "PCA": (z - mu) @ pca[:, -32:],
                        "SVD": z @ basis[:, -32:],
                        "SVD-1k": z @ subbasis[:, -32:],
                    }
                    for tag, x in cases.items():
                        r, top = search(x, truth)
                        if tag == "full":
                            original = top
                        else:
                            for length in (10, 100):
                                intersection = np.array(
                                    [
                                        len(set(u[:length]).intersection(v[:length]))
                                        for u, v in zip(original, top)
                                    ]
                                )
                                overlap.append(
                                    [
                                        method,
                                        depth,
                                        seed,
                                        tag,
                                        length,
                                        100 * intersection.mean() / length,
                                        int((intersection == length).sum()),
                                    ]
                                )
                        if tag in ("full", "prefix") and method != "public":
                            np.testing.assert_allclose(
                                r.mean(1),
                                [
                                    ref[f"{depth}_{x.shape[1]}"][k]
                                    for k in ("R10", "R100")
                                ],
                                rtol=0,
                                atol=1e-5,
                            )
                        projected.setdefault((method, depth, tag), []).append(r)
    for (m, lid, tag), v in projected.items():
        z = np.stack(v)
        projected[m, lid, tag] = z
        info.append([m, lid, tag, len(z), *z.mean((0, 2))])
    save(
        OUTPUT / "투영대조.csv",
        ["모델", "층", "투영", "모델 수", "R10", "R100"],
        info,
    )
    save(
        OUTPUT / "후보겹침.csv",
        [
            "모델",
            "층",
            "시드",
            "방법",
            "K",
            "원래 후보 유지율(%)",
            "후보집합 동일한 질의 수",
        ],
        overlap,
    )
    stats = []
    for depth in (3, 6):
        for k, K in enumerate([10, 100]):

            def scores(m, mode="prefix"):
                return projected[m, depth, mode][:, k]

            tests = {
                "DW-D": scores("DW") - scores("D"),
                "DW-F": scores("DW") - scores("F"),
                "D SVD32 vs DW 앞32": scores("D", "SVD") - scores("DW"),
                "DW SVD32 vs D SVD32": scores("DW", "SVD") - scores("D", "SVD"),
                "DW PCA32 vs DW 앞32": scores("DW", "PCA") - scores("DW"),
                "DW-W": scores("DW") - scores("W"),
                "W-F": scores("W") - scores("F"),
                "D-F": scores("D") - scores("F"),
                "F SVD32 vs 전체": scores("F", "SVD") - scores("F", "full"),
                "F SVD32 vs W": scores("F", "SVD") - scores("W"),
                "DW SVD32 vs 앞32": scores("DW", "SVD") - scores("DW"),
            }
            for a, b in [("DW", "D"), ("DW", "W"), ("W", "F"), ("M", "F")]:
                tests[f"{a}-{b} 절단 손실 완화"] = (scores(a) - scores(a, "full")) - (
                    scores(b) - scores(b, "full")
                )
            for name, delta in tests.items():
                d = delta.mean(0)
                stats.append(
                    [
                        name,
                        depth,
                        K,
                        *intervals(delta, weights),
                        sum(d > 1e-8),
                        sum(abs(d) <= 1e-8),
                        sum(d < -1e-8),
                    ]
                )
    save(
        OUTPUT / "투영과절단.csv",
        [
            "비교",
            "층",
            "K",
            "평균차",
            "시드 SD",
            "시드95 하한",
            "시드95 상한",
            "family95 하한",
            "family95 상한",
            "개선 시드 수",
            *SEEDS,
            "개선 질의",
            "동률",
            "하락 질의",
        ],
        stats,
    )


if __name__ == "__main__":
    main()
