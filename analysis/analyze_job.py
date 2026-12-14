"""VESSL 실험 ZIP 25개를 검산하고 조건별 검색 통계와 모형 간 짝 비교를 출력한다."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from embedding_study import unit, recall, DIMS, spectrum, predict_rest, SEED

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
OUTPUT = ROOT / "generated"
SEEDS = range(42, 47)
METHODS = ["F", "W", "D", "DW", "M"]
SETTINGS = {
    "F": [[6, 128]],
    "D": [[6, 128], [3, 128]],
    "W": [[6, 128], [6, 32]],
    "DW": [[6, 128], [6, 32], [3, 128], [3, 32]],
    "M": [[6, d] for d in [128, 64, 32, 16, 8]],
}


def sha(v):
    return hashlib.sha256(v).hexdigest()


def save(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        for row in rows:
            assert len(header) == len(row)
            out.writerow(
                [
                    round(float(x), 7) if isinstance(x, (float, np.floating)) else x
                    for x in row
                ]
            )


def check(z, method, seed, manifest_hash, model_hash, ref, rng):
    assert z.testzip() is None
    if method in ("F", "DW"):
        src = json.loads(z.read("source.json"))
        assert src["sha256"] == ref and src["manifest_sha256"] == manifest_hash
        assert src["settings"] == SETTINGS[method] and src["seed"] == seed
        return [method, seed, 0, "", "", "", "", ref]
    env = json.loads(z.read("environment.json"))
    end = json.loads(z.read("completion.json"))
    stats = json.loads(z.read("batch_rng_hash.json"))
    for x in (env, end):
        assert x["steps"] == 3000 and x["seed"] == seed and x["method"] == method
    assert (
        env["manifest_sha256"] == manifest_hash
        and env["initial_checkpoint_sha256"] == model_hash
    )
    assert (
        env["training_settings"]
        == end["checkpoint_training_settings"]
        == SETTINGS[method]
    )
    assert end["state"] == "complete" and end["output_order"] == "gallery_then_query"
    assert (env["lr"], env["noise"], env["batch_size"], env["eval_batch_size"]) == (
        1e-5,
        1.0,
        12,
        8,
    )
    assert sha(z.read("checkpoint_" + end["mode"] + ".pt")) == end["checkpoint_sha256"]
    log = json.loads(z.read(end["training_log"]))
    assert len(log) == 3000
    keys = [f"{d}_{w}" for d, w in SETTINGS[method]]
    errors = []
    for i, row in enumerate(log, 1):
        assert row["step"] == i and np.isfinite(row["gradient_norm"])
        err = abs(sum(row[k] for k in keys) / len(keys) - row["loss"])
        assert err < 2e-6
        errors.append(err)
    return [
        method,
        seed,
        3000,
        stats["seconds"],
        max(errors),
        stats["batch_id_trace_sha256"] == rng["batch_id_trace_sha256"],
        stats["cpu_rng_end_sha256"] == rng["cpu_rng_end_sha256"],
        end["checkpoint_sha256"],
    ]


def intervals(a, weights):
    x = a.mean(1)
    margin = 2.7764451052 * x.std(ddof=1) / np.sqrt(5)
    boot = np.percentile(weights @ a.mean(0), [2.5, 97.5])
    return [
        x.mean(),
        x.std(ddof=1),
        x.mean() - margin,
        x.mean() + margin,
        *boot,
        int((x > 0).sum()),
        *x,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    home = args.out
    home.mkdir(exist_ok=True, parents=True)
    data = (TRAINING / "data/scale_manifest.json").read_bytes()
    mf = json.loads(data)
    init = sha((TRAINING / "models/progres_pretrained.pt").read_bytes())
    refs = {
        (m, s): sha((TRAINING / f"models/checkpoints/{name}_seed{s}.pt").read_bytes())
        for m, name in [("F", "d6_128"), ("DW", "two_d")]
        for s in SEEDS
    }
    rng = json.loads((ROOT / "analysis/rng_reference.json").read_text(encoding="utf-8"))
    q, g, f = mf["validation_query_ids"], mf["gallery_ids"], mf["families"]
    labs = np.array([f[x] for x in q])
    truth = labs[:, None] == np.array([f[x] for x in g])[None, :]
    assert truth.shape == (100, 4000) and truth.any(1).all() and not set(q) & set(g)
    fam, ix = np.unique(labs, return_inverse=True)
    w = np.random.default_rng(SEED).multinomial(
        len(fam), np.full(len(fam), 1 / len(fam)), size=20000
    )[:, ix]
    weights = w / w.sum(1, keepdims=True)
    a = np.empty((5, 5, 2, 6, 2, 100))
    audit, per_seed, outputs = [], [], {}
    maxerr = 0.0
    for mi, m in enumerate(METHODS):
        for si, s in enumerate(SEEDS):
            src = args.results / f"{m}_{s}.zip"
            with ZipFile(src) as z:
                audit.append(
                    check(z, m, s, sha(data), init, refs.get((m, s)), rng[str(s)])
                )
                scores = json.loads(z.read("scores.json"))
                with np.load(io.BytesIO(z.read("out.npz")), allow_pickle=False) as raw:
                    for li, depth in enumerate([3, 6]):
                        v = raw[str(depth)].astype(np.float64)
                        assert v.shape == (4100, 128) and np.isfinite(v).all()
                        outputs[m, s, depth] = v
                        for di, d in enumerate(DIMS):
                            r = recall(v[:, :d], truth)
                            a[mi, si, li, di] = r
                            diff = max(
                                abs(r[i].mean() - scores[f"{depth}_{d}"][k])
                                for i, k in enumerate(["R10", "R100"])
                            )
                            maxerr = max(maxerr, diff)
                            per_seed.append([m, s, depth, d, *r.mean(1), diff])
        print(
            m,
            "3층·32",
            a[mi, :, 0, 2].mean((0, 2)),
            "6층 R10",
            a[mi, :, 1, :, 0].mean((0, 2)),
            flush=True,
        )
    assert maxerr < 0.0001, maxerr
    # 정답 수와 질의별 적중 수만 저장하면 모델 파일 없이도 600개 지표를 검산할 수 있다.
    save(
        home / "query_hits.csv",
        ["method", "seed", "depth", "dim", "query", "positives", "hits10", "hits100"],
        (
            [
                METHODS[i],
                SEEDS[j],
                (3, 6)[lidx],
                DIMS[d],
                q[u],
                int(npos),
                *np.rint(a[i, j, lidx, d, :, u] * npos / 100).astype(int),
            ]
            for i, j, lidx, d in np.ndindex(a.shape[:4])
            for u, npos in enumerate(truth.sum(1))
        ),
    )
    print("maxerr", maxerr, flush=True)
    save(
        home / "검산.csv",
        [
            "조건",
            "시드",
            "학습 횟수",
            "학습 초",
            "손실 최대오차",
            "기존 배치 일치",
            "기존 CPU 난수 일치",
            "모델 SHA256",
        ],
        audit,
    )
    save(
        home / "시드별.csv",
        ["조건", "시드", "층", "차원", "R10", "R100", "재계산 최대오차"],
        per_seed,
    )
    agg = []
    for mi, li, di in np.ndindex(5, 2, 6):
        b = a[mi, :, li, di].mean(-1)
        agg.append(
            [
                METHODS[mi],
                [3, 6][li],
                DIMS[di],
                *np.column_stack((b.mean(0), b.std(0, ddof=1))).flatten(),
            ]
        )
    save(
        home / "조건별.csv",
        ["조건", "층", "차원", "R10", "R10 시드 SD", "R100", "R100 시드 SD"],
        agg,
    )
    stats = [
        "평균차(%p)",
        "시드 SD",
        "시드95 하한",
        "시드95 상한",
        "family95 하한",
        "family95 상한",
        "개선 시드 수",
        *SEEDS,
    ]
    pairs = [
        ("DW-D", 3, 2),
        ("D-F", 2, 0),
        ("DW-W", 3, 1),
        ("W-F", 1, 0),
        ("DW-F", 3, 0),
        ("M-W", 4, 1),
        ("M-F", 4, 0),
    ]
    rows = []
    for li, di, k in np.ndindex(2, 6, 2):
        x = a[:, :, li, di, k]
        for name, dd in [(name, x[i] - x[j]) for name, i, j in pairs] + [
            ("상호작용", x[3] - x[2] - x[1] + x[0])
        ]:
            rows.append(
                [
                    name,
                    [3, 6][li],
                    DIMS[di],
                    [10, 100][k],
                    *intervals(dd, weights),
                    dd[:, ~np.char.endswith(labs, ".0")].mean(),
                ]
            )
    save(home / "짝비교.csv", ["비교", "층", "차원", "K", *stats, ".0 제외 차이"], rows)
    if not args.draws:
        return
    cols = np.random.default_rng(SEED).random((args.draws, 128)).argsort(1)
    diagnostics = []
    pe = []
    for mi, m in enumerate(METHODS):
        for li, depth in enumerate([3, 6]):
            for si, s in enumerate(SEEDS):
                z = outputs[m, s, depth]
                norm = unit(z)
                sp = spectrum(norm[:4000])
                center = norm[:4000].mean(0)
                _, eig = np.linalg.eigh(
                    (norm[:4000] - center).T @ (norm[:4000] - center)
                )
                pca = recall((norm - center) @ eig[:, -32:], truth)
                pred = [
                    predict_rest(norm, c, 4000)
                    for c in [np.arange(32), np.arange(96, 128)]
                ]
                rand = np.mean([predict_rest(norm, c[:32], 4000) for c in cols])
                diagnostics.append([m, depth, s, *sp, *pred, rand, *pca.mean(1)])
            print("진단", m, depth, flush=True)
            for d in [32] if depth == 3 else [8, 16, 32]:
                prefix = a[mi, :, li, DIMS.index(d)]
                rnd = np.stack(
                    [
                        np.mean(
                            [
                                recall(outputs[m, s, depth][:, np.sort(col[:d])], truth)
                                for col in cols
                            ],
                            axis=0,
                        )
                        for s in SEEDS
                    ]
                )
                for k in (0, 1):
                    pe.append(
                        [
                            m,
                            depth,
                            d,
                            [10, 100][k],
                            prefix[:, k].mean(),
                            rnd[:, k].mean(),
                            *intervals(prefix[:, k] - rnd[:, k], weights),
                        ]
                    )
    save(
        home / "중복성.csv",
        [
            "모델",
            "층",
            "시드",
            "분산 참여비",
            "주성분32 분산%",
            "주성분90 수",
            "주성분95 수",
            "상관 RMS",
            "앞32 R²%",
            "뒤32 R²%",
            "임의32 R²%",
            "PCA32 R10",
            "PCA32 R100",
        ],
        diagnostics,
    )
    save(home / "앞좌표비교.csv", ["모델", "층", "차원", "K", "앞", "임의", *stats], pe)


if __name__ == "__main__":
    main()
