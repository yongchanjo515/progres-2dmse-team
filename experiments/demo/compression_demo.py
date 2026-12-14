"""공개 Progres 출력층 기저로 만든 FP32 DB와 검색 결과를 검증한다."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ["public", "F", "W", "D", "DW", "M"]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load_basis(root):
    import torch

    head = torch.load(
        root / "training/models/progres_pretrained.pt",
        map_location="cpu",
        weights_only=True,
    )["model"]["graph_dec.4.weight"]
    u, s, _ = np.linalg.svd(head.numpy().astype("float64"), full_matrices=False)
    print("상위 32개 방향의 특이값 제곱합 비중", sum(s[:32] ** 2) / sum(s**2))
    return u[:, :32].astype("float32")


def build(root):
    mf = json.loads((root / "training/data/scale_manifest.json").read_bytes())
    queries, db = mf["validation_query_ids"], mf["gallery_ids"]
    ids = db + queries
    assert len(set(ids)) == 4100 and len(db) == 4000
    text = "".join(f"{sid} {mf['families'][sid]}\n" for sid in ids)
    (HERE / "labels.txt").write_text(text, encoding="utf-8")
    basis = load_basis(root)
    np.save(HERE / "basis.npy", basis)
    with np.load(root / "results/public.npz") as a:
        x = a["6"].astype("float32")
    np.save(HERE / "query128.npy", x[4000:])
    np.save(HERE / "db128.npy", unit(x[:4000]))
    np.save(HERE / "db32.npy", unit(x[:4000] @ basis))


def compare(x, db32, query, basis, labels):
    relevant = labels[4000:, None] == labels[None, :4000]

    def rank(q, db):
        return np.argsort(-(q @ db.T), axis=1, kind="stable")[:, :100]

    full = rank(unit(query), x)
    pref = rank(unit(query[:, :32]), unit(x[:, :32]))
    reduced = rank(unit(query @ basis), db32)
    table = []
    for name, order in [("128", full), ("prefix32", pref), ("weight32", reduced)]:
        correct = np.take_along_axis(relevant, order, axis=1)
        vals = [
            100 * (correct[:, :k].sum(1) / relevant.sum(1)).mean() for k in [10, 100]
        ]
        matches = np.array(
            [len(set(a[:10]) & set(b[:10])) for a, b in zip(full, order)]
        )
        table.append([name, *vals, matches.mean() * 10, int((matches == 10).sum())])
    return table, (full, pref, reduced)


def validate_all(root, basis, labels):
    with (HERE / "all_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "모델",
                "시드",
                "층",
                "방식",
                "R@10",
                "R@100",
                "Top10 원래 후보 유지율(%)",
                "10개 모두 동일한 질의 수",
            ]
        )
        for model in MODES:
            for seed in [0] if model == "public" else range(42, 47):
                if model == "public":
                    src = root / "results/public.npz"
                else:
                    with ZipFile(root / f"results/{model}_{seed}.zip") as z:
                        src = io.BytesIO(z.read("out.npz"))
                with np.load(src) as embeddings:
                    for depth in [3, 6]:
                        x = embeddings[str(depth)].astype("float32")
                        table, _ = compare(
                            unit(x[:4000]),
                            unit(x[:4000] @ basis),
                            x[4000:],
                            basis,
                            labels,
                        )
                        for row in table:
                            out.writerow([model, seed, depth, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="기존 Progres2D 전체 제출본 경로")
    parser.add_argument(
        "--query", type=int, default=1, choices=range(1, 101), metavar="1~100"
    )
    args = parser.parse_args()
    if args.build:
        build(args.build)
    x, compressed, query, basis = [
        np.load(HERE / f"{name}.npy") for name in ["db128", "db32", "query128", "basis"]
    ]
    ids, labels = np.array(
        [line.split() for line in (HERE / "labels.txt").read_text().splitlines()]
    ).T
    assert x.shape == (4000, 128) and compressed.shape == (4000, 32)
    assert np.allclose(unit(x @ basis), compressed, atol=1e-6)
    table, ranks = compare(x, compressed, query, basis, labels)
    print("공개 Progres 6층, 검증 질의 100개, DB 4000개")
    print("방법        R@10    R@100   Top10 후보 유지율   동일한 집합 수")
    for name, r10, r100, rate, same in table:
        print(f"{name:9s} {r10:7.3f} {r100:7.3f}  {rate:8.2f}%  {same}/100")
    print(
        "DB 벡터 바이트",
        x.nbytes,
        "압축 DB + 기저 바이트",
        compressed.nbytes + basis.nbytes,
    )
    i = args.query - 1
    print("질의", ids[4000 + i], "  * 같은 family")
    print("순위   128차원       앞32       공개가중치32")
    for j in range(10):
        vals = [
            ids[t[i, j]] + ("*" if labels[t[i, j]] == labels[4000 + i] else "")
            for t in ranks
        ]
        print(f"{j + 1:2d}     " + "    ".join(f"{item:10s}" for item in vals))
    if args.build:
        validate_all(args.build, basis, labels)


if __name__ == "__main__":
    main()
