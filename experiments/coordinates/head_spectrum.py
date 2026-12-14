"""공개 Progres와 25개 미세조정 모델의 마지막 선형층 및 DB 임베딩을 비교한다."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from embedding_study import recall

ROOT = Path(__file__).resolve().parent


def load(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    return ck["model"]["graph_dec.4.weight"].numpy().astype(float)


def measure(tag, seed, weight, vectors, ref_basis, truth):
    u, s, _ = np.linalg.svd(weight, full_matrices=False)
    share = s**2 / (s**2).sum()
    row = [
        tag,
        seed,
        int(np.searchsorted(share.cumsum(), 0.95)) + 1,
        100 * share[:32].sum(),
        1 / (share @ share),
    ]
    for depth in ["3", "6"]:
        x = vectors[depth][:4000].astype(float)
        y = x / np.linalg.norm(x, axis=1, keepdims=True)
        y -= y.mean(0)
        for basis in [u[:, :32], ref_basis]:
            row.append(100 * np.sum((y @ basis) ** 2) / np.sum(y**2))
    for depth in ["3", "6"]:
        x = vectors[depth].astype(float)
        for arr in (x, x @ ref_basis):
            row.extend(recall(arr, truth).mean(1))
    return row


def main():
    torch.set_num_threads(1)
    rows = []
    project = ROOT.parents[1]
    mf = json.loads((project / "training/data/scale_manifest.json").read_bytes())
    f = mf["families"]
    truth = np.array(
        [
            [f[q] == f[g] for g in mf["gallery_ids"]]
            for q in mf["validation_query_ids"]
        ]
    )
    public = load(project / "training/models/progres_pretrained.pt")
    basis = np.linalg.svd(public, full_matrices=False)[0][:, :32]
    with np.load(ROOT.parents[1] / "results/public.npz") as vec:
        rows.append(measure("public", "-", public, vec, basis, truth))
    for tag in ["F", "W", "D", "DW", "M"]:
        for seed in range(42, 47):
            with ZipFile(ROOT.parents[1] / f"results/{tag}_{seed}.zip") as run:
                if tag in ["F", "DW"]:
                    source = json.loads(run.read("source.json"))
                    weight = load(project / "training/models/checkpoints" / source["name"])
                else:
                    mode = json.loads(run.read("completion.json"))["mode"]
                    weight = load(io.BytesIO(run.read(f"checkpoint_{mode}.pt")))
                with np.load(io.BytesIO(run.read("out.npz"))) as vec:
                    rows.append(measure(tag, seed, weight, vec, basis, truth))
    with (ROOT / "출력층_분석.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "모델",
                "시드",
                "가중치95% 방향수",
                "가중치 상위32 비중(%)",
                "가중치 참여비",
                "3층 출력 분산 보존(%)",
                "공개 기저로 3층 분산 보존(%)",
                "6층 출력 분산 보존(%)",
                "공개 기저로 6층 분산 보존(%)",
                *[
                    f"{d}층 {method} R{k}"
                    for d in [3, 6]
                    for method in ["전체", "공개가중치32"]
                    for k in [10, 100]
                ],
            ]
        )
        w.writerows(rows)
    print(rows[0])
    a = np.array([x[2:] for x in rows[1:]])
    print(a.min(0), a.max(0))
    for m in ["F", "W", "D", "DW", "M"]:
        print(m, np.mean([x[2:] for x in rows if x[0] == m], axis=0))


if __name__ == "__main__":
    main()
