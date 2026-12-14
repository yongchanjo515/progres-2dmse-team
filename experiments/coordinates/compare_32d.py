"""Compare matched random subsets and weight-SVD widths using saved vectors."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "analysis"))
from embedding_study import SEED, recall


def compare():
    manifest = json.loads((PROJECT / "training/data/scale_manifest.json").read_bytes())
    family = manifest["families"]
    truth = np.array([
        [family[q] == family[g] for g in manifest["gallery_ids"]]
        for q in manifest["validation_query_ids"]
    ])
    samples = np.random.default_rng(SEED).random((200, 128)).argsort(axis=1)[:, :32]
    subsets = np.sort(samples, axis=1)
    assert len(np.unique(subsets, axis=0)) == 200
    basis = np.load(PROJECT / "experiments/scale/basis64.npy").astype(float)

    for method in ("D", "DW"):
        for seed in range(42, 47):
            with ZipFile(PROJECT / f"results/{method}_{seed}.zip") as run:
                with np.load(io.BytesIO(run.read("out.npz")), allow_pickle=False) as raw:
                    for layer in (3, 6):
                        vectors = raw[str(layer)].astype(float)
                        estimates = {
                            "full128": recall(vectors, truth).mean(axis=1),
                            "prefix32": recall(vectors[:, :32], truth).mean(axis=1),
                            "random32_200": np.mean([
                                recall(vectors[:, idx], truth).mean(axis=1)
                                for idx in subsets
                            ], axis=0),
                        }
                        if method == "D":
                            for width in (32, 24, 16, 8):
                                estimates[f"weight_svd{width}"] = recall(
                                    vectors @ basis[:, :width], truth
                                ).mean(axis=1)
                        for name, scores in estimates.items():
                            yield method, seed, layer, name, *scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "seed", "layer", "representation", "recall10", "recall100"])
        writer.writerows(compare())
