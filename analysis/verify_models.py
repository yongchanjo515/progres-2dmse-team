"""VESSL에서 학습한 15개 모델의 출력 일부를 CPU에서 대조한다."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from analyze_job import ROOT, TRAINING, OUTPUT, SEEDS, SETTINGS, save


def main():
    OUTPUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(TRAINING))
    from train_controls import install_einops_fallback

    install_einops_fallback()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    from model import ElasticProgres, collate, coords_to_graph

    m = json.loads((TRAINING / "data/scale_manifest.json").read_bytes())
    ids = m["gallery_ids"] + m["validation_query_ids"]
    positions = list(range(8)) + list(range(4000, 4008))
    graphs = [
        coords_to_graph(
            torch.tensor(
                np.loadtxt(TRAINING / "data/coords" / ids[i]),
                dtype=torch.float32,
            )
        )
        for i in positions
    ]
    batches = [collate(graphs[i : i + 8], "cpu") for i in [0, 8]]
    result = []
    with torch.no_grad():
        for method in ("D", "W", "M"):
            for seed in SEEDS:
                with ZipFile(ROOT / f"results/{method}_{seed}.zip") as run:
                    metadata = json.loads(run.read("completion.json"))
                    ck = torch.load(
                        io.BytesIO(run.read("checkpoint_" + metadata["mode"] + ".pt")),
                        map_location="cpu",
                        weights_only=True,
                    )
                    assert ck["steps"] == 3000 and ck["seed"] == seed
                    assert [list(x) for x in ck["training_settings"]] == SETTINGS[
                        method
                    ]
                    model = ElasticProgres.from_checkpoint(ck).eval()
                    assert all(
                        torch.isfinite(t).all() for t in model.state_dict().values()
                    )
                    out = [model(b, (3, 6)) for b in batches]
                    with np.load(
                        io.BytesIO(run.read("out.npz")), allow_pickle=False
                    ) as arr:
                        for d in [3, 6]:
                            actual = torch.cat([o[d] for o in out])
                            original = torch.from_numpy(arr[str(d)][positions])
                            err = (actual - original).abs().max().item()
                            similarity = (
                                torch.nn.functional.cosine_similarity(
                                    actual, original, dim=1
                                )
                                .min()
                                .item()
                            )
                            assert similarity > 0.99999
                            result.append(
                                [method, seed, d, len(positions), err, similarity]
                            )
            print(method, "통과", flush=True)
    save(
        Path(OUTPUT / "재추론.csv"),
        ["방법", "시드", "층", "표본 수", "최대 절대오차", "최소 코사인 유사도"],
        result,
    )
    print(max(x[-2] for x in result), min(x[-1] for x in result))


if __name__ == "__main__":
    main()
