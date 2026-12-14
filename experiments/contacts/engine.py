"""고정 모델에서 그래프의 유효한 간선만 계산하는 CPU 추론. 원본 순전파와 대조한다."""

import sys
from pathlib import Path
import io
import json
from zipfile import ZipFile
import time
import numpy as np
import torch
from torch.nn.functional import linear, normalize

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parents[1]
sys.path.insert(0, str(MODEL / "training"))
from train_controls import install_einops_fallback  # noqa: E402

install_einops_fallback()
from model import ElasticProgres, collate as collate  # noqa: E402
from upstream_core import coords_to_graph, Data as Data  # noqa: E402

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
mf = json.loads((MODEL / "training/data/scale_manifest.json").read_bytes())
Q, G = mf["validation_query_ids"], mf["gallery_ids"]
SEEDS = range(42, 47)
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def load(seed, method="DW"):
    with ZipFile(MODEL / f"results/{method}_{seed}.zip") as z:
        if method in ("F", "DW"):
            path = (
                MODEL
                / "training/models/checkpoints"
                / json.loads(z.read("source.json"))["name"]
            )
        else:
            path = io.BytesIO(
                z.read(
                    "checkpoint_"
                    + json.loads(z.read("completion.json"))["mode"]
                    + ".pt"
                )
            )
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["seed"] == seed and ck["steps"] == 3000
        with np.load(io.BytesIO(z.read("out.npz"))) as raw:
            ref = {d: torch.from_numpy(raw[str(d)]) for d in [3, 6]}
    return ElasticProgres.from_checkpoint(ck).eval(), ref


def graph(sid):
    coords = torch.tensor(
        np.loadtxt(MODEL / "training/data/coords" / sid), dtype=torch.float32
    )
    return coords_to_graph(coords)


def pack(graphs):
    lengths = [g.num_nodes for g in graphs]
    coords = torch.cat([g.coords for g in graphs])
    src, dst = torch.cat(
        [
            g.edge_index + int(offset)
            for offset, g in zip(np.cumsum([0] + lengths[:-1]), graphs)
        ],
        1,
    )
    dist2 = (coords[src] - coords[dst]).square().sum(1, keepdim=True)
    return torch.cat([g.x for g in graphs]), src, dst, dist2, lengths


@torch.inference_mode()
def predict(model, batch):
    features, src, dst, dist2, sizes = batch
    h = model.node_enc(features)
    outputs = {}
    for depth, layer in enumerate(model.layers, 1):
        first = layer.edge_mlp[0]
        a, b, c = first.weight.split([128, 128, 1], dim=1)
        # 선형층의 세 입력 블록을 분배해 각 노드에 한 번씩만 계산한다.
        msg = linear(h, a, first.bias).index_select(0, src)
        msg.add_(linear(h, b).index_select(0, dst))
        msg.addcmul_(dist2, c.T)
        msg = layer.edge_mlp[4](layer.edge_mlp[3](layer.edge_mlp[2](msg)))
        total = msg.new_zeros((len(h), msg.shape[1]))
        total.index_add_(0, src, msg)
        h = h + layer.node_mlp(torch.cat((h, total), 1))
        if depth in (3, 6):
            pooled = torch.stack([t.sum(0) for t in model.node_dec(h).split(sizes)])
            outputs[depth] = model.graph_dec(pooled)
    return outputs


if __name__ == "__main__":
    gs = [graph(q) for q in Q]
    net, ref = load(42)
    for bs in [1, 3, 6, 12]:
        t = time.perf_counter()
        r = [predict(net, pack(gs[i : i + bs])) for i in range(0, 36, bs)]
        print(bs, (time.perf_counter() - t) / 36, flush=True)
        for d in [3, 6]:
            vals = torch.cat([x[d] for x in r])
            orig = ref[d][4000:4036]
            print(
                d,
                float((vals - orig).abs().max()),
                float((normalize(vals) - normalize(orig)).abs().max()),
            )
