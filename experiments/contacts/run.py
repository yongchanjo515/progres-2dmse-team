"""양방향 간선 마스크, 대조군, 두 층 임베딩 저장. 쿼리 그래프만 변경."""

import csv
import sys
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from engine import Q, OUT, SEEDS, graph, pack, predict, load, Data, collate

SEED = 20261213
REPEATS = 5


def vary(g, tag, rep, idx):
    if tag == "clean":
        return g
    kind, mode = tag.split("_")
    edges = g.edge_index.numpy()
    a, b = edges
    pairs = np.flatnonzero((a < b) & (b - a > 2))
    far = pairs[(b - a)[pairs] >= 24]
    count = (
        len(far)
        if kind.startswith("all")
        else min(len(far), int(round(np.sum(a < b) * 0.1)))
    )

    if kind in ("thirdfar", "thirdrandom"):
        count = round(len(far) / 3)
        kind = kind[5:]

    def rng(salt):
        return np.random.default_rng([SEED, rep, idx, salt])

    if kind.startswith("all"):
        target = far
    else:
        target = rng(1).choice(far, count, replace=False)
    if kind in ("far", "allfar"):
        remove = target
    elif kind in ("random", "allrandom"):
        remove = rng(2).choice(pairs, count, replace=False)
    elif kind == "matched":
        lengths = np.linalg.norm(g.coords.numpy()[a] - g.coords.numpy()[b], axis=1)
        bins = np.floor(lengths * 2).astype(int)
        gen = rng(3)
        remove = np.array(
            [
                i
                for k in np.unique(bins[target])
                for i in gen.choice(
                    pairs[bins[pairs] == k], sum(bins[target] == k), replace=False
                )
            ],
            dtype=int,
        )
        assert sorted(bins[remove]) == sorted(bins[target])
    else:
        raise ValueError(tag)
    mask = np.ones((g.num_nodes, g.num_nodes), bool)
    mask[a[remove], b[remove]] = False
    mask[b[remove], a[remove]] = False
    retained = mask[a, b]
    assert sum(~retained) == 2 * count and np.all(retained[np.abs(a - b) <= 2])
    ei = g.edge_index[:, torch.from_numpy(retained)]
    x = g.x
    if mode == "degree":
        deg = torch.bincount(ei[0], minlength=g.num_nodes)
        x = x.clone()
        x[:, 0] = deg / deg.max()
    else:
        assert mode == "fixed"
    return Data(x, ei, g.coords)


def conditions():
    yield "clean", 0
    for kind in [
        "far_fixed",
        "random_fixed",
        "matched_fixed",
        "far_degree",
        "random_degree",
        "allfar_fixed",
        "allrandom_fixed",
    ]:
        for r in range(1 if kind == "allfar_fixed" else REPEATS):
            yield kind, r


@torch.inference_mode()
def main(extra=False):
    gs = [graph(q) for q in Q]
    models = {s: load(s) for s in SEEDS}
    errors = []
    start = time.perf_counter()
    jobs = (
        [
            (tag, r)
            for tag in ("thirdfar_fixed", "thirdrandom_fixed")
            for r in range(REPEATS)
        ]
        if extra
        else conditions()
    )
    for tag, rep in jobs:
        batch = [vary(g, tag, rep, idx) for idx, g in enumerate(gs)]
        packed = [pack(batch[i : i + 3]) for i in range(0, len(Q), 3)]
        save = {}
        for seed, (model, ref) in models.items():
            results = [predict(model, item) for item in packed]
            if seed == 42 and rep == 0:
                test = model(collate(batch[:3], "cpu"), (3, 6))
            for depth in (3, 6):
                v = torch.cat([x[depth] for x in results])
                assert v.shape == (100, 128) and torch.isfinite(v).all()
                save[f"{seed}_{depth}"] = v.numpy()
                if tag == "clean":
                    err = (
                        (normalize(v) - normalize(ref[depth][4000:])).abs().max().item()
                    )
                    assert err < 2e-5
                    errors.append((tag, seed, depth, "archived_GPU", 100, err))
                if seed == 42 and rep == 0:
                    err = (normalize(v[:3]) - normalize(test[depth])).abs().max().item()
                    assert err < 2e-5
                    errors.append((tag, seed, depth, "native_CPU", 3, err))
        np.savez(OUT / f"{tag}_{rep}.npz", **save)
        print(tag, rep, round(time.perf_counter() - start, 1), flush=True)
    with (OUT / ("extra_check.csv" if extra else "forward_check.csv")).open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "depth", "reference", "n", "max_error"])
        w.writerows(errors)


if __name__ == "__main__":
    main("--extra" in sys.argv)
