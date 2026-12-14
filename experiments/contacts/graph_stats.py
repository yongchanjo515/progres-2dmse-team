"""무방향 그래프의 모든 쌍 최단 경로. 대각선은 평가에서 제외한다."""

import csv
import numpy as np
from run import conditions, vary
from engine import Q, OUT, graph, mf, ROOT


def shortest(g):
    n = g.num_nodes
    a, b = g.edge_index.numpy()
    dist = np.full((n, n), n + 1, dtype=np.int16)
    dist[a, b] = 1
    assert np.array_equal(dist, dist.T)
    np.fill_diagonal(dist, 0)
    for i in range(n):
        np.minimum(dist, dist[:, i, None] + dist[None, i, :], out=dist)
    return dist


def describe(g):
    a, b = g.edge_index.numpy()
    i, j = np.triu_indices(g.num_nodes, 1)
    d = shortest(g)[i, j]
    connected = d < g.num_nodes
    long = j - i >= 24
    return dict(
        edges=int(sum(b > a)),
        far_edges=int(sum(b - a >= 24)),
        mean_hops=float(d[connected].mean()),
        disconnected=float(1 - connected.mean()),
        efficiency=float(np.mean(connected / d)),
        reach3=float((d <= 3).mean()),
        reach6=float((d <= 6).mean()),
        long_reach3=float((d[long] <= 3).mean()),
        long_reach6=float((d[long] <= 6).mean()),
    )


def main():
    gs = [graph(s) for s in Q]
    co = {
        q: (int(n), float(v))
        for q, n, v in map(
            str.split, (ROOT / "contact_order.txt").read_text().splitlines()
        )
    }
    rows = []
    for name, trial in [
        *conditions(),
        *((c, r) for c in ("thirdfar_fixed", "thirdrandom_fixed") for r in range(5)),
    ]:
        if name.endswith("degree"):
            continue
        for i, (g, sid) in enumerate(zip(gs, Q)):
            altered = vary(g, name, trial, i)
            v = describe(altered)
            a, b = g.edge_index.numpy()
            assert v["edges"] <= sum(b > a)
            if name == "allfar_fixed":
                assert v["far_edges"] == 0
            rows.append(
                dict(
                    query=sid,
                    tag=name,
                    trial=trial,
                    n=g.num_nodes,
                    family=mf["families"][sid],
                    co=co[sid][1],
                    length_match=int(co[sid][0] == g.num_nodes),
                    removed=int(sum(b > a) - v["edges"]),
                    **v,
                )
            )
        print(name, trial, flush=True)
    with (OUT / "graph.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
