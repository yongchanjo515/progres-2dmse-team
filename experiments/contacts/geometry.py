"""경로 변화와 동일 개수 마스킹 점검. 결과에서 경로와 길이의 상관을 함께 보고한다."""

from analyze import load_table, save, Q, OUT
import numpy as np


def main():
    rows = load_table("graph.csv")
    groups = {}
    for tag in dict.fromkeys(r["tag"] for r in rows):
        r = [x for x in rows if x["tag"] == tag]
        assert [v["query"] for v in r] == Q * (len(r) // len(Q))
        groups[tag] = {
            k: np.array([float(v[k]) for v in r]).reshape(-1, 100)
            for k in [
                "edges",
                "far_edges",
                "removed",
                "mean_hops",
                "disconnected",
                "efficiency",
                "reach3",
                "reach6",
                "long_reach3",
                "long_reach6",
                "n",
            ]
        }
    for a, b in [
        ("far_fixed", "random_fixed"),
        ("far_fixed", "matched_fixed"),
        ("allfar_fixed", "allrandom_fixed"),
        ("thirdfar_fixed", "thirdrandom_fixed"),
    ]:
        assert (groups[a]["removed"] == groups[b]["removed"]).all()
    for tag, x in groups.items():
        print(
            tag,
            "mean",
            [
                (k, round(x[k].mean(), 4))
                for k in [
                    "edges",
                    "removed",
                    "mean_hops",
                    "disconnected",
                    "reach3",
                    "reach6",
                    "long_reach3",
                ]
            ],
        )
    g = groups["clean"]
    print(
        "n disconnected",
        np.sum(g["disconnected"] > 0),
        "no far",
        np.sum(g["far_edges"] == 0),
        "under budget",
        np.sum(g["far_edges"] < np.rint(g["edges"] * 0.1)),
    )
    print(
        "share",
        np.mean(groups["far_fixed"]["removed"] / g["edges"]),
        "mean far removed in random",
        (g["far_edges"] - groups["random_fixed"]["far_edges"]).mean(),
    )
    print(
        "n changed reach3",
        sum(
            (groups["far_fixed"]["reach3"] - groups["random_fixed"]["reach3"]).mean(0)
            < 0
        ),
    )
    original = g["edges"]
    save(
        "per_graph.csv",
        [
            dict(
                query=q,
                **{k: v[:, i].mean() for k, v in g.items()},
                fraction_removed=groups["far_fixed"]["removed"][:, i].mean()
                / original[0, i],
            )
            for i, q in enumerate(Q)
        ],
    )
    assert (OUT / "per_graph.csv").exists()


if __name__ == "__main__":
    main()
