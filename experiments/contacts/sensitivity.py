"""거리와 검색 점수 차이의 연관성, 통제 실험 간 효과 변화."""

import numpy as np
from analyze import OUT, Q, G, F, save, load_table, resample, rank


def main():
    w = resample()
    table = load_table("graph.csv")
    base = [r for r in table if r["tag"] == "clean"]
    assert [r["query"] for r in base] == Q

    def prop(name, metric):
        return (
            np.array([float(r[metric]) for r in table if r["tag"] == name])
            .reshape(-1, 100)
            .mean(0)
        )

    stats = np.load(OUT / "query_scores.npz")
    graph_tests = []
    for metric in ("mean_hops", "reach3", "reach6", "long_reach3", "long_reach6"):
        for tag in ("random_fixed", "matched_fixed"):
            change = prop("far_fixed", metric) - prop(tag, metric)
            lo, hi = np.percentile((w @ change) / w.sum(1), [2.5, 97.5])
            graph_tests.append(
                dict(
                    graph_metric=metric,
                    comparison="far_minus_" + tag,
                    mean=change.mean(),
                    fold_low=lo,
                    fold_high=hi,
                )
            )
    save("graph_changes.csv", graph_tests)

    def col(k):
        return np.array([float(r[k]) for r in base])

    labels = np.array([F[i] for i in Q])
    npositive = np.array([sum(F[y] == F[i] for y in G) for i in Q])
    controls = np.column_stack([np.ones(len(Q)), rank(col("n")), rank(npositive)])

    def resid(v):
        t = rank(v)
        return t - controls @ np.linalg.lstsq(controls, t, rcond=None)[0]

    def boot(x, y):
        a = w / w.sum(1, keepdims=True)
        mx, my = a @ x, a @ y
        cov = a @ (x * y) - mx * my
        den = np.sqrt((a @ (x * x) - mx * mx) * (a @ (y * y) - my * my))
        return np.nanpercentile(cov / den, [2.5, 97.5])

    interactions = []
    corr = []
    for k, dim in enumerate([32, 128]):
        for j, metric in enumerate(["R10", "R100"]):
            z = {name: stats[name][:, :, k, j, :] for name in stats}
            excess = z["random_fixed"] - z["far_fixed"]
            dd = excess[:, 0] - excess[:, 1]
            for name, mask in [
                ("CO", col("co") >= 0.125),
                ("short", col("n") < 100),
                ("few_edges", col("far_edges") < np.rint(col("edges") * 0.1)),
                *[(c, np.char.startswith(labels, c + ".")) for c in "abcdg"],
            ]:
                for typ, arr in [
                    ("dd", dd),
                    ("shallow", excess[:, 0]),
                    ("deep", excess[:, 1]),
                ]:
                    vals = arr.mean(0)
                    a = w[:, mask].sum(1)
                    b = w[:, ~mask].sum(1)
                    ok = (a > 0) & (b > 0)
                    bootdiff = (w[:, mask] @ vals[mask])[ok] / a[ok] - (
                        w[:, ~mask] @ vals[~mask]
                    )[ok] / b[ok]
                    lo, hi = (
                        np.percentile(bootdiff, [2.5, 97.5])
                        if min(mask.sum(), (~mask).sum()) >= 20
                        else ("", "")
                    )
                    interactions.append(
                        dict(
                            dim=dim,
                            metric=metric,
                            contrast=typ,
                            group=name,
                            n=sum(mask),
                            group_effect=vals[mask].mean(),
                            rest_effect=vals[~mask].mean(),
                            group_minus_rest=vals[mask].mean() - vals[~mask].mean(),
                            fold_low=lo,
                            fold_high=hi,
                        )
                    )
            gap = (z["clean"][:, 1] - z["clean"][:, 0]).mean(0)
            for key in [
                "mean_hops",
                "reach3",
                "long_reach3",
                "efficiency",
                "co",
                "far_edges",
            ]:
                for adjust in (False, True):
                    x, y = [resid(t) if adjust else rank(t) for t in (col(key), gap)]
                    lo, hi = boot(x, y)
                    corr.append(
                        dict(
                            dim=dim,
                            metric=metric,
                            variable=key,
                            adjusted=adjust,
                            rho=np.corrcoef(x, y)[0, 1],
                            lo=lo,
                            hi=hi,
                        )
                    )
            for key in ["reach3", "long_reach3", "mean_hops"]:
                change = prop("random_fixed", key) - prop("far_fixed", key)
                for depth in (0, 1):
                    x, y = rank(change), rank(excess[:, depth].mean(0))
                    lo, hi = boot(x, y)
                    corr.append(
                        dict(
                            dim=dim,
                            metric=metric,
                            variable=key + "_change_vs_effect_" + str([3, 6][depth]),
                            adjusted=False,
                            rho=np.corrcoef(x, y)[0, 1],
                            lo=lo,
                            hi=hi,
                        )
                    )
    save("interaction.csv", interactions)
    save("correlation_intervals.csv", corr)
    for tag in ("primary", "distance_match", "degree_update", "all_far"):
        print(
            [
                r
                for r in load_table("tests.csv")
                if r["method"] == tag
                and r["group"] == "all"
                and r["metric"] == "R10"
                and r["dim"] == "32"
                and r["estimate"] == "difference"
            ][0]
        )


if __name__ == "__main__":
    main()
