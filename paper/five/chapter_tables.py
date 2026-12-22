"""Manuscript tables, coverage masks and exploratory Duet contrasts."""

import json
from report import D, ID, SETS, LABELS, read, save, test, holm, pd, np
from selected_report import build as old_build, LABELS_2B
from pooled_report import build, FIXED_LABELS
from functools import lru_cache

KEEP = ["ST", "PT", "PS", "P", "S", "T"]


def kul_transfer():
    info = json.loads((D.parent / "p0/regions/run.json").read_text())
    raw = read("fair_ab/kul_csp_listeners.csv")
    assert raw.groupby("arm").checkpoint.unique().apply(list).to_dict() == {
        "hybrid": [info["checkpoint"]],
        "global": [info["control"]],
    }
    assert raw.support.eq(504).all() and raw["query"].eq(72).all()
    x = raw.pivot(index="person", columns="arm", values="window") * 100
    assert set(x.index) == {f"S{i}" for i in range(1, 17)} and not x.isna().any().any()
    np.testing.assert_allclose(x * 0.72, (x * 0.72).round())
    delta = (x.hybrid - x["global"]).to_numpy()
    idx = np.random.default_rng(info["seed"]).integers(len(x), size=(info["bootstrap"], len(x)))
    lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
    return x.hybrid.mean(), x["global"].mean(), delta.mean(), lo, hi, test(delta)[-1]


@lru_cache(maxsize=1)
def branch_tables():
    b = read("fair_ab/B_branch.csv.gz")
    ref = read("fair_ab/B_joint.csv.gz")
    pd.testing.assert_frame_equal(b[ref.columns], ref)
    assert len(b) == 4440 * 3 and not b.duplicated(["dataset", "seed", "row"]).any()
    assert b.budget.eq(120).all() and b.draw.eq(0).all()
    for n, g in b.groupby("dataset"):
        assert g[KEEP].isin(range(g.truth.max() + 1)).all().all()
    hit = b[["prediction", *KEEP]].eq(b.truth, axis=0).rename(columns={"prediction": "PST"})
    by_seed = (
        hit.groupby([b.dataset, b.person, b.seed, b.truth]).mean().groupby(level=[0, 1, 2]).mean()
        * 100
    )
    person = by_seed.groupby(level=[0, 1]).mean()
    acc = person.groupby(level=0).mean().loc[SETS]
    if "--joint" not in __import__("sys").argv:
        np.testing.assert_allclose(acc.PST, build()[1].loc["joint", SETS])
    loss = acc[KEEP].rsub(acc.PST, axis=0)
    loss.columns = ["drop_P", "drop_S", "drop_T", "drop_ST", "drop_PT", "drop_PS"]
    loss.insert(0, "full_pct", acc.PST)
    stats = []
    for n in SETS:
        d = person.loc[n]
        for a, c in [("PST", k) for k in KEEP] + [("ST", "PT")]:
            stats.append([n, a, c, len(d), *test((d[a] - d[c]).to_numpy())])
    paired = pd.DataFrame(stats, columns="dataset left right n delta_pp lower upper p".split())
    paired["holm_42"] = holm(paired.p)
    return dict(
        branch_loss_pp=loss.reset_index(),
        branch_accuracy_pct=acc.reset_index(),
        branch_paired=paired,
        branch_listeners_pct=person.reset_index(),
    )


@lru_cache(maxsize=1)
def tables():
    sensors = (
        read("tables/regions_pct.csv").query("recalibrated==False").set_index("dataset").loc[SETS]
    )
    region = sensors[
        ["full"] + ["drop_" + r for r in "frontal central temporal parietal occipital".split()]
    ].copy()
    legacy = (
        read("../p0/regions/csp.csv").query("mode=='global' and probe=='PTS'").set_index("dataset")
    )
    assert set(legacy.index) == set(SETS) - {"kul"}
    cols = ["hybrid_pct", "global_pct", "gain_pp", "low_pp", "high_pp", "p"]
    csp = legacy.reindex(SETS)[cols].copy()
    csp.loc["kul"] = kul_transfer()
    csp["p_holm"] = holm(csp.pop("p"))
    seeds = old_build()[0]
    main = build()[1]
    return region, csp, seeds, main


def offsets():
    a = read("controls.csv.gz").query("model=='T' and method=='shift'")
    assert a.budget.eq(304).all() and len(a) == 16 * 3 * 11
    assert not a.duplicated(ID + ["seed", "condition"]).any()
    counts = read("windows.csv.gz").query("budget==304").groupby(ID + ["seed", "truth"]).size()
    assert len(counts) == 96 and counts.eq(24).all()
    np.testing.assert_allclose(48 * a.window, (48 * a.window).round(), rtol=0, atol=1e-8)
    w = a.groupby(ID + ["condition"]).window.mean().unstack() * 100
    w.columns = w.columns - 5
    assert not w.isna().any().any()
    out = []
    for tag, shifts in [
        ("minus5", [-5]),
        ("plus5", [5]),
        ("abs1", [-1, 1]),
        ("abs1_to_5", list(range(-5, 0)) + list(range(1, 6))),
    ]:
        d = w[0] - w[shifts].mean(axis=1)
        x, y = [d.loc[n].to_numpy() for n in ("NH", "CI")]
        assert len(x) == len(y) == 8
        out.append([tag, x.mean(), y.mean(), *test(x, y)])
    t = pd.DataFrame(out, columns="contrast NH_pp CI_pp delta_pp lower upper p".split())
    t["holm_4"] = holm(t.p)
    return t


def render(frame, cols, labels):
    rows = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * len(frame.columns)]
    for label, vs in zip(labels, frame.to_numpy()):
        cells = [
            "" if pd.isna(v) else f"{v+1e-10:.{4 if col=='p_holm' else 2}f}"
            for col, v in zip(frame.columns, vs)
        ]
        rows.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(rows)


def blocks():
    region, csp, main, external = tables()
    return [
        render(
            region,
            ["数据组", "完整输入", "去额区", "去中央区", "去颞区", "去顶区", "去枕区"],
            LABELS,
        ),
        render(
            csp,
            ["数据组", "混合 CSP", "全局 CSP", "差值", "区间下限", "区间上限", "Holm p"],
            [v if v != "KUL" else "KUL（迁移）" for v in LABELS],
        ),
        render(
            main,
            ["数据组", "种子 2026", "种子 2027", "种子 2028", "均值"],
            LABELS,
        ),
        render(
            build()[0],
            ["方法", *LABELS],
            FIXED_LABELS,
        ),
        render(
            external,
            ["方法", *LABELS],
            LABELS_2B,
        ),
        render(
            branch_tables()["branch_loss_pp"].set_index("dataset").T,
            ["移除的分支", *LABELS],
            [
                "无（完整准确率，%）",
                "频谱",
                "空间",
                "时间",
                "空间＋时间（仅频谱）",
                "频谱＋时间（仅空间）",
                "频谱＋空间（仅时间）",
            ],
        ),
    ]


if __name__ == "__main__":
    for name, df in branch_tables().items():
        save(df, name)
    if "--joint" in __import__("sys").argv:
        raise SystemExit(0)
    for name, df in zip(
        ["electrode_removal_pct", "csp_four_corpus", "shared_model_pct", "published_scope_pct"],
        tables(),
    ):
        save(
            df.rename_axis("method" if df.columns.tolist() == SETS else "dataset").reset_index(),
            name,
        )
    save(offsets(), "duet_timing_interactions")
    print(offsets().to_string(index=False))
