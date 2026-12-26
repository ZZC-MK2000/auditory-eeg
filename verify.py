"""Run from any directory. Use --output DIR to keep the recomputed figures and tables as CSV."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from paper.five.table4_stats import summarize
from scores import (ID, SETS, SEEDS, FULL, LABELS, META, test, ci, holm, read,
                    ablations, experiment_a, comparison)

NAMES = dict(zip(SETS, LABELS))


def csp():
    """Four-corpus design comparison, plus transfer to KUL."""
    info = META["csp"]
    raw = read("kul_csp_listeners")
    assert raw.groupby("arm").checkpoint.unique().apply(list).to_dict() == {
        "hybrid": [info["checkpoint"]],
        "global": [info["control"]],
    }
    assert raw.support.eq(504).all() and raw["query"].eq(72).all()
    x = raw.pivot(index="person", columns="arm", values="window") * 100
    assert set(x.index) == {f"S{i}" for i in range(1, 17)} and not x.isna().any().any()
    np.testing.assert_allclose(x * 0.72, (x * 0.72).round())
    old = read("csp").pivot(index=ID,columns="arm",values="window") * 100
    old = old.rename(columns={"full":"hybrid","global_PTS":"global"})
    rows = []
    for n in SETS:
        df = x if n == "kul" else old.loc[n]
        delta = (df.hybrid - df["global"]).to_numpy()
        idx = np.random.default_rng(info["seed"]).integers(len(df),size=(info["bootstrap"],len(df)))
        lo,hi = np.quantile(delta[idx].mean(1),[0.025,0.975])
        rows.append([n,df.hybrid.mean(),df["global"].mean(),delta.mean(),lo,hi,test(delta)[-1]])
    b = pd.DataFrame(rows,columns="dataset hybrid_pct global_pct gain_pp low_pp high_pp p".split())
    b["p_holm"] = holm(b.pop("p"))
    return b


def sensors():
    a = read("sensors").groupby(ID+["recalibrated","arm"]).window.mean().unstack()*100
    z = a.xs(False,level="recalibrated")
    np.testing.assert_allclose(z.reference,z.full)
    pv = []
    for group in ["NH","CI"]:
        r = a.loc[group].xs(True,level="recalibrated")
        for name, channels in META["regions"][group].items():
            controls = r.filter(like=f"random_{len(channels)}_")
            assert controls.shape == (8,20)
            pv.append(test((controls.mean(axis=1)-r["drop_"+name]).to_numpy())[-1])
    assert len(pv) == 10 and min(holm(pd.Series(pv))) >= .05
    fixed = z.loc["CI"].mean()
    rec = a.loc["CI"].xs(True,level="recalibrated").mean()
    np.testing.assert_allclose([fixed.full,fixed["mix_-1.0"],rec["mix_-1.0"],rec["mix_0.0"]],
                               [95.83,50.87,96.53,90.89],atol=.005)
    cols = ["full"] + ["drop_"+k for k in "frontal central temporal parietal occipital".split()]
    return z.groupby(level=0).mean().loc[SETS,cols].reset_index()


def controls():
    a = read("attributes")
    np.testing.assert_allclose(a["mean"],a.iloc[:,5:].mean(axis=1))
    m = a.groupby(["dataset","method"])[["mean","exact"]].mean()*100
    for n, expected in zip(SETS[:2],[[84.60,83.53,69.75,90.28],[85.58,82.67,62.08,88.92]]):
        x=m.loc[n]
        np.testing.assert_allclose([x.loc["direct","mean"],*x.loc["reranked"],x.loc["song_lookup","mean"]],
                                   expected,atol=.005)
    pairs = read("duet_pairs")
    for n,v in [("NH",40.28),("CI",37.67)]:
        p = pairs[pairs.dataset==n]
        d = p.groupby(["person","donor"]).window.mean().unstack()*100
        partner = p.set_index("person").paired.to_dict()
        groups = [tuple(sorted([k,partner[k]])) for k in d.index]
        effects = (d[False]-d[True]).groupby(pd.Index(groups,tupleize_cols=False)).mean()
        assert len(effects)==4 and test(effects.to_numpy())[-1]==.125
        np.testing.assert_allclose(effects.mean(),v,atol=.005)


def separate_controls():
    """Historical controls use distinct classifiers and calibration budgets."""
    x = read("identity")
    assert not x.duplicated(ID).any()
    groups = x.groupby("dataset")
    n = groups.size().loc[SETS[2:]]
    assert n.tolist() == [18, 16, 8, 8] and n.sum() == len(x)
    s3 = groups[["trial_id", "chance", "random_labels"]].mean().loc[n.index] * 100
    s3.columns = ["trial_id_pct", "chance_pct", "random_labels_pct"]
    s3.insert(0, "listeners", n)
    s3.insert(1, "budget", [FULL[k] for k in n.index])
    s3.insert(2, "trials", (100 / s3.chance_pct).round().astype(int))
    e = read("kul_external")
    assert e.model.eq("joint").all() and e.dataset.eq("kul").all() and e.condition.eq(0).all()
    assert e.budget.eq(252).all() and set(e.seed) == set(SEEDS)
    assert len(e) == 96 and not e.duplicated(["person", "seed", "fold"]).any()
    assert set(e.person) == set(x.person[x.dataset == "kul"])
    assert e.fold.map({1:"0 1 4 5", 2:"2 3 6 7"}).eq(e.test_trials).all()
    ba = e.groupby(["person", "seed"]).window.mean().groupby(level=0).mean() * 100
    transfer = pd.DataFrame([dict(dataset="kul", listeners=len(ba), budget=252, BA_pct=ba.mean())])
    return s3.reset_index().round(2), transfer.round(2)


def timing():
    data = read("offsets")
    assert data.budget.eq(304).all() and len(data)==1056
    assert not data.duplicated(ID+["seed","model","condition"]).any()
    points = data.groupby(["dataset","model","condition","person"]).window.mean().unstack()*100
    assert len(points) == 44 and points.count(axis=1).eq(8).all()
    fig = pd.DataFrame([ci(row[np.isfinite(row)]) for row in points.to_numpy()],index=points.index,
                       columns=["window","lower","upper"]).reset_index()
    fig["seconds"] = fig.pop("condition")-5
    a = data[data.model=="T"]
    assert a.budget.eq(304).all() and len(a) == 16 * 3 * 11
    assert not a.duplicated(ID + ["seed", "condition"]).any()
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
    np.testing.assert_allclose(w.groupby(level=0).mean().loc[["NH","CI"],[0,-1,1]].to_numpy() @
                               np.array([[1,0],[0,.5],[0,.5]]),[[51.65,49.96],[47.57,50.30]],atol=.005)
    return t, fig[["dataset","model","seconds","window","lower","upper"]]


def supplement():
    data = read("s1_windows")
    ref = data[data.model=="joint"]
    key = ID + ["row"]
    index = ref[ref.seed == 2026].set_index(key).truth.sort_index()
    assert index.index.is_unique and len(index) == 4440
    classes = dict(zip(SETS, [10, 12, 2, 2, 2, 2]))
    assert (data.prediction.ge(0) & data.prediction.lt(data.dataset.map(classes))).all()
    seeds = [2026, 2027, 2028]
    expected = {"joint": seeds, "PCRNet_CSP16": seeds, "LaBraM_200": [0], "LaBraM_3800": [0]}
    assert data.groupby("model").seed.unique().map(sorted).to_dict() == expected
    for _, block in data.groupby(["model", "seed"]):
        pd.testing.assert_series_equal(index, block.set_index(key).truth.sort_index())
    metrics = (
        data.assign(hit=data.truth == data.prediction)
        .groupby(ID + ["seed", "model", "truth"])
        .hit.mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .unstack("model")
    )
    base = read("s1_baselines")
    null = read("s1_zero").pivot(index=ID+["seed"],columns="arm",values="window")
    assert len(null) == 240
    np.testing.assert_allclose(null.full, null.reference, atol=1e-7)
    np.testing.assert_allclose(null.reference, metrics.joint.dropna().sort_index(), atol=1e-7)
    x = (
        metrics.groupby(level=[0, 1])
        .mean()
        .join(base.groupby(ID + ["model"]).window.mean().unstack())
        .join(null.zero.groupby(level=[0, 1]).mean())
        * 100
    )
    assert len(x) == 80 and x.notna().all().all()
    x = x[["joint", "cov_SVM", "EEGNet_style", "LaBraM_200", "LaBraM_3800", "PCRNet_CSP16", "zero"]]
    summary = x.groupby(level=0).mean().loc[SETS]
    np.testing.assert_allclose(summary.zero, 100 / np.array(list(classes.values())), atol=1e-6)
    # The additional CI covariance comparison averaged ten draws on the older model.
    legacy = read("s1_ci").groupby("model").window.mean()*100
    np.testing.assert_allclose(legacy.loc[["only_common","joint"]],[94.14,93.59],atol=.005)
    rows = []
    for n in SETS:
        sample = x.loc[n]
        for model in x.columns[1:-1]:
            delta = (sample.joint - sample[model]).to_numpy()
            rows.append([n, model, len(delta), *test(delta, tie_atol=1e-6)])
    effects = pd.DataFrame(rows, columns="dataset baseline n delta_pp lower upper p".split())
    effects["holm"] = holm(effects.p)
    return summary.reset_index(), effects


def audit():
    raw = read("mindmix_control")
    modes = ["real", "zero", "shuffle"]
    counts = ["released", "target_query_logit", "distractor_query", "balanced_order", "symmetric_logit"]
    assert len(raw) == 9 and raw.batch.eq(16).all() and not raw.duplicated(ID + ["mode"]).any()
    for mode in modes:
        assert raw[raw["mode"] == mode].set_index(ID).n.to_dict() == {
            ("KUL", "S1"): 780,
            ("KUL", "S2"): 780,
            ("DTU", "S1"): 480,
        }
    assert raw[counts].ge(0).all().all() and raw[counts].le(raw.n, axis=0).all().all()
    totals = raw.groupby("mode")[["n"] + counts].sum().loc[modes]
    return totals[counts].div(totals.n, axis=0).mul(100).reset_index()


def estimates(v, key, unit):
    m, lo, hi = ci(v)
    return {f"{key}_{unit}": m, f"{key}_lo": lo, f"{key}_hi": hi,
            f"{key}_err_minus": m-lo, f"{key}_err_plus": hi-m}


def calibration(pst):
    """Use the same test windows as Table 3, averaging alternative sources within target."""
    df = read("calibration")
    keys = [*ID, "source", "windows"]
    assert not df.duplicated(keys + ["row"]).any()
    own = df.person.eq(df.source)
    ref = read("branches")
    index = ID + ["row", "truth"]
    base = ref.pivot(index=index, columns="seed", values="prediction")
    cols = [f"pred_{s}" for s in SEEDS]
    ten = df[own & df.windows.eq(120)].set_index(index)[cols].sort_index()
    assert ten.index.equals(base.index) and len(ten) == 4440
    np.testing.assert_array_equal(ten, base[SEEDS])
    assert df.loc[~own, "windows"].eq(120).all()
    assert df.set_index(index).index.isin(base.index).all()
    sizes = df.groupby(keys).size()
    expected = ten.groupby(level=[0, 1]).size()
    np.testing.assert_array_equal(sizes, expected.reindex(sizes.index.droplevel([2, 3])))
    assert not df[cols].isna().any().any()
    hits = df[cols].eq(df.truth, axis=0)
    scores = (pd.concat([df[keys+["truth"]], hits], axis=1)
              .groupby(keys+["truth"])[cols].mean().groupby(level=keys).mean()*100)
    scores.columns = [f"BA_{s}_pct" for s in SEEDS]
    scores["BA_pct"] = scores.mean(axis=1)
    s = scores.reset_index()
    own = s.person.eq(s.source)
    curve = s[own].drop(columns="source").copy()
    curve.insert(3, "minutes", curve.windows / 12)
    self10 = curve[curve.windows.eq(120)].set_index(ID).BA_pct
    other = s[~own].groupby(ID).BA_pct.agg(["mean","size"])
    paired = pd.DataFrame(dict(own_pct=self10, donor_pct=other["mean"], donors=other["size"]))
    paired["gain_pp"] = paired.own_pct - paired.donor_pct
    assert len(paired) == 80 and paired.notna().all().all()
    np.testing.assert_allclose(paired.own_pct, pst.loc[paired.index], atol=1e-6)
    groups, pts = [], []
    for i,n in enumerate(SETS):
        b = paired.loc[n]
        groups.append(dict(dataset=NAMES[n], y=6-i, n=len(b), minutes=10,
                           **estimates(b.own_pct,"own","pct"), **estimates(b.donor_pct,"donor","pct"),
                           **estimates(b.gain_pp,"gain","pp")))
        rows = []
        for m,g in curve[curve.dataset.eq(n)].groupby("windows"):
            assert len(g) == len(b)
            rows.append(dict(dataset=NAMES[n], minutes=m/12, seconds=m*5, windows=m, n=len(b),
                             **estimates(g.BA_pct,"BA","pct")))
        assert rows[-1]["windows"] == FULL[n]
        pts.extend(rows)
    assert len(pts) == 57
    g3,g4 = pd.DataFrame(groups),pd.DataFrame(pts)
    np.testing.assert_allclose(g3.own_pct, g4.loc[g4.windows.eq(120),"BA_pct"])
    np.testing.assert_allclose(g3.own_pct,pst.groupby(level=0).mean().loc[SETS],atol=1e-6)
    return g3, g4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="New directory for recomputed CSV files")
    parser.add_argument("--refresh", action="store_true", help="Replace generated CSVs after verification")
    args = parser.parse_args()
    dest = args.output
    outputs = {"1A":sensors(),"1B":csp(),"A":experiment_a(),**comparison()}
    outputs["3"],outputs["ablations"],pst = ablations()
    outputs["4"], outputs["4_listeners"], outputs["4_by_seed"] = summarize(
        read("split"), read("branches"), read("trial_predictions"), read("trial_support"), test, holm)
    full = outputs["3"].set_index("dataset").full_pct
    np.testing.assert_allclose(outputs["4"].within_pct, full.loc[outputs["4"].dataset], atol=1e-8, rtol=0)
    outputs["Fig3"],outputs["Fig4"] = calibration(pst)
    outputs["timing"],outputs["Fig5"] = timing()
    outputs["S1"],outputs["S1_effects"] = supplement()
    outputs["S2"] = audit()
    outputs["S3"], outputs["KUL_transfer"] = separate_controls()
    controls()
    for name, value in outputs.items():
        expected = read("expected/"+name)
        # The original Fig. 5 archive stores means. Recompute interval endpoints for export.
        checked = value.drop(columns=["lower","upper"]) if name=="Fig5" else value
        pd.testing.assert_frame_equal(checked.reset_index(drop=True),expected,check_dtype=False,
                                      check_names=False,rtol=1e-7,atol=1e-7)
        print(f"OK  {name:12} {len(value):3} rows")
    np.testing.assert_allclose(outputs["2A"]["mean"],outputs["3"].full_pct)
    np.testing.assert_allclose(outputs["2C"].iloc[0,1:].astype(float),outputs["3"].full_pct)
    if dest:
        dest.mkdir(parents=True,exist_ok=args.refresh)
        for name, value in outputs.items():
            value.to_csv(dest/f"{name}.csv",index=False)
    print("Verified 80 listener records, 4,440 test windows, 13,320 joint predictions, and 57 duration points.")
    print("Table 4: 5,760 within-trial decisions match Table 3. Both splits cover the same 1,920 windows.")
    print(outputs["4"].to_string(index=False))
    if dest:
        print(f"Wrote {len(outputs)} CSV files to {dest.resolve()}")


if __name__ == "__main__":
    main()
