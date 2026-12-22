"""Rebuild Origin data for Figures 3 and 4 from corrected per-window predictions."""
from report import D, SETS, LABELS, ID, FULL, ci, read, pd, np

ROOT = D / "origin"
NAMES = dict(zip(SETS, LABELS))
SEEDS = [2026, 2027, 2028]


def estimates(v, key, unit):
    m, lo, hi = ci(v)
    return {f"{key}_{unit}": m, f"{key}_lo": lo, f"{key}_hi": hi,
            f"{key}_err_minus": m-lo, f"{key}_err_plus": hi-m}


def build():
    df = pd.concat([read(f"fair_ab/calibration_{n}.csv.gz") for n in SETS], ignore_index=True)
    keys = [*ID, "source", "windows"]
    assert not df.duplicated(keys + ["row"]).any()
    own = df.person.eq(df.source)
    ref = read("fair_ab/B_joint.csv.gz")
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
    target = read("tables/branch_listeners_pct.csv").set_index(ID)
    np.testing.assert_allclose(paired.own_pct, target.loc[paired.index,"PST"], atol=1e-6)
    groups, pts, wide = [], [], []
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
        part = pd.DataFrame(rows)[["minutes","BA_pct","BA_lo","BA_hi","BA_err_minus","BA_err_plus"]]
        wide.append(part.add_prefix(n+"_"))
    assert len(pts) == 57
    g3,g4 = pd.DataFrame(groups),pd.DataFrame(pts)
    np.testing.assert_allclose(g3.own_pct, g4.loc[g4.windows.eq(120),"BA_pct"])
    np.testing.assert_allclose(g3.own_pct,read("tables/branch_accuracy_pct.csv").set_index("dataset").loc[SETS,"PST"],atol=1e-6)
    def label(t):
        return t.assign(dataset=t.dataset.map(NAMES))
    return {"Fig3":g3, "Fig4":g4, "Fig4_XY":pd.concat(wide,axis=1),
            "Fig3_listeners":label(paired.reset_index()), "Fig4_listeners":label(curve),
            "Fig3_sources":label(s[s.windows.eq(120)])}


def verify():
    for name, expected in build().items():
        actual = read(f"origin/{name}.csv")
        pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True),check_dtype=False,rtol=1e-10)
    print("Figures 3 and 4 match 13,320 predictions and 80 listener scores in Table 3.")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for name, table in build().items():
        table.to_csv(ROOT/f"{name}.csv",index=False)
    verify()
