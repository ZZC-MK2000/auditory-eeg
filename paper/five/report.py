"""Rebuild the tables from the archived per-listener CSVs. No GPU required."""

from pathlib import Path
import numpy as np, pandas as pd
from itertools import combinations
from hashlib import sha256
import json

D = Path(__file__).resolve().parent
OUT = D / "tables"
OUT.mkdir(exist_ok=True)
SETS = ["nmedt", "musin", "dtu", "kul", "NH", "CI"]
LABELS = ["NMED-T", "MUSIN-G", "DTU", "KUL", "Duet NH", "Duet CI"]
FULL = dict(zip(SETS, [420, 168, 420, 504, 304, 304]))
ID = ["dataset", "person"]


def read(name):
    return pd.read_csv(D / name, dtype={"person": str, "source": str, "paired": str}, low_memory=False)


def save(d, name):
    d.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8g")


def ci(x):
    x = np.asarray(x)
    b = np.random.default_rng(2026).choice(x, (10000, len(x))).mean(1)
    return np.mean(x), *np.percentile(b, [2.5, 97.5])


def test(x, y=None, *, tie_atol=1e-8):
    if y is None:
        z = x.mean()
        mu, l, h = ci(x)
        count = 0
        for i in range(0, 2 ** len(x), 4096):
            sign = (
                (np.arange(i, min(i + 4096, 2 ** len(x)))[:, None] >> np.arange(len(x))) & 1
            ) * 2.0 - 1
            count += (np.abs(sign @ x) >= abs(x.sum()) - tie_atol).sum()
        return mu, l, h, count / 2 ** len(x)
    z = x.mean() - y.mean()
    v = np.r_[x, y]
    delta = v[list(combinations(range(len(v)), len(x)))].mean(1) * 2 - v.mean() * 2
    rng = np.random.default_rng(91)
    l, h = np.percentile(
        rng.choice(x, (10000, len(x))).mean(1) - rng.choice(y, (10000, len(y))).mean(1), [2.5, 97.5]
    )
    return z, l, h, (abs(delta) >= abs(z) - 1e-8).mean()


def holm(p):
    ix = np.argsort(p.to_numpy())
    return np.minimum(1, np.maximum.accumulate(np.sort(p) * np.arange(len(p), 0, -1)))[ix.argsort()]


def branch_effects(p):
    """Exploratory paired readout ablations at a common labeled budget."""
    rows = []
    for n in SETS:
        listeners = p.xs((n, "120"), level=["dataset", "scheme"])
        for left, right in [("joint", "ST"), ("joint", "PT"), ("joint", "PS"), ("ST", "PT")]:
            delta = (listeners[left] - listeners[right]).to_numpy()
            assert np.isfinite(delta).all()
            # Scores were stored with eight significant digits in [0, 1].
            # Include sign-flip ties within the maximum cumulative rounding error (pp).
            stats = test(delta, tie_atol=2.1e-6 * len(delta))
            rows.append([n, 120, left, right, len(delta), *stats])
    out = pd.DataFrame(rows, columns="dataset budget left right n delta_pp lower upper p".split())
    out["holm"] = holm(out.p)
    save(out, "branch_effects")


def main():
    x = read("scores.csv.gz")
    assert not x.duplicated(ID + ["seed", "budget", "draw", "model"]).any()
    assert x[x.model == "joint"].shape[0] == 6880 * 3
    for seed, path in [(s, D / f"checkpoints/joint_{s}.pt") for s in (2026, 2027, 2028)]:
        assert (
            sha256(path.read_bytes()).hexdigest()
            == read("training.csv").query("seed==@seed and variant=='joint'").sha256.iloc[0]
        )
    sc = (
        x.groupby(ID + ["budget", "model"])[
            ["window", "recording", "shift", "other", "swap", "rec_shift", "rec_other", "rec_swap"]
        ].mean()
        * 100
    )
    save(sc.groupby(["dataset", "budget", "model"]).mean().reset_index(), "budgets")
    gate = read("gates.csv.gz")
    save(
        gate[gate.model == "joint"]
        .groupby(["dataset", "budget"])[list(gate.columns)[7:]]
        .mean()
        .reset_index(),
        "gates",
    )
    z = sc.reset_index()
    z = z[(z.budget == 120) | (z.budget == z.dataset.map(FULL))]
    z["scheme"] = np.where(z.budget == 120, "120", "full")
    parent = pd.concat(
        [read("../unified_moe/scores.csv.gz"), read("kul_four.csv.gz").assign(model="joint")]
    )
    par = parent[
        (parent.model == "joint")
        & ((parent.budget == 120) | (parent.budget == parent.dataset.map(FULL)))
    ].copy()
    par["scheme"] = np.where(par.budget == 120, "120", "full")
    p = z.pivot(index=ID + ["scheme"], columns="model", values="window")
    p["four"] = par.groupby(ID + ["scheme"]).window.mean() * 100
    b = read("baselines.csv.gz")
    p = p.join(b[b.scheme != "held"].groupby(ID + ["scheme", "model"]).window.mean().unstack() * 100)
    sub = x[(x.draw == 0) & (x.model == "joint")].copy()
    sub["scheme"] = np.where(sub.budget == 120, "120", "full")
    p["joint_matched_EEGNet"] = (
        sub[(sub.budget == 120) | (sub.budget == sub.dataset.map(FULL))]
        .groupby(ID + ["scheme"])
        .window.mean()
        * 100
    )
    save(p.reset_index(), "listener_pct")
    save(p.groupby(["dataset", "scheme"]).mean().reset_index(), "models_pct")
    branch_effects(p)
    intervals = []
    for (n, h), d in p.groupby(["dataset", "scheme"]):
        for k in d:
            if d[k].notna().all():
                intervals.append([n, h, k, len(d), *ci(d[k])])
    save(
        pd.DataFrame(intervals, columns="dataset scheme model n mean lower upper".split()),
        "intervals_pct",
    )
    stats = []

    def add(n, f, k, v):
        stats.append([n, f, k, len(v), *test(v.to_numpy())])

    for (n, h), d in p.groupby(["dataset", "scheme"]):
        for k in [
            "P",
            "S",
            "T",
            "cov_SVM",
            "only_common",
            "task_only",
            "no_loss",
            "four",
            "no_native",
            "equal",
        ]:
            if not d[k].isna().any():
                add(n, h + "_" + k, "joint minus " + k, d.joint - d[k])
        add(n, h + "_EEGNet", "matched joint minus EEGNet", d.joint_matched_EEGNet - d.EEGNet_style)
    w = read("windows.csv.gz")
    trials = read("kul_trials.csv")
    trials["trial"] = trials.trial_id - 1
    kw = w[w.dataset == "kul"].merge(trials, on=["person", "trial"], validate="many_to_one")
    assert len(kw) == (w.dataset == "kul").sum() and (kw.label == kw.truth).all()
    strata = (
        kw.assign(correct=kw.prediction == kw.truth)
        .groupby(["person", "budget", "condition", "truth"])
        .correct.mean()
    )
    assert len(strata) == 16 * 2 * 2 * 2
    save(
        strata.groupby(["person", "budget", "condition"]).mean().mul(100).reset_index(),
        "kul_condition_pct",
    )
    cf = w.groupby(ID + ["budget", "truth", "prediction"]).size().unstack(fill_value=0)
    cf = cf.div(cf.sum(axis=1), axis=0) * 100
    cm = cf.groupby(["dataset", "budget", "truth"]).mean()
    rows = []
    for (n, m), v in cm.groupby(["dataset", "budget"]):
        a = v.to_numpy()[:, : len(v)]
        np.testing.assert_allclose(
            a.diagonal().mean(),
            p.xs((n, "120" if m == 120 else "full"), level=["dataset", "scheme"]).joint.mean(),
            atol=1e-5,
        )
        rows.extend((n, m, i, j, a[i, j]) for i, j in np.ndindex(a.shape))
    save(pd.DataFrame(rows, columns="dataset budget truth prediction pct".split()), "confusion")
    controls = read("controls.csv.gz")
    ca = (
        controls[controls.model.eq("joint") & controls.method.ne("shift")]
        .groupby(ID + ["method"])
        .window.mean()
        .unstack()
        * 100
    )
    ma = read("matched.csv.gz")
    ca = ca.join(ma[ma.model.eq("joint")].groupby(ID + ["method"]).window.mean().unstack() * 100)
    np.testing.assert_allclose(ca.personal, p.xs("full", level="scheme").joint, atol=1e-5)
    for n, d in ca.groupby("dataset"):
        add(n, "calibration", "personal minus fixed donor", d.personal - d.fixed_donor)
        if n in ["NH", "CI", "kul"]:
            add(n, "exposure", "same budget minus held readout", d.same_budget - d.held_readout)
    save(ca.reset_index(), "calibration_pct")
    pairs = read("duet_pairs.csv")
    dd = pairs[pairs.model == "joint"].groupby(ID + ["donor"]).window.mean().unstack() * 100
    for n, d in dd.groupby("dataset"):
        partner = pairs[pairs.dataset == n].set_index(ID).paired.to_dict()
        clusters = [tuple(sorted((k[1], partner[k]))) for k in d.index]
        effects = pd.Series((d[False] - d[True]).values, index=pd.Index(clusters, tupleize_cols=False))
        add(n, "paired", "personal minus matched donor (pairs)", effects.groupby(level=0).mean())
    am = read("attributes.csv")
    save(
        am.groupby(["dataset", "method"]).mean(numeric_only=True).mul(100).reset_index(),
        "attributes_pct",
    )
    for n, d in am.groupby("dataset"):
        for field in ["mean", "exact"]:
            u = d.pivot(index="person", columns="method", values=field) * 100
            for k in ["majority", "bart", "song_lookup"]:
                add(n, "caption", "reranked " + field + " minus " + k, u.reranked - u[k])
    sen = read("sensors.csv.gz")
    a = sen[sen.model == "joint"].groupby(ID + ["recalibrated", "arm"]).window.mean().unstack() * 100
    np.testing.assert_allclose(a["full"], a.reference, atol=0.01)
    save(a.groupby(["dataset", "recalibrated"]).mean().reset_index(), "regions_pct")
    mirror = sen[sen.arm.str.startswith("mix_")].copy()
    mirror["alpha"] = mirror.arm.str[4:].astype(float)
    save(
        mirror.groupby(["dataset", "model", "recalibrated", "alpha"])
        .window.mean()
        .mul(100)
        .reset_index(),
        "mirror_pct",
    )
    for n in ["NH", "CI"]:
        d = a.loc[n]
        v = d.xs(False, level="recalibrated")
        r = d.xs(True, level="recalibrated")
        add(n, "mirror", "original minus mirrored fixed", v.reference - v["mix_-1.0"])
        add(n, "mirror", "mirrored recalibrated minus fixed", r["mix_-1.0"] - v["mix_-1.0"])
        add(n, "mirror", "mirrored recalibrated minus original", r["mix_-1.0"] - v.reference)
        groups = json.loads((D / f"{n}_regions.json").read_text())
        for region, channels in groups.items():
            control = r.filter(like=f"random_{len(channels)}_")
            assert control.shape[1] == 20
            add(n, "region", "random minus drop " + region, control.mean(axis=1) - r["drop_" + region])
    shifts = controls[controls.method == "shift"].copy()
    shifts["seconds"] = shifts.condition - 5
    save(
        shifts.groupby(["dataset", "model", "seconds"]).window.mean().mul(100).reset_index(),
        "duet_offsets_pct",
    )
    # Duet has 24 test windows per class. Recover integer hit counts before
    # averaging draws so that CSV rounding cannot split exact permutation ties.
    duet = x[x.dataset.isin(["NH", "CI"]) & x.budget.isin([120, 304]) & x.model.isin(["joint", "T"])]
    counts = duet[["window", "other", "shift", "swap"]] * 48
    np.testing.assert_allclose(counts, counts.round(), rtol=0, atol=2e-7)
    exact = counts.round().groupby([duet[k] for k in ID + ["model", "budget"]]).mean() * (100 / 48)
    for h in ["120", "full"]:
        for k in ["joint", "T"]:
            t = z[(z.scheme == h) & (z.model == k)].set_index(ID)
            for alt in ["other", "shift", "swap"]:
                diff = t.window - t[alt]
                values = exact.xs((k, 120 if h == "120" else 304), level=["model", "budget"])
                diff.loc[values.index] = values.window - values[alt]
                for n, g in diff.groupby("dataset"):
                    add(n, "audio_" + h, k + " aligned minus " + alt, g)
                stats.append(
                    [
                        "NH-CI",
                        "interaction_" + h,
                        k + " aligned minus " + alt,
                        16,
                        *test(diff.loc["NH"].values, diff.loc["CI"].values),
                    ]
                )
    stat = pd.DataFrame(stats, columns="group family contrast n delta_pp lower upper p".split())
    stat["holm"] = stat.groupby("family").p.transform(holm)
    save(stat, "contrasts")
    starts = [*range(0, 55, 5), *range(60, 115, 5)]
    save(
        pd.DataFrame(
            [
                (i, s, s + 5, "train" if i < 16 else "development" if i < 19 else "test", i < 19)
                for i, s in enumerate(starts)
            ],
            columns="slot start_s end_s network calibration_pool".split(),
        ),
        "duet_split",
    )
    print(ca.groupby("dataset").mean().round(2))
    print(dd.groupby("dataset").mean().round(2))
    print(stat[stat.family.isin(["interaction_full", "region"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
