"""Statistical reconstruction from archived decisions. No GPU or network access."""
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).with_name("data.zip")
DIGEST = "e8e946f0b27df0eb6a61a8eb48bec5181b8cc095a22d7650c6eeaa00ac633a67"
if not __debug__:
    raise RuntimeError("Verification requires assertions. Run Python without -O.")
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
    raise ValueError("Unexpected data.zip checksum")
with ZipFile(ARCHIVE) as archive:
    META = json.loads(archive.read("metadata.json"))


def read(name):
    with ZipFile(ARCHIVE) as z, z.open(name + ".csv") as f:
        return pd.read_csv(f, dtype={"person": str, "source": str, "paired": str})


SETS = ["nmedt", "musin", "dtu", "kul", "NH", "CI"]
LABELS = ["NMED-T", "MUSIN-G", "DTU", "KUL", "Duet NH", "Duet CI"]
FULL = dict(zip(SETS, [420, 168, 420, 504, 304, 304]))
ID = ["dataset", "person"]


SEEDS = [2026, 2027, 2028]
SCOPE = {
    "joint": SETS,
    "LaBraM": SETS,
    "PCRNet": ["dtu", "kul"],
    "PredANN": ["nmedt"],
    "PredANNpp": ["nmedt"],
    "SongCNN": ["nmedt", "musin"],
    "EEGNet": SETS,
    "SVM": SETS,
}
KEY = ID + ["row", "segment"]
KEEP = ["ST", "PT", "PS", "P", "S", "T"]
LIMITS = {
    "EEGNet": (240, 14, 25),
    "PCRNet": (90, 10, 20),
    "PredANN": (100, 14, 25),
    "SongCNN": (120, 14, 25),
}


def corpus(g):
    return "duet" if g in ("NH", "CI") else g


def ci(x):
    x = np.asarray(x)
    b = np.random.default_rng(2026).choice(x, (10000, len(x))).mean(1)
    return np.mean(x), *np.percentile(b, [2.5, 97.5])


def test(x, y=None, *, tie_atol=1e-8):
    """Paired sign flips for one sample, or exact group reassignment for two."""
    if y is None:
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


def check_split():
    t = read("split")
    assert not t.duplicated(["dataset", "row"]).any()
    assert t.groupby(ID).support.sum().eq(120).all()
    assert not t.loc[t.support, "role"].eq("test").any()
    assert t.role.value_counts().to_dict() == {"train": 26128, "test": 4440, "valid": 4440}
    bounds = dict(zip(SETS, [(36, 42), (12, 14), (6, 7), (54, 63), (16, 19), (16, 19)]))
    for n, (a, b) in bounds.items():
        d = t[t.dataset == n]
        assert set(d.row) == set(range(len(d)))
        np.testing.assert_array_equal(
            d.role, np.where(d.slot < a, "train", np.where(d.slot < b, "valid", "test"))
        )
        assert d.groupby(["person", "trial", "slot"]).size().eq(1).all()
        assert d.route.isin([-1, 1]).all() and (n in ("NH", "CI") or d.route.eq(1).all())
        np.testing.assert_array_equal(d.y.to_numpy(), d.label.to_numpy() ^ (d.route.to_numpy() < 0))
    ref = t[t.role == "test"][ID + ["row", "label"]].rename(columns={"label": "truth"})
    assert ref.groupby("dataset").person.nunique().loc[SETS].tolist() == [20, 10, 18, 16, 8, 8]
    t["corpus"] = t.dataset.map(corpus)
    assert t[t.role == "train"].groupby("corpus").size().to_dict() == dict(
        nmedt=7200, musin=1440, dtu=6480, kul=6912, duet=4096)
    return t, ref


def check_timing(ref):
    clock = read("nmed_onsets")
    assert len(clock) == 200 and not clock.duplicated(["session", "song"]).any()
    assert (clock.click_sample - clock.onset_sample).eq(1000).all()
    assert tuple((clock.onset_sample - clock.trigger_sample).quantile([0, 0.5, 1])) == (48, 77, 96)
    windows = read("nmed_windows")
    assert len(windows) == 9600 and (windows.start_s == 15 + 5 * windows.slot).all()
    m = windows.assign(song=windows.truth + 21).merge(
        clock, on=["session", "song", "onset_sample"], validate="many_to_one"
    )
    assert len(m) == 9600 and m.row.nunique() == 9600
    speech = read("speech_alignment").set_index(ID).sort_index()
    grouped = ref[ref.dataset.isin(["dtu", "kul"])].groupby(ID).size()
    pd.testing.assert_series_equal(speech["query"], grouped, check_names=False)
    assert speech.support.eq(120).all() and speech.max_abs_error.eq(0).all()
    assert speech.decisions.eq(5 * speech["query"]).all()
    assert speech.loc["dtu"].rate.eq(64).all() and speech.loc["kul"].rate.eq(128).all()
    pd.testing.assert_frame_equal(
        ref[ref.dataset == "nmedt"].set_index("row")[["person", "truth"]].sort_index(),
        windows[windows.slot >= 42].set_index("row")[["person", "truth"]].sort_index(),
    )


def check_training(t):
    train = read("training")
    linear = read("linear_validation")
    selection = read("selection")
    keys = ["model", "corpus", "seed"]
    assert len(selection) == 43 and not selection.duplicated(keys).any()
    assert selection.personal_weight.isin([0, 0.25, 0.5, 0.75, 0.9]).all()
    assert (selection.val_adapted <= selection.val_fixed + 1e-10).all()
    assert np.isfinite(selection.select_dtypes("number")).all().all()
    expect = {
        (m, corpus(g), s)
        for m, gs in SCOPE.items()
        if m != "joint"
        for g in gs
        for s in ([0] if m in ("SVM", "LaBraM") else SEEDS)
    }
    assert set(selection.set_index(keys).index) == expect
    assert len(linear) == 30 and train.groupby(keys).ngroups == 33
    long = read("predann_long").set_index("seed")
    assert long.index.tolist() == SEEDS and long.sha256.nunique() == 3
    assert long.sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert long.optimizer.eq("Adam").all() and long.lr.eq(0.003).all()
    assert long.batch_size.eq(48).all() and long.draws_per_epoch.eq(1200).all()
    assert long.updates.eq(87500).all() and long.test_count.eq(1200).all()
    for r in selection.itertuples():
        count = t[t.corpus == r.corpus].role.value_counts()
        assert (r.train_windows, r.valid_windows, r.test_windows) == tuple(
            count[k] for k in ["train", "valid", "test"]
        )
        is_linear = r.model in ["SVM", "LaBraM"]
        frame = linear if is_linear else train
        d = frame[(frame.model == r.model) & (frame.corpus == r.corpus) & (frame.seed == r.seed)]
        if r.model == "PredANNpp":
            info = long.loc[r.seed]
            assert r.corpus == "nmedt" and r.selected == info.epoch == 3500
            assert d.epoch.tolist() == [1, *range(10, 3501, 10)]
            assert d.train_count.eq(info.draws_per_epoch).all()
            assert np.isfinite(d[["train_loss", "val_loss"]]).all().all()
            assert abs(info.valid_loss - d.val_loss.iloc[-1]) < 1e-4
            assert d.best_epoch.iloc[-1] == d.loc[d.val_loss.idxmin(), "epoch"]
            continue
        factor = 5 if r.model in ["SongCNN", "PCRNet"] else 1
        assert d.train_count.eq(r.train_windows * factor).all() and np.isfinite(d.val_loss).all()
        best = d.loc[d.val_loss.idxmin()]
        if is_linear:
            assert len(d) == 3 and best.parameter == r.selected
        else:
            limit, patience, minimum = LIMITS[r.model]
            assert (
                d.epoch.tolist() == list(range(1, len(d) + 1)) and np.isfinite(d.train_loss).all()
            )
            assert best.epoch == r.selected == d.best_epoch.iloc[-1]
            assert minimum <= len(d) <= limit and (
                len(d) == limit or len(d) - best.epoch >= patience
            )

    train = read("joint_training")
    assert len(train) == 54
    for seed, epoch in zip(SEEDS, [11, 11, 12]):
        h = train[train.seed == seed]
        assert len(h) == 18 and h.loc[h.mid.idxmin(), "epoch"] == epoch
        assert META["checkpoints"][str(seed)]["epoch"] == epoch
        np.testing.assert_allclose(h.mid, (h[SETS[:4]].sum(axis=1) + (h.NH + h.CI)/2) / 5)


def check_part(df, model, n, ref):
    assert df.model.eq(model).all() and df.dataset.eq(n).all()
    expected = [0] if model in ("SVM", "LaBraM") else SEEDS
    assert sorted(df.seed.unique()) == expected
    segments = 5 if model == "PCRNet" else 1
    target = ref[ref.dataset == n][ID + ["row", "truth"]].merge(
        pd.DataFrame({"segment": range(segments)}), how="cross"
    )
    index = target.set_index(KEY).truth.sort_index()
    assert df.prediction.isin(range(int(index.max()) + 1)).all()
    for seed, b in df.groupby("seed"):
        pd.testing.assert_series_equal(index, b.set_index(KEY).truth.sort_index())


def experiment_a():
    b = read("experiment_A")
    keys = ["person", "truth", "chunk"]
    assert len(b) == 5600 and b.groupby(keys).size().eq(14).all()
    assert b.groupby("truth").size().eq(560).all() and not b.duplicated(keys+["start125"]).any()
    assert b.groupby(keys[:2]).chunk.nunique().between(1,7).sum() == 178
    assert (b.PredANN_reference.value_counts().max() == 3151)
    assert b[keys].drop_duplicates().shape[0] == 400
    h = read("A_PredANN_training")
    assert h.epoch.tolist() == list(range(1,26)) and np.isfinite(h.train_loss).all()
    rows = []
    for k in ["PredANN_reference", "papp42", "MuQ", "Surprisal-ctx16", "Entropy-ctx16", "ensemble"]:
        hits = int((b[k] == b.truth).sum())
        rows.append([k, 3, len(b), hits, 100 * hits / len(b)])
    return pd.DataFrame(rows, columns="model decision_s windows correct accuracy_pct".split())


def comparison():
    t, ref = check_split()
    check_timing(ref)
    check_training(t)
    b = read("branches")
    assert b.model.eq("joint").all() and b.budget.eq(120).all() and b.draw.eq(0).all()
    assert b.selected_epoch.eq(b.seed.map({s:META["checkpoints"][str(s)]["epoch"] for s in SEEDS})).all()
    joint = b.assign(segment=0)
    # The historical personal-only baselines supply the training-source comparison.
    personal, data = read("individual"), read("pooled")
    assert len(data) == len(personal) == 67200
    for model, groups in SCOPE.items():
        for n in groups:
            for frame in ([joint] if model == "joint" else [personal, data]):
                g = frame[(frame.model==model) & (frame.dataset==n)]
                check_part(g, model, n, ref)
                if "fixed" in g:
                    assert g.fixed.isin(range(int(g.truth.max())+1)).all()
    short = read("short")
    check_part(short, "PredANNpp", "nmedt", ref)
    np.testing.assert_allclose(short[["fixed","prediction"]].eq(short.truth,axis=0).mean()*100,
                               [29.67,36.53], atol=.005)
    logs = read("predann_long").set_index("seed")
    for seed, g in data[data.model=="PredANNpp"].groupby("seed"):
        for col, kind in [("fixed","direct"),("prediction","calibrated")]:
            hits = g.truth.eq(g[col]).sum()
            assert hits == logs.loc[seed,kind+"_correct"]
            np.testing.assert_allclose(100*hits/len(g), logs.loc[seed,kind+"_pct"])

    def scores(df, cols):
        return (df[cols].eq(df.truth,axis=0)
                .groupby([df[k] for k in ID+["model","seed","truth"]]).mean()
                .groupby(level=[0,1,2,3]).mean().mul(100))

    # Average class recalls within a listener and seed before pooling listeners.
    joint_seed = scores(joint, ["prediction"]).prediction
    tab2a = joint_seed.groupby(level=[0,3]).mean().unstack().loc[SETS]
    tab2a.columns = [f"seed_{s}" for s in SEEDS]
    tab2a["mean"] = tab2a.mean(axis=1)
    joint_person = joint_seed.groupby(level=[0,1]).mean()
    old = scores(personal, ["prediction"]).groupby(level=[0,1,2]).mean().prediction
    listeners = scores(data, ["fixed","prediction"]).groupby(level=[0,1,2]).mean()
    listeners.columns = ["shared","calibrated"]
    listeners = listeners.join(old.rename("previous")).join(joint_person.rename("joint"))
    assert listeners.notna().all().all()
    summary = listeners.groupby(["model","dataset"]).mean()
    index = list(SCOPE)[1:]
    fixed = summary.shared.unstack().reindex(index=index,columns=SETS)
    adapted = summary.calibrated.unstack().reindex(index=index,columns=SETS)
    adapted.loc["joint"] = tab2a["mean"]
    adapted = adapted.loc[list(SCOPE)]
    assert fixed.notna().sum().sum() == 24
    people = listeners.reset_index()
    rows = []
    for (model, n), d in people.groupby(["model", "dataset"]):
        rows.append(
            [
                model,
                n,
                len(d),
                *d[["previous", "shared", "calibrated", "joint"]].mean(),
                *test((d.joint - d.calibrated).to_numpy()),
            ]
        )
    stats = pd.DataFrame(
        rows,
        columns="model dataset listeners previous shared calibrated joint delta_pp lower upper p".split(),
    )
    stats["holm_24"] = holm(stats.p)

    assert (stats.holm_24 < 0.05).sum() == 17
    assert fixed.loc["PCRNet"].notna().sum() == 2
    return {"2A":tab2a.reset_index(),"2B":fixed.rename_axis("method").reset_index(),
            "2C":adapted.rename_axis("method").reset_index(),"contrasts":stats}


def ablations():
    b = read("branches")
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
    # Rows report full minus retained branches, in percentage points.
    return loss.reset_index(), paired, person.PST
