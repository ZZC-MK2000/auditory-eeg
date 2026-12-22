"""Independent CPU checks and tables for the within-corpus reference systems."""

from functools import lru_cache
from report import SETS, ID, read, save, np, pd, test, holm
from selected_report import (
    build as personal_only,
    check_sources,
    check_part,
    SCOPE,
    SEEDS,
    LABELS_2B,
)

FIXED_LABELS = LABELS_2B[1:]
LIMITS = {
    "EEGNet": (240, 14, 25),
    "PCRNet": (90, 10, 20),
    "PredANN": (100, 14, 25),
    "SongCNN": (120, 14, 25),
}


def corpus(g):
    return "duet" if g in ("NH", "CI") else g


def check_split():
    t = read("pooled/split.csv.gz")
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
    draws = pd.concat(
        [
            read("../icml/tasks/support.csv.gz").rename(columns={"indices": "support"}),
            read("kul_draws.csv.gz").assign(dataset="kul"),
        ]
    ).query("budget==120 and draw==0")
    for r in draws.itertuples():
        a = t[(t.dataset == r.dataset) & (t.person == r.person) & t.support]
        np.testing.assert_array_equal(
            np.sort(np.fromstring(r.support, sep=" ", dtype=int)), np.sort(a.row)
        )
    ref, _ = check_sources()
    key = ID + ["row"]
    pd.testing.assert_series_equal(
        t[t.role == "test"].set_index(key).label.sort_index().rename("truth"),
        ref.set_index(key).truth.sort_index(),
    )
    t["corpus"] = t.dataset.map(corpus)
    return t, ref


def check_training(t):
    train = read("pooled/training.csv")
    linear = read("pooled/linear_validation.csv")
    selection = read("pooled/selection.csv")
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
    long = read("pooled/predann_long.csv").set_index("seed")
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
    return selection


@lru_cache(maxsize=1)
def build():
    t, ref = check_split()
    check_training(t)
    orig = personal_only()
    parts = []
    counts = []
    for model, gs in SCOPE.items():
        if model == "joint":
            continue
        for n in gs:
            df = read(f"pooled/{model}_{n}.csv.gz")
            if model == "PredANNpp":
                logs = read("pooled/predann_long.csv").set_index("seed")
                assert df.groupby(["seed", "person", "truth"]).size().eq(6).all()
                for s, part in df.groupby("seed"):
                    for col, kind in [("fixed", "direct"), ("prediction", "calibrated")]:
                        correct = part.truth.eq(part[col]).sum()
                        assert correct == logs.loc[s, kind + "_correct"]
                        np.testing.assert_allclose(
                            100 * correct / len(part), logs.loc[s, kind + "_pct"]
                        )
            counts.append(check_part(df, model, n, ref))
            old = read(f"fair_ab/selected_{model}_{n}.csv.gz")
            cols = ID + ["seed", "row", "segment", "truth"]
            pd.testing.assert_index_equal(
                df.set_index(cols).index.sort_values(), old.set_index(cols).index.sort_values()
            )
            assert df.fixed.isin(range(int(df.truth.max()) + 1)).all()
            parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    assert len(counts) == 24 and len(data) == 67200
    perseed = (
        data.assign(shared=data.fixed == data.truth, calibrated=data.prediction == data.truth)
        .groupby(ID + ["model", "seed", "truth"])[["shared", "calibrated"]]
        .mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .mul(100)
    )
    perperson = perseed.groupby(level=[0, 1, 2]).mean()
    old = orig[2].set_index(ID)
    listeners = perperson.join(
        old.drop(columns="joint").rename_axis(columns="model").stack().rename("previous")
    ).join(old.joint)
    assert not listeners.isna().any().any()
    summary = listeners.groupby(["model", "dataset"]).mean()
    fixed = summary.shared.unstack().reindex(index=list(SCOPE)[1:], columns=SETS)
    calibrated = summary.calibrated.unstack().reindex(index=list(SCOPE)[1:], columns=SETS)
    calibrated = pd.concat([orig[1].loc[["joint"]], calibrated])
    assert fixed.notna().sum().sum() == 24 and calibrated.notna().sum().sum() == 30
    return fixed, calibrated, listeners.reset_index(), perseed.reset_index()


@lru_cache(maxsize=1)
def outputs():
    fixed, calibrated, people, seeds = build()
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
    return dict(
        pooled_fixed_pct=fixed.rename_axis("method").reset_index().rename_axis(columns=None),
        pooled_listeners_pct=people,
        pooled_by_seed_pct=seeds,
        pooled_contrasts=stats,
    )


if __name__ == "__main__":
    for name, table in outputs().items():
        save(table, name)
    for v in build()[:2]:
        print(v.round(3).to_string())
