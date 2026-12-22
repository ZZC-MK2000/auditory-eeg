"""Check every requested decision against the frozen split and rebuild Chapter 3 on CPU."""

from functools import lru_cache
from report import D, ID, SETS, read, save, test, holm, pd, np
import json, hashlib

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
SECONDS = {"PCRNet": 1, "PredANN": 3, "PredANNpp": 3}
LABELS_2B = [
    "三分支＋RCMA（5 s）",
    "LaBraM＋岭回归（5 s）[8]",
    "PCRNet（1 s）[9]",
    "PredANN（3 s，参考音频）[12]",
    "PredANN++（3 s，3,500 轮）[13]",
    "SongCNN（5 s）[15]",
    "EEGNet（5 s）[7,14]",
    "线性 SVM（5 s）",
]
KEY = ID + ["row", "segment"]
HERE = D / "fair_ab"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_sources():
    info = json.loads((HERE / "checkpoints/manifest.json").read_text())
    train = read("fair_ab/joint_training.csv")
    assert len(train) == 54
    for seed in SEEDS:
        entry = info["checkpoints"][str(seed)]
        assert digest(HERE / f"checkpoints/joint_{seed}.pt") == entry["sha256"]
        h = train[train.seed == seed]
        assert len(h) == 18 and h.loc[h.mid.idxmin(), "epoch"] == entry["epoch"]
    clock = read("fair_ab/nmed_onsets.csv")
    assert len(clock) == 200 and not clock.duplicated(["session", "song"]).any()
    assert (clock.click_sample - clock.onset_sample).eq(1000).all()
    assert tuple((clock.onset_sample - clock.trigger_sample).quantile([0, 0.5, 1])) == (48, 77, 96)
    windows = read("fair_ab/nmed_windows.csv")
    assert len(windows) == 9600 and (windows.start_s == 15 + 5 * windows.slot).all()
    m = windows.assign(song=windows.truth + 21).merge(
        clock, on=["session", "song", "onset_sample"], validate="many_to_one"
    )
    assert len(m) == 9600 and m.row.nunique() == 9600
    ref = read("fair_ab/B_joint.csv.gz").query("budget==120 and draw==0 and seed==2026")
    assert len(ref) == 4440 and not ref.duplicated(ID + ["row"]).any()
    assert ref.groupby("dataset").person.nunique().loc[SETS].tolist() == [20, 10, 18, 16, 8, 8]
    speech = read("fair_ab/speech_alignment.csv").set_index(ID).sort_index()
    grouped = ref[ref.dataset.isin(["dtu", "kul"])].groupby(ID).size()
    pd.testing.assert_series_equal(speech["query"], grouped, check_names=False)
    assert speech.support.eq(120).all() and speech.max_abs_error.eq(0).all()
    assert speech.decisions.eq(5 * speech["query"]).all()
    assert speech.loc["dtu"].rate.eq(64).all() and speech.loc["kul"].rate.eq(128).all()
    pd.testing.assert_frame_equal(
        ref[ref.dataset == "nmedt"].set_index("row")[["person", "truth"]].sort_index(),
        windows[windows.slot >= 42].set_index("row")[["person", "truth"]].sort_index(),
    )
    a = read("../icml/tasks/support.csv.gz").rename(columns={"indices": "support"})
    a = pd.concat([a, read("kul_draws.csv.gz").assign(dataset="kul")]).query(
        "budget==120 and draw==0"
    )
    assert len(a) == 80 and not a.duplicated(ID).any()
    for r in a.itertuples():
        s = np.fromstring(r.support, dtype=int, sep=" ")
        q = ref[(ref.dataset == r.dataset) & (ref.person == r.person)].row.to_numpy()
        assert len(s) == len(set(s)) == 120 and len(q) and not set(s) & set(q)
        if r.dataset == "nmedt":
            assert windows.iloc[s].person.eq(r.person).all() and windows.iloc[s].slot.max() < 42
    return ref, info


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
    return [
        model,
        n,
        SECONDS.get(model, 5),
        df.person.nunique(),
        len(expected),
        len(index) // segments,
        len(index),
        len(df),
    ]


@lru_cache(maxsize=1)
def build():
    ref, info = check_sources()
    joint = read("fair_ab/B_joint.csv.gz").assign(segment=0)
    assert set(joint.dataset) == set(SETS) and joint.draw.eq(0).all() and joint.budget.eq(120).all()
    assert joint.selected_epoch.eq(
        joint.seed.map({s: info["checkpoints"][str(s)]["epoch"] for s in SEEDS})
    ).all()
    frames = []
    rows = []
    for model, groups in SCOPE.items():
        for n in groups:
            df = (
                joint[joint.dataset == n]
                if model == "joint"
                else read(f"fair_ab/selected_{model}_{n}.csv.gz")
            )
            rows.append(check_part(df, model, n, ref))
            frames.append(df)
    audit = pd.DataFrame(
        rows,
        columns="model dataset decision_s listeners seeds parent_windows decisions_per_seed predictions".split(),
    )
    assert len(audit) == 30 and audit.decisions_per_seed.sum() == (
        4440 * 4 + 2232 * 5 + 1200 * 2 + 1440
    )
    data = pd.concat(frames, ignore_index=True)
    byseed = (
        data.assign(hit=data.truth == data.prediction)
        .groupby(ID + ["model", "seed", "truth"])
        .hit.mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .mul(100)
        .rename("balanced_accuracy_pct")
        .reset_index()
    )
    scores = (
        byseed.groupby(ID + ["model"])
        .balanced_accuracy_pct.mean()
        .unstack()
        .reindex(columns=list(SCOPE))
    )
    main = scores.groupby(level=0).mean().loc[SETS].T
    assert main.notna().sum().sum() == 30
    seeds = (
        byseed[byseed.model == "joint"]
        .groupby(["dataset", "seed"])
        .balanced_accuracy_pct.mean()
        .unstack()
        .loc[SETS]
    )
    seeds["mean"] = seeds.mean(axis=1)
    np.testing.assert_allclose(seeds["mean"], main.loc["joint"])
    seeds.columns = ["seed_2026", "seed_2027", "seed_2028", "mean"]
    return seeds, main, scores.reset_index(), audit, byseed


@lru_cache(maxsize=1)
def outputs():
    _, main, listeners, audit, byseed = build()
    effects = []
    for model, groups in SCOPE.items():
        if model == "joint":
            continue
        for n in groups:
            a = listeners[listeners.dataset == n]
            diff = (a.joint - a[model]).to_numpy()
            assert np.isfinite(diff).all()
            effects.append([model, n, len(diff), *test(diff)])
    stats = pd.DataFrame(
        effects, columns="model dataset listeners joint_minus_model_pp lower upper p".split()
    )
    stats["holm_24"] = holm(stats.p)
    return dict(
        selected_listeners_pct=listeners.rename_axis(columns=None),
        selected_counts=audit,
        selected_by_seed_pct=byseed,
        selected_contrasts=stats,
        selected_A_pct=original_split(),
    )


def original_split():
    cols = ["person", "truth", "chunk", "start125"]
    a = read("fair_ab/A_PredANN.csv.gz")
    b = read("audit_original.csv.gz").query("subset=='validation'").reset_index(drop=True)
    history = read("fair_ab/A_PredANN_training.csv")
    assert history.epoch.tolist() == list(range(1, 26)) and np.isfinite(history.train_loss).all()
    assert len(a) == 5600 and a.subset.eq("validation").all()
    assert a.prediction.isin(range(10)).all() and not a.duplicated(cols).any()
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert a.groupby("truth").size().eq(560).all()
    assert a.groupby(cols[:3]).size().eq(14).all()
    b["PredANN_reference"] = a.prediction
    rows = []
    for k in ["PredANN_reference", "papp42", "MuQ", "Surprisal-ctx16", "Entropy-ctx16", "ensemble"]:
        hits = int((b[k] == b.truth).sum())
        rows.append([k, 3, len(b), hits, 100 * hits / len(b)])
    return pd.DataFrame(rows, columns="model decision_s windows correct accuracy_pct".split())


if __name__ == "__main__":
    for name, table in outputs().items():
        save(table, name)
    print(build()[1].round(3).to_string())
