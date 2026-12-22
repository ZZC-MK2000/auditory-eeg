"""Full early / validation / late partitions for the requested five-corpus comparisons."""

import numpy as np
import pandas as pd
from report import D, read
from selected_models import TMP, ROOT, WORK, native_speech, manifest
from matched_models import features, load_labram

CACHE = ROOT / "tmp/pooled_v1"
DEST = D / "pooled"
for path in (CACHE, DEST):
    path.mkdir(exist_ok=True, parents=True)
CUTS = {
    "nmedt": (36, 42),
    "musin": (12, 14),
    "dtu": (6, 7),
    "kul": (54, 63),
    "NH": (16, 19),
    "CI": (16, 19),
}
DATASETS = ["nmedt", "musin", "dtu", "kul", "duet"]


def groups(n):
    return ["NH", "CI"] if n == "duet" else [n]


def source(n):
    return TMP / "kul.npz" if n == "kul" else ROOT / f"tmp/unified/joint_four_v1/{n}.npz"


def split(n):
    pieces = []
    for g in groups(n):
        with np.load(source(g)) as d:
            t = pd.DataFrame({k: d[k] for k in ("person", "trial", "slot", "label")})
            t["route"] = d["route"].astype(int) if g in ["NH", "CI"] else 1
        t["row"] = np.arange(len(t))
        t["dataset"] = g
        lo, hi = CUTS[g]
        t["role"] = np.where(t.slot < lo, "train", np.where(t.slot < hi, "valid", "test"))
        t["support"] = False
        for r in manifest(g).itertuples():
            s, q = [np.fromstring(v, sep=" ", dtype=int) for v in [r.support, r.query]]
            assert len(s) == len(set(s)) == 120 and t.iloc[s].person.eq(r.person).all()
            assert t.iloc[s].slot.lt(hi).all()
            np.testing.assert_array_equal(q, t.index[(t.person == r.person) & (t.role == "test")])
            t.loc[s, "support"] = True
        if g == "nmedt":
            m = read("fair_ab/nmed_windows.csv")
            for a, b in [
                ("row", "row"),
                ("person", "person"),
                ("label", "truth"),
                ("slot", "slot"),
            ]:
                np.testing.assert_array_equal(t[a], m[b])
        pieces.append(t)
    meta = pd.concat(pieces, ignore_index=True)
    # Predict instrument in the canonical ear map, undo the known map for scoring.
    meta["y"] = meta.label.astype(int) ^ (meta.route < 0).astype(int)
    assert meta.groupby("person").support.sum().eq(120).all()
    return meta


def array(n, model):
    parts = []
    for g in groups(n):
        if model.startswith("PredANN"):
            assert g == "nmedt"
            return np.load(WORK / "eeg128_125.npy", mmap_mode="r")
        if model == "PCRNet":
            file = CACHE / f"{g}_native.npy"
            if not file.exists():
                t = split(g)
                x = np.empty((len(t), 64, 320 if g == "dtu" else 640), dtype="f4")
                for who, a in t.groupby("person"):
                    x[a.index] = native_speech(g, who, a.trial.to_numpy(), a.slot.to_numpy())
                np.save(file.with_suffix(".tmp.npy"), x)
                file.with_suffix(".tmp.npy").replace(file)
            return np.load(file, mmap_mode="r")
        if g == "nmedt":
            parts.append(
                np.load(
                    WORK / ("nmed_full.npy" if model == "SVM" else "nmed_raw.npy"), mmap_mode="r"
                )
            )
        elif model == "SVM":
            p = source(g) if g == "kul" else ROOT / f"tmp/unified/full_spatial/{g}.npz"
            with np.load(p) as d:
                parts.append(d["full"])
        else:
            with np.load(source(g)) as d:
                parts.append(d["raw"])
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def prepare():
    rows = pd.concat([split(n) for n in DATASETS], ignore_index=True)
    print(rows.groupby(["dataset", "role"]).size().unstack(), flush=True)
    rows.to_csv(DEST / "split.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    net = load_labram()
    for n in DATASETS:
        p = CACHE / f"{n}_labram.npy"
        if p.exists():
            continue
        raw = array(n, "LaBraM")
        v = []
        for i in range(0, len(raw), 256):
            v.append(features(net, raw[i : i + 256])["LaBraM_3800"])
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(v))
        p.with_suffix(".tmp.npy").replace(p)
        print("frozen LaBraM", n, len(raw), flush=True)


if __name__ == "__main__":
    prepare()
