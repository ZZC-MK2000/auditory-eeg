"""Independent original-split validation and disjoint diagnostic experiments for NMED-T."""

from pathlib import Path
import os, hashlib, sys
import numpy as np
import pandas as pd
import h5py
from scipy.signal import resample
from sklearn.model_selection import train_test_split
from task_models import TMP, D, source, module, torch, nn

CACHE = TMP / "nmed128"
PEOPLE = [*range(2, 18), 19, 20, 21, 23]
DURATIONS = [278, 271, 276, 294, 289, 276, 292, 292, 293, 298]


def prepare():
    # PredANN mat_to_pkl.py H_raw, ds=yes. Parse DIN explicitly for v7.3 MAT.
    CACHE.mkdir(exist_ok=True)
    files = sorted(Path(os.environ["NMED_SONGS"]).glob("*_raw.mat"))
    assert len(files) == 40
    for path in files:
        person = int(path.name.split("_")[0])
        with h5py.File(path) as f:
            assert f["X"].shape[1] == 129 and f["fs"][0, 0] == 1000
            events = [
                ("".join(map(chr, f[a][()].ravel())), int(f[b][()].item()))
                for a, b, *_ in f["DIN_1"][()]
            ]
            for i, (name, _) in enumerate(events):
                if name not in {f"DI{j}" for j in range(21, 31)}:
                    continue
                song = int(name[2:])
                dest = CACHE / f"{person}_{song}_1.npy"
                if dest.exists():
                    continue
                click, sample = events[i + 1]
                assert click == "D128", (path, song, click)
                start = sample - 1000
                x = f["X"][start : start + DURATIONS[song - 21] * 1000 - 1, :128].T
                assert x.shape[1] >= 241000
                out = resample(x, x.shape[1] // 8, axis=1).astype("f4")
                assert np.isfinite(out).all()
                np.save(dest, out)
        print(path.name, flush=True)
    assert len(list(CACHE.glob("*.npy"))) == 200


HASHES = {
    "papp42": "e46cc56003a8f00815d690a10fffc30acc3ddb5507b651e1ffc896082a80416b",
    "MuQ": "7eab2d06d24b62044a368525ae6cd168e99559cf405d064e407079bc632952a9",
    "Surprisal-ctx16": "5a647c49765ad19565cf0c6dcf199687acd40fb0c4cff24c4d56c512910f123e",
    "Entropy-ctx16": "d46c9a163bb6c98f8f6669915a4e964cc2afcff901d2237781f097b5183566f2",
}


def checkpoints():
    from collections import OrderedDict

    cls = module(source("modeling_fineEMenc.py"), "papp128").Comp1FineEMEncoder
    for key, sha in HASHES.items():
        path = TMP / (key + ".ckpt")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with torch.serialization.safe_globals(
            [
                (
                    type("UnusedCallback", (), {}),
                    "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
                )
            ]
        ):
            d = torch.load(path, map_location="cpu", weights_only=True)
        h = d["hyper_parameters"]
        assert [
            h[k] for k in ["split_seed", "window_size", "stride", "shifting_time", "start_position"]
        ] == [42, 1000, 200, 200, 0]
        print(key, d["epoch"], d["global_step"], flush=True)
        net = nn.Sequential(
            OrderedDict(
                emenc=cls(),
                norm=nn.LayerNorm(512, eps=1e-6),
                projector1=nn.Sequential(
                    nn.Linear(512, 256, bias=False),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Linear(256, 10, bias=False),
                ),
            )
        )
        # Legacy projection is commented out in the released classifier, never used for logits.
        state = d["state_dict"]
        for k in ["emenc.proj_out.weight", "emenc.proj_out.bias"]:
            state.pop(k, None)
        net.load_state_dict(state, strict=True)
        yield key, net.eval().cuda()


def design():
    files = sorted(f"{p}_{s}_1" for p in PEOPLE for s in range(21, 31))
    rows = [(int(f.split("_")[0]), int(f.split("_")[1]) - 21, b) for f in files for b in range(8)]
    train, valid = train_test_split(
        rows, test_size=0.25, random_state=42, stratify=[t[1] for t in rows]
    )
    assert len(train) == 1200 and len(valid) == 400 and set(train).isdisjoint(valid)
    # 14 overlapping validation crops for each 30 s block.
    meta = [
        ("validation", p, s, b, b * 3750 + 25 + 200 * i + 312)
        for p, s, b in valid
        for i in range(14)
    ]
    # Independently check 3 s crops centered in the *same* late 5 s slots.
    # Separate slots according to the original training allocation.
    for p, s, b in rows:
        if b == 7:
            label = "train_block" if (p, s, b) in train else "heldout_block"
            for sec in range(225, 255, 5):
                meta.append((label if sec < 240 else "later", p, s, sec // 30, sec * 125 + 125))
    df = pd.DataFrame(meta, columns=["subset", "person", "truth", "chunk", "start125"])
    assert len(df) == 6800
    return df


@torch.no_grad()
def evaluate():
    models = dict(checkpoints())
    df = design()
    from functools import lru_cache

    @lru_cache(200)
    def load(p, s):
        return np.load(CACHE / f"{p}_{s+21}_1.npy", mmap_mode="r")

    predictions = []
    for i in range(0, len(df), 48):
        batch = df.iloc[i : i + 48]
        x = np.stack(
            [load(r.person, r.truth)[:, r.start125 : r.start125 + 375] for r in batch.itertuples()]
        )
        lo, m, hi = np.percentile(x, [25, 50, 75], axis=-1, keepdims=True)
        x = ((x - m) / np.where(hi == lo, 1, hi - lo)).clip(-20, 20).astype("f4")
        z = torch.from_numpy(x).cuda().view(len(x), 128, 3, 125)
        scores = {k: net(z).softmax(1) for k, net in models.items()}
        scores["ensemble"] = sum(scores[k] for k in HASHES if k != "papp42") / 3
        assert all(v.isfinite().all() for v in scores.values())
        predictions.append(pd.DataFrame({k: v.argmax(1).cpu().numpy() for k, v in scores.items()}))
    df = pd.concat([df, pd.concat(predictions, ignore_index=True)], axis=1)
    print(df.groupby("subset").size())
    print(df[list(HASHES) + ["ensemble"]].eq(df.truth, axis=0).groupby(df.subset).mean())
    df.to_csv(D / "audit_original.csv.gz", index=False)


if __name__ == "__main__":
    {"prepare": prepare, "evaluate": evaluate, "check": lambda: dict(checkpoints())}[sys.argv[1]]()
