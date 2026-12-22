"""Matched song and Duet benchmarks. Use reviewed, pinned source files from a local checkout."""

import os, sys, types, ast, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from matched_models import manifest, TMP, ROOT, SEEDS
from report import D, read

SRC = Path(os.getenv("SONG_SOURCE", TMP / "inspect"))
FILES = {
    "PredANN/codes_3s/predann/modules/predann_loss.py": "a4c08bf0ad7f1827a7dfa41cf7b7d085923920b7",
    "PredANNpp/codes_3s/predann/models/modeling_fineEMenc.py": "6a1acb5dc219a32320047b843700189aa0aa44f6",
    "PredANN/codes_3s/predann/models/sample_cnn2d_eeg.py": "b350ea75d697546395265359e811293190a1b94e",
    "PredANN/codes_3s/predann/models/model.py": "3fb3934474ff9ad3adeaaa212c1d678be6d308e7",
    "es606/src/eg606/models/cnn_songid.py": "42872fdde6ca940ed1c0f9fb71bdd396e12a0ab0",
    "es606/src/eg606/eval/songid.py": "ebdf0410301b1185410d645fc5b452cde5b6aaea",
    "es606/src/eg606/eval/newlistener.py": "b32860f9bcc062ae9c4489da4072c8c063471b1f",
    "es606/src/eg606/eval/linear.py": "8a1e40f21b02a0920141b45cab8d1bb4abfd78b4",
    "es606/src/eg606/audio/features.py": "f9f13aca20ea67ecf0364272547e07d9b1264845",
}


def source(suffix):
    (key,) = [s for s in FILES if s.endswith("/" + suffix)]
    data = (SRC / key).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != FILES[key]:
        raise ValueError(key)
    return data.decode()


def module(code, name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    exec(compile(code, name, "exec"), m.__dict__)
    return m


def definitions(file, names, scope):
    # Select only requested functions, without original data loaders or command-line code.
    body = [
        f for f in ast.parse(source(file)).body if isinstance(f, ast.FunctionDef) and f.name in names
    ]
    assert len(body) == len(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), file, "exec"), scope)
    return SimpleNamespace(**scope)


def cases(n):
    ref = read("windows.csv.gz").query("budget==120 and draw==0 and seed==2026")
    with np.load(ROOT / f"tmp/unified/joint_four_v1/{n}.npz") as d:
        raw, labels, people = d["raw"], d["label"], d["person"]
        slot, trial = d["slot"], d["trial"]
    for row in manifest(n).itertuples():
        s, q = [np.fromstring(z, sep=" ", dtype=int) for z in (row.support, row.query)]
        ix = np.r_[s, q]
        assert len(s) == 120 and len(ix) == len(np.unique(ix)) and (people[ix] == row.person).all()
        check = ref[(ref.dataset == n) & (ref.person == row.person)]
        np.testing.assert_array_equal(q, check.row)
        np.testing.assert_array_equal(labels[q], check.truth)

        # Query labels are held by the reporting callback only.
        def record(model, seed, pred):
            assert pred.shape == q.shape
            return pd.DataFrame(
                dict(
                    dataset=n,
                    person=row.person,
                    model=model,
                    seed=seed,
                    row=q,
                    truth=labels[q],
                    prediction=pred,
                )
            )

        yield row.person, raw[ix], labels[s], slot[ix], trial[ix], record


def encoder(mode, seconds=5):
    if mode == "pa":
        a = (
            source("model.py")
            + "\n"
            + source("sample_cnn2d_eeg.py")
            .replace("from .model import Model", "")
            .replace("from simclr.modules.identity import Identity", "Identity=nn.Identity")
        )
        cls = module(a, "pa").SampleCNN2DEEG
        return lambda: cls(10, 3)
    # Change only positional grid size. The audit also tests native 3 s crops.
    assert seconds in (3, 5)
    a = source("modeling_fineEMenc.py")
    for prev, new in [
        ("torch.zeros(128, embed_dim)", "torch.zeros(19, embed_dim)"),
        ("torch.zeros(3,   embed_dim)", f"torch.zeros({seconds},   embed_dim)"),
        ("B, 128, 3, -1", f"B, 19, {seconds}, -1"),
        ("idx = list(range(128))", "idx = list(range(19))"),
        ("B, 384, -1", f"B, {19*seconds}, -1"),
    ]:
        assert prev in a
        a = a.replace(prev, new)
    cls = module(a, "papp").Comp1FineEMEncoder
    return lambda: nn.Sequential(
        cls(),
        nn.LayerNorm(512, eps=1e-6),
        nn.Linear(512, 256, bias=False),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Linear(256, 10, bias=False),
    )


def train(mode):
    factory = encoder(mode)
    for p, x, y, _, _, record in cases("nmedt"):
        a = torch.tensor(resample_poly(x, 5, 4, axis=-1).copy(), device="cuda", dtype=torch.float32)
        z = (a - a[:120].mean((0, 2), keepdim=True)) / a[:120].std((0, 2), keepdim=True).clamp_min(1e-6)
        if mode == "papp":
            z = z.reshape(-1, 19, 5, 125)
        target = torch.as_tensor(y, device="cuda", dtype=torch.long)
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = factory().cuda().train()
            opt = torch.optim.Adam(net.parameters(), lr=0.003, fused=True)

            def forward(x):
                score = net(x)
                return score[0] if mode == "pa" else score

            for _ in range(25):
                for idx in torch.randperm(120, device="cuda").split(48):
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(forward(z[idx]), target[idx])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                net.eval()
                scores = forward(z[120:])
                assert scores.isfinite().all()
                yield record(
                    "PredANN_EEG" if mode == "pa" else "PredANNpp_scratch",
                    seed,
                    scores.argmax(1).cpu().numpy(),
                )
            print(p, mode, seed, flush=True)


def music():
    cnn = module(source("cnn_songid.py"), "songcnn")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    linear = definitions(
        "songid.py",
        ["band_features", "clf"],
        dict(
            np=np,
            FS=64,
            WIN=128,
            BANDS={"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)},
            LogisticRegression=LogisticRegression,
            make_pipeline=make_pipeline,
            StandardScaler=StandardScaler,
        ),
    )
    for p, x, y, _, _, record in cases("musin"):
        z = resample_poly(x, 16, 25, axis=-1).astype("f4")
        feat = np.stack([linear.band_features(t) for t in z])
        logreg = linear.clf().fit(feat[:120].reshape(240, -1), np.repeat(y, 2))
        pred = logreg.predict_log_proba(feat[120:].reshape(-1, 76)).reshape(-1, 2, 12).sum(1)
        yield record("ES606_logreg", 0, pred.argmax(1))
        images = cnn.spectrograms(z.transpose(1, 0, 2).reshape(19, -1))
        assert len(images) == len(z) * 5
        for seed in SEEDS:
            score = (
                cnn.fit(images[:600], np.repeat(y, 5), 12, "cuda", 25, seed)(images[600:])
                .reshape(-1, 5, 12)
                .sum(1)
            )
            assert np.isfinite(score).all()
            yield record("ES606_SongCNN", seed, score.argmax(1))
        print(p, "es606", flush=True)


def archive(mode, rows):
    parts = []
    for block in rows:
        parts.append(block)
        pd.concat(parts).to_csv(TMP / f"{mode}_interim.csv", index=False)
    df = pd.concat(parts)
    df.to_csv(D / f"{mode}_windows.csv.gz", index=False)
    print(df.assign(hit=df.truth == df.prediction).groupby(["dataset", "model"]).hit.mean())


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in {"pa", "papp", "es606"}
    with threadpool_limits(1):
        archive(mode, music() if mode == "es606" else train(mode))
