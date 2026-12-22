"""Specified five-corpus comparison, resumable by listener and seed."""

import sys, os, hashlib, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.io import loadmat
from scipy.signal import resample_poly
from matched_models import manifest, SEEDS, ROOT, TMP, PCR, PCR_SHA, load_labram, features, ridge
from report import D, SETS, read
from task_models import source, module, encoder
from threadpoolctl import threadpool_limits

WORK = ROOT / "tmp/fair_ab"
DEST = D / "fair_ab"
CACHE = WORK / "selected"
CACHE.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(2)
SCOPE = {
    "PCRNet": ["dtu", "kul"],
    "LaBraM": SETS,
    "SVM": SETS,
    "SongCNN": ["nmedt", "musin"],
    "EEGNet": SETS,
    "PredANN": ["nmedt"],
    "PredANNpp": ["nmedt"],
}


def native_speech(n, p, trial, slot):
    if n == "kul":
        a = np.load(TMP / f"kul_raw{int(p[1:])}.npy", mmap_mode="r")
        assert a.shape == (576, 64, 640)
        return a[72 * trial + slot]
    base = Path(os.getenv("DTU_PREPROC", "raw/DTU/DATA_preproc"))
    d = loadmat(base / f"{p}_data_preproc.mat", squeeze_me=True, struct_as_record=False)["data"]
    assert list(d.dim.chan.eeg[0][-2:]) == ["EXG1", "EXG2"]
    a = np.stack(d.eeg).astype("f4")[:, 128:2688, :64]
    return a.reshape(60, 8, 320, 64)[trial, slot].transpose(0, 2, 1)


def train_pcr(x, y, seed):
    from pcrnet_official import PCRNet

    torch.manual_seed(seed)
    rate = x.shape[2] // 5
    assert rate in [64, 128] and x.shape[1] == 64
    v = (
        torch.as_tensor(x.copy(), device="cuda")
        .reshape(-1, 64, 5, rate)
        .transpose(1, 2)
        .reshape(-1, 1, 64, rate)
    )
    z = (v - v[:600].mean((0, 3), keepdim=True)) / v[:600].std((0, 3), keepdim=True).clamp_min(1e-6)
    target = torch.tensor(y.repeat(5), device="cuda", dtype=torch.long)
    net = PCRNet(types.SimpleNamespace(eeg_channel=64, window_length=rate)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001, fused=True)
    for _ in range(25):
        for ids in torch.randperm(600, device="cuda").split(128):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(z[ids]), target[ids]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(b) for b in z[600:].split(128)])
        assert out.isfinite().all()
        return out.argmax(1).cpu().numpy()


def cases(n, name):
    path = TMP / "kul.npz" if n == "kul" else ROOT / f"tmp/unified/joint_four_v1/{n}.npz"
    with np.load(path) as d:
        person, labels, trial, slot = [d[k] for k in ("person", "label", "trial", "slot")]
        if name == "PCRNet":
            raw = None
        elif name == "SVM":
            if n == "nmedt":
                raw = np.load(WORK / "nmed_full.npy", mmap_mode="r")
            elif n == "kul":
                raw = d["full"]
            else:
                with np.load(ROOT / f"tmp/unified/full_spatial/{n}.npz") as cf:
                    raw = cf["full"]
        elif n == "nmedt":
            f = "eeg128_125" if name.startswith("PredANN") else "nmed_raw"
            raw = np.load(WORK / (f + ".npy"), mmap_mode="r")
            meta = read("fair_ab/nmed_windows.csv")
            for col, val in [("person", person), ("truth", labels), ("slot", slot)]:
                np.testing.assert_array_equal(meta[col], val)
        else:
            raw = d["raw"]
    for r in manifest(n).itertuples():
        s, q = [np.fromstring(a, sep=" ", dtype=int) for a in [r.support, r.query]]
        ids = np.r_[s, q]
        assert len(s) == 120 and len(ids) == len(set(ids)) and (person[ids] == r.person).all()
        assert np.all((slot[s] < slot[q].min()))
        x = native_speech(n, r.person, trial[ids], slot[ids]) if raw is None else raw[ids]
        assert np.isfinite(x).all()
        yield r.person, x, labels[s], slot[s], q, labels[q]


def run(name):
    if name == "PCRNet":
        assert hashlib.sha256(PCR.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PCR_SHA
        sys.path.insert(0, str(PCR.parent))
    context = setup(name)
    for n in SCOPE[name]:
        parts = []
        for who, x, y, slot, q, truth in cases(n, name):
            for seed in [0] if name in ["LaBraM", "SVM"] else SEEDS:
                path = CACHE / f"{name}_{n}_{who}_{seed}.csv"
                if not path.exists():
                    pred = predict(name, context, x, y, slot, seed)
                    m = 5 if name == "PCRNet" else 1
                    assert pred.shape == (len(q) * m,)
                    frame = pd.DataFrame(
                        dict(
                            dataset=n,
                            person=who,
                            model=name,
                            seed=seed,
                            row=q.repeat(m),
                            segment=np.tile(np.arange(m), len(q)),
                            truth=truth.repeat(m),
                            prediction=pred,
                        )
                    )
                    tmp = path.with_suffix(".part")
                    frame.to_csv(tmp, index=False)
                    tmp.replace(path)
                parts.append(pd.read_csv(path, dtype={"person": str}))
            print(name, n, who, flush=True)
        output = pd.concat(parts)
        target = DEST / f"selected_{name}_{n}.csv.gz"
        tmp = target.with_suffix(".part.gz")
        output.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})
        tmp.replace(target)
        print(name, n, len(output), float((output.truth == output.prediction).mean()), flush=True)


def setup(name):
    if name == "LaBraM":
        return load_labram()
    if name == "SongCNN":
        return module(source("cnn_songid.py"), "selected_song")
    if name == "PredANN":
        from predann_pair import waveform_bank

        loss = module(source("predann_loss.py"), "selected_loss").PredANN_Loss(24, 0.5, 1, 1)
        loss.mask = loss.mask.cuda()
        return waveform_bank(), loss, encoder("pa")
    if name == "PredANNpp":
        from selected_encoder import model

        return model
    return None


def eegnet_model(c):
    # EEGNet-8,2. PyTorch realization of the notebook topology, including max-norm.

    def bn(k):
        return nn.BatchNorm2d(k, eps=0.001, momentum=0.01)

    net = nn.Sequential(
        nn.Conv2d(1, 8, (1, 32), padding="same", bias=False),
        bn(8),
        nn.Conv2d(8, 16, (19, 1), groups=8, bias=False),
        bn(16),
        nn.ELU(),
        nn.AvgPool2d((1, 4)),
        nn.Dropout(0.5),
        nn.Conv2d(16, 16, (1, 16), groups=16, padding="same", bias=False),
        nn.Conv2d(16, 16, 1, bias=False),
        bn(16),
        nn.ELU(),
        nn.AvgPool2d((1, 8)),
        nn.Dropout(0.5),
        nn.Flatten(),
        nn.Linear(16 * 15, c),
    )
    for layer in net:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    net.cuda().to(memory_format=torch.channels_last)
    return net


def eegnet(x, y, seed):
    torch.manual_seed(seed)
    net = eegnet_model(int(y.max() + 1))
    z = torch.tensor(x, dtype=torch.float32, device="cuda")[:, None]
    z = (z - z[:120].mean((0, 3), keepdim=True)) / z[:120].std(
        (0, 3), correction=0, keepdim=True
    ).clamp_min(1e-6)
    target = torch.tensor(y, dtype=torch.long, device="cuda")
    opt = torch.optim.Adam(net.parameters(), lr=0.001, eps=1e-7, fused=True)
    for _ in range(25):
        for idx in torch.randperm(120, device="cuda").split(32):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(z[idx]), target[idx]).backward()
            opt.step()
            with torch.no_grad():
                net[2].weight.renorm_(2, 0, 1)
                net[-1].weight.renorm_(2, 0, 0.25)
    with torch.no_grad():
        scores = net.eval()(z[120:])
        assert scores.isfinite().all()
        return scores.argmax(1).cpu().numpy()


def predann(name, ctx, x, y, slot, seed):
    from selected_encoder import robust

    torch.manual_seed(seed)
    paired = name == "PredANN"
    target = torch.tensor(y, device="cuda", dtype=torch.long)
    z = torch.tensor(x, device="cuda")
    assert z.shape == (180, 128, 625)
    if paired:
        bank, lossfn, factory = ctx
        audio = torch.tensor(bank[y, slot], device="cuda")
        eeg = factory().cuda().to(memory_format=torch.channels_last)
        wav = factory().cuda().to(memory_format=torch.channels_last)
        params = [*eeg.parameters(), *wav.parameters()]
    else:
        eeg = ctx().cuda()
        params = list(eeg.parameters())
    opt = torch.optim.Adam(params, lr=0.003, fused=True)
    for _ in range(25):
        for idx in torch.randperm(120, device="cuda").split(24 if paired else 48):
            opt.zero_grad(set_to_none=True)
            off = torch.randint(226, (len(idx), 1, 1), device="cuda")
            j = off + 25 + torch.arange(375, device="cuda")
            crop = robust(z[idx].gather(2, j.expand(-1, 128, -1)))
            if paired:
                pos = off * 64 + torch.arange(24000, device="cuda")
                a = audio[idx].gather(2, pos.expand(-1, 2, -1))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e, ze = eeg(crop)
                    w, zw = wav(a)
                loss = (
                    nn.functional.cross_entropy(e.float(), target[idx])
                    + nn.functional.cross_entropy(w.float(), target[idx])
                    + 0.05 * lossfn(ze.float(), zw.float())
                )
            else:
                loss = nn.functional.cross_entropy(eeg(crop.reshape(-1, 128, 3, 125)), target[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        eeg.eval()
        # One 3-s EEG decision at 137/125 s. Acoustic start 112/125 s + 200 ms.
        test = robust(z[120:, :, 137:512])
        scores = (
            torch.cat([eeg(v)[0] for v in test.split(12)])
            if paired
            else eeg(test.reshape(-1, 128, 3, 125))
        )
        assert scores.isfinite().all()
        return scores.argmax(1).cpu().numpy()


def predict(name, ctx, x, y, slot, seed):
    if name == "PCRNet":
        return train_pcr(x, y, seed)
    if name == "EEGNet":
        return eegnet(x, y, seed)
    if name.startswith("PredANN"):
        return predann(name, ctx, x, y, slot, seed)
    if name == "SVM":
        from sklearn.svm import SVC

        assert x.shape[1] == 950
        z = x.astype(float)
        z -= z[:120].mean(0)
        z /= np.sqrt((z[:120] ** 2).sum() / 120)
        k = z @ z[:120].T
        return SVC(kernel="precomputed", C=1).fit(k[:120], y).predict(k[120:])
    if name == "LaBraM":
        return ridge(features(ctx, x)["LaBraM_3800"], y, int(y.max() + 1))
    if name == "SongCNN":
        z = resample_poly(x, 16, 25, axis=-1).astype("f4")
        images = ctx.spectrograms(z.transpose(1, 0, 2).reshape(19, -1))
        c = int(y.max() + 1)
        scores = ctx.fit(images[:600], np.repeat(y, 5), c, "cuda", 25, seed)(images[600:])
        assert np.isfinite(scores).all()
        return scores.reshape(-1, 5, c).sum(1).argmax(1)
    raise ValueError(name)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:]:
            assert name in SCOPE
            run(name)
