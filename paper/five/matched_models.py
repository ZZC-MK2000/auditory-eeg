"""Matched first 120-window draw. No query labels enter fitting."""

from pathlib import Path
import os, sys, ast, argparse, hashlib, types
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from report import D, SETS, read

ROOT = D.parents[1]
TMP = ROOT / "tmp/five"
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(TMP))
os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")
torch.set_num_threads(2)
SEEDS = [2026, 2027, 2028]
PCR = Path(
    os.getenv(
        "PCRNET_SOURCE", "external/pcrnet_official.py"
    )
)


def manifest(n):
    if n == "kul":
        a = read("kul_draws.csv.gz")
    else:
        a = read("../icml/tasks/support.csv.gz")
        a = a[a.dataset == n].rename(columns={"indices": "support"})
        b = read("../icml/tasks/tests.csv")
        a = a.merge(
            b[b.dataset == n][["person", "query_indices"]], on="person", validate="many_to_one"
        ).rename(columns={"query_indices": "query"})
    return a[(a.budget == 120) & (a.draw == 0)]


def pcr_input(x, y):
    from mne.decoding import CSP

    # 16 attention heads require a multiple of 16 channels.
    proj = CSP(
        n_components=16,
        reg=0.1,
        rank="full",
        log=None,
        transform_into="csp_space",
        cov_est="concat",
        norm_trace=True,
    )
    v = proj.fit(x[:120].astype(float), y).transform(x.astype(float)).astype("f4")
    z = torch.as_tensor(v, device="cuda")[:, None]
    return (z - z[:120].mean((0, 3), keepdim=True)) / z[:120].std((0, 3), keepdim=True).clamp_min(1e-6)


def pcr_train(z, y, seed, c):
    from pcrnet_official import PCRNet

    torch.manual_seed(seed)
    net = PCRNet(types.SimpleNamespace(eeg_channel=16, window_length=500))
    if c != 2:
        net.out = nn.Linear(5, c)
    net.cuda().train()
    target = torch.tensor(y, device="cuda", dtype=torch.long)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001, fused=True)
    for _ in range(25):
        for idx in torch.randperm(120, device="cuda").split(64):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(z[idx]), target[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        out = net.eval()(z[120:])
        assert out.isfinite().all()
        return out.argmax(1).cpu().numpy()


def load_labram():
    home = Path(os.getenv("LABRAM_HOME", "models/LaBraM-main"))
    weights = home / "checkpoints/labram-base.pth"
    assert (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        == "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"
    )
    assert (
        hashlib.sha256((home / "modeling_finetune.py").read_bytes()).hexdigest()
        == "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88"
    )
    sys.path.insert(0, str(home))
    from modeling_finetune import labram_base_patch200_200

    tree = ast.parse((home / "utils.py").read_text(encoding="utf8"))
    labels = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "standard_1020"
    )
    channels = "FP1 FP2 F7 F3 FZ F4 F8 T7 C3 CZ C4 T8 P7 P3 PZ P4 P8 O1 O2".split()
    ids = [0] + [labels.index(c) + 1 for c in channels]
    with torch.serialization.safe_globals(
        [
            argparse.Namespace,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("f8")),
            type(np.dtype("f4")),
        ]
    ):
        ck = torch.load(weights, weights_only=True, map_location="cpu")["model"]
    net = labram_base_patch200_200(num_classes=0, init_values=0.1, use_mean_pooling=False)
    state = {
        k[8:]: v
        for k, v in ck.items()
        if k.startswith("student.") and not k.startswith(("student.mask_token", "student.lm_head."))
    }
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).cuda(), ids


@torch.no_grad()
def features(model, x):
    from scipy.signal import resample_poly

    net, ids = model
    v = (
        torch.as_tensor(
            resample_poly(x, 2, 1, axis=-1).copy(), device="cuda", dtype=torch.float32
        ).reshape(-1, 19, 5, 200)
        / 100
    )
    h = torch.cat(
        [
            net.forward_features(batch, input_chans=ids, return_patch_tokens=True)
            .reshape(len(batch), 19, 5, 200)
            .mean(2)
            for batch in v.split(64)
        ]
    )
    assert h.isfinite().all()
    return {"LaBraM_200": h.mean(1).cpu().numpy(), "LaBraM_3800": h.flatten(1).cpu().numpy()}


def ridge(x, y, c):
    x = x.astype(float)
    x -= x[:120].mean(0)
    var = x[:120].var(0)
    x /= np.sqrt(var + 0.1 * var.mean() + 1e-8)
    k = x @ x[:120].T
    k /= max(k[:120].trace() / 120, 1e-8)
    Y = np.eye(c)[y]
    z = k[120:] @ np.linalg.solve(k[:120] + 0.1 * np.eye(120), Y - Y.mean(0)) + Y.mean(0)
    return z.argmax(1)


def run(mode):
    if mode == "pcr":
        assert hashlib.sha256(PCR.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PCR_SHA
        sys.path.insert(0, str(PCR.parent))
    else:
        model = load_labram()
    ref = read("windows.csv.gz").query("budget==120 and draw==0 and seed==2026")
    items = []
    for n in SETS:
        with np.load(
            TMP / "kul.npz" if n == "kul" else ROOT / f"tmp/unified/joint_four_v1/{n}.npz"
        ) as d:
            raw, labels, people = d["raw"], d["label"], d["person"]
        c = int(labels.max() + 1)
        for row in manifest(n).itertuples():
            p = row.person
            s, q = [np.fromstring(z, sep=" ", dtype=int) for z in (row.support, row.query)]
            ix = np.r_[s, q]
            assert len(s) == 120 and len(ix) == len(np.unique(ix)) and (people[ix] == p).all()
            check = ref[(ref.person == p) & (ref.dataset == n)]
            np.testing.assert_array_equal(q, check.row)
            np.testing.assert_array_equal(labels[q], check.truth)
            x = raw[ix]
            y = labels[s]
            if mode == "pcr":
                z = pcr_input(x, y)
                scores = {("PCRNet_CSP16", seed): pcr_train(z, y, seed, c) for seed in SEEDS}
            else:
                scores = {(key, 0): ridge(z, y, c) for key, z in features(model, x).items()}
            for (k, seed), pred in scores.items():
                items.append(
                    pd.DataFrame(
                        dict(
                            dataset=n,
                            person=p,
                            model=k,
                            seed=seed,
                            row=q,
                            truth=labels[q],
                            prediction=pred,
                        )
                    )
                )
            print(n, p, mode, flush=True)
        pd.concat(items).to_csv(TMP / f"{mode}_partial.csv", index=False)
    pd.concat(items).to_csv(D / f"{mode}_predictions.csv.gz", index=False)


PCR_SHA = "99e35605fe8303d3331c095c1439acd912848ce51dd22830aabb9b1a2d5e33fd"
if __name__ == "__main__":
    assert sys.argv[1] in ("pcr", "labram")
    with threadpool_limits(1):
        run(sys.argv[1])
