"""Re-evaluate the corrected checkpoints on archived draw 0, including cross-listener support."""
import copy
import hashlib
import os
LOCAL = os.getenv("EEG_RETRAINED") == "1"
import json
import sys
import numpy as np
import pandas as pd
import torch
from fair_final import CorrectedNmed, OUT, WORK, SEEDS, load, gpu, fit_metric, transform
from study import draws
from probes import factors, original
from unified_spatial_moe import UnifiedSpatialMoE, gram
from report import SETS, FULL, read


def whitened(a):
    if a.n != "nmedt":
        return original(a, factors(a))
    # Same corrected inputs and leave-fold-out transforms as CorrectedNmed.
    xs = []
    for k, name in enumerate(["P", "full"]):
        x = gpu(np.load(WORK / f"nmed_{name}.npy")[a.ids]).double()
        pool = x.reshape(20, 10, 48, -1)[:, :, :42]
        z = torch.empty_like(x)
        for f in range(4):
            ix = np.arange(20) % 4 == f
            L = fit_metric(pool[~ix].flatten(0, 1))
            z[ix] = transform(x[ix].flatten(0, 1), L).reshape(x[ix].shape)
        torch.testing.assert_close(z @ z.mT, a.grams[:, k], atol=1e-4, rtol=2e-5)
        xs.append(z)
    return xs


def cross(a, x, j, q, h, s):
    # Source h supplies its own labeled support. Target j supplies only test EEG.
    assert j != h and j % 4 == h % 4
    b = copy.copy(a)

    def pair(v):
        return torch.cat([v[h, s], v[j, q]])[None]

    for key in ["spec", "band", "space", "mirror", "labels", "t"]:
        setattr(b, key, pair(getattr(a, key)))
    b.native = {k: pair(v) for k, v in a.native.items()}
    both = torch.stack([pair(v) @ pair(v).mT for v in x], 1)
    b.grams = both
    b.r = np.r_[a.r[h, s], a.r[j, q]][None]
    return b, 0, np.arange(len(s)), len(s) + np.arange(len(q))


def predict(nets, a, j, s, q):
    ix = gpu(np.array([j]))
    query = gpu(q[None])
    pred = np.full((len(q), len(nets)), -1)
    for route in np.unique(a.r):
        st = gpu(s[a.r[j, s] == route][None])
        ids = torch.cat([st, query], 1)
        m = st.shape[1]
        P, S = a.priors(ix, ids, st)
        use = a.r[j, q] == route
        for k, net in enumerate(nets):
            p, v = net.features(a.band[ix[:, None], ids].flatten(0, 1),
                                a.space[ix[:, None], ids].flatten(0, 1), a.task)
            P["tokens"] = gram(p.view(1, ids.size(1), -1), m)
            S["learned"] = gram(v.view(1, ids.size(1), -1), m)
            z = net(a.task, P, S, net.tracks(a.t[ix[:, None], st]),
                    net.tracks(a.t[ix[:, None], query])[:, None], a.labels[ix[:, None], st])[0]
            assert torch.isfinite(z).all()
            pred[use, k] = z[0, 0].argmax(-1).cpu().numpy()[use]
    assert (pred >= 0).all()
    return pred


def replay(n, nets):
    a = CorrectedNmed(True) if n == "nmedt" else load(n, True)
    split = read("pooled/split.csv.gz")
    ref = read("fair_ab/B_joint.csv.gz")
    plans = {}
    for cols, ii, ss, qq in draws(a):
        for (_, p, m, r), j, s, q in zip(cols, ii, ss, qq):
            if r == 0:
                assert a.people[j] == p and (j, m) not in plans
                plans[j, m] = (s, q)
    budgets = sorted({m for _, m in plans})
    print(n, budgets, flush=True)
    frames = []
    for j, p in enumerate(a.people):
        part = split[(split.dataset == n) & (split.person == p)]
        for m in budgets:
            s, q = plans[j, m]
            assert len(set(s)) == len(s) == m and not set(s).intersection(q)
            np.testing.assert_array_equal(a.ids[j, q], part.row[part.role == "test"])
            assert set(a.ids[j, s]) <= set(part.row[part.role != "test"])
            if m == 120:
                np.testing.assert_array_equal(np.sort(a.ids[j, s]), np.sort(part.row[part.support]))
            pred = predict(nets, a, j, s, q)
            if m == 120:
                for k, seed in enumerate(SEEDS):
                    r = ref[(ref.dataset == n) & (ref.person == p) & (ref.seed == seed)]
                    np.testing.assert_array_equal(pred[:, k], r.prediction)
            frames.append(frame(a, j, j, q, m, pred))
    print(n, "all Table 3 predictions reproduced", flush=True)
    x = whitened(a)
    for j in range(len(a.people)):
        q = plans[j, 120][1]
        for h in range(j % 4, len(a.people), 4):
            if j == h:
                continue
            pred = predict(nets, *cross(a, x, j, q, h, plans[h, 120][0]))
            frames.append(frame(a, j, h, q, 120, pred))
    return pd.concat(frames)


def frame(a, j, h, q, m, pred):
    return pd.DataFrame(dict(dataset=a.n, person=a.people[j], source=a.people[h], windows=m,
                             row=a.ids[j, q], truth=a.y[j, q],
                             **{f"pred_{seed}": pred[:, i] for i, seed in enumerate(SEEDS)}))


def load_nets():
    weights = WORK if LOCAL else OUT / "checkpoints"
    manifest = None if LOCAL else json.loads((weights / "manifest.json").read_text())["checkpoints"]
    nets = []
    for seed in SEEDS:
        path = weights / f"joint_{seed}.pt"
        assert LOCAL or hashlib.sha256(path.read_bytes()).hexdigest() == manifest[str(seed)]["sha256"]
        net = UnifiedSpatialMoE().cuda().eval()
        net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["model"])
        nets.append(net)
    return nets


@torch.no_grad()
def main():
    nets = load_nets()
    for n in sys.argv[1:] or SETS:
        df = replay(n, nets)
        assert df.windows.max() == FULL[n]
        df.to_csv(OUT / f"calibration_{n}.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
        print(n, "complete", len(df), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
