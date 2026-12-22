"""Recreate non-test RCMA priors and paired physical time shifts for training."""

from config import *
import json, hashlib, torch
from kernels import gram
from extract import music_shift
from p0_features import tracking
from unified_personal_attention import dtu_audio, SPEECH_STARTS
from threadpoolctl import threadpool_limits


def audio(n):
    with np.load(DATA / f"{n}.npz") as z:
        d = {s: z[s] for s in ["raw", "trial", "slot", "timing", "person"]}
    s = d["slot"]
    train = s < early_end(n)
    # Training negatives never need audio from the test segment.
    q = np.flatnonzero(train)
    if n in ["nmedt", "musin"]:
        q = q[s[q] > 0]
        alt = music_shift(n, d, q, Path(sys.argv[1]))
    elif n == "dtu":
        entries = json.loads((ROOT / "results/p16_dtu_tracking/data/metadata.json").read_text())
        _, bank = dtu_audio(entries, np.r_[SPEECH_STARTS, 42])
        ix = {(e["subject"], e["trial"]): i for i, e in enumerate(entries)}
        t = np.array([ix[p, j] for p, j in zip(d["person"], d["trial"])])
        np.testing.assert_allclose(
            tracking(d["raw"][q[:64]], t[q[:64]], s[q[:64]], speech=bank), d["timing"][q[:64]], atol=3e-6
        )
        alt = tracking(d["raw"][q], t[q], s[q], 5, bank)
    else:
        args = d["raw"][q], d["trial"][q], s[q]
        np.testing.assert_allclose(tracking(*args), d["timing"][q], atol=2e-6)
        alt = tracking(*args, shift=5)
    out = np.full_like(d["timing"], np.nan)
    out[q] = alt
    assert np.isfinite(out[q]).all() and np.isnan(out[~train]).all()
    np.save(paths(n)[0], out)
    print(n, "shifted", len(q), flush=True)


def priors(names):
    ds = {n: meta(n) for n in names}
    ids = {n: groups(n, d)[1] for n, d in ds.items()}
    rows = []
    for n in names:
        d = ds[n]
        for i, ix in enumerate(ids[n]):
            a = ix[d["slot"][ix] < early_end(n)]
            u = np.stack([a[d["trial"][a] == t] for t in np.unique(d["trial"][a])])
            rows.append((n, i, i % 4, u))
    saved = {n: [] for n in names}
    for key in ("P", "C"):
        x = {n: torch.tensor(array(n, key), device="cuda", dtype=torch.float64) for n in names}
        pool = torch.stack([x[n][u] for n, i, f, u in rows])
        for fold in range(4):
            z = pool[[j for j, v in enumerate(rows) if v[2] != fold]].flatten(0, 1)
            aims = [v for v in rows if v[2] == fold]
            query = torch.stack([x[n][ids[n][i]] for n, i, _, _ in aims])
            h = gram(z, query, query.shape[1])
            for (n, i, _, _), v in zip(aims, h):
                late = ds[n]["query"][ids[n][i]]
                # Validation uses the middle slice. Drop all late rows/columns.
                v[late, :] = 0
                v[:, late] = 0
                saved[n].append((key, i, v.cpu().numpy()))
    for n in names:
        v = np.stack([a for _, _, a in sorted(saved[n], key=lambda x: (x[1], x[0] == "C"))])
        np.save(paths(n)[1], v.reshape(len(ids[n]), 2, *v.shape[1:]))
        print(n, "early-only metrics", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for n in ORDER:
            audio(n)
        for n in ORDER[:3]:
            priors([n])
        priors(ORDER[3:])
