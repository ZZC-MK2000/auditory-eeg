"""Aligned three-branch scores on the same 120-label calibration draws."""

from fair_final import *
from study import draws
from unified_spatial_moe import UnifiedSpatialMoE, gram
import pandas as pd
import hashlib
import os
LOCAL = os.getenv("EEG_RETRAINED") == "1"

KEEP = ("ST", "PT", "PS", "T", "S", "P")


@torch.no_grad()
def evaluate(ablate=False):
    frames = []
    weights = WORK if LOCAL else OUT / "checkpoints" if ablate else WORK
    if ablate:
        manifest = None if LOCAL else json.loads((weights / "manifest.json").read_text())["checkpoints"]
    split = pd.read_csv(OUT.parent / "pooled/split.csv.gz", dtype={"person": str})
    for n in FIVE:
        a = CorrectedNmed(True) if n == "nmedt" else load(n, True)
        # Batches may contain several draws from the same listener. Select by
        # listener AND draw across all batches rather than using batch position.
        pairs = {}
        for cols, indices, ss, qq in draws(a, {120}):
            for key, index, support, query_ids in zip(cols, indices, ss, qq):
                if key[-1] == 0:
                    assert key == (n, a.people[index], 120, 0) and index not in pairs
                    pairs[index] = (support, query_ids)
        assert len(pairs) == len(a.people)
        s, q = [np.stack(v) for v in zip(*(pairs[j] for j in range(len(a.people))))]
        for j, person in enumerate(a.people):
            part = split[(split.dataset == n) & (split.person == person)]
            np.testing.assert_array_equal(np.sort(a.ids[j, s[j]]), np.sort(part.row[part.support]))
            np.testing.assert_array_equal(a.ids[j, q[j]], part.row[part.role == "test"])
        for seed in SEEDS:
            path = weights / f"joint_{seed}.pt"
            if ablate and not LOCAL:
                assert (
                    hashlib.sha256(path.read_bytes()).hexdigest() == manifest[str(seed)]["sha256"]
                )
            ck = torch.load(path, map_location="cuda", weights_only=True)
            net = UnifiedSpatialMoE().cuda().eval()
            net.load_state_dict(ck["model"])
            # Evaluate a listener at a time to bound native-feature gathers.
            for j, person in enumerate(a.people):
                ix = gpu(np.array([j]))
                query = gpu(q[j : j + 1])
                # Duet's two ear maps require separate classifiers.
                scores = []
                for route in np.unique(a.r):
                    ss = s[j][a.r[j, s[j]] == route][None]
                    st = gpu(ss)
                    ids = torch.cat([st, query], 1)
                    m = st.shape[1]
                    P, S = a.priors(ix, ids, st)
                    p, v = net.features(
                        a.band[ix[:, None], ids].flatten(0, 1),
                        a.space[ix[:, None], ids].flatten(0, 1),
                        a.task,
                    )
                    P["tokens"] = gram(p.view(1, len(ids[0]), -1), m)
                    S["learned"] = gram(v.view(1, len(ids[0]), -1), m)
                    out = net(
                        a.task,
                        P,
                        S,
                        net.tracks(a.t[ix[:, None], st]),
                        net.tracks(a.t[ix[:, None], query])[:, None],
                        a.labels[ix[:, None], st],
                    )
                    variants = [out[0]]
                    if ablate:
                        for name in KEEP:
                            keep = tuple("PST".index(c) for c in name)
                            z, g = net.combine(out[1], keep)
                            assert torch.isfinite(z).all()
                            assert (g[:, [i for i in range(3) if i not in keep]] == 0).all()
                            variants.append(z)
                    scores.append(torch.stack(variants, dim=3)[0, 0].argmax(-1).cpu().numpy())
                logits = (
                    scores[0]
                    if len(scores) == 1
                    else np.where(a.r[j, q[j], None] > 0, scores[1], scores[0])
                )
                rows = a.ids[j, q[j]]
                frames.append(
                    pd.DataFrame(
                        dict(
                            dataset=n,
                            person=person,
                            row=rows,
                            truth=a.y[j, q[j]],
                            prediction=logits[:, 0],
                            seed=seed,
                            model="joint",
                            budget=120,
                            draw=0,
                            selected_epoch=ck["epoch"],
                        )
                    )
                )
                if ablate:
                    frames[-1][list(KEEP)] = logits[:, 1:]
            del net
        del a
        torch.cuda.empty_cache()
    out = pd.concat(frames)
    if ablate:
        out.drop(columns=list(KEEP)).to_csv(OUT / "B_joint.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
        out.to_csv(OUT / "B_branch.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    else:
        out.to_csv(OUT / "B_joint.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    print(out.assign(hit=out.prediction == out.truth).groupby("dataset").hit.mean())


if __name__ == "__main__":
    evaluate("--ablate" in sys.argv)
