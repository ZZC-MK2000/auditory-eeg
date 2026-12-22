"""Table 1B transfer evaluation of both frozen four-corpus backbones on KUL."""

import json
import hashlib
import pandas as pd
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import WORK, PUB, MODEL, gpu
from p0_regions import build_model, represent, classify, time_split, CTRL


@torch.no_grad()
def run():
    meta = json.loads((PUB.parent / "p0/regions/run.json").read_text())
    split = pd.read_csv(PUB / "pooled/split.csv.gz").query("dataset=='kul'").reset_index(drop=True)
    with np.load(WORK / "kul.npz") as z:
        d = {k: z[k] for k in ("person", "label", "trial", "slot")}
        for k in d:
            np.testing.assert_array_equal(d[k], split[k])
        raw, side, timing, full = [gpu(z[k]).float() for k in ("raw", "space", "timing", "full")]
    assert len(raw) == 9216
    for role, ids in zip(("train", "valid", "test"), time_split("dtu", d)):
        np.testing.assert_array_equal(ids, np.flatnonzero(split.role == role))
    assert split.groupby("person").size().eq(576).all()
    assert split[split.role == "test"].groupby(["person", "label"]).size().eq(36).all()
    results = []
    for arm, path, key in [
        ("hybrid", MODEL, "checkpoint"),
        ("global", CTRL / "model.pt", "control"),
    ]:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == meta[key]
        model, mean, std = build_model(path)
        features = []
        for i in range(0, len(raw), 128):
            a = slice(i, i + 128)
            b = ((model.encoder.band_features(raw[a]) - mean) / std).clamp(-8, 8)
            args = [b, side[a], timing[a], b.new_zeros(len(b), 2, 512), b.new_ones(len(b)), full[a]]
            features.append(represent(model, "dtu", args))
        x = torch.cat(features)
        assert torch.isfinite(x).all()
        # As in P0, fit a personal PTS ridge on early+middle and test the late part.
        rows = pd.DataFrame(classify("dtu", d, x)).assign(
            arm=arm, checkpoint=sha, support=504, query=72
        )
        assert len(rows) == 16
        print(arm, rows.window.mean() * 100, flush=True)
        results.append(rows)
        del x, features, model
    pd.concat(results).to_csv(PUB / "fair_ab/kul_csp_listeners.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
