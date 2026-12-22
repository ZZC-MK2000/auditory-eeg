"""Train on early windows and select by held-out middle CE, without test labels."""

import sys, json, time, hashlib, os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parent / "icml" / "branch_moe"))
from train import Data, gpu, D
from config import ROOT, DATA, CACHE, HERE, MODEL, SEEDS, ORDER, array
from archive import sha
from unified_spatial_moe import UnifiedSpatialMoE, gram, centered, training_loss

STAGE = ROOT / "tmp/unified_moe"
VARIANTS = ["joint", "no_native", "task_only", "no_loss"]
NATIVE = ("native_full", "native_csp")
EPOCHS = 18


def init_check():
    if os.environ.get("AUDITORY_EEG_MUSIN_FULL") == "1":
        raise ValueError("This protocol uses the original 10-listener MUSIN-G split.")
    assert sha(MODEL) == json.loads((HERE / "run.json").read_text())["parent"]
    assert all((CACHE / n / "sha").read_text() == sha(MODEL) for n in ORDER)


class Inputs(Data):
    def __init__(self, n, evaluation=False):
        super().__init__(n, evaluation)
        with np.load(DATA / (n + ".npz")) as d:
            self.mirror = gpu(d["space"][self.ids])
            self.trial = d["trial"][self.ids]
            self.native = {}
            if n in ORDER[:3]:
                folder = DATA.parent / "native_covariance" / n
                info = json.loads((folder / "manifest.json").read_text())
                assert (
                    info["row_hash"]
                    == hashlib.sha256(np.c_[d["trial"], d["slot"]].astype("<i8").tobytes()).hexdigest()
                )
                assert info["bands"] == [[2, 5], [5, 8], [8, 13], [13, 22], [22, 35]]
                for key in NATIVE if n != "dtu" else NATIVE[:1]:
                    x = np.load(folder / (key + ".npy"), mmap_mode="r")
                    assert list(x.shape) == info["shapes"][key]
                    self.native[key] = gpu(x[self.ids])
        self.spec = gpu(array(n, "P")[self.ids][:, :, :-128])
        if self.task == 0:
            np.testing.assert_array_equal(
                self.spec.cpu().numpy(),
                np.load(CACHE / n / "spectral_token.npy", mmap_mode="r")[self.ids],
            )
        # Validate the common covariance orientation and the mirrored component.
        with np.load(DATA.parent / "full_spatial" / (n + ".npz")) as f:
            np.testing.assert_array_equal(self.space.cpu().numpy(), f["full"][self.ids])
        for x in [self.spec, self.space, self.mirror, *self.native.values()]:
            assert torch.isfinite(x).all()

    def priors(self, i, ids, a, native=True):
        m = a.size(1)
        prior, common = [
            centered(self.grams[i[:, None, None], k, ids[:, :, None], a[:, None, :]], m).float()
            for k in range(2)
        ]

        def normalized(x):
            return gram(x[i[:, None], ids], m, True)

        P = {"prior": prior, "spectrum": normalized(self.spec)}
        S = {"common": common, "mirror": normalized(self.mirror)}
        if native:
            S.update({k: normalized(v) for k, v in self.native.items()})
        return P, S

    def episode(self, net, indices, variant, valid=False):
        i, a, q = indices
        ids = torch.cat([a, q], 1)
        m = a.size(1)
        P, S = self.priors(i, ids, a, variant != "no_native")
        p, s = net.features(
            self.band[i[:, None], ids].flatten(0, 1),
            self.space[i[:, None], ids].flatten(0, 1),
            self.task,
        )
        P["tokens"] = gram(p.reshape(*ids.shape, -1), m)
        S["learned"] = gram(s.reshape(*ids.shape, -1), m)
        aligned = self.t[i[:, None], q]
        times = aligned[:, None] if valid else torch.stack([aligned, self.negative[i[:, None], q]], 1)
        ts = net.tracks(self.t[i[:, None], a])
        tq = net.tracks(times)
        y = self.labels[i[:, None], a]
        return net(self.task, P, S, ts, tq, y, personal=variant != "task_only"), self.labels[
            i[:, None], q
        ].argmax(-1)


def fit(data, seed, variant, stage=STAGE):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = UnifiedSpatialMoE().to(D)
    model.initialize(torch.load(MODEL, map_location=D, weights_only=True)["model"])
    slow = list(model.temporal.parameters()) + list(model.proj.parameters()) + [model.position]
    other = [p for p in model.parameters() if not any(p is s for s in slow)]
    opt = torch.optim.AdamW(
        [dict(params=slow, lr=3e-5), dict(params=other, lr=0.001)], weight_decay=0.005, fused=True
    )
    valrng = np.random.default_rng(2601)
    checks = {n: d.indices(True, 120, valrng) for n, d in data.items()}
    history = []
    best = float("inf")
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        costs = []
        for _ in range(2):
            for n in rng.permutation(list(data)):
                d = data[n]
                out, y = d.episode(model, d.indices(False, int(rng.choice([60, 120])), rng), variant)
                loss = training_loss(out, y, variant != "no_loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
                costs.append(loss.detach())
        model.eval()
        with torch.no_grad():
            values = {}
            for n, d in data.items():
                out, y = d.episode(model, checks[n], variant, True)
                values[n] = float(F.cross_entropy(8 * out[0][:, 0].flatten(0, 1), y.flatten()))
        weights = {n: 0.5 if n in ("NH", "CI") else 1.0 for n in values}
        score = sum(weights[n] * v for n, v in values.items()) / sum(weights.values())
        assert np.isfinite(score)
        history.append(dict(epoch=epoch, loss=float(torch.stack(costs).mean()), mid=score, **values))
        if score < best:
            best = score
            torch.save(
                dict(model=model.state_dict(), variant=variant, seed=seed, epoch=epoch, mid=score),
                stage / f"{variant}_{seed}.pt",
            )
        if epoch in (1, 18):
            print(variant, seed, epoch, best, round(time.time() - start, 2), flush=True)
    (stage / f"{variant}_{seed}.json").write_text(json.dumps(history))


if __name__ == "__main__":
    torch.set_num_threads(2)
    init_check()
    STAGE.mkdir(parents=True, exist_ok=True)
    data = {n: Inputs(n) for n in ORDER}
    for variant in sys.argv[1:] or VARIANTS:
        assert variant in VARIANTS
        for seed in SEEDS:
            fit(data, seed, variant)
