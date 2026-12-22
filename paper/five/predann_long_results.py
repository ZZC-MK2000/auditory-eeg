"""Re-evaluate fixed epoch 3500 on the frozen chronological split, without test selection."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from pooled_readout import readout
from pooled_report import check_split
from report import D, read
from selected_encoder import model, robust
from selected_report import SEEDS

WORK = D.parents[1] / "tmp/fair_ab"
DEST = D / "pooled"
NAME = "PredANNpp"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    data, _ = check_split()
    data = data.query("dataset=='nmedt'").reset_index(drop=True)
    m = read("fair_ab/nmed_windows.csv")
    assert len(data) == 9600
    for a, b in [("person", "person"), ("row", "row"), ("slot", "slot"), ("truth", "y")]:
        np.testing.assert_array_equal(m[a], data[b])
    assert (m.start_s == 15 + m.slot * 5).all()
    np.testing.assert_array_equal(m.slot, np.tile(np.arange(48), 200))
    assert m.groupby(["person", "truth"]).size().eq(48).all()
    assert m.groupby(m.index // 48)[["person", "truth"]].nunique().eq(1).all().all()
    path = WORK / "eeg128_125.npy"
    inputs = json.loads((D / "fair_ab/inputs.json").read_text())
    assert digest(path) == inputs["input_hashes"][path.name]
    x = np.load(path, mmap_mode="r")
    assert x.shape == (9600, 128, 625)
    return data, x


def checkpoint(seed):
    path = WORK / f"papp_B_{seed}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["epoch"] == 3500 and int(ck["last"]["projector1.1.num_batches_tracked"]) == 87500
    (group,) = ck["optimizer"]["param_groups"]
    assert group["lr"] == 0.003 and group["weight_decay"] == 0
    assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
    assert {int(s["step"]) for s in ck["optimizer"]["state"].values()} == {87500}
    rng = np.random.default_rng(seed)
    for _ in range(3500):
        rng.integers(6, size=1200)
        rng.permutation(1200)
    assert rng.bit_generator.state == json.loads(ck["numpy_rng"])
    hist = pd.DataFrame(ck["history"])
    assert hist.epoch.tolist() == [1, *range(10, 3501, 10)]
    assert np.isfinite(hist[["loss", "mid"]]).all().all()
    assert ck["best"] == hist.mid.min()
    curve = pd.DataFrame(
        dict(
            model=NAME,
            corpus="nmedt",
            seed=seed,
            epoch=hist.epoch,
            train_count=1200,
            train_loss=hist.loss,
            val_loss=hist.mid,
            best_epoch=hist.epoch.where(hist.mid.eq(hist.mid.cummin())).ffill().astype(int),
        )
    )
    return ck["last"], curve, digest(path)


def independent_predictions(t, z, h, detail, pred):
    # Refit the personal readout in the primal with sklearn. The production path
    # uses a dual kernel solve and centered targets.
    for _, part in t.groupby("person"):
        s = part.index[part.support].to_numpy()
        q = part.index[part.role == "test"].to_numpy()
        assert len(s) == 120 and len(q) == 60 and not np.intersect1d(s, q).size
        a = h[s].astype(float)
        var = a.var(0)
        scale = np.sqrt(var + 0.1 * var.mean() + 1e-8)
        x = (h[np.r_[s, q]].astype(float) - a.mean(0)) / scale
        x /= np.sqrt(np.mean((x[:120] ** 2).sum(1)))
        y = np.eye(10)[t.y.to_numpy()[s]]
        reg = Ridge(alpha=0.1, fit_intercept=True, solver="cholesky").fit(x[:120], y)
        w = detail["personal_weight"]
        scores = (1 - w) * z[q] / detail["shared_temperature"] + w * reg.predict(x[120:]) / detail[
            "personal_temperature"
        ]
        actual = pred.set_index("row").loc[q]
        np.testing.assert_array_equal(actual.fixed, z[q].argmax(1))
        np.testing.assert_array_equal(actual.prediction, scores.argmax(1))
        np.testing.assert_array_equal(actual.truth, t.y.iloc[q])


@torch.inference_mode()
def score(seed, data, x):
    state, curve, sha = checkpoint(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = model()
    net.load_state_dict(state, strict=True)
    net.cuda().eval()
    chunks = []
    for i in range(0, len(x), 48):
        v = torch.tensor(x[i : i + 48], device="cuda")
        eeg = robust(v[:, :, 137:512]).reshape(-1, 128, 3, 125)
        chunks.append(net.norm(net.emenc(eeg)))
    features = torch.cat(chunks)
    logits = torch.cat([net.projector1(v) for v in chunks])
    assert logits.isfinite().all() and features.isfinite().all()
    z, h = logits.cpu().numpy(), features.cpu().numpy()
    val = data.role.eq("valid").to_numpy()
    loss = torch.nn.functional.cross_entropy(
        torch.from_numpy(z[val]), torch.tensor(data.y.to_numpy()[val], dtype=torch.long)
    )
    assert abs(loss.item() - curve.val_loss.iloc[-1]) < 1e-4
    pred, detail = readout("nmedt", NAME, seed, data, z, h, 3500)
    independent_predictions(data, z, h, detail, pred)
    correct = pred.truth.eq(pred.fixed).sum()
    calibrated = pred.truth.eq(pred.prediction).sum()
    result = dict(
        seed=seed,
        epoch=3500,
        updates=87500,
        draws_per_epoch=1200,
        batch_size=48,
        optimizer="Adam",
        lr=0.003,
        valid_loss=loss.item(),
        valid_pct=np.mean(z[val].argmax(1) == data.y.to_numpy()[val]) * 100,
        test_count=len(pred),
        direct_correct=correct,
        calibrated_correct=calibrated,
        direct_pct=100 * correct / len(pred),
        calibrated_pct=100 * calibrated / len(pred),
        sha256=sha,
    )
    print(result, flush=True)
    return curve, detail, pred, result


def collect():
    data, x = inputs()
    curves, details, preds, stats = zip(*(score(s, data, x) for s in SEEDS))
    pred = pd.concat(preds, ignore_index=True)
    assert len(pred) == 3600 and not pred.duplicated(["seed", "row"]).any()
    assert pred.groupby(["seed", "person", "truth"]).size().eq(6).all()
    assert len({i["sha256"] for i in stats}) == 3
    pred.to_csv(
        DEST / "PredANNpp_nmedt.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    pd.DataFrame(stats).to_csv(DEST / "predann_long.csv", index=False)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(details)


def publish():
    # Preserve every unrelated row exactly when updating just this baseline.
    for name, frame in zip(("training", "selection"), collect()):
        path = DEST / f"{name}.csv"
        lines = path.read_text(encoding="utf8").splitlines()
        assert lines[0] == ",".join(frame.columns)
        first = next(i for i, line in enumerate(lines) if line.startswith(NAME + ","))
        kept = [line for line in lines if not line.startswith(NAME + ",")]
        kept[first:first] = frame.to_csv(index=False, header=False).splitlines()
        path.write_text("\n".join(kept) + "\n", encoding="utf8", newline="\r\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if len(sys.argv) > 1:
            seed = int(sys.argv[1])
            assert seed in SEEDS
            score(seed, *inputs())
        else:
            publish()
