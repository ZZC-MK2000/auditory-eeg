"""Within-dataset training. Full early epochs, validation-only checkpoint selection."""

import sys, hashlib
import numpy as np
import pandas as pd
from pooled_data import CACHE, array, split, groups
from selected_models import SCOPE, SEEDS
from selected_models import setup, eegnet_model, PCR, PCR_SHA
from selected_encoder import robust, atomic_save
from scipy.signal import resample_poly
import types, time, torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

# Batch, initial rate, upper limit, patience, minimum epochs
CONFIG = {
    "EEGNet": (128, 0.001, 240, 14, 25),
    "SongCNN": (256, 0.0003, 120, 14, 25),
    "PredANNpp": (48, 0.0003, 160, 24, 40),
    "PredANN": (24, 0.003, 100, 14, 25),
    "PCRNet": (128, 0.002, 90, 10, 20),
}


def gpu(a):
    return torch.as_tensor(a, device="cuda")


def standardized(x, idx, dims):
    v = x[idx]
    return (x - v.mean(dims, keepdim=True)) / v.std(dims, correction=0, keepdim=True).clamp_min(
        1e-6
    )


def prepare(n, name, t):
    raw = array(n, name)
    assert len(raw) == len(t)
    ctx = setup(name)
    if name == "SongCNN":
        z = resample_poly(raw, 16, 25, axis=-1).astype("f4")
        x = gpu(ctx.spectrograms(z.transpose(1, 0, 2).reshape(19, -1)))
        ids = np.flatnonzero(np.repeat(t.role.to_numpy() == "train", 5))
        return standardized(x, ids, (0, 3)).contiguous(memory_format=torch.channels_last), ctx
    if name == "PCRNet":
        assert hashlib.sha256(PCR.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PCR_SHA
        sys.path.insert(0, str(PCR.parent))
        from pcrnet_official import PCRNet

        rate = raw.shape[-1] // 5
        v = gpu(np.array(raw)).reshape(-1, 64, 5, rate).transpose(1, 2).reshape(-1, 1, 64, rate)
        ids = np.flatnonzero(np.repeat(t.role.to_numpy() == "train", 5))
        return standardized(v, ids, (0, 3)), PCRNet
    if name == "EEGNet":
        v = gpu(np.array(raw))[:, None].float()
        # Estimate channel statistics on each known listener's early data only.
        for _, b in t.groupby("person"):
            i = b.index.to_numpy(copy=True)
            v[i] = standardized(v[i], np.flatnonzero(b.role == "train"), (0, 3))
        return v, ctx
    if name == "PredANN":
        bank, loss, factory = ctx
        ctx = (gpu(bank), loss, factory)
    # Keep the 3 GB native parent windows in host memory; transfer only
    # the current batch. Both 3-second models use the same parent array.
    return torch.from_numpy(np.array(raw)), ctx


def batch_input(x, idx):
    if x.is_cuda:
        return x[idx]
    return x.index_select(0, idx.cpu()).to("cuda", non_blocking=True)


def build(name, ctx, x, c):
    if name == "EEGNet":
        return eegnet_model(c)
    if name == "SongCNN":
        return ctx.SongCNN(19, c).cuda().to(memory_format=torch.channels_last)
    if name == "PCRNet":
        return ctx(types.SimpleNamespace(eeg_channel=64, window_length=x.shape[-1])).cuda()
    if name == "PredANNpp":
        return ctx().cuda()
    return nn.ModuleList([ctx[2](), ctx[2]()]).cuda().to(memory_format=torch.channels_last)


def forward(net, name, x):
    if name == "PredANN":
        h = net[0].sequential(x[:, None]).mean((2, 3))
        return net[0].projector1(h), h
    if name == "PredANNpp":
        h = net.norm(net.emenc(x.reshape(-1, 128, 3, 125)))
        return net.projector1(h), h
    if name == "PCRNet":
        h = net.channelAttention(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        h = net.flatten(net.Spatiotemporal_Convolution(net.Context_Fusion(h)))
        return net.out(h), h
    layers = net.net if name == "SongCNN" else net
    h = layers[:-1](x)
    return layers[-1](h), h


@torch.no_grad()
def encode(net, name, x, ids):
    net.eval()
    out = []
    feat = []
    for i in ids.split(CONFIG[name][0]):
        v = batch_input(x, i)
        if name.startswith("PredANN"):
            v = robust(v[:, :, 137:512])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name in ["PredANN", "PredANNpp"]):
            z, h = forward(net, name, v)
        out.append(z.float())
        feat.append(h.float())
    z, h = torch.cat(out), torch.cat(feat)
    if name == "SongCNN":
        z = z.reshape(-1, 5, z.shape[-1]).sum(1)
        h = h.reshape(-1, 5, h.shape[-1]).mean(1)
    assert z.isfinite().all() and h.isfinite().all()
    return z, h


def update(net, name, x, ctx, idx, y, slot):
    v = batch_input(x, idx)
    if name.startswith("PredANN"):
        off = torch.randint(226, (len(idx), 1, 1), device="cuda")
        v = robust(v.gather(2, (off + 25 + torch.arange(375, device="cuda")).expand(-1, 128, -1)))
    if name == "PredANN":
        bank, lossfn, _ = ctx
        a = bank[y[idx], slot[idx]].gather(
            2, (off * 64 + torch.arange(24000, device="cuda")).expand(-1, 2, -1)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, ze = net[0](v)
            w, zw = net[1](a)
        return (
            F.cross_entropy(e.float(), y[idx])
            + F.cross_entropy(w.float(), y[idx])
            + 0.05 * lossfn(ze.float(), zw.float())
        )
    if name == "PredANNpp":
        v = v.reshape(-1, 128, 3, 125)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "PredANNpp"):
        z = net(v)
    return F.cross_entropy(z.float(), y[idx])


def fit(name, n, t, x, ctx, seed):
    torch.manual_seed(seed)
    batch, lr, limit, patience, minimum = CONFIG[name]
    tag = f"{name}_{n}_{seed}"
    last = CACHE / (tag + ".last.pt")
    dest = CACHE / (tag + ".best.pt")
    result = CACHE / (tag + ".npz")
    if result.exists():
        curve = pd.read_csv(CACHE / (tag + ".csv"))
        if len(curve) >= limit or len(curve) - curve.best_epoch.iloc[-1] >= patience:
            return
        assert last.exists()
    c = int(t.y.max() + 1)
    net = build(name, ctx, x, c)
    reps = 5 if name in ("PCRNet", "SongCNN") else 1
    train = gpu(np.flatnonzero(np.repeat(t.role.to_numpy() == "train", reps)))
    valid = gpu(np.flatnonzero(np.repeat(t.role.to_numpy() == "valid", reps)))
    y = gpu(np.repeat(t.y.to_numpy(), reps)).long()
    slot = gpu(t.slot.to_numpy()).long()
    assert len(train) % batch == 0 or name != "PredANN"
    adamw = name in ("PCRNet", "SongCNN", "PredANNpp")
    opt = (torch.optim.AdamW if adamw else torch.optim.Adam)(
        net.parameters(),
        lr=lr,
        weight_decay={"SongCNN": 0.05, "PCRNet": 0.001, "PredANNpp": 0.01}.get(name, 0.0),
        fused=True,
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.4, patience=patience // 3
    )
    hist = []
    best = float("inf")
    selected = 0
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cuda")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["scheduler"])
        hist, best, selected = ck["history"], ck["best"], ck["selected"]
        torch.cuda.set_rng_state(ck["rng"].cpu())
        del ck
    for epoch in range(len(hist) + 1, limit + 1):
        if epoch > minimum and epoch - 1 - selected >= patience:
            break
        net.train()
        start = time.time()
        loss_sum = torch.zeros((), device="cuda")
        for ids in train[torch.randperm(len(train), device="cuda")].split(batch):
            opt.zero_grad(set_to_none=True)
            loss = update(net, name, x, ctx, ids, y, slot)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(ids)
            if name == "EEGNet":
                with torch.no_grad():
                    net[2].weight.renorm_(2, 0, 1)
                    net[-1].weight.renorm_(2, 0, 0.25)
        logits, _ = encode(net, name, x, valid)
        score = F.cross_entropy(logits, y[valid][::5] if name == "SongCNN" else y[valid]).item()
        sched.step(score)
        value = loss_sum.item() / len(train)
        assert np.isfinite([value, score]).all()
        if score < best:
            best, selected = score, epoch
            atomic_save(dict(net=net.state_dict(), epoch=epoch), dest)
        hist.append(
            dict(
                model=name,
                corpus=n,
                seed=seed,
                epoch=epoch,
                train_count=len(train),
                train_loss=value,
                val_loss=score,
                best_epoch=selected,
            )
        )
        print(tag, epoch, round(score, 5), selected, round(time.time() - start, 2), flush=True)
        if (
            epoch == selected
            or epoch % 3 == 0
            or epoch == limit
            or (epoch >= minimum and epoch - selected >= patience)
        ):
            atomic_save(
                dict(
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    history=hist,
                    best=best,
                    selected=selected,
                    rng=torch.cuda.get_rng_state(),
                ),
                last,
            )
            pd.DataFrame(hist).to_csv(CACHE / (tag + ".csv"), index=False)
    ck = torch.load(dest, weights_only=True, map_location="cuda")
    assert ck["epoch"] == selected
    net.load_state_dict(ck["net"])
    z, h = encode(net, name, x, torch.arange(len(x), device="cuda"))
    tmp = result.with_suffix(".tmp.npz")
    np.savez(tmp, logits=z.cpu().numpy(), features=h.cpu().numpy(), epoch=selected)
    tmp.replace(result)
    print("finished", tag, selected, flush=True)


def run(name, n):
    assert all(g in SCOPE[name] for g in groups(n))
    t = split(n)
    x, ctx = prepare(n, name, t)
    print(name, n, x.shape, flush=True)
    for seed in SEEDS:
        fit(name, n, t, x, ctx, seed)


if __name__ == "__main__":
    run(*sys.argv[1:])
