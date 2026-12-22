"""PredANN++ chronological training, fixed 87,500-update budget for Chapter 3."""

from fair_prepare import OUT, WORK
from selected_encoder import robust, model, atomic_save
import torch, json, time, sys
from torch import nn
import pandas as pd
import numpy as np

torch.set_num_threads(2)


def train(seed=2026, epochs=3500):
    assert seed in (2026, 2027, 2028) and epochs == 3500
    assert (OUT / "inputs.json").exists()
    meta = pd.read_csv(OUT / "nmed_windows.csv", dtype={"person": str})
    train = meta.query("slot<36").row.to_numpy()
    valid = meta.query("36<=slot<42").row.to_numpy()
    query = meta.query("slot>=42").row.to_numpy()
    assert len(train) == 7200 and len(valid) == len(query) == 1200
    assert not set(train) & set(query)
    path = WORK / f"papp_B_{seed}.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    raw = np.load(WORK / "eeg128_125.npy", mmap_mode="r")
    x = torch.tensor(np.array(raw[train]), device="cuda")
    val = robust(torch.tensor(np.array(raw[valid, :, 137:512]), device="cuda")).view(
        -1, 128, 3, 125
    )
    y = torch.tensor(meta.truth.to_numpy(), device="cuda")
    net = model().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=0.003, fused=True)
    start = 1
    best = float("inf")
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cuda", weights_only=True)
        assert 0 < ck["epoch"] <= epochs
        assert ck["history"][-1]["epoch"] == ck["epoch"]
        assert int(ck["last"]["projector1.1.num_batches_tracked"]) == 25 * ck["epoch"]
        group = ck["optimizer"]["param_groups"][0]
        assert group["lr"] == 0.003 and group["weight_decay"] == 0
        assert {int(s["step"]) for s in ck["optimizer"]["state"].values()} == {25 * ck["epoch"]}
        for _ in range(ck["epoch"]):
            rng.integers(6, size=1200)
            rng.permutation(1200)
        assert rng.bit_generator.state == json.loads(ck["numpy_rng"])
        if ck["epoch"] == epochs:
            print("verified complete", seed, epochs, flush=True)
            return
        net.load_state_dict(ck["last"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"] + 1
        best = ck["best"]
        history = ck["history"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        rng.bit_generator.state = json.loads(ck["numpy_rng"])
    begin = time.time()
    for epoch in range(start, epochs + 1):
        net.train()
        # 1,200 draws/epoch, sampled from the 1,200 disjoint early 30s blocks.
        # One of the six 5s source windows per block, then a random 3s crop.
        tr = train.reshape(20, 10, 36).reshape(-1, 6)
        ids = np.arange(len(tr)) * 6 + rng.integers(6, size=len(tr))
        perm = rng.permutation(len(ids))
        total = 0.0
        for p in np.array_split(perm, 25):
            i = torch.tensor(ids[p], device="cuda")
            offset = torch.randint(226, (len(p), 1, 1), device="cuda") + 25
            crop = x[i].gather(2, (offset + torch.arange(375, device="cuda")).expand(-1, 128, -1))
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                net(robust(crop).view(-1, 128, 3, 125)),
                y[torch.tensor(train[ids[p]], device="cuda")],
            )
            loss.backward()
            opt.step()
            total += loss.item() / 25
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(v) for v in val.split(48)])
                score = nn.functional.cross_entropy(
                    logits, y[torch.tensor(valid, device="cuda")]
                ).item()
            assert np.isfinite([total, score]).all()
            if score < best:
                best = score
                atomic_save(
                    dict(
                        model=net.state_dict(),
                        seed=seed,
                        epoch=epoch,
                        mid=score,
                        protocol="B",
                        inputs=json.loads((OUT / "inputs.json").read_text()),
                    ),
                    WORK / f"papp_B_best_{seed}.pt",
                )
            history.append(dict(epoch=epoch, loss=total, mid=score, elapsed_s=time.time() - begin))
            print(
                seed,
                epoch,
                round(total, 4),
                round(score, 4),
                round(time.time() - begin, 1),
                flush=True,
            )
            atomic_save(
                dict(
                    last=net.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=epoch,
                    best=best,
                    history=history,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    numpy_rng=json.dumps(rng.bit_generator.state),
                ),
                path,
            )
            pd.DataFrame(history).to_csv(WORK / f"papp_B_training_{seed}.csv", index=False)
    print("completed", seed, flush=True)
    (WORK / f"papp_completed_{seed}.json").write_text(
        json.dumps(dict(seed=seed, epochs=epochs, best=best))
    )


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
