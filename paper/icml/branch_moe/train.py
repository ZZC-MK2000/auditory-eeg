"""Train only with early EEG, select on the middle segment; no late scores here."""

from config import *
import torch, json, time
from torch.nn import functional as F
from conditional_branch_moe import BranchMoE, centered, objective

D = "cuda"
VARIANTS = ["joint", "no_shift_loss", "task_only", "listener_only"]


def gpu(a):
    return torch.as_tensor(a, device=D)


class Data:
    def __init__(self, n, evaluation=False):
        self.n = n
        self.task = TASK_ID[n]
        d = meta(n)
        self.people, self.ids = groups(n, d)
        self.y, self.slot, self.r = [d[k][self.ids] for k in ("label", "slot", "route")]
        self.c = int(self.y.max() + 1)
        self.band = gpu(array(n, "P")[self.ids][:, :, :800]).reshape(*self.ids.shape, 5, 160)
        self.space = gpu(array(n, "C")[self.ids]) * gpu(self.r).float()[..., None]
        with np.load(DATA / (n + ".npz")) as z:
            self.t = gpu(z["timing"][self.ids])
        self.labels = F.one_hot(gpu(self.y).long(), self.c).float()
        if not evaluation:
            self.grams = gpu(np.load(paths(n)[1]))
            self.negative = gpu(np.load(paths(n)[0])[self.ids])
        else:
            self.grams = gpu(
                np.stack(
                    [
                        [np.load(WORK / n / f"{k}_{i}_gram.npy") for k in ["P", "C"]]
                        for i in range(len(self.people))
                    ]
                )
            )
        self.per_sign = 2 if n in ["NH", "CI"] else 1
        self.episodes = []
        if evaluation:
            return
        for i in range(len(self.people)):
            for v in np.unique(self.r[i]):
                self.episodes.append((i, v))

    def indices(self, valid, budget, rng):
        end = early_end(self.n)
        size = budget // self.per_sign
        split = dict(nmedt=26, musin=10, dtu=4, NH=11, CI=11)[self.n]
        items = []
        choices = (
            self.episodes
            if valid
            else [self.episodes[i] for i in rng.choice(len(self.episodes), 6, False)]
        )
        for i, v in choices:
            slot = self.slot[i]
            route = self.r[i] == v
            tr = route & (slot < (end if valid else split))
            test = route & (
                (slot >= end) & (slot < test_start(self.n)) if valid else (slot >= split) & (slot < end)
            )
            q = np.flatnonzero(test)
            if not valid:
                q = rng.choice(q, min(24, len(q)), False)
            a = np.concatenate(
                [
                    rng.choice(np.flatnonzero(tr & (self.y[i] == j)), size // self.c, False)
                    for j in range(self.c)
                ]
            )
            assert (
                len(a) == size
                and slot[a].max() < slot[q].min()
                and slot[q].max() < (test_start(self.n) if valid else end)
            )
            items.append((i, a, q))
        return [gpu(np.array(x)) for x in zip(*items)]

    def predict(self, model, indices, variant, valid=False):
        i, a, q = indices
        ids = torch.cat([a, q], 1)
        b, m = a.shape
        band = self.band[i[:, None], ids].flatten(0, 1)
        spatial = self.space[i[:, None], ids].flatten(0, 1)
        latent = [x.reshape(b, ids.shape[1], -1) for x in model.features(band, spatial, self.task)]
        aligned = self.t[i[:, None], q]
        times = aligned[:, None] if valid else torch.stack([aligned, self.negative[i[:, None], q]], 1)
        ts = model.tracks(self.t[i[:, None], a])
        tq = model.tracks(times)
        kernels = [
            centered(self.grams[i[:, None, None], k, ids[:, :, None], a[:, None, :]], m).float()
            for k in range(2)
        ]
        y = self.labels[i[:, None], a]
        out = model(
            self.task,
            latent,
            ts,
            tq,
            kernels,
            y,
            personal=variant != "task_only",
            task_gate=variant != "listener_only",
        )
        return out, self.labels[i[:, None], q].argmax(-1)


def train(data, seed, variant, epochs=18):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = BranchMoE().to(D)
    model.initialize(torch.load(MODEL, map_location=D, weights_only=True)["model"])
    slow = list(model.temporal.parameters()) + list(model.proj.parameters()) + [model.position]
    other = [v for v in model.parameters() if not any(v is u for u in slow)]
    opt = torch.optim.AdamW(
        [dict(params=slow, lr=3e-5), dict(params=other, lr=0.001)], weight_decay=0.005, fused=True
    )
    valrng = np.random.default_rng(2601)
    checks = {n: [a.indices(True, 120, valrng)] for n, a in data.items()}
    best = float("inf")
    rows = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        costs = []
        for _ in range(2):
            for n in rng.permutation(ORDER):
                a = data[n]
                budget = int(rng.choice([60, 120]))
                out, y = a.predict(model, a.indices(False, budget, rng), variant)
                loss = objective(out, y, variant != "no_shift_loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
                costs.append(loss.detach())
        model.eval()
        with torch.no_grad():
            values = {}
            for n, a in data.items():
                pred, y = a.predict(model, checks[n][0], variant, True)
                logits = pred[0][:, 0].flatten(0, 1) * 8
                values[n] = float(F.cross_entropy(logits, y.flatten()))
        score = (
            values["nmedt"] + values["musin"] + values["dtu"] + 0.5 * (values["NH"] + values["CI"])
        ) / 4
        rows.append(dict(epoch=epoch, loss=float(torch.stack(costs).mean()), mid=score, **values))
        if score < best:
            best = score
            torch.save(
                dict(model=model.state_dict(), epoch=epoch, variant=variant, seed=seed, mid=score),
                TMP / f"{variant}_{seed}.pt",
            )
        if epoch in (1, 6, 12, epochs):
            print(
                variant,
                seed,
                epoch,
                round(score, 5),
                round(best, 5),
                round(time.time() - start, 1),
                flush=True,
            )
    (TMP / f"{variant}_{seed}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = {n: Data(n) for n in ORDER}
    for variant in sys.argv[1:] or VARIANTS:
        for seed in SEEDS:
            train(data, seed, variant)
