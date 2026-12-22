"""Paired, locked test replay using the original support/test manifest."""

from train import *
import pandas as pd
from archive import read, sha
from ridge import sample
from threadpoolctl import threadpool_limits


def changes(a):
    n = a.n
    d = meta(n)
    q = np.flatnonzero(d["query"])
    pos = np.searchsorted(q, a.ids[d["query"][a.ids]].reshape(len(a.ids), -1))

    def convert(v):
        if n in ORDER[:2]:
            return gpu(v[pos].reshape(*pos.shape, a.c, 684))
        delta, total = np.split(v, 2, axis=-1)
        return gpu(np.stack([(total - delta) / 2, (total + delta) / 2], 1)[pos])

    primary = convert(array(n, "T", "shift")[:, :-128])
    alt = (
        np.load(TMP / f"{n}_other.npy")
        if n in ORDER[:2]
        else np.load(CACHE / n / "T_shift-5.npy")[:, :-128]
    )
    base = a.t[
        gpu(np.broadcast_to(np.arange(len(pos))[:, None], pos.shape).copy()),
        gpu(np.flatnonzero(d["query"][a.ids]).reshape(pos.shape) % a.ids.shape[1]),
    ]
    return torch.stack((base, primary, base.roll(1, 2), convert(alt)), 1)


def batches(a):
    d = meta(a.n)
    source = read(OUT / "support.csv.gz")
    source = source[source.dataset == a.n].set_index(["person", "budget", "draw"])
    tests = read(OUT / "tests.csv")
    test = tests[tests.dataset == a.n].set_index("person")
    groups = {k: [] for k in GRIDS[a.n]}
    for i, (person, row) in enumerate(zip(a.people, a.ids)):
        draws, q = sample(a.n, i, d, row)
        np.testing.assert_array_equal(
            np.fromstring(test.loc[person, "query_indices"], sep=" ", dtype=int), row[q]
        )
        for k, j, v in draws:
            np.testing.assert_array_equal(
                np.fromstring(source.loc[(person, k, j), "indices"], sep=" ", dtype=int), row[v]
            )
            assert not np.intersect1d(v, q).size
            groups[k].append((i, j, v, q))
    for k, items in groups.items():
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            i, j, v, q = [np.asarray(z) for z in zip(*batch)]
            meta_cols = [(a.n, p, k, rep) for p, rep in zip(a.people[i], j)]
            yield meta_cols, i, v, q


def accuracy(v, y, tr, c):
    # N x models x condition x test times x classes
    one = np.eye(c)[y]
    correct = v.argmax(-1) == y[:, None, None, :]
    freq = one.sum(1)
    assert np.all(freq > 0)
    weight = (one / freq[:, None, :]).sum(-1) / c
    ba = (correct * weight[:, None, None, :]).sum(-1)
    eq = (tr[:, :, None] == tr[:, None, :]).astype(float)
    eq /= eq.sum(-1, keepdims=True)
    assert (eq.diagonal(axis1=1, axis2=2) == eq[0, 0, 0]).all()
    rec = (np.einsum("njk,nbokc->nbojc", eq, v, optimize=True).argmax(-1) == y[:, None, None, :]).mean(
        -1
    )
    return np.concatenate([ba, rec], axis=2)


def evaluate(data, prepared, model, variant, seed):
    a = data
    rows = []
    m = len(a.people)
    n = a.ids.shape[1]
    latent = [
        torch.cat(z).reshape(m, n, -1)
        for z in zip(
            *[
                model.features(b, s, a.task)
                for b, s in zip(a.band.flatten(0, 1).split(256), a.space.flatten(0, 1).split(256))
            ]
        )
    ]
    ts = model.tracks(a.t)
    tq = model.tracks(a.controls)
    for meta_cols, i, v, q in prepared:
        b = len(i)
        gates = []
        pred = []
        for side in np.unique(a.r):
            route = a.r[i[:, None], v] == side
            support = v[route].reshape(b, -1)
            ii, ss, qq = map(gpu, (i, support, q))
            ids = torch.cat([ss, qq], 1)
            x = [l[ii[:, None], ids] for l in latent]
            kr = [
                centered(
                    a.grams[ii[:, None, None], k, ids[:, :, None], ss[:, None, :]], ss.size(1)
                ).float()
                for k in range(2)
            ]
            y = a.labels[ii[:, None], ss]
            z, p, s, t, g = model(
                a.task,
                x,
                ts[ii[:, None], ss],
                tq[ii],
                kr,
                y,
                personal=variant != "task_only",
                task_gate=variant != "listener_only",
            )
            gates.append(g)
            values = [z]
            if variant == "joint":
                values.extend([p[:, None].expand_as(z), s[:, None].expand_as(z), t])
            pred.append(torch.stack(values, 1))
        vpred = (
            pred[0]
            if len(pred) == 1
            else torch.where(gpu(a.r[i[:, None], q] > 0)[:, None, None, :, None], pred[1], pred[0])
        )
        assert vpred.isfinite().all()
        score = accuracy(vpred.cpu().numpy(), a.y[i[:, None], q], a.trial[i[:, None], q], a.c)
        gt = torch.stack(gates).mean(0).cpu().numpy()
        for j, scores in enumerate(score):
            for name, nums in zip([variant, "newP", "newS", "newT"], scores):
                rows.append((*meta_cols[j], seed, name, *nums, *gt[j]))
    return rows


@torch.no_grad()
def main(check_joint=False):
    torch.set_num_threads(2)
    assert sha(MODEL) == json.loads((OUT / "run.json").read_text())["checkpoint"]
    if check_joint:
        archived = read(HERE / "scores.csv.gz")
        archived = archived[archived.model.isin(["joint", "newP", "newS", "newT"])]
    net = BranchMoE().cuda().eval()
    for n in ORDER:
        a = Data(n, True)
        a.trial = meta(n)["trial"][a.ids]
        a.controls = changes(a)
        prepared = list(batches(a))
        rows = []
        for variant in ["joint"] if check_joint else VARIANTS:
            for seed in SEEDS:
                path = TMP / f"{variant}_{seed}.pt"
                if check_joint:
                    path = HERE / "checkpoints" / path.name
                state = torch.load(path, map_location=D, weights_only=True)
                net.load_state_dict(state["model"])
                rows.extend(evaluate(a, prepared, net, variant, seed))
        cols = "dataset person budget draw seed model window shift swap other recording rec_shift rec_swap rec_other wP wS wT".split()
        df = pd.DataFrame(rows, columns=cols)
        if check_joint:
            ref = archived[archived.dataset == n].reset_index(drop=True)
            pd.testing.assert_frame_equal(df, ref, check_dtype=False, rtol=0.0, atol=2e-7)
        else:
            df.to_csv(TMP / f"{n}_scores.csv", index=False)
        print(n, len(rows), flush=True)
        del a


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main("--check-joint" in sys.argv)
