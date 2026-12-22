"""Support-only classifiers on matched windows. EEGNet-style training from scratch."""

from probes import *
from torch import nn
from sklearn.svm import SVC
from p0_evaluate import operator, apply
from threadpoolctl import threadpool_limits


def conv(c):
    return nn.Sequential(
        nn.Conv2d(1, 8, (1, 51), padding=(0, 25), bias=False),
        nn.BatchNorm2d(8),
        nn.Conv2d(8, 16, (19, 1), groups=8, bias=False),
        nn.BatchNorm2d(16),
        nn.ELU(),
        nn.AvgPool2d((1, 4)),
        nn.Dropout(0.25),
        nn.Conv2d(16, 16, (1, 15), padding=(0, 7), groups=16, bias=False),
        nn.Conv2d(16, 16, 1, bias=False),
        nn.BatchNorm2d(16),
        nn.ELU(),
        nn.AvgPool2d((1, 8)),
        nn.Dropout(0.25),
        nn.Flatten(),
        nn.Linear(16 * 15, c),
    ).cuda()


def deep(x, y, m, c, seed):
    torch.manual_seed(seed)
    net = conv(c)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001, fused=True)
    x = gpu(x).float()[:, None]
    x = (x - x[:m].mean((0, 3), keepdim=True)) / x[:m].std((0, 3), keepdim=True).clamp_min(1e-6)
    target = gpu(y[:m]).long()
    for _ in range(25):
        for ix in torch.randperm(m, device="cuda").split(64):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[ix]), target[ix]).backward()
            opt.step()
    with torch.no_grad():
        return net.eval()(x[m:]).cpu().numpy()


def main(n):
    a = load(n)
    raw = np.load(DATA / f"{n}.npz" if n != "kul" else WORK / "kul.npz")["raw"]
    cv = a.space.cpu().numpy()
    i, j = np.triu_indices(19)
    power = cv.reshape(*a.ids.shape, 5, 190)[..., i == j].reshape(*a.ids.shape, -1)
    rows = []

    def test(w, s, q, scheme, rep):
        m = len(s)
        ix = np.r_[s, q]
        y = a.y[w, ix]
        Y = np.eye(a.c)[y[:m]]

        def save(method, z, seed=0):
            value = metrics(z, y[m:])
            rows.append([n, a.people[w], m, scheme, rep, method, seed, value])

        x = cv[w, ix].astype(float)
        for key, x0 in [("logdiag", power[w, ix]), ("cov_ridge", x)]:
            save(key, apply(operator(x0[:m], x0[m:]), Y))
        means = np.stack([x[:m][y[:m] == k].mean(0) for k in range(a.c)])
        save("log_MDM", 2 * x[m:] @ means.T - (means**2).sum(1))
        x -= x[:m].mean(0)
        x /= np.sqrt((x[:m] ** 2).sum() / m)
        clf = SVC(kernel="precomputed", C=1).fit(x[:m] @ x[:m].T, y[:m])
        save("cov_SVM", np.eye(a.c)[clf.predict(x[m:] @ x[:m].T)])
        if scheme == "full" or (scheme == "120" and rep == 0):
            for seed in SEEDS:
                save("EEGNet_style", deep(raw[a.ids[w, ix]], y, m, a.c, seed), seed)

    for cols, who, s, q in draws(a, {120}):
        for j, (_, _, _, rep) in enumerate(cols):
            test(who[j], s[j], q[j], "120", rep)
    s, q = full(a)
    for w in range(len(s)):
        test(w, s[w], q[w], "full", 0)
    if n in (*DUET, "kul"):
        for fold, (s1, q1) in enumerate(group_splits(a, s, q)):
            for w in range(len(s)):
                test(w, s1[w], q1[w], "held", fold)
    df = pd.DataFrame(rows, columns="dataset person budget scheme draw model seed window".split())
    df.to_csv(WORK / f"{n}_base.csv", index=False)
    print(n, df.groupby(["scheme", "model"]).window.mean(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for n in sys.argv[1:] or FIVE:
            main(n)
    pd.concat([pd.read_csv(WORK / f"{n}_base.csv", dtype={"person": str}) for n in FIVE]).to_csv(
        PUB / "baselines.csv.gz", index=False
    )
