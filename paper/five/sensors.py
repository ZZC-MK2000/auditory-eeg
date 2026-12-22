"""Physical interventions at common and native inputs. No intact covariance bypass."""

from probes import *
import p0_regions as reg
from p0_features import blocks
import probe_native_spatial as native
from scipy.io import loadmat
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

ROOTDATA = Path(os.environ.get("EEG_ROOT", "."))
native.REPO = ROOTDATA


def mirrors():
    R = np.eye(19)
    for left, right in reg.MIRROR:
        i, j = map(reg.CHANNELS.index, (left, right))
        R[[i, j]] = R[[j, i]]
    np.testing.assert_equal(R @ R, np.eye(19))
    for lam in np.linspace(-1, 1, 21):
        yield f"mix_{lam:.1f}", gpu(((np.eye(19) + R + lam * (np.eye(19) - R)) / 2).astype("f4"))


def native_input(n, d, ix, r):
    if n == "kul":
        ch = json.loads((PUB / "kul_sources.json").read_text())["channels"]
        chunks = (
            (np.arange(576) + 576 * i, np.load(WORK / f"kul_raw{i+1}.npy"), 128, None) for i in range(16)
        )
    else:
        chunks = native.chunks(n, d)
        if n == "dtu":
            p = d["person"][0]
            raw = loadmat(
                Path(os.environ["DTU_PREPROC"]) / f"{p}_data_preproc.mat",
                squeeze_me=True,
                struct_as_record=False,
            )["data"]
            ch = [str(c).upper() for c in raw.dim.chan.eeg[0] if not str(c).upper().startswith("EXG")]
        else:
            ch = r.order
    if n in ("dtu", "kul"):
        positions = reg.montage("standard_1005")
        xyz = np.array([positions[c] for c in ch])
        closest = np.linalg.norm(xyz[:, None] - r.xyz[None], axis=-1).argmin(1)
        groups = {k: np.flatnonzero(np.isin(closest, g)).tolist() for k, g in r.groups.items()}
    else:
        xyz = r.xyz
        groups = r.groups
    cv = np.empty((len(ix), 5, len(ch), len(ch)), np.float32)
    at = np.full(len(d["person"]), -1)
    at[ix] = np.arange(len(ix))
    hit = np.zeros(len(ix), bool)
    for ids, raw, hz, W in chunks:
        loc = at[ids]
        sel = loc >= 0
        if not sel.any():
            continue
        x = raw[sel].astype(float)
        x -= x.mean(1, keepdims=True)
        for b, (l, h) in enumerate(reg.BROAD):
            u = reg.bandpass(x, hz, (l, min(h, hz / 2 - 0.5)))
            u -= u.mean(-1, keepdims=True)
            cv[loc[sel], b] = u @ u.transpose(0, 2, 1)
        hit[loc[sel]] = True
    assert hit.all()
    return gpu(cv), None if W is None else gpu(W).float(), xyz, groups, ch


def native_blocks(nat, A, pool):
    cov, W = nat[:2]
    c = cov if A is None else A @ cov @ A.T

    def logmat(x):
        values = list(pool.map(native.covariance_features, np.array_split(x.cpu().numpy(), 48)))
        return gpu(np.concatenate(values)).flatten(1)

    result = dict(native_full=logmat(c))
    if W is not None:
        result["native_csp"] = logmat(W @ c @ W.T)
    return result


@torch.no_grad()
def compute(n, base, nets, pool, null=False):
    a = load(n)
    s, q = full(a)
    if null:
        support = {}
        for cols, who, selected, query in draws(a, {120}):
            for j, (_, _, _, rep) in enumerate(cols):
                if rep == 0:
                    np.testing.assert_array_equal(q[who[j]], query[j])
                    support[who[j]] = selected[j]
        s = np.stack([support[i] for i in range(len(q))])
    whole = n in DUET
    idx = a.ids if whole else a.ids[np.arange(len(s))[:, None], q]
    ix = idx.ravel()
    L = factors(a)
    u = original(a, L)
    d = dict(np.load(DATA / f"{n}.npz" if n != "kul" else WORK / "kul.npz"))
    if n == "kul":
        d.update(audio=np.zeros((len(d["raw"]), 2, 512), "f4"), route=np.ones(len(d["raw"])))
    r = reg.Inputs(n, d, ROOTDATA / "raw/dataset")
    for k in ["x", "take", "audio", "route", "original_time", "slow_std"]:
        if hasattr(r, k):
            setattr(r, k, getattr(r, k)[ix])
    nat = None if whole else native_input(n, d, ix, r)
    groups = r.groups if whole else nat[3]
    names = r.order if whole else nat[4]
    if not null:
        (PUB / f"{n}_regions.json").write_text(
            json.dumps({k: [names[i] for i in v] for k, v in groups.items()}, indent=2)
        )

    def arms():
        if null:
            # A zero channel projection also zeroes the time-lag products and
            # native covariance before matrix log. Preserve real support inputs.
            yield "full", None, None
            yield "zero", r.x.new_zeros((len(r.order),) * 2), (
                None if whole else r.x.new_zeros((len(names),) * 2)
            )
            return
        for tag, keep in reg.designs(r.groups):
            if tag == "full":
                yield tag, None, None
                continue
            if tag.startswith("random") and not whole:
                break
            A = reg.reconstruction(r.xyz, keep)
            B = None
            if not whole:
                key, region = tag.split("_")
                kept = [j for j in range(len(names)) if (j in groups[region]) == (key == "only")]
                B = reg.reconstruction(nat[2], kept)
            yield tag, A, B
        if whole:
            for tag, A in mirrors():
                yield tag, A, None

    rows = []

    def merged(x, z, both):
        v = x.clone()
        at = np.arange(len(x))[:, None]
        if whole:
            z = z.reshape(x.shape)
            if both:
                return z
            z = z[at, q]
        v[at, q] = z.reshape(v[at, q].shape).to(v)
        return v

    for tag, A, B in arms():
        sp = r.spatial(A, pool)
        args = [r.features(slice(j, j + 128), A, *base, sp) for j in range(0, len(ix), 128)]
        inputs = [torch.cat(v) for v in zip(*args)]
        p = gpu(blocks(base[0], "dtu" if n == "kul" else n, inputs, ["P"])["P"])
        cov = sp[1] * r.route[:, None]
        feats = dict(band=inputs[0], spec=p[:, :-128], space=sp[1], mirror=sp[0], t=inputs[2])
        vals = [whiten(a, x.reshape(*idx.shape, -1), l) for x, l in zip([p, cov], L)]
        nb = {} if whole else native_blocks(nat, B, pool)
        if tag == "zero":
            assert inputs[2].count_nonzero() == 0
        for both in [False, True] if whole and not null else [False]:
            b = copy.copy(a)
            for k, z in feats.items():
                setattr(b, k, merged(getattr(a, k), z, both))
            b.native = {k: merged(a.native[k], z, both) for k, z in nb.items()}
            b = with_grams(b, [merged(x, z, both) for x, z in zip(u, vals)])
            if tag == "full":
                for name in [*feats, *nb]:
                    left, right = (
                        (getattr(a, name), getattr(b, name))
                        if name in feats
                        else (a.native[name], b.native[name])
                    )
                    print(
                        n, name, float((left - right).norm() / left.norm().clamp_min(0.001)), flush=True
                    )
                # Include both exact production and reconstructed identity as numerical controls.
                for line in run(a, s, q, nets):
                    rows.append((*line, "reference", both))
            for line in run(b, s, q, nets):
                rows.append((*line, tag, both))
        if not tag.startswith("random") or tag.endswith("_19"):
            print(n, tag, flush=True)
    frame = pd.DataFrame(rows, columns=BASE + ["arm", "recalibrated"])
    if null:
        return frame
    frame.to_csv(WORK / f"{n}_sensors.csv", index=False)


if __name__ == "__main__":
    base = reg.build_model(MODEL)
    nets = {s: getnet(s) for s in SEEDS}
    with threadpool_limits(1), ThreadPoolExecutor(8) as pool:
        if sys.argv[1:] == ["--null"]:
            pd.concat([compute(n, base, nets, pool, null=True) for n in FIVE]).to_csv(
                PUB / "zero_eeg.csv.gz", index=False
            )
            sys.exit(0)
        for n in sys.argv[1:] or ["NH", "CI", "kul", "dtu", "musin", "nmedt"]:
            compute(n, base, nets, pool)
            torch.cuda.empty_cache()
    pd.concat([pd.read_csv(WORK / f"{n}_sensors.csv", dtype={"person": str}) for n in FIVE]).to_csv(
        PUB / "sensors.csv.gz", index=False
    )
