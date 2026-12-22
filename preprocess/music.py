"""Rebuild continuous NMED-T EEG and both native music inputs in the original row order."""
from pathlib import Path
import sys, os, json, shutil, math
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/auditory_encoder"))
from nmed_timing import audio_onsets

FS_IN, FS_OUT = 1000.0, 200.0
BAND = (0.3, 50.0)          # the prior art's band, for comparability
CLIP_UV = 300.0             # median electrode RMS is 13 uV; peaks reach 56 mV
STATS = {}


def load_eeg(path, egi_idx):
    """NMED-T .mat -> [n_sel, T] at 200 Hz, band-limited, chunked, SANITISED.

    The raw recordings are not clean: `_check_cache_stats.py` measured non-finite
    samples in 2 of 40 recordings, per-electrode RMS p95 = inf, and spikes up to
    56 mV (1123x the |x|~0.5 LaBraM is pretrained on).  Feeding /100 of that into a
    fp16 transformer gave NaN within 250 steps of the first pretraining run.
    So: replace non-finite with 0 BEFORE filtering (otherwise inf propagates through
    sosfiltfilt), then clip the filtered output.
    """
    import h5py
    from scipy.signal import butter, sosfiltfilt, resample_poly
    sos = butter(4, list(BAND), "band", fs=FS_IN, output="sos")
    out = []
    n_nf = n_clip = n_tot = 0
    with h5py.File(str(path), "r") as h:
        X = h["X"]
        T, C = X.shape
        step = 200_000
        for a in range(0, T, step):
            b = min(a + step, T)
            blk = np.asarray(X[a:b, :], dtype=np.float64)
            if blk.shape[0] < 1000:
                break
            nf = ~np.isfinite(blk)
            if nf.any():
                n_nf += int(nf.sum())
                blk[nf] = 0.0
            blk = sosfiltfilt(sos, blk, axis=0)
            blk = resample_poly(blk, 1, 5, axis=0)          # 1000 -> 200 Hz
            blk = blk[:, egi_idx]
            n_tot += blk.size
            n_clip += int((np.abs(blk) > CLIP_UV).sum())
            np.clip(blk, -CLIP_UV, CLIP_UV, out=blk)
            out.append(blk.T.astype(np.float16))
    STATS[path.stem] = (n_nf, n_clip, n_tot)
    return np.concatenate(out, axis=1)



def load_musin(path):
    mat = loadmat(path, variable_names=["data","srate","chanlocs"], squeeze_me=True, struct_as_record=False)
    raw, hz = mat["data"], int(mat["srate"])
    assert [str(x.labels) for x in mat["chanlocs"]] == [f"E{i}" for i in range(1,130)]
    assert raw.shape[0] == 129 and not raw[-1].any() and np.isfinite(raw).all()
    sos = butter(4, (.75,45), "bandpass", fs=hz, output="sos")
    y = np.clip(sosfiltfilt(sos, raw[:128].astype("f4"), axis=-1), -200, 200)
    y -= y.mean(0, keepdims=True)
    g = math.gcd(200,hz)
    return resample_poly(y,200//g,hz//g,axis=-1)


def main(n):
    src = ROOT/"protocol"/n
    dst = ROOT/"tmp/music_caption"/n
    dst.mkdir(exist_ok=True, parents=True)
    for k in ("manifest.json","targets.npz","audio.npy","attributes.npz","audio_target.json"):
        shutil.copyfile(src/k,dst/k)
    info = json.loads((src/"manifest.json").read_text(encoding="utf8"))
    rows = np.load(src/"targets.npz")["rows"]
    is_nmed = n=="nmedt"
    eeg = np.lib.format.open_memmap(dst/"pending.npy",mode="w+",dtype="f4",
                                     shape=(len(rows),82 if is_nmed else 128,1000))
    if is_nmed:
        root = Path(os.environ["NMED_SONGS"])
        _, clock = audio_onsets(root)
        timing = {(x["session"].split("_")[0],x["song"]):(x["session"],x["trigger_sample"]) for x in clock}
        cache = ROOT/"tmp/nmedt200"
        cache.mkdir(exist_ok=True)
        idx = [int(x[1:])-1 for x in info["electrode_order"]]
        for file in sorted(root.glob("*_raw.mat")):
            dest = cache/(file.stem.removesuffix("_raw")+".npy")
            if not dest.exists():
                arr = load_eeg(file,idx)
                np.save(dest.with_suffix(".pending.npy"),arr)
                dest.with_suffix(".pending.npy").replace(dest)
                print("200 Hz",file.name,flush=True)
    else:
        timing = json.loads((src/"onsets.json").read_text())
        root = Path(os.environ["MUSIN_ROOT"])
    last = None
    for i,(p,c) in enumerate(rows):
        person,clip = info["subjects"][p],info["clips"][c]
        song = clip["song"]
        if is_nmed:
            # Trigger-aligned features reproduce the frozen initialization and archived controls.
            # fair_prepare.py independently rebuilds all final inputs using D128 minus one second.
            key, trigger = timing[person,song]
            if key != last:
                raw = np.load(cache/(key+".npy"),mmap_mode="r")
            start = round(trigger/1000*200)
        else:
            key = f"{person}/{song}"
            if key != last:
                path = root/person/f"ses-{song:02}"/"eeg"/timing[key]["file"]
                raw = load_musin(path)
            start = round(timing[key]["onset"]*200)
        last = key
        j = start+clip["start_s"]*200
        u = np.asarray(raw[:,j:j+1000],dtype="f4")
        eeg[i] = u-u.mean(0,keepdims=True) if is_nmed else u
    assert np.isfinite(eeg).all()
    del eeg
    (dst/"pending.npy").replace(dst/"eeg.npy")
    print(n,len(rows),"native windows",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
