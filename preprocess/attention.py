"""Build DTU and Duet from publisher files. Use physical audio order, never target-first."""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"ci_transfer"),str(ROOT/"code/auditory_encoder")]
from p16_prepare_dtu import histories
from attention_data import CHANNELS, SUBJECTS, CACHE, INSTRUMENTS, prepare_trials
from instrument_waveform import build, WAVE_CACHE
from instrument_attacks import attacks, prepare as duet_bank
from unified_personal_attention import windows, SPEECH_STARTS, MUSIC_STARTS
from joint_four_data import DATA, extract
from instrument_encoding import LAGS
from evaluate import save_features


def batch(eeg,hz,flux,starts,emb):
    raw = windows(eeg,starts,hz).reshape(-1,19,5*hz)
    v = windows(flux,starts,25).reshape(-1,4,125)
    lag = v[:,:,np.arange(12,113)[:,None]-LAGS].transpose(0,2,3,1).reshape(-1,101,36)
    lag -= lag.mean(1,keepdims=True)
    take = np.arange(len(raw)*2).reshape(-1,2)
    return [extract(raw[i:i+48],hz,take[i:i+48],emb.reshape(-1,512),lag)
            for i in range(0,len(raw),48)]


def meta(person,labels,slots,duet=False):
    t = np.repeat(np.arange(len(labels)),slots)
    return dict(person=np.repeat(person,len(t)),label=np.repeat(labels,slots),trial=t,
                route=1-2*(t//8) if duet else np.ones(len(t),int),
                slot=np.arange(len(t))%slots,pulse=np.zeros(len(t)))


def save(name,parts,records):
    x = {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    x.update({k:np.concatenate([a[k] for a in records]) for k in records[0]})
    DATA.mkdir(exist_ok=True,parents=True)
    np.savez(DATA/(name+".npz"),**x)
    print(name,len(x["raw"]),flush=True)


def speech():
    folder = Path(os.environ["DTU_PREPROC"])
    audio = Path(os.environ["DTU_AUDIO"])
    with np.load(ROOT/"protocol/attention_clap.npz") as z:
        names,emb = z["names"], z["dtu"]
    flux = np.stack([attacks(audio/f,50)[4:] for f in names])
    save_features(DATA.parent/"personal_dtu_audio.npz",names=names,embeddings=emb,flux=flux)
    rows,parts,records = [],[],[]
    for p in sorted(f"S{i}" for i in range(1,19)):
        a = loadmat(folder/f"{p}_data_preproc.mat",squeeze_me=True,struct_as_record=False)["data"]
        pairs = [(r["wavA"],r["wavB"]) for r in histories(a)]
        ix = np.array([[names.tolist().index(f) for f in sorted(pair)] for pair in pairs])
        rows.extend(dict(subject=p,trial=j,attended=x,unattended=y) for j,(x,y) in enumerate(pairs))
        channels = [str(c).upper() for c in a.dim.chan.eeg[0]]
        eeg = np.stack(a.eeg).transpose(0,2,1).astype("f4")[:,[channels.index(k) for k in CHANNELS]]
        parts.extend(batch(eeg,64,flux[ix],SPEECH_STARTS,emb[ix][:,:,:8].transpose(0,2,1,3)))
        records.append(meta(p,[int(x>y) for x,y in pairs],8))
    dest = ROOT/"results/p16_dtu_tracking/data"
    dest.mkdir(exist_ok=True,parents=True)
    (dest/"metadata.json").write_text(json.dumps(rows),encoding="utf8")
    save("dtu",parts,records)


def duet():
    folder = Path(os.environ["DUET_ROOT"])
    inventory = {}
    stems = {}
    for group,people in SUBJECTS.items():
        for p in people:
            home, = [x for x in folder.rglob(p) if x.is_dir() and (x/"EEG").is_dir()]
            by_trial = {}
            for kind in ["EEG","target","interferer"]:
                files = [f for f in (home/kind).iterdir() if f.is_file() and not f.name.startswith(".")
                         and f.suffix.lower() in (".edf",".wav")]
                by_trial[kind] = {int(f.stem[-2:]):f for f in files}
                assert len(files)==16 and set(by_trial[kind])==set(range(1,17)),(p,kind)
            for j in range(1,17):
                label = INSTRUMENTS.index(by_trial["target"][j].stem.split("_")[0])
                inventory[p,j] = dict(EEG=str(by_trial["EEG"][j].resolve()),label=label)
                for kind in ["target","interferer"]:
                    f = by_trial[kind][j]
                    inst = f.stem.split("_")[0]
                    assert inst in INSTRUMENTS
                    stems.setdefault((inst,j),f)
    assert len(stems)==32
    for cohort in SUBJECTS.values():
        labels = np.array([[inventory[p,j]["label"] for j in range(1,17)] for p in cohort])
        assert (labels.sum(axis=0)==4).all()
        assert (np.ptp(labels.reshape(8,4,4),axis=-1)==0).all()
    # Check candidate order and trial labels against the fixed public protocol.
    import pandas as pd
    split = pd.read_csv(ROOT/"paper/five/pooled/split.csv.gz",dtype={"person":str})
    for group,people in SUBJECTS.items():
        expected = [inventory[p,j]["label"] for p in people for j in range(1,17)]
        part = split[split.dataset==group].sort_values("row")
        np.testing.assert_array_equal(part.label,np.repeat(expected,22))
    import hashlib,csv
    with (ROOT/"protocol/task_audio_sources.csv").open(encoding="utf8") as stream:
        audio_hashes = {x["stimulus"]:x["sha256"] for x in csv.DictReader(stream) if x["dataset"]=="Duet"}
    for (inst,j),file in stems.items():
        assert hashlib.sha256(file.read_bytes()).hexdigest()==audio_hashes[f"{inst}_{j:02}.wav"],file
    dest = CACHE.parent/"audio"
    dest.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True)
    WAVE_CACHE.mkdir(exist_ok=True)
    for (inst,j),file in stems.items():
        shutil.copyfile(file,dest/f"{inst}_{j:02}.wav")
    flux = duet_bank()[:,:,4:]
    emb = np.load(ROOT/"protocol/attention_clap.npz")["duet"]
    for group,people in SUBJECTS.items():
        prepare_trials(inventory,group)
        build(group,inventory)
        parts,records = [],[]
        for p in people:
            eeg = np.stack([np.load(WAVE_CACHE/f"{p}_{j:02}.npz")["eeg"] for j in range(1,17)])
            parts.extend(batch(eeg,100,flux,MUSIC_STARTS,emb))
            records.append(meta(p,[inventory[p,j]["label"] for j in range(1,17)],22,True))
        save(group,parts,records)


if __name__=="__main__":
    DATA.parent.mkdir(exist_ok=True,parents=True)
    {"dtu":speech,"duet":duet}[sys.argv[1]]()
