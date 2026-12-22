"""Predefined cross-ear CI transfer evaluation, using the existing MUSIN-G MoE implementation."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")
import mne
import numpy as np
import torch
from mne.channels.interpolation import _make_interpolation_matrix
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fetch import ROOT, directory_entries

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"code/auditory_encoder"))
from train_music_caption_alignment import MusicCaptionEncoder

OUT = Path(__file__).resolve().parents[1]/"results/ci_moe_transfer"
CACHE = ROOT/"derived"
RUN = REPO/"results/music_caption_pilot/musin_5s_block_moe_audio_3seed"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLAP_ID = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
INSTRUMENTS = ("Cello","Clarinet")


def montage(name):
    net = mne.channels.make_standard_montage(name)
    net.apply_trans(mne.channels.compute_native_head_t(net))
    positions = net.get_positions()["ch_pos"]
    # Same anatomical origin for spherical directions: midpoint of preauricular fiducials.
    center = (net.get_positions()["lpa"] + net.get_positions()["rpa"]) / 2
    return {key.upper():value-center for key,value in positions.items()}


def mapping(names):
    source = montage("standard_1005")
    target = montage("GSN-HydroCel-128")
    included = [k for k in names if k in source and k not in {"M1","M2","A1","A2"}]
    if len(included)<24:
        raise ValueError(f"Insufficient mapped scalp channels: {included}")
    positions = np.stack([source[k] for k in included])
    dest = np.stack([target[f"E{i}"] for i in range(1,129)])
    weights = _make_interpolation_matrix(positions,dest)
    assert np.max(np.abs(weights.sum(1)-1)) < 1e-4
    return included, weights


def edf_arrays(path, prefix=False):
    # EDF stores each one-second record channel by channel. Stream within channels
    # to avoid loading a 20 kHz float64 recording into memory.
    header = path.open("rb")
    with header:
        first = header.read(256)
        offset, ns = int(first[184:192]), int(first[252:256])
        duration = float(first[244:252])
        signals = header.read(offset-256)
    def column(pos,w):
        return [signals[ns*pos+i*w:ns*pos+(i+1)*w].decode("latin1").strip() for i in range(ns)]
    names = [n.upper() for n in column(0,16)]
    samples = np.array(column(216,8),int)
    assert len(set(samples))==1 and samples[0]==20000 and duration==1
    records = (path.stat().st_size-offset)//(2*ns*samples[0])
    if not prefix:
        assert records==int(first[236:244])==120
    raw = np.memmap(path,mode="r",dtype="<i2",offset=offset,shape=(records,ns,samples[0]))
    keep, weights = mapping(names)
    low,high,dmin,dmax = (np.array(column(pos,8),float) for pos in (104,112,120,128))
    indices = [names.index(name) for name in keep]
    assert all(column(96,8)[i] in ("uV","碌V") for i in indices)
    scale = (high-low)/(dmax-dmin)
    waves = []
    for i in indices:
        wave = raw[:,i,:].reshape(-1).astype(np.float64)*scale[i]
        # Physical DC offset is removed by the bandpass. Center before resampling to avoid edge transients.
        wave -= wave.mean()
        wave = signal.resample_poly(wave,1,100,padtype="line")
        waves.append(wave)
    eeg = np.array(waves)
    triggers = {}
    for n in ("TRIGGER","STATUS"):
        if n in names:
            v = raw[:,names.index(n),:].reshape(-1)
            changes = np.flatnonzero(np.diff(v)!=0)+1
            triggers[n] = {"changes":len(changes),"first_edges_seconds":(changes[:8]/20000).tolist()}
    return eeg, weights, keep, triggers


def models():
    ckpt=torch.load(RUN/"regional_csp_s0.pt",map_location="cpu",weights_only=True)
    state=ckpt["state_dict"]
    result={}
    for kind in ("trained","random"):
        torch.manual_seed(0)
        model=MusicCaptionEncoder(state["spatial_filters"],**ckpt["model"])
        if kind=="trained":
            model.load_state_dict(state)
        else:
            # Match the fixed CSP front-end and source feature normalization.
            model.feature_mean.copy_(state["feature_mean"])
            model.feature_std.copy_(state["feature_std"])
        result[kind]=model.eval().to(DEVICE)
    return result


@torch.inference_mode()
def representations(eeg, weights, nets, offset_samples=0):
    filt=signal.butter(4,[0.75,45],btype="bandpass",fs=200,output="sos")
    mapped=weights @ signal.sosfiltfilt(filt,eeg)
    clipped=float((np.abs(mapped)>200).mean())
    mapped=np.clip(mapped,-200,200)
    mapped-=mapped.mean(0)
    if mapped.shape[1]==24000:
        # Eleven complete five-second windows from each decision minute; the final
        # window is omitted to keep all latency-shifted EEG inside its minute.
        starts=[half*12000 + 1000*j + offset_samples for half in (0,1) for j in range(11)]
    else:
        starts=list(range(offset_samples,mapped.shape[1]-999,1000))
    windows=torch.from_numpy(np.stack([mapped[:,i:i+1000] for i in starts]).astype("f4")).to(DEVICE)
    result={}
    for kind,net in nets.items():
        features=net.band_features(windows)
        shared=net.encode_tokens(features)
        result[kind+"_shared"]=shared.mean(1).cpu().numpy()
        for task in ("song","caption"):
            routed,_=net.moe.route(shared,task)
            result[kind+"_"+task]=routed.mean(1).cpu().numpy()
            if kind=="trained" and task=="song":
                result["projected"]=net.task_output(shared,task)[2].cpu().numpy()
    assert all(np.isfinite(arr).all() for arr in result.values())
    return result,clipped


def save_features(destination, **values):
    temporary=destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output,**values)
    temporary.replace(destination)


def preprocess(subject,nets):
    for n in range(1,17):
        src=ROOT/"data set"/subject/"EEG"/f"EEG_{n:02}.edf"
        dest=CACHE/f"{subject}_{n:02}.npz"
        if dest.exists() or not src.exists():
            continue
        eeg,weights,keep,trigger=edf_arrays(src)
        onset=trigger.get("TRIGGER",{}).get("first_edges_seconds",[])
        # These two-minute exports start at presentation. Use an early TTL when present.
        if not onset or onset[0]>1:
            print("No onset TTL within 1 s; assuming export onset for",src,flush=True)
        ttl=onset[0] if onset and onset[0]<=1 else 0.
        shift=round((ttl+0.05)*200)
        features,clip=representations(eeg,weights,nets,shift)
        # Electrode sensitivity: repeat without the lateral temporal electrodes nearest the implants.
        medial=[name for name in keep if name not in {"T7","T8","FT7","FT8","TP7","TP8","P7","P8"}]
        _,reduced=mapping(medial)
        alt,_=representations(eeg[[keep.index(name) for name in medial]],reduced,nets,shift)
        features.update({"temporal_exclusion_"+k:v for k,v in alt.items() if k.startswith("trained_")})
        # Fixed-geometry 128-channel space supports EDFs with different exported scalp rows.
        # 64 Hz full-band envelope reconstruction; 50 ms streamer delay + 224 ms neural lag.
        base=signal.resample_poly(weights@eeg,8,25,axis=1,padtype="line")
        base=signal.sosfiltfilt(signal.butter(4,[2,8],fs=64,btype="bandpass",output="sos"),base)
        base-=base.mean(0)
        save_features(dest,**features,base=base.astype("f4"),channels=keep,
                            trigger=json.dumps(trigger),ttl_seconds=ttl,clipped_fraction=clip)
        print("Prepared",dest.stem,flush=True)


def audio_features():
    import soundfile as sf
    from transformers import ClapProcessor, ClapModel
    snapshot=Path(os.environ.get("CI_CLAP_SNAPSHOT", REPO/"models/hf/hub/models--laion--clap-htsat-unfused/snapshots"/CLAP_ID))
    model=None
    for path in sorted((ROOT/"audio").glob("*.wav")):
        dest=CACHE/(path.stem+".npz")
        if dest.exists():
            continue
        if model is None:
            processor=ClapProcessor.from_pretrained(snapshot,local_files_only=True)
            model=ClapModel.from_pretrained(snapshot,local_files_only=True).eval().to(DEVICE)
        wave,sr=sf.read(path,always_2d=True,dtype="float32")
        wave=wave.mean(1)
        assert abs(len(wave)/sr-120)<0.1
        wave=np.pad(wave[:120*sr],(0,max(0,120*sr-len(wave))))
        env=signal.resample_poly(np.abs(signal.hilbert(wave)),64,sr)
        env=signal.sosfiltfilt(signal.butter(4,[2,8],btype="bandpass",fs=64,output="sos"),env)
        audio=signal.resample_poly(wave,48000,sr).reshape(24,240000)
        embeds=[]
        with torch.inference_mode():
            for batch in np.array_split(audio,6):
                x=processor(audio=list(batch),sampling_rate=48000,return_tensors="pt").to(DEVICE)
                embeds.extend(torch.nn.functional.normalize(model.get_audio_features(**x).pooler_output).cpu().numpy())
        save_features(dest,env=env,embeddings=np.array(embeds))
        print("Prepared",dest.stem,flush=True)


def labels_for(subject):
    files=directory_entries((ROOT/"directory.bin").read_bytes())
    labels={int(Path(f.filename).stem[-2:])-1:INSTRUMENTS.index(Path(f.filename).stem.split("_")[0])
            for f in files if f"/{subject}/target/" in f.filename and f.filename.endswith(".wav")}
    y=np.array([labels[i] for i in range(16)])
    assert all(len(set(b))==1 for b in y.reshape(4,4)) and y[:8].sum()==y[8:].sum()==4
    return y


def scores(subject):
    files=[CACHE/f"{subject}_{n:02}.npz" for n in range(1,17)]
    if not all(p.exists() for p in files):
        return []
    data=[]
    for p in files:
        with np.load(p) as z:
            data.append({key:z[key] for key in z.files})
    y=labels_for(subject)
    rows=[]
    for reverse in (False,True):
        cal=np.arange(8)+(8 if reverse else 0)
        test=np.arange(8)+(0 if reverse else 8)
        def add(method,minutes,decisions):
            # 2 decisions per presentation, 11 non-overlapping 5-second windows per decision.
            rows.append(dict(subject=subject,direction="reverse" if reverse else "forward",method=method,
                             minutes=minutes,accuracy=float((decisions==np.repeat(y[test],2)).mean()),
                             decisions="".join(map(str,decisions.astype(int)))))
        for count in (1,2,4):
            train=np.r_[cal[:count],cal[4:4+count]]
            for method in [k for k in data[0] if k.startswith(("random_","trained_","temporal_exclusion_"))]:
                x=np.concatenate([data[i][method] for i in train])
                scale=StandardScaler().fit(x)
                clf=LogisticRegression(C=0.1,max_iter=500).fit(scale.transform(x),np.repeat(y[train],22))
                predictions=clf.decision_function(scale.transform(np.concatenate([data[i][method] for i in test])))
                add(method,4*count,predictions.reshape(-1,11).mean(1)>0)
            if all((CACHE/f"{inst}_{i+1:02}.npz").exists() for inst in INSTRUMENTS for i in range(16)):
                audio=[[np.load(CACHE/f"{inst}_{i+1:02}.npz") for inst in INSTRUMENTS] for i in range(16)]
                try:
                    if count==1:
                        margins=[np.sum(data[i]["projected"]*((audio[i][1]["embeddings"]-audio[i][0]["embeddings"]).reshape(2,12,512)[:,:11].reshape(22,512)),axis=1) for i in test]
                        add("zero_shot_clap",0,np.array(margins).reshape(-1,11).mean(1)>0)
                    # 2 consecutive samples at fixed delay. Ignore both decision-window edges.
                    def design(i,half):
                        t=half*3840+np.arange(32,55*64-32)
                        ttl=round(float(data[i]["ttl_seconds"])*64)
                        return np.hstack([data[i]["base"][:,t+ttl+lag].T for lag in (17,18)]),t
                    xy=[(design(i,h),audio[i][y[i]]["env"]) for i in train for h in range(2)]
                    x=np.concatenate([d[0] for d,_ in xy])
                    target=np.concatenate([env[d[1]] for d,env in xy])
                    scale=StandardScaler().fit(x)
                    x=scale.transform(x).astype(float)
                    gram=x.T@x
                    beta=np.linalg.solve(gram+0.1*np.trace(gram)/len(gram)*np.eye(len(gram)),x.T@target)
                    pred=[]
                    for i in test:
                        for h in range(2):
                            xt,t=design(i,h)
                            estimate=scale.transform(xt)@beta
                            cor=[np.corrcoef(estimate,a["env"][t])[0,1] for a in audio[i]]
                            pred.append(np.argmax(cor))
                    add("envelope_ridge",4*count,np.array(pred))
                finally:
                    for pair in audio:
                        for a in pair:
                            a.close()
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--audio",action="store_true")
    ap.add_argument("--score",action="store_true")
    args=ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.audio:
        audio_features()
    elif args.score:
        rows=sum((scores(f"CI{s:02}") for s in range(1,9)),[])
        if rows:
            with (OUT/"scores.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    else:
        nets=models()
        for s in range(1,9):
            preprocess(f"CI{s:02}",nets)

if __name__=="__main__":
    main()
