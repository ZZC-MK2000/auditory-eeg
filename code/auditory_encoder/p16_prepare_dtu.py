"""Audit publisher-aligned long speech trials before another encoder experiment."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt,resample_poly
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'raw/DTU';OUT=ROOT/'results/p16_dtu_tracking'
CHANNELS=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']


def filename(value):return str(value).replace('\\','/').split('/')[-1]


def histories(data):
    # Author co_appenddata retains the first trial history in cfg[:-1] and
    # the subsequent59 histories in the last append call's datacfg.
    histories=[data.cfg[:-1]]+list(data.cfg[-1].datacfg);result=[]
    for hist in histories:
        names={}
        for node in hist:
            for key in ('wavA','wavB'):
                if hasattr(node,key) and hasattr(getattr(node,key),'dataset'):names[key]=filename(getattr(node,key).dataset)
        assert set(names)=={'wavA','wavB'};result.append(names)
    assert len(result)==60;return result


def standardize(x):
    x=x-x.mean(-1,keepdims=True);return x/np.maximum(x.std(-1,keepdims=True),1e-6)


def main():
    OUT.mkdir(exist_ok=True);dest=OUT/'data';dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists():print('Audited DTU cache already exists');return
    eeg=[];audio=[];other=[];records=[];known={};reverse={};files=[];channel_audits={}
    sos=butter(4,[.5,8],btype='band',fs=64,output='sos')
    for sid in range(1,19):
        path=RAW/f'DATA_preproc/S{sid}_data_preproc.mat';d=loadmat(path,squeeze_me=True,struct_as_record=False)['data'];hh=histories(d)
        assert all(int(getattr(d.fsample,k))==64 for k in ('eeg','wavA','wavB'))
        assert len(d.eeg)==len(d.wavA)==len(d.wavB)==60
        names=list(d.dim.chan.eeg[0]);picks=[names.index(c) for c in CHANNELS];assert len(names)==66
        channel_audits[f'S{sid}']=dict(names=names,picks=picks)
        for trial in range(60):
            assert list(d.dim.chan.eeg[trial])==names
            x=np.asarray(d.eeg[trial],np.float64);a=np.asarray(d.wavA[trial],np.float64);b=np.asarray(d.wavB[trial],np.float64)
            assert x.shape==(3200,66) and a.shape==b.shape==(3200,) and np.isfinite(x).all() and np.isfinite(a).all() and np.isfinite(b).all()
            fileset=[]
            for key,values in (('wavA',a),('wavB',b)):
                name=hh[trial][key];wav=RAW/'AUDIO'/name;assert wav.exists(),name
                assert abs(sf.info(wav).duration-50)<.02,(name,sf.info(wav).duration)
                digest=hashlib.sha256(values.astype(np.float32).tobytes()).hexdigest()
                if name in known:assert known[name]==digest,(name,trial,sid,'publisher audio filename/envelope inconsistency')
                if digest in reverse:assert reverse[digest]==name,(name,reverse[digest],'ambiguous filename')
                known[name]=digest;reverse[digest]=name;fileset.append(name)
            wave=resample_poly(sosfiltfilt(sos,x[:,picks],axis=0),25,64,axis=0).T
            target=resample_poly(sosfiltfilt(sos,np.stack([a,b]),axis=-1),25,64,axis=-1)
            assert wave.shape==(19,1250) and target.shape==(2,1250)
            eeg.append(standardize(wave).astype(np.float32));audio.append(standardize(target[0]).astype(np.float32));other.append(standardize(target[1]).astype(np.float32))
            records.append(dict(subject=f'S{sid}',trial=trial,attended=fileset[0],unattended=fileset[1]))
        files.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print('S'+str(sid),'60 aligned50-second trials; filename/envelope identity verified',flush=True)
    # Never place an audio file on both sides simply because talker roles switch.
    parent={name:name for name in known}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for r in records:parent[find(r['attended'])]=find(r['unattended'])
    components=defaultdict(list)
    for name in known:components[find(name)].append(name)
    components=sorted([sorted(v) for v in components.values()]);assert len(components)>=10,len(components)
    rng=np.random.default_rng(1616);order=rng.permutation(len(components));n=len(order);parts=dict(train=order[:int(.7*n)],val=order[int(.7*n):int(.85*n)],test=order[int(.85*n):])
    by_file={name:i for i,c in enumerate(components) for name in c};groups={key:[i for i,r in enumerate(records) if by_file[r['attended']] in set(ids)] for key,ids in parts.items()}
    for r in records:r['component']=by_file[r['attended']];assert r['component']==by_file[r['unattended']]
    for a,b in (('train','val'),('train','test'),('val','test')):
        assert {records[i][k] for i in groups[a] for k in ('attended','unattended')}.isdisjoint({records[i][k] for i in groups[b] for k in ('attended','unattended')})
    np.save(dest/'eeg_25.npy',np.stack(eeg));np.save(dest/'envelope_25.npy',np.stack(audio));np.save(dest/'unattended_25.npy',np.stack(other))
    (dest/'metadata.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    spec=dict(source_subjects=[f'S{i}' for i in range(1,16)],held_subjects=['S16','S17','S18'],groups=groups,components=components,
        component_partitions={k:v.tolist() for k,v in parts.items()},rule='Audio-identity connected components include both attended/unattended files; shared files never cross lexical train/val/test. Same story can still span multiple distinct excerpts; this is held excerpt, not necessarily held story.')
    (dest/'splits.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    manifest=dict(n=1080,shape=[1080,19,1250],fs=25,seconds=50,channels=CHANNELS,source_files=files,channel_audits=channel_audits,
        unique_audio_files=len(known),n_components=len(components),component_sizes=[len(v) for v in components],audio_identity_hashes=known,
        grouping='Includes unattended identity; order does not imply shared content. Same complete publisher envelope is bit-identical as float32 across every repeated filename.',
        normalization='Per trial/channel z-score after0.5-8Hz filtering and64->25Hz resampling; no microvolt branch.',
        provenance='Publisher preproc_data.m assigns wavA to attended speaker,wavB to unattended; loads named audio,downsamp64 and trims EEG/audio identically. Onsets follow publisher alignment; filename/duration/hash consistency is not independent raw-event alignment verification.',
        evaluation_limit='S16-18 held from the proposed new encoder only. These people appeared in older exploratory source mixtures; not pristine cohort confirmation. All OpenMIIR sealed EEG remains untouched.',
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('DTU prepared',len(known),'audio files',len(components),'connected components',flush=True)


if __name__=='__main__':main()
