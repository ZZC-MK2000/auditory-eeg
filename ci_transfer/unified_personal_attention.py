"""Fit separate attention readouts on early windows from each listener's trials."""
import argparse
import json
from dataclasses import dataclass, replace

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression

import instrument_encoding as encoding
from attention_data import CACHE, CHANNELS, Dataset, RATE, bandpass, load_dtu, load_music
from evaluate import CACHE as CLAP_CACHE
from evaluate import CLAP_ID, DEVICE, INSTRUMENTS, REPO, mapping, models, save_features
from instrument_attacks import prepare as music_flux
from instrument_encoding import AttentionHypotheses, Structure
from instrument_spatial import fit as fit_spatial
from instrument_spatial_audit import influence
from instrument_waveform import WAVE_CACHE, WAVE_RATE
from linear_attention import LinearTask, fit as fit_linear
from summarize_attention import mean_interval
from unified_benchmark import OUT, TMP, spatial, weights

SECONDS = 5
SAMPLES = RATE * SECONDS
SPEECH_STARTS = np.arange(2, 42, SECONDS)
MUSIC_STARTS = np.r_[np.arange(0, 55, SECONDS), np.arange(60, 115, SECONDS)]
SPEECH_ROOT = REPO / 'raw/DTU'
TIMES = np.arange(12, SAMPLES - 12)[None, :]
NULL_SHIFT = 2 * RATE


@dataclass
class Listener:
    name: str
    trials: np.ndarray
    labels: np.ndarray
    route: np.ndarray
    eeg: np.ndarray
    sample_rate: int
    flux: np.ndarray
    envelope: np.ndarray
    pioneer: np.ndarray
    pioneer_shifted: np.ndarray


def windows(array, starts, rate):
    return np.stack([array[..., start*rate:(start+SECONDS)*rate] for start in starts], axis=1)


@torch.inference_mode()
def dtu_audio(meta, positions):
    cache = TMP / 'personal_dtu_audio.npz'
    pairs = [tuple(sorted((row['attended'],row['unattended']))) for row in meta]
    names = sorted({name for pair in pairs for name in pair})
    if not cache.exists():
        from transformers import ClapModel, ClapProcessor
        from instrument_attacks import attacks

        snapshot = REPO / 'models/hf/hub/models--laion--clap-htsat-unfused/snapshots' / CLAP_ID
        clap = ClapModel.from_pretrained(snapshot, local_files_only=True).to(DEVICE).eval()
        processor = ClapProcessor.from_pretrained(snapshot, local_files_only=True)
        embeddings, flux = [], []
        for name in names:
            path = SPEECH_ROOT/'AUDIO'/name
            waveform, rate = sf.read(path, always_2d=True, dtype='float32')
            mono = signal.resample_poly(waveform.mean(1), 48000, rate)
            clips = [mono[p*48000:(p+SECONDS)*48000] for p in positions]
            batch = processor(audio=clips, sampling_rate=48000, return_tensors='pt', padding=True).to(DEVICE)
            embeddings.append(torch.nn.functional.normalize(clap.get_audio_features(**batch).pooler_output).cpu().numpy())
            flux.append(attacks(path,50)[4:])
        save_features(cache, names=np.asarray(names), embeddings=np.stack(embeddings), flux=np.stack(flux))
    with np.load(cache) as features:
        assert features['names'].tolist()==names
        idx = np.searchsorted(names,pairs)
        return features['embeddings'][idx], features['flux'][idx]


@torch.inference_mode()
def dtu_subject(person, audio):
    cache = TMP/f'personal_dtu_{person}.npz'
    if not cache.exists():
        raw = loadmat(SPEECH_ROOT / f'DATA_preproc/{person}_data_preproc.mat', squeeze_me=True,
                      struct_as_record=False)['data']
        channels = [str(v).upper() for v in raw.dim.chan.eeg[0]]
        included, project = mapping(channels)
        indices = [channels.index(v) for v in included]
        scalp = np.stack(raw.eeg).transpose(0,2,1).astype('f4')
        model = models()['trained']
        clips = windows(scalp[:,indices], SPEECH_STARTS, 64)
        clips = signal.resample_poly(bandpass(clips,64,(.75,30)),25,8,axis=-1).astype('f4')
        clips = np.clip(project.astype('f4') @ clips,-200,200)
        clips -= clips.mean(-2,keepdims=True)
        flat = clips.reshape(-1,clips.shape[-2],clips.shape[-1])
        preds = []
        for start in range(0,len(flat),64):
            x = torch.as_tensor(flat[start:start+64],device=DEVICE)
            preds.append(model(model.band_features(x),task='song')[2].cpu().numpy())
        semantic = np.concatenate(preds).reshape(len(scalp),len(SPEECH_STARTS),-1)
        contrast = audio[:,1]-audio[:,0]
        pioneer = np.einsum('twc,twc->tw',semantic,contrast[:,:-1])
        shifted = np.einsum('twc,twc->tw',semantic,contrast[:,1:])
        save_features(cache, scalp=scalp[:,[channels.index(v) for v in CHANNELS]],
                      pioneer=pioneer, shifted=shifted)
    with np.load(cache) as data:
        return data['scalp'],data['pioneer'],data['shifted']


def speech_listeners():
    source = load_dtu()
    meta = json.loads((REPO / 'results/p16_dtu_tracking/data/metadata.json').read_text())
    positions = np.r_[SPEECH_STARTS,SPEECH_STARTS[-1]+SECONDS]
    audio, flux = dtu_audio(meta, positions)
    labels = np.array([int(item['attended']>item['unattended']) for item in meta])
    paired = source.audio.copy()
    paired[labels==1] = paired[labels==1,::-1]
    for person in np.unique(source.people):
        idx = np.flatnonzero(source.people==person)
        assert [meta[i]['trial'] for i in idx]==list(range(60))
        eeg, pioneer, shifted = dtu_subject(person,audio[idx])
        yield Listener(person,source.trials[idx],labels[idx],np.ones(len(idx),dtype=int),
                       eeg,64,flux[idx],paired[idx],pioneer,shifted)


def music_listeners(cohort):
    data = load_music(cohort)
    flux = music_flux()[:,:,4:]
    stems = []
    for trial in range(16):
        with np.load(CLAP_CACHE/f'{INSTRUMENTS[0]}_{trial+1:02}.npz') as first, \
             np.load(CLAP_CACHE/f'{INSTRUMENTS[1]}_{trial+1:02}.npz') as second:
            stems.append(second['embeddings']-first['embeddings'])
    stems = np.stack(stems)
    for person in np.unique(data.people):
        idx = np.flatnonzero(data.people==person)
        trials = data.trials[idx]
        scalp, content, shifted = [], [], []
        for trial in trials:
            name = f'{person}_{trial+1:02}.npz'
            with np.load(WAVE_CACHE/name) as raw, np.load(CACHE/f'moe_{name}') as readout:
                scalp.append(raw['eeg'])
                heads = readout['trained'].reshape(len(MUSIC_STARTS),-1)
                content.append((heads*stems[trial,MUSIC_STARTS//SECONDS]).sum(1))
                shifted.append((heads*stems[trial,MUSIC_STARTS//SECONDS+1]).sum(1))
        yield Listener(person,trials,data.labels[idx],1-2*(trials//8),np.stack(scalp),WAVE_RATE,
                       flux[trials],data.audio[idx],np.stack(content),np.stack(shifted))


def accuracy(margin):
    return (margin > 0).astype(float) + .5*(margin==0)


def trial_label_control(cov, person, windows_per_trial, train, test, observed):
    """Reuse randomized labels across windows of their assigned trial."""
    rng = np.random.default_rng(1257)
    labels = np.repeat((2*person.labels-1)[:,None],201,axis=1)
    for draw in range(1,labels.shape[1]):
        for route in np.unique(person.route):
            group = person.route==route
            labels[group,draw] = rng.permutation(labels[group,0])
    labels *= person.route[:,None]
    labels = np.repeat(labels,windows_per_trial,axis=0)
    estimates = influence(cov[train],cov[test],len(train)) @ labels[train]
    np.testing.assert_allclose(estimates[:,0],observed,atol=1e-8)
    scores = accuracy(estimates*labels[test]).mean(0)
    return dict(person=person.name,actual=scores[0],random_trial_mean=scores[1:].mean(),
                random_trial_lo=np.quantile(scores[1:],.025),random_trial_hi=np.quantile(scores[1:],.975))


def evaluate(person, starts, boundaries, all_pairs=False):
    n = len(person.labels)
    w = len(starts)
    train_end, val_end = boundaries
    slot = np.tile(np.arange(w),n)
    train = np.flatnonzero(slot < train_end)
    val = np.flatnonzero((slot >= train_end) & (slot < val_end))
    test = np.flatnonzero(slot >= val_end)
    truth = np.repeat(person.labels,w)
    signed = 2*truth-1
    route = np.repeat(person.route,w)
    trial = np.repeat(person.trials,w)
    raw = windows(person.eeg,starts,person.sample_rate).reshape(-1,len(CHANNELS),SECONDS*person.sample_rate)
    raw -= raw.mean(1,keepdims=True)
    wave = signal.resample_poly(raw,RATE,person.sample_rate,axis=-1)
    normalized = bandpass(wave,RATE,(1,4)).astype('f4')
    normalized /= np.maximum(normalized.std(axis=(1,2),keepdims=True),1e-6)
    acoustic = windows(person.flux,starts,RATE).reshape(-1,2,4,SAMPLES)
    envelope = windows(person.envelope[:,:,:1],starts,RATE).reshape(-1,2,1,SAMPLES)
    # Only training windows supply labels to the model's sufficient statistics.
    supervised = np.zeros_like(truth)
    supervised[train] = truth[train]
    data = Dataset(normalized,envelope,supervised,np.repeat(person.name,n*w),trial,trial)

    task = AttentionHypotheses(data,Structure(bands=4,instrument=True),acoustic=acoustic,
                               times=TIMES,shift=NULL_SHIFT)
    model = task.fit(task.moments(train))
    eval_rows = np.r_[val,test]
    aligned = task.score(model,eval_rows).ravel()
    offset = task.score(model,eval_rows,NULL_SHIFT).ravel()

    cov = spatial(raw,person.sample_rate,0,SECONDS)
    learned, center, bias = fit_spatial(cov[train],signed[train]*route[train],len(train))
    spatial_scores = ((cov[eval_rows]-center) @ learned + bias)*route[eval_rows]
    label_control = trial_label_control(cov,person,w,train,test,spatial_scores[len(val):]*route[test])

    sem = person.pioneer.ravel()
    sem_shifted = person.pioneer_shifted.ravel()
    mean, std = sem[train].mean(), max(sem[train].std(),1e-8)
    head = LogisticRegression(C=1.).fit(((sem[train]-mean)/std)[:,None],truth[train])
    pioneer = head.decision_function(((sem[eval_rows]-mean)/std)[:,None])
    pioneer_shifted = head.decision_function(((sem_shifted[eval_rows]-mean)/std)[:,None])
    features = np.column_stack((aligned,spatial_scores,pioneer))
    disturbed = np.column_stack((offset,spatial_scores,pioneer_shifted))
    val_count = len(val)
    gate = weights(features[:val_count]*signed[val,None], all_pairs=all_pairs)
    scores = {name: (features[val_count:] @ weight, disturbed[val_count:] @ weight)
              for name,weight in gate.items()}

    envelope_eeg = bandpass(wave,RATE,(1,8)).astype('f4')
    envelope_eeg /= np.maximum(envelope_eeg.std(axis=(1,2),keepdims=True),1e-6)
    baseline = LinearTask(replace(data,eeg=envelope_eeg),times=TIMES,lags=(0,1,2,3,4,6,8,10))
    ridge = fit_linear('ridge',baseline.moments.average(train))
    ridge_scores = np.diff(baseline.score(test,ridge),axis=-1).ravel()
    scores['envelope_ridge'] = (ridge_scores,None)
    scores['pioneer_raw'] = (sem[test],sem_shifted[test])
    scores['majority'] = (np.full(len(test),signed[train].mean()),None)
    summary = []
    for name,(actual,null) in scores.items():
        margins = actual*signed[test]
        shifted = [None]*len(test) if null is None else null*signed[test]
        for row,value,control in zip(test,margins,shifted,strict=True):
            summary.append(dict(person=person.name,trial=int(trial[row]),start=int(starts[slot[row]]),
                                label=int(truth[row]),variant=name,margin=float(value),
                                correct=float(accuracy(np.asarray(value))),
                                shifted_correct='' if control is None else float(accuracy(np.asarray(control)))))
    return summary, [dict(person=person.name,variant=name,temporal=float(value[0]),spatial=float(value[1]),
                          pioneer=float(value[2])) for name,value in gate.items()], label_control


def summarize(rows):
    result = []
    trial_rows = []
    for variant, arm in encoding.group_rows(rows,('variant',)):
        comparison = {}
        for _, group in encoding.group_rows(arm,('person','trial')):
            value = np.mean([r['margin'] for r in group])
            trial_rows.append(dict(person=group[0]['person'],trial=group[0]['trial'],variant=variant['variant'],
                                   correct=float(accuracy(np.asarray(value)))))
        for _, group in encoding.group_rows(arm,('person',)):
            person = group[0]['person']
            vals = [r['correct'] for r in group]
            shifted = [r['shifted_correct'] for r in group if r['shifted_correct']!='']
            trial = [r['correct'] for r in trial_rows if r['person']==person and r['variant']==variant['variant']]
            for key, values in [('window',vals),('trial',trial),('shifted',shifted),('gap',np.subtract(vals,shifted) if shifted else [])]:
                if len(values):
                    comparison.setdefault(key,[]).append(np.mean(values))
        for metric,vals in comparison.items():
            mean,lo,hi = mean_interval(vals)
            result.append(dict(**variant,metric=metric,participants=len(vals),score=mean,lo=lo,hi=hi))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('dtu','NH','CI'))
    parser.add_argument('--ablation', action='store_true', help='Evaluate every pair of branches as well.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    TMP.mkdir(exist_ok=True,parents=True)
    encoding.OUT = OUT
    rows, gates, controls = [], [], []
    if args.dataset=='dtu':
        people,starts,bounds = speech_listeners(),SPEECH_STARTS,(6,7)
    else:
        people,starts,bounds = music_listeners(args.dataset),MUSIC_STARTS,(16,19)
    for person in people:
        decisions, local_gates, control = evaluate(person,starts,bounds,all_pairs=args.ablation)
        rows.extend(decisions)
        gates.extend(local_gates)
        controls.append(control)
        print(f'{args.dataset} held-out tails completed for {person.name}',flush=True)
    prefix = f'{"ablation" if args.ablation else "personal"}_{args.dataset}'
    encoding.write_csv(f'{prefix}_predictions.csv',rows)
    encoding.write_csv(f'{prefix}_gates.csv',gates)
    encoding.write_csv(f'{prefix}_group.csv',summarize(rows))
    encoding.write_csv(f'{prefix}_trial_label_control.csv',controls)


if __name__=='__main__':
    main()
