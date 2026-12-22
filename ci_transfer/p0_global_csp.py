"""All-global CSP control. Isolate outputs and reuse the final three-stage training schedule."""
import argparse
import gc
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import joint_known_listeners as joint
import joint_personal_objective as personal
from joint_four_train import DATA, MUSIC, DEVICE, pooled_csp
from train_music_caption_alignment import fit_filters
from unified_music import locate
from evaluate import MusicCaptionEncoder

ROOT = DATA.parents[1] / 'p0_regions' / 'global'
STAGES = ('native_pioneer_finite', 'personal_objective', 'complete_spatial')


def global_filters(data, splits):
    # Average reference leaves at most 18 independent directions. Do not
    # request 32 eigenvectors from one 19-channel generalized eigensystem.
    # Keep the shared 16 and replace the 16 local rows with two global banks.
    banks = [pooled_csp(data, splits)[:16]]
    banks.extend(pooled_csp(data, splits, [n])[:8] for n in MUSIC)
    filters = torch.cat(banks)
    assert filters.shape == (32,19) and torch.all(torch.count_nonzero(filters,dim=1)>7)
    return filters


@torch.no_grad()
def build_music(n):
    run, cache, manifest = locate(n)
    state = torch.load(run/'regional_csp_s0.pt',map_location=DEVICE,weights_only=True)
    encoder = MusicCaptionEncoder(state['state_dict']['spatial_filters'],**state['model']).to(DEVICE)
    encoder.load_state_dict(state['state_dict'])
    x = np.load(cache/'eeg.npy',mmap_mode='r')
    rows = np.load(cache/'targets.npz')['rows']
    with np.load(DATA/f'{n}.npz') as z:
        train = joint.time_split(n,z)[0]
    with np.load(DATA.parent/'native_pioneer'/f'{n}.npz') as z:
        np.testing.assert_array_equal(rows,z['rows'])
    pulses = np.array([c['pulse_proxy'] for c in manifest['clips']])
    eeg = torch.as_tensor(np.array(x),device=DEVICE)
    filters,_ = fit_filters(eeg, torch.as_tensor(train,device=DEVICE),
                            torch.as_tensor(rows[:,1],device=DEVICE),pulses,
                            manifest['region_indices'],manifest['legacy_electrodes'])
    w = filters['global_csp']
    overlap = (w[:16]*encoder.spatial_filters[:16]).sum(1).abs()
    print(n,'global alignment',overlap.tolist(),flush=True)
    assert overlap.min()>.995
    encoder.spatial_filters.copy_(w)
    bands = torch.cat([encoder.band_features(a) for a in eeg.split(96)])
    encoder.feature_mean.copy_(bands[train].mean((0,1)))
    encoder.feature_std.copy_(bands[train].std((0,1)).clamp_min(.001))
    np.savez(ROOT/f'{n}.npz', bands=encoder.standardize(bands).cpu().numpy(),filters=w.cpu().numpy())


def prepare_native(model,feat):
    # Same initializer and distillation targets as in the published arm.
    teachers=joint.native_features(model,feat)
    for n in MUSIC:
        with np.load(ROOT/f'{n}.npz') as z:
            feat[n][0]=torch.as_tensor(z['bands'],device=DEVICE)
    return teachers


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,choices=range(4),default=0)
    parser.add_argument('--music-only',action='store_true',help='Rebuild native global inputs for the archived control')
    args=parser.parse_args()
    start=args.start
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    if start==0 or args.music_only:
        for n in MUSIC:
            build_music(n)
    if args.music_only:
        return
    for i,stage in enumerate(STAGES,1):
        if start>i:
            continue
        print('Training',stage,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        options=dict(destination=ROOT,prepare_native=prepare_native,training_only=True)
        if i==1:
            joint.main(['--native-pioneer'],fit_csp=global_filters,**options)
        else:
            args=[] if i==2 else ['--complete-spatial','--source-directory',str(ROOT/STAGES[1])]
            personal.main(args,**options)
        history=json.loads((ROOT/stage/'history.json').read_text())
        assert len(history)==(24 if i==1 else 19)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
