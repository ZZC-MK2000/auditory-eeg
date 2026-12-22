"""Audit original early-window Pioneer checkpoints and retain their native CSP inputs."""
import hashlib
import json
import argparse

import numpy as np
import torch

from evaluate import DEVICE, MusicCaptionEncoder
from joint_four_train import DATA, LOCATION, MUSIC
from joint_known_listeners import time_split
from train_music_caption_alignment import make_splits
from unified_music import locate

DESTINATION=DATA.parent/'native_pioneer'


def prepare(name):
    run,cache,manifest=locate(name)
    checkpoint_path=run/'regional_csp_s0.pt'
    checkpoint=torch.load(checkpoint_path,map_location=DEVICE,weights_only=True)
    model=MusicCaptionEncoder(checkpoint['state_dict']['spatial_filters'],**checkpoint['model']).to(DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval().requires_grad_(False)
    original=np.load(cache/'eeg.npy',mmap_mode='r')
    rows=np.load(cache/'targets.npz')['rows']
    songs=np.array([c['song'] for c in manifest['clips']])
    splits=make_splits(manifest,rows,songs,'block')
    with np.load(DATA/f'{name}.npz') as prepared:
        current={k:prepared[k] for k in ('person','slot','label')}
    np.testing.assert_array_equal(current['person'],np.asarray(manifest['subjects'])[rows[:,0]])
    for ids,role in zip(time_split(name,current),('train','val','test_block')):
        np.testing.assert_array_equal(np.sort(ids),np.sort(splits[role]))
    values={k:[] for k in ('bands','song','caption','tokens')}
    with torch.no_grad():
        for start in range(0,len(rows),96):
            eeg=torch.as_tensor(np.array(original[start:start+96]),device=DEVICE)
            bands=model.band_features(eeg)
            outputs=model.forward_tasks(bands,('song','caption'))
            values['bands'].append(model.standardize(bands).cpu().numpy())
            for task in ('song','caption'):
                values[task].append(outputs[task][2].cpu().numpy())
            values['tokens'].append(outputs['song'][0].cpu().numpy())
    DESTINATION.mkdir(parents=True,exist_ok=True)
    np.savez(DESTINATION/f'{name}.npz',**{k:np.concatenate(v) for k,v in values.items()},rows=rows,
             filters=checkpoint['state_dict']['spatial_filters'].cpu().numpy())
    metadata=dict(dataset=name,source_checkpoint=str(checkpoint_path),
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  native_channels=original.shape[1],model=checkpoint['model'],
                  validation_of_split='Exact equality with the currently authorized all-listener early-window split.',
                  shapes={k:list(np.concatenate(v).shape) for k,v in values.items()})
    (DESTINATION/f'{name}.json').write_text(json.dumps(metadata,indent=2))
    print(name,metadata['native_channels'],metadata['shapes'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='*',metavar='DATASET')
    args=parser.parse_args()
    if any(name not in MUSIC for name in args.datasets):
        parser.error('Use nmedt or musin.')
    torch.set_num_threads(2)
    for name in args.datasets or MUSIC:
        prepare(name)
