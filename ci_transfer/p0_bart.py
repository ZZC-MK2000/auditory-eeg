"""Constrained five-attribute BART readout. EEG weights are never updated."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from transformers import BartConfig, BartForConditionalGeneration, BartTokenizer

from joint_known_listeners import DESTINATION, time_split
from joint_four_train import DATA, DEVICE
from complete_spatial_model import CompleteSpatialDecoder
from unified_music import locate

ROOT = Path(__file__).resolve().parents[1]
MODEL = DESTINATION/'complete_spatial/model.pt'
OUT = ROOT/'paper/p0'
TMP = ROOT/'tmp/p0'
PHRASES = dict(dense_onsets='dense rhythmic attacks', bright_timbre='bright timbre',
               bass_heavy='prominent bass', wide_dynamics='wide dynamics', fast_tempo='fast tempo')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def attributes(name):
    _,cache,manifest = locate(name)
    rows = np.load(cache/'targets.npz')['rows']
    a = np.load(cache/'attributes.npz')
    names = a['names'].tolist()
    clips = np.array([r['song'] for r in manifest['clips']])
    d = np.load(DATA/f'{name}.npz')
    y = d['label']
    np.testing.assert_array_equal(np.searchsorted(np.unique(clips),clips[rows[:,1]]),y)
    np.testing.assert_array_equal(np.array(manifest['subjects'])[rows[:,0]],d['person'])
    truth = a['labels'][rows[:,1]].astype(int)
    np.testing.assert_array_equal(truth,a['song_labels'][y])
    assert set(names)==set(PHRASES)
    return truth,names


def load_readout(models):
    folder = models/'bart-base-tokenizer'
    tokenizer = BartTokenizer.from_pretrained(folder,local_files_only=True)
    bart = BartForConditionalGeneration(BartConfig.from_pretrained(folder,local_files_only=True))
    weights = models/'lp-music-caps/model.safetensors'
    state = {k[5:]:v for k,v in load_file(str(weights)).items() if k.startswith('bart.')}
    for part in ('encoder','decoder'):
        state.setdefault(f'model.{part}.embed_tokens.weight',state['model.shared.weight'])
    bart.load_state_dict(state,strict=True)
    projector = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,768),nn.GELU(),nn.Linear(768,768))
    return tokenizer,bart.to(DEVICE),projector.to(DEVICE)


def train(name,models):
    torch.manual_seed(17)
    d = np.load(DATA/f'{name}.npz')
    tr,va,te = time_split(name,d)
    truth,names = attributes(name)
    weights = torch.load(MODEL,map_location='cpu',weights_only=True)['model']
    net = CompleteSpatialDecoder(weights['encoder.spatial_filters'],native=True)
    net.load_state_dict(weights,strict=True)
    net.to(DEVICE).requires_grad_(False).eval()
    bands = torch.tensor(np.load(DATA.parent/f'native_pioneer/{name}.npz')['bands'],device=DEVICE)
    with torch.no_grad():
        tokens = torch.cat([net.encoder.caption_tokens(b,routed=True) for b in bands.split(128)])
    print(name,tokens.shape,flush=True)
    fit_tokens(name,models,tokens,MODEL,TMP,OUT,tr,va,te,truth,names)


def fit_tokens(name,models,tokens,checkpoint,tmp,out,tr,va,te,truth,names):
    tokenizer,bart,projector = load_readout(models)
    phrases = [PHRASES[k] for k in names]
    sentences = ['The music has '+', '.join(p for p,v in zip(phrases,t) if v)+'.'
                 if any(t) else 'No listed rhythm or timbre attribute is prominent.' for t in truth]
    enc = tokenizer(sentences,padding=True,return_tensors='pt')
    target = enc.input_ids.masked_fill(enc.attention_mask==0,-100).to(DEVICE)
    params = list(projector.parameters())+list(bart.parameters())
    opt = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
    generator = np.random.default_rng(17)
    local = tmp/f'{name}_bart.pt'

    @torch.no_grad()
    def generate(idx):
        bart.eval()
        projector.eval()
        texts=[]
        for j in range(0,len(idx),32):
            batch = tokens[idx[j:j+32]]
            output = bart.generate(inputs_embeds=projector(batch),num_beams=2,num_return_sequences=2,
                                   max_new_tokens=40,no_repeat_ngram_size=2,
                                   decoder_start_token_id=bart.config.decoder_start_token_id)
            texts.extend(tokenizer.batch_decode(output,skip_special_tokens=True))
        codes = np.array([[p in sent.lower() for p in phrases] for sent in texts],int)
        return codes.reshape(-1,2,5),np.array(texts).reshape(-1,2)

    best=-1
    history=[]
    for epoch in range(1,5):
        projector.train()
        bart.train()
        for idx in np.array_split(generator.permutation(tr),int(np.ceil(len(tr)/64))):
            opt.zero_grad(set_to_none=True)
            loss=bart(inputs_embeds=projector(tokens[idx]),labels=target[idx]).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        val,_=generate(va)
        score=float((val[:,0]==truth[va]).mean())
        history.append(score)
        print(name,epoch,score,flush=True)
        if score>best:
            best=score
            torch.save(dict(projector=projector.state_dict(),bart=bart.state_dict(),epoch=epoch),local)
    state=torch.load(local,map_location='cpu',weights_only=True)
    bart.load_state_dict(state['bart'])
    projector.load_state_dict(state['projector'])
    codes,texts=generate(te)
    meta=dict(checkpoint=sha(checkpoint),bart_init=sha(models/'lp-music-caps/model.safetensors'),
              readout=sha(local),epoch=state['epoch'],validation=history,names=names,
              attributes=sha(locate(name)[1]/'attributes.npz'))
    rows=[dict(row=int(i),beams=t.tolist(),codes=c.tolist()) for i,t,c in zip(te,texts,codes,strict=True)]
    (out/f'{name}_beams.json').write_text(json.dumps(dict(meta=meta,rows=rows)),encoding='utf8')
    print(name,'done',float((codes[:,0]==truth[te]).mean()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--datasets',nargs='+',default=['musin','nmedt'])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    TMP.mkdir(parents=True,exist_ok=True)
    for name in args.datasets:
        train(name,args.models)
