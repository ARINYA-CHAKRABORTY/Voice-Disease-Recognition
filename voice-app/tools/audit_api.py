"""Read-only reference and API comparison on prepared 16 kHz waveforms."""
from pathlib import Path
import sys,json,time,io,asyncio
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
import api_server as a
import soundfile as sf
import numpy as np
from fastapi import UploadFile
a.torch.set_num_threads(3)
b=a.bundle=a.ModelBundle()
assert not b.fe.do_normalize and b.fe.return_attention_mask
meta=json.loads((ROOT/'model/heads.json').read_text())
assert all(ck['encoder']==b.s1[1]['encoder'] for _,ck in b.s2)
out={}
runner=asyncio.Runner()
scores=[]
original=a.score
def capture(*args):
    p=original(*args)
    scores.extend(map(float,p))
    return p
a.score=capture
for name in json.loads((ROOT/'model/_verify/reference.json').read_text())['clips']:
    x=np.load(ROOT/f'model/_verify/{name}.npy')
    mode='cardiac' if name=='aortic_stenosis' else 'voice'
    f=io.BytesIO()
    sf.write(f,x,16000,format='WAV',subtype='FLOAT')
    f.seek(0)
    t=time.perf_counter()
    scores.clear()
    r=runner.run(a.screen(UploadFile(f,filename='sample.wav'),mode,'{}',0.2))
    dt=time.perf_counter()-t

    keys=meta["order"][:3]+["stage2:"+ck["task"] for m,ck in b.heads_for_mode(mode)]
    raw=dict(zip(keys,scores,strict=True))
    out[name]=dict(raw=raw,seconds=dt,mean=float(x.mean()),rms=float(np.mean(x*x)**.5),std=float(x.std()),length=len(x),minimum=float(x.min()),maximum=float(x.max()),quality=r['quality'],stage1=r['stage1'],stage2={k:v['score'] for k,v in r['stage2'].items()},triage=r['triage']['level'],bio=r['biomarkers'])
    print(name,dt,r['triage']['level'],list(out[name]['stage2'].items())[:2],flush=True)
    (ROOT/'audit'/('server-'+sys.argv[1]+'.json')).write_text(json.dumps(out,indent=2))
