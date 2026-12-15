"""Desktop ONNX with compiled Android WAV reader and quality gate, not a physical phone run."""
import os,subprocess,sys,csv,json,math,hashlib
from pathlib import Path
import onnxruntime as ort
import numpy as np
root=Path(__file__).resolve().parents[1]
ref=root.parent if (root.parent/'src'/'infer.py').is_file() else root.parent/'speech-disease'
out=root/'audit'
meta=json.loads((root/'model/heads.json').read_text())
model=root/'model/voice_vital.onnx'
with model.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
opts.enable_cpu_mem_arena=False
s=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
def calibrated(p,c):
    p=min(1-1e-6,max(1e-6,float(p)))
    z=c['scale']*math.log(p/(1-p))+c['bias']
    return math.floor(1000/(1+math.exp(-max(-30,min(30,z))))+.5)/1000
rows=[]
with (ref/'data/meta.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        path=ref/r['path']
        if not path.is_file() or path.suffix.lower()!='.wav': continue
        label=r['disease']
        mode='cardiac' if r['dataset']=='bmd_hs' else 'voice'
        payload=subprocess.check_output([str(Path(os.environ['JAVA_HOME'])/'bin/java.exe'),'-Xmx128m','-cp',sys.argv[1],'ReadFixture',str(path),mode])
        scores={}
        if payload:
            data=np.frombuffer(payload,dtype='<f4')
            values=s.run(['scores'],{'input_values':data[None,:]})[0]
            assert np.isfinite(values).all()
            raw=dict(zip(meta['order'],values,strict=True))
            scores={h['task']:calibrated(raw['stage2:'+h['task']],h['calibration']) for h in meta['heads'] if (h['category']=='cardiac')==(mode=='cardiac')}
        top=max(scores,key=scores.get,default=None)
        peak=scores.get(top)
        level='retake' if not scores else 'elevated' if peak>=.65 else 'moderate' if peak>=.35 else 'low'
        rows.append(dict(label=label,mode=mode,level=level,target=scores.get(label),top=top,maximum=peak,**scores))
        print(label,level,scores.get(label),top,peak,flush=True)
        with (out/'audio-onnx.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['label','mode','level','target','top','maximum']+[h['task'] for h in meta['heads']])
            w.writeheader()
            w.writerows(rows)
