"""Run the production laptop pipeline on every available labeled WAV, without changing data."""
import csv,json,sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'backend'))
import api_server as api
api.torch.set_num_threads(3)
bundle=api.ModelBundle()
ref=api.SPEECH_DIR
meta=json.loads((root/'model/heads.json').read_text())
out=root/'audit'
out.mkdir(exist_ok=True)
rows=[]
seen=set()
with (ref/'data/meta.csv').open(encoding='utf-8-sig') as manifest:
    for r in csv.DictReader(manifest):
        path=ref/r['path']
        if not path.is_file() or path.suffix.lower()!='.wav':continue
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest in seen:continue
        seen.add(digest)
        mode='cardiac' if r['dataset']=='bmd_hs' else 'voice'
        result=bundle.analyze(path,mode,{})
        scores={k:v['score'] for k,v in result['stage2'].items()}
        label=r['disease']
        top=max(scores,key=scores.get,default=None)
        assert not scores or set(scores)==api.MODE_TASKS[mode]
        rows.append(dict(label=label,mode=mode,task=r['task_type'],duration=result['quality']['duration_sec'],
                         issues=','.join(result['quality']['issues']),level=result['triage']['level'],
                         target=scores.get(label),top=top,maximum=scores.get(top),**scores))
        print(label,rows[-1]['level'],scores.get(label),top,scores.get(top),rows[-1]['issues'],flush=True)
        with (out/'audio-check.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])[:9]+[h['task'] for h in meta['heads']])
            w.writeheader()
            w.writerows(rows)
assert set(r['label'] for r in rows)>={h['task'] for h in meta['heads']}
