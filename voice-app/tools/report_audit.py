"""Recheck deployment integrity and assemble numerical comparisons without any audio export."""
from pathlib import Path
import csv,json,hashlib,zipfile
root=Path(__file__).resolve().parents[1]
ref=root.parent if (root.parent/'src'/'infer.py').is_file() else root.parent/'speech-disease'
out=root/'audit'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
meta=read(root/'model/heads.json')
assert meta==read(root/'android/app/src/main/assets/heads.json')
assert meta['sha256']==sha(root/'model/voice_vital.onnx')
apk=root/'android/app/build/outputs/apk/debug/app-debug.apk'
with zipfile.ZipFile(apk) as z:
    assert json.loads(z.read('assets/heads.json'))==meta
    assert not any('parity/' in p or p.endswith('.onnx') for p in z.namelist())
    for abi in ['arm64-v8a','x86_64']:
        assert any(p.startswith('lib/'+abi+'/') and 'onnxruntime' in p for p in z.namelist())
    print('APK bytes',apk.stat().st_size,'metadata and native libraries OK')
initial={Path(r['Path']):r['Hash'].lower() for r in csv.DictReader((out/'hashes.csv').open(encoding='utf-8-sig'))}
manifest={'onnx':meta['sha256'],'order':meta['order'],'sha256':{},'apk':sha(apk)}
for f in sorted((ref/'checkpoints').rglob('*.pt')):
    value=sha(f)
    assert value==initial[f]
    manifest['sha256'][str(f.relative_to(ref))]=value
for f in (ref/'.cache/huggingface/hub').rglob('pytorch_model.bin'):
    if f.stat().st_size: manifest['sha256'][str(f.relative_to(ref))]=sha(f)
(out/'model_manifest.json').write_text(json.dumps(manifest,indent=2))
assert len(manifest['sha256'])==17
lines=['# Model coverage','', 'One frozen WavLM Base Plus, layers 6/9/12, pooling 1. The 37,467 cached feature tensors are training inputs, not additional classifiers. One Stage 1 checkpoint produces three categories. Each Stage 2 checkpoint produces one condition score.','', 'The phone runs one fused graph. All raw slots are computed. Mode filtering happens before result assembly. The backend loads the encoder and individual PyTorch checkpoints and evaluates only the selected Stage 2 tasks.','', '|Index|Output|Checkpoint|Mode|','|---|---|---|---|']
for i,key in enumerate(meta['order']):
    stage,task=key.split(':')
    file='stage1.pt' if stage=='stage1' else f'stage2/{task}.pt'
    cat=task if stage=='stage1' else next(h['category'] for h in meta['heads'] if h['task']==task)
    mode='cardiac' if cat=='cardiac' else 'voice'
    lines.append(f'|{i}|{key}|checkpoints/{file}|{mode}|')
(out/'MODEL_COVERAGE.md').write_text('\n'.join(lines))
before=read(out/'server-before.json')
after=read(out/'server-after.json')
onnx=read(out/'desktop-onnx.json')
def device(log):
    return {v['name']:v for s in (out/log).read_text().splitlines() if 'sample={' in s for v in [json.loads(s.split('sample=',1)[1])]}
android=device('phone-after.log')
previous=device('phone-before.log')
rows=[]
lines=['# Results on engineering fixtures','','These clips are not an independent evaluation. The self-test duplicates the dysarthria waveform. Scores are model outputs on a 0–1 scale. They are not disease probabilities.','','|Fixture|Backend top before|Backend top after|Phone top before|Phone top after|Phone level|Warm session s|','|---|---|---|---|---|---|---|']
def top(item):
    if not item:return 'Not measured'
    return '%s %.3f'%max(item['stage2'].items(),key=lambda kv:kv[1])
for name,b in before.items():
    a=after[name]
    phone=android.get(name,{})
    lines.append(f"|{name}|{top(b)}|{top(a)}|{top(previous.get(name))}|{top(phone)}|{phone.get('triage','unverified')}|{phone.get('seconds',0):.2f}|")
    for key in meta['order']:
        stage,task=key.split(':')
        def cal(row):
            data=row.get(stage,{})
            return data.get('scores',data).get(task)
        torch=b['raw'][key]
        rows.append([name,key,torch,onnx[name][key],a['raw'].get(key),phone.get('raw',{}).get(key),cal(b),cal(a),cal(previous.get(name,{})),cal(phone)])
    if phone:
        print(name,a['triage'],phone['triage'],len(phone['stage2']),phone['quality']['issues'] if 'issues' in phone['quality'] else '-')
        assert set(a['stage2'])==set(phone['stage2']) and set(a['stage1']['scores'])==set(phone['stage1'])
with (out/'parity_results.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('clip output pytorch_raw desktop_onnx_raw backend_raw android_raw backend_before backend_after android_before android_after'.split())
    w.writerows(rows)
for title,idx in [('Desktop ONNX',3),('Backend',4),('Phone raw',5)]:
    diff=[abs(r[2]-r[idx]) for r in rows if r[idx]!=None]
    if diff:
        lines.append(f'\n{title} versus PyTorch across {len(diff)} outputs. Max absolute difference {max(diff):.8f}, mean {sum(diff)/len(diff):.8f}.')
diff=[abs(r[7]-r[9]) for r in rows if r[7]!=None and r[9]!=None]
if diff:lines.append(f'\nPhone vs server on {len(diff)} in-mode calibrated values. Max absolute difference {max(diff):.6f}, mean {sum(diff)/len(diff):.6f}.')
lines+=['','The Parkinson’s fixture scored low despite its label. The aortic stenosis fixture ranked mitral regurgitation first. No threshold was tuned on these examples. See parity_results.csv for every output. Blank means missing or inapplicable.','', 'descriptive-cohort.csv reports exploratory sensitivity, specificity, confusion counts, AUROC, AUPRC, calibration and other statistics at 0.35 and 0.65 on cached features. The sampled cohort uses at most 100 clips per disease from the present group split. Speaker IDs are disjoint within that reconstructed split. Counts disagree with the recorded training results, and calibration reused validation and sometimes training samples. Some tasks have no positives. Treat these as debugging measurements only. Independent accuracy, false-positive rates, and clinical validity remain unknown.']
(out/'ACCURACY_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines[:19]))
