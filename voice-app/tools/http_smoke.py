"""Exercise the real loopback server using only generated and bundled WAV data."""
import io, wave, urllib.request, urllib.error, time, json, sys, subprocess, os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
url='http://127.0.0.1:18769/v1/'
def post(data,mode="voice",symptoms="{}"):
    body=b""
    for name,value in [("mode",mode),("symptoms",symptoms)]:
        body+=f'--abcxyz\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    body+=b'--abcxyz\r\nContent-Disposition: form-data; name="audio"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'+data+b'\r\n--abcxyz--\r\n'
    req=urllib.request.Request(url+"screen",body,{"Content-Type":"multipart/form-data; boundary=abcxyz"})
    try:
        with urllib.request.urlopen(req,timeout=90) as res:return json.load(res)
    except urllib.error.HTTPError as e:return e.code
def wav(samples):
    out=io.BytesIO()
    with wave.open(out,'wb') as f:
        f.setparams((1,2,16000,0,"NONE","")); f.writeframes(samples)
    return out.getvalue()
def get(path):
    with urllib.request.urlopen(url+path,timeout=25) as res:return json.load(res)
proc=subprocess.Popen([sys.executable,'-B','backend/api_server.py','--port','18769'],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
try:
    for i in range(120):
        assert proc.poll() is None
        try:
            h=get('health')
            break
        except OSError:time.sleep(1)
    assert len(h['modes']['voice'])==10 and len(h['modes']['cardiac'])==5
    print('Health OK')
    for data in [b'',b'garbage',wav(b'')]:assert post(data)==400
    assert post(b'abc','wrong')==400
    silent=wav(bytes(32000))
    assert post(silent,symptoms='{"fever":"false"}')==400
    assert post(silent,symptoms='{"chest_pain":true}')['triage']['level']=='urgent'
    for data in [silent,wav(b'\xff\x7f'*16000),wav(b'\x02\x00'*16000),wav(bytes(1600))]:
        r=post(data)
        assert not r['quality']['passed'] and not r['stage2'] and r['triage']['level']=='retake'
    print('Retake, urgent, invalid requests OK')
    for _ in range(2):
        r=post((root/'android/app/src/main/assets/selftest.wav').read_bytes())
        assert r['triage']['level']=='elevated' and len(r['stage2'])==10 and 'cardiac' not in r['stage1']['scores']
        print('Selftest',r['triage']['top_condition'],r['triage']['top_score'])
    print('Gemini help length',len(get('setup-help')['guide']))
finally:
    proc.terminate()
    proc.wait(timeout=10)
