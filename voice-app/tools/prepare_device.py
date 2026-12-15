"""Stage only the six public project fixtures for the separate instrumentation APK."""
import numpy as np, soundfile as sf
from pathlib import Path
root=Path(__file__).resolve().parents[1]
target=root/'android/app/build/qaAssets/parity'
target.mkdir(exist_ok=True,parents=True)
for name in ('healthy','parkinsons','covid19','dysarthria','selftest','aortic_stenosis'):
    sf.write(target/(name+'.wav'),np.load(root/'model/_verify'/(name+'.npy')),16000,subtype='FLOAT')
