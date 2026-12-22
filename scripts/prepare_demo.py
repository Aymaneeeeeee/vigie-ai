"""Prepare a real-image video for the browser integration test; no training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.main import ffmpeg, DATA
from backend.core import RESULTS
import numpy as np
import subprocess
frames=np.load(RESULTS/'VP.npy',allow_pickle=False)
target=DATA/'demo-test.mp4'
subprocess.run([ffmpeg(),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','384x216','-r','1','-i','pipe:0','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(target)],input=frames.tobytes(),check=True)
print(target)
