import numpy as np
from librosa import resample
import time
from scipy.signal import resample_poly
import math

def downsample_int16(
    audio_int16: np.ndarray, orig_sr: int, target_sr: int
) -> np.ndarray:
  # 1. Convert int16 to float32 normalized to [-1.0, 1.0]
  audio_float = audio_int16.astype(np.float32) / 32768.0
  c1 = time.time()
  # 2. Resample using librosa
  resampled_float = resample(
      y=audio_float, orig_sr=orig_sr, target_sr=target_sr,res_type="polyphase"
  )
  c2 = time.time()
  print(c2 - c1)

  # 3. Clip to prevent overflow and scale back to int16
  resampled_float = np.clip(resampled_float, -1.0, 1.0)
  return (resampled_float * 32767.0).astype(np.int16)

def downsample_numpy(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    # Convert stereo to mono if shape is (samples, channels)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        
    # Find greatest common divisor to simplify up/down factors
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    
    # Resample with anti-aliasing filter
    downsampled = resample_poly(audio, up, down)
    return downsampled.astype(np.int16)