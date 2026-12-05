'''
Plots the haar and daubechies wavelet functions
'''

import pywt
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


save_loc = '/home/anne/scripts/fgsm/figures/'

# Choose your wavelet (e.g., 'haar', 'db2')
wav = 'haar'
wavelet = pywt.Wavelet(wav)  # or 'db2', 'db4', etc.

# Get the wavelet and scaling functions
phi, psi, x = wavelet.wavefun(level=5)

# Plot
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(x, phi)
plt.title(f'{wavelet.name.upper()} Scaling Function (φ)')
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(x, psi)
plt.title(f'{wavelet.name.upper()} Wavelet Function (ψ)')
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.savefig(save_loc + f'wavelet_{wav}.png', dpi=400)