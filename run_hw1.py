"""
Neurophotonics HW1 - Run Script
Run fNIRS analysis on the data files
"""

import scipy.io as sio
import matplotlib.pyplot as plt
from hw1_functions import calc_nirs, compute_fft_snr

# TASK 1 and 2: Calculate HbR, HbO and plot first two channels

# File 1: FN_031
print("Processing File 1: FN_031_V2_Postdose2_Nback.mat")
dHbR_1, dHbO_1, fig1 = calc_nirs(
    data_file='FN_031_V2_Postdose2_Nback.mat',
    sds=3.0,
    tissue_type='adult_head',
    plot_channel_idx=[1, 2]
)
plt.savefig('file1_channels.png', dpi=150)
plt.show()

# File 2: FN_032
print("\nProcessing File 2: FN_032_V1_Postdose1_Nback.mat")
dHbR_2, dHbO_2, fig2 = calc_nirs(
    data_file='FN_032_V1_Postdose1_Nback.mat',
    sds=3.0,
    tissue_type='adult_head',
    plot_channel_idx=[1, 2]
)
plt.savefig('file2_channels.png', dpi=150)
plt.show()

# TASK 3: FFT and SNR Analysis on Raw Intensity

print("\n" + "="*50)
print("TASK 3: FFT Analysis of Raw Intensity - Channel 1, File 1")
print("="*50)

# Load data from first file
mat_data = sio.loadmat('FN_031_V2_Postdose2_Nback.mat')
time = mat_data['t'].flatten()

# Raw intensity - Channel 1, first wavelength
raw_intensity = mat_data['d'][:, 0]

# Compute FFT and SNR on RAW data
snr, heartbeat_freq, fig_fft = compute_fft_snr(raw_intensity, time, plot=True)

print(f"\nResults:")
print(f"  Heartbeat frequency: {heartbeat_freq:.2f} Hz")
print(f"  SNR (Signal/Noise):  {snr:.2f}")

plt.savefig('fft_analysis.png', dpi=150)
plt.show()