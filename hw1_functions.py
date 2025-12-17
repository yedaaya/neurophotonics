"""
Neurophotonics HW1 - fNIRS Analysis Functions
Calculate ΔHbR and ΔHbO from intensity measurements using Modified Beer-Lambert Law
"""

import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from pathlib import Path
import os


def calc_nirs(data_file, sds, tissue_type, plot_channel_idx=None,
              extinction_coefficients_file=None,
              dpf_per_tissue_file=None,
              rel_dpf_file=None):
    """
    Calculate and plot HbR and HbO concentration changes from fNIRS data.
    
    Parameters
    ----------
    data_file : str
        Path to .mat file with intensity data.
        Contains: DS.Lambda (wavelengths in nm), t (time vector), 
                  d (intensity: first 20 cols = λ1, last 20 cols = λ2)
    sds : float
        Source-Detector Separation distance in cm
    tissue_type : str
        One of: 'adult_forearm', 'baby_head', 'adult_head', 'adult_leg'
    plot_channel_idx : list, optional
        List of channel indices [1-20] to plot. Default is None (no plot).
    extinction_coefficients_file : str, optional
        CSV file with extinction coefficients. Default: 'ExtinctionCoefficientsData.csv'
    dpf_per_tissue_file : str, optional
        TXT file with DPF per tissue at 807nm. Default: 'DPFperTissue.txt'
    rel_dpf_file : str, optional
        CSV file with relative DPF coefficients. Default: 'RelativeDPFCoefficients.csv'
    
    Returns
    -------
    dHbR : ndarray
        HbR concentration change (n_timepoints x 20 channels)
    dHbO : ndarray
        HbO concentration change (n_timepoints x 20 channels)
    fig : Figure or None
        Matplotlib figure handle (None if no channels plotted)
    """
    
    # 1. Set default file paths
    if extinction_coefficients_file is None:
        extinction_coefficients_file = 'ExtinctionCoefficientsData.csv'
    if dpf_per_tissue_file is None:
        dpf_per_tissue_file = 'DPFperTissue.txt'
    if rel_dpf_file is None:
        rel_dpf_file = 'RelativeDPFCoefficients.csv'
    
    if plot_channel_idx is None:
        plot_channel_idx = []
    
    # 2. Validate inputs
    _validate_inputs(data_file, sds, tissue_type, plot_channel_idx,
                     extinction_coefficients_file, dpf_per_tissue_file, rel_dpf_file)
    
    # 3. Load data files
    # Load .mat file
    mat_data = sio.loadmat(data_file)
    
    # Extract data from mat file
    # DS structure contains Lambda (wavelengths)
    sd = mat_data['SD']
    wavelengths = sd['Lambda'][0, 0].flatten()
    time = mat_data['t'].flatten()
    intensity = mat_data['d']
    
    lambda1, lambda2 = int(wavelengths[0]), int(wavelengths[1])
    n_timepoints = len(time)
    n_channels = 20
    
    # Separate intensity for each wavelength
    intensity_lambda1 = intensity[:, :n_channels]
    intensity_lambda2 = intensity[:, n_channels:]
    
    # 4. Load extinction coefficients
    ext_df = pd.read_csv(extinction_coefficients_file, skiprows=4)
    ext_df.columns = ext_df.columns.str.strip()
    
    # Get extinction coefficients for our wavelengths
    # HbO2 = oxy-hemoglobin, HHb = deoxy-hemoglobin (HbR)
    eps_hbo_lambda1 = ext_df.loc[ext_df['wavelength'] == lambda1, 'HbO2'].values[0]
    eps_hbr_lambda1 = ext_df.loc[ext_df['wavelength'] == lambda1, 'HHb'].values[0]
    eps_hbo_lambda2 = ext_df.loc[ext_df['wavelength'] == lambda2, 'HbO2'].values[0]
    eps_hbr_lambda2 = ext_df.loc[ext_df['wavelength'] == lambda2, 'HHb'].values[0]
    
    # 5. Load DPF data
    # Base DPF at 807nm for the tissue type
    dpf_df = pd.read_csv(dpf_per_tissue_file, sep='\t', skiprows=1)
    dpf_df.columns = ['Tissue', 'DPF']
    dpf_df['Tissue'] = dpf_df['Tissue'].str.strip()
    dpf_base = dpf_df.loc[dpf_df['Tissue'] == tissue_type, 'DPF'].values[0]
    
    # Relative DPF coefficients (wavelength-dependent)
    rel_dpf_df = pd.read_csv(rel_dpf_file, skiprows=3)
    rel_dpf_df.columns = rel_dpf_df.columns.str.strip()
    
    rel_dpf_lambda1 = rel_dpf_df.loc[rel_dpf_df['wavelength'] == lambda1, 'relDPFcoeff'].values[0]
    rel_dpf_lambda2 = rel_dpf_df.loc[rel_dpf_df['wavelength'] == lambda2, 'relDPFcoeff'].values[0]
    
    # Calculate effective path length: L_eff = SDS * DPF(λ)
    # DPF(λ) = DPF_base * relDPF(λ)
    l_eff_lambda1 = sds * dpf_base * rel_dpf_lambda1
    l_eff_lambda2 = sds * dpf_base * rel_dpf_lambda2
    
    # 6. Calculate optical density change
    I0_lambda1 = intensity_lambda1[0, :]
    I0_lambda2 = intensity_lambda2[0, :]
    
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        delta_od_lambda1 = np.log10(I0_lambda1 / intensity_lambda1)
        delta_od_lambda2 = np.log10(I0_lambda2 / intensity_lambda2)
    
    # Replace inf/nan with 0
    delta_od_lambda1 = np.nan_to_num(delta_od_lambda1, nan=0.0, posinf=0.0, neginf=0.0)
    delta_od_lambda2 = np.nan_to_num(delta_od_lambda2, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 7. Solve for HbR and HbO
    # Extinction coefficient matrix
    E = np.array([
        [eps_hbr_lambda1, eps_hbo_lambda1],
        [eps_hbr_lambda2, eps_hbo_lambda2]
    ])
    
    # Invert extinction matrix
    E_inv = np.linalg.inv(E)
    
    # Initialize output arrays
    dHbR = np.zeros((n_timepoints, n_channels))
    dHbO = np.zeros((n_timepoints, n_channels))
    
    # Solve for each channel
    for ch in range(n_channels):
        od_normalized = np.column_stack([
            delta_od_lambda1[:, ch] / l_eff_lambda1,
            delta_od_lambda2[:, ch] / l_eff_lambda2
        ])
        
        concentrations = od_normalized @ E_inv.T
        
        dHbR[:, ch] = concentrations[:, 0]
        dHbO[:, ch] = concentrations[:, 1]
    
    # 8. Plot results
    fig = None
    if len(plot_channel_idx) > 0:
        fig, axes = plt.subplots(len(plot_channel_idx), 1, 
                                  figsize=(12, 4 * len(plot_channel_idx)),
                                  squeeze=False)
        
        for i, ch_idx in enumerate(plot_channel_idx):
            ax = axes[i, 0]
            ch = ch_idx - 1
            
            ax.plot(time, dHbR[:, ch], 'b-', label='ΔHbR', linewidth=1)
            ax.plot(time, dHbO[:, ch], 'r-', label='ΔHbO', linewidth=1)
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Δ Concentration (μM)')
            ax.set_title(f'Channel {ch_idx} - {Path(data_file).stem}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    return dHbR, dHbO, fig


def _validate_inputs(data_file, sds, tissue_type, plot_channel_idx,
                     extinction_coefficients_file, dpf_per_tissue_file, rel_dpf_file):
    """Validate all input parameters."""
    
    # Check data file exists
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")
    
    # Check SDS is positive number
    if not isinstance(sds, (int, float)) or sds <= 0:
        raise ValueError(f"SDS must be a positive number, got: {sds}")
    
    # Check tissue type
    valid_tissues = ['adult_forearm', 'baby_head', 'adult_head', 'adult_leg']
    if tissue_type not in valid_tissues:
        raise ValueError(f"tissue_type must be one of {valid_tissues}, got: {tissue_type}")
    
    # Check plot_channel_idx
    if plot_channel_idx:
        for idx in plot_channel_idx:
            if not isinstance(idx, int) or idx < 1 or idx > 20:
                raise ValueError(f"Channel indices must be integers in [1, 20], got: {idx}")
    
    # Check auxiliary files exist
    for f in [extinction_coefficients_file, dpf_per_tissue_file, rel_dpf_file]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Required file not found: {f}")


def compute_fft_snr(raw_intensity, time, plot=True):
    """
    Compute FFT and SNR for a single channel.
    
    SNR = signal at heartbeat frequency / average noise above 2.5 Hz
    
    Parameters
    ----------
    raw_intensity : ndarray
        1D array of HbO concentration for one channel
    time : ndarray
        Time vector in seconds
    plot : bool
        Whether to plot the FFT
    
    Returns
    -------
    snr : float
        Signal-to-noise ratio
    heartbeat_freq : float
        Detected heartbeat frequency (Hz)
    fig : Figure or None
    """
    
    # Sampling frequency
    dt = np.mean(np.diff(time))
    fs = 1 / dt
    n = len(raw_intensity)
    
    # Compute FFT
    fft_vals = np.fft.fft(raw_intensity)
    freqs = np.fft.fftfreq(n, dt)
    
    # Only positive frequencies
    pos_mask = freqs > 0
    freqs_pos = freqs[pos_mask]
    magnitude = np.abs(fft_vals[pos_mask])
    
    # Find heartbeat frequency (peak in ~0.8-2 Hz range, typically ~1 Hz)
    heartbeat_mask = (freqs_pos >= 0.5) & (freqs_pos <= 2.5)
    heartbeat_idx = np.argmax(magnitude[heartbeat_mask])
    heartbeat_freq = freqs_pos[heartbeat_mask][heartbeat_idx]
    signal_strength = magnitude[heartbeat_mask][heartbeat_idx]
    
    # Noise: average magnitude above 2.5 Hz
    noise_mask = freqs_pos > 2.5
    noise_avg = np.mean(magnitude[noise_mask])
    
    # SNR
    snr = signal_strength / noise_avg
    
    # Plot
    fig = None
    if plot:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(freqs_pos, magnitude, 'b-', linewidth=0.8)
        ax.axvline(heartbeat_freq, color='r', linestyle='--', 
                    alpha=0.5, zorder=0, label=f'Heartbeat: {heartbeat_freq:.2f} Hz')
        ax.axvline(2.5, color='g', linestyle=':', label='Noise threshold (2.5 Hz)')
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Magnitude')
        ax.set_title(f'FFT of Raw Intensity\nSNR = {snr:.2f}')
        ax.legend()
        ax.set_xlim([0, 4])
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
    
    return snr, heartbeat_freq, fig