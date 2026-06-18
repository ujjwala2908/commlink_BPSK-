# -*- coding: utf-8 -*-
"""
CommLink-BPSK Batch 8 | Advanced Matched Filter (RRC) | MFCS Project
Course: Mathematics for Communication Systems (MFCS)
Project Title: CommLink-BPSK with Advanced Matched Filter (Root Raised Cosine)

This script is a standalone Python implementation of the 6-layer communication
system simulation designed for the MFCS course project. It generates and saves
all relevant plots as image files.

Layers:
1. Signal Representation (CO1)
2. Fourier Transform & Spectrum Analysis (CO2)
3. LTI Channel & Matched Filter (CO3)
4. Root Raised Cosine (RRC) FIR Matched Filter (CO4)
5. BER Derivation & Monte Carlo Simulation (CO5)
6. Shannon Capacity & Shannon Gap Analysis (CO6)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc, erfcinv

# Create figures directory if it doesn't exist
os.makedirs("plots", exist_ok=True)
print("Plots will be saved in the 'plots/' directory.\n")

# =============================================================================
# COMMON PARAMETERS
# =============================================================================
fs = 100000          # Sampling frequency (Hz)
fc = 10000           # Carrier frequency (Hz)
Rb = 1000            # Bit rate (bps)
Tb = 1 / Rb          # Bit period (seconds)
samples_per_bit = int(fs * Tb) # Samples per bit (100)

print("=================== COMMON PARAMETERS ===================")
print(f"Sampling Frequency (fs)  = {fs} Hz")
print(f"Carrier Frequency (fc)   = {fc} Hz")
print(f"Bit Rate (Rb)            = {Rb} bps")
print(f"Bit Period (Tb)          = {Tb} s")
print(f"Samples per Bit (M)      = {samples_per_bit}")
print("=========================================================\n")


# =============================================================================
# LAYER 1: SIGNAL REPRESENTATION (CO1)
# =============================================================================
print("--- Layer 1: Signal Representation ---")
# Time vector for a single bit period
t = np.arange(0, Tb, 1 / fs)

# Generate BPSK symbols for bit 1 and bit 0
s1 = np.cos(2 * np.pi * fc * t)
s0 = -np.cos(2 * np.pi * fc * t)

# Compute symbol energy Eb
Eb_analytical = Tb / 2
Eb_discrete = (1 / fs) * np.sum(s1 ** 2)

print(f"Analytical Symbol Energy (Eb) = {Eb_analytical:.6f} Joules")
print(f"Discrete-Time Symbol Energy (Eb) = {Eb_discrete:.6f} Joules")
print(f"Percentage Difference = {abs(Eb_discrete - Eb_analytical)/Eb_analytical:.4%}")

# Plot waveforms
plt.figure(figsize=(12, 5))
plt.plot(t * 1000, s1, label="Bit 1: $s_1(t) = \\cos(2\\pi f_c t)$", color="#1f77b4", linewidth=2.5)
plt.plot(t * 1000, s0, label="Bit 0: $s_0(t) = -\\cos(2\\pi f_c t)$", color="#d62728", linestyle="--", linewidth=2.5)
plt.title("Layer 1: BPSK Modulated Waveforms for a Single Bit Duration", fontsize=12, fontweight="bold")
plt.xlabel("Time (ms)", fontsize=11)
plt.ylabel("Amplitude (V)", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(fontsize=10, loc="upper right")
plt.tight_layout()
plt.savefig("plots/layer1_waveforms.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer1_waveforms.png\n")


# =============================================================================
# LAYER 2: FOURIER TRANSFORM & SPECTRUM ANALYSIS (CO2)
# =============================================================================
print("--- Layer 2: Fourier Transform & Spectrum Analysis ---")
np.random.seed(42)
N_bits_spectrum = 1000
bits_spectrum = np.random.randint(0, 2, N_bits_spectrum)
symbols_spectrum = 2 * bits_spectrum - 1

# Construct the continuous modulated carrier signal
t_total = np.arange(0, N_bits_spectrum * Tb, 1 / fs)
bpsk_signal = np.zeros_like(t_total)
for k, sym in enumerate(symbols_spectrum):
    idx = range(k * samples_per_bit, (k + 1) * samples_per_bit)
    bpsk_signal[idx] = sym * np.cos(2 * np.pi * fc * t_total[idx])

# Compute FFT
N_samples = len(bpsk_signal)
fft_vals = np.fft.fft(bpsk_signal)
frequencies = np.fft.fftfreq(N_samples, 1 / fs)

# Center the spectrum
fft_shifted = np.fft.fftshift(fft_vals)
freq_shifted = np.fft.fftshift(frequencies)

# Compute PSD
psd = (np.abs(fft_shifted) ** 2) / (N_samples * fs)
psd_db = 10 * np.log10(psd + 1e-12)

# Verify Parseval's Theorem
E_time = np.sum(np.abs(bpsk_signal) ** 2)
E_freq = np.sum(np.abs(fft_vals) ** 2) / N_samples

print("Parseval's Theorem Verification:")
print(f"  Time-Domain Energy: {E_time:.6f}")
print(f"  Frequency-Domain Energy: {E_freq:.6f}")
print(f"  Absolute Difference: {abs(E_time - E_freq):.2e}")

# Plot PSD
plt.figure(figsize=(12, 6))
plt.plot(freq_shifted / 1000, psd_db, color="#4b0082", linewidth=1.5, label="Simulated BPSK PSD")
plt.axvline(x=fc/1000, color="black", linestyle="--", alpha=0.5, label=f"Carrier Frequency (fc = {fc/1000:.0f} kHz)")

# Highlight null-to-null bandwidth
f_null_low = (fc - Rb) / 1000
f_null_high = (fc + Rb) / 1000
plt.axvline(x=f_null_low, color="#d62728", linestyle=":", linewidth=2, label=f"First Nulls at $f_c \\pm R_b$")
plt.axvline(x=f_null_high, color="#d62728", linestyle=":", linewidth=2)
plt.axvspan(f_null_low, f_null_high, color="#d62728", alpha=0.1, label=f"Null-to-Null Bandwidth = 2*$R_b$ = {2*Rb/1000:.1f} kHz")

plt.title("Layer 2: Power Spectral Density (PSD) and Null-to-Null Bandwidth", fontsize=12, fontweight="bold")
plt.xlabel("Frequency (kHz)", fontsize=11)
plt.ylabel("PSD (dB/Hz)", fontsize=11)
plt.xlim([(fc - 4 * Rb) / 1000, (fc + 4 * Rb) / 1000])
plt.ylim([np.max(psd_db) - 45, np.max(psd_db) + 3])
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(fontsize=9, loc="upper right")
plt.tight_layout()
plt.savefig("plots/layer2_spectrum.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer2_spectrum.png\n")


# =============================================================================
# LAYER 3: LTI CHANNEL & MATCHED FILTER (CO3)
# =============================================================================
print("--- Layer 3: LTI Channel & Matched Filter ---")
np.random.seed(10)
N_bits_mf = 10
bits_mf = np.random.randint(0, 2, N_bits_mf)
symbols_mf = 2 * bits_mf - 1

# Generate the modulated transmitter signal
t_mf = np.arange(0, N_bits_mf * Tb, 1 / fs)
tx_signal_mf = np.zeros_like(t_mf)
for k, sym in enumerate(symbols_mf):
    idx = range(k * samples_per_bit, (k + 1) * samples_per_bit)
    tx_signal_mf[idx] = sym * np.cos(2 * np.pi * fc * t_mf[idx])

# Add AWGN noise at Eb/N0 = 5 dB
EbN0_db_mf = 5
Eb_val = Tb / 2
N0_val = Eb_val / (10 ** (EbN0_db_mf / 10.0))
sigma_noise = np.sqrt((N0_val / 2.0) * fs)
noise_mf = np.random.normal(0, sigma_noise, len(t_mf))
rx_signal_mf = tx_signal_mf + noise_mf

# Implement correlator
correlator_output = np.zeros_like(t_mf)
sampling_points = []
sampled_outputs = []
ref_carrier = np.cos(2 * np.pi * fc * t_mf)

for k in range(N_bits_mf):
    idx = np.arange(k * samples_per_bit, (k + 1) * samples_per_bit)
    running_sum = 0.0
    for i in idx:
        running_sum += rx_signal_mf[i] * ref_carrier[i] * (1 / fs)
        correlator_output[i] = running_sum
    sampling_points.append(idx[-1])
    sampled_outputs.append(correlator_output[idx[-1]])

# Plot waveforms
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
axes[0].plot(t_mf * 1000, tx_signal_mf, color="#2ca02c", linewidth=2)
axes[0].set_title("Layer 3: Transmitted Signal (10 bits)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Tx Signal (V)")
axes[0].grid(True, linestyle=":", alpha=0.6)
for k in range(N_bits_mf):
    axes[0].text((k + 0.35) * Tb * 1000, 1.2, f"Bit {bits_mf[k]}", fontsize=10, fontweight="bold", color="#1a5f1a")

axes[1].plot(t_mf * 1000, rx_signal_mf, color="#ff7f0e", linewidth=1)
axes[1].set_title(f"Received Signal + AWGN ($E_b/N_0$ = {EbN0_db_mf} dB)", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Rx Signal (V)")
axes[1].grid(True, linestyle=":", alpha=0.6)

axes[2].plot(t_mf * 1000, correlator_output, color="#1f77b4", linewidth=2, label="Correlator Output")
axes[2].scatter(t_mf[sampling_points] * 1000, sampled_outputs, color="#d62728", zorder=5, s=70, label="Decision Sampling Points ($k \\cdot T_b$)")
axes[2].axhline(0, color="black", linestyle="--", linewidth=1)
axes[2].set_xlabel("Time (ms)", fontsize=11)
axes[2].set_ylabel("Output (V)")
axes[2].grid(True, linestyle=":", alpha=0.6)
axes[2].legend(fontsize=10, loc="lower right")

for k, (idx, val) in enumerate(zip(sampling_points, sampled_outputs)):
    dec_bit = 1 if val >= 0 else 0
    color = "green" if dec_bit == bits_mf[k] else "red"
    axes[2].text(t_mf[idx] * 1000 - 0.25, val + (0.00015 if val >= 0 else -0.00025), f"Dec: {dec_bit}", fontsize=10, fontweight="bold", color=color)

plt.tight_layout()
plt.savefig("plots/layer3_correlator.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer3_correlator.png\n")


# =============================================================================
# LAYER 4: ROOT RAISED COSINE (RRC) FIR MATCHED FILTER (CO4)
# =============================================================================
print("--- Layer 4: Root Raised Cosine (RRC) FIR Matched Filter ---")
def rrc_impulse_response(alpha, Tb, fs, span):
    samples_per_bit = int(fs * Tb)
    n = np.arange(-span * samples_per_bit // 2, span * samples_per_bit // 2 + 1)
    t = n / fs
    h = np.zeros_like(t, dtype=float)
    
    for i, ni in enumerate(n):
        if ni == 0:
            h[i] = (1.0 / np.sqrt(Tb)) * (1.0 - alpha + (4.0 * alpha / np.pi))
        elif np.isclose(abs(ni), Tb * fs / (4.0 * alpha)):
            term1 = np.sin(np.pi / (4.0 * alpha)) * (1.0 + 2.0 / np.pi)
            term2 = np.cos(np.pi / (4.0 * alpha)) * (1.0 - 2.0 / np.pi)
            h[i] = (alpha / np.sqrt(2.0 * Tb)) * (term1 + term2)
        else:
            x = ni / (fs * Tb)
            num = np.cos((1.0 + alpha) * np.pi * x) + np.sin((1.0 - alpha) * np.pi * x) / (4.0 * alpha * x)
            den = 1.0 - (4.0 * alpha * x) ** 2
            h[i] = (4.0 * alpha / (np.pi * np.sqrt(Tb))) * (num / den)
            
    # Normalize energy to 1
    h_normalized = h / np.sqrt(np.sum(h ** 2))
    return t, h_normalized

alpha_rrc = 0.35
span_rrc = 10
t_rrc, h_rrc = rrc_impulse_response(alpha_rrc, Tb, fs, span_rrc)

# Rectangular filter
t_rect = np.arange(0, samples_per_bit) / fs
h_rect = np.ones(samples_per_bit) / np.sqrt(samples_per_bit)

# Plot impulse responses
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].plot(t_rrc * 1000, h_rrc, color="#008080", linewidth=2.5)
axes[0].title.set_text(f"RRC Filter Impulse Response $h_{{RRC}}[n]$\n($\\alpha$ = {alpha_rrc}, span = {span_rrc} symbols)")
axes[0].set_xlabel("Time Offset (ms)", fontsize=11)
axes[0].set_ylabel("Normalized Amplitude", fontsize=11)
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].step(t_rect * 1000, h_rect, where="post", color="#000080", linewidth=2.5)
axes[1].title.set_text("Rectangular Filter Impulse Response $h_{{rect}}[n]$\n(1 Symbol duration)")
axes[1].set_xlabel("Time (ms)", fontsize=11)
axes[1].set_ylabel("Normalized Amplitude", fontsize=11)
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("plots/layer4_filters.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer4_filters.png\n")


# =============================================================================
# LAYER 5: BER DERIVATION & MONTE CARLO SIMULATION (CO5)
# =============================================================================
print("--- Layer 5: BER Derivation & Monte Carlo Simulation ---")
N_bits = 100000
np.random.seed(12345)
bits = np.random.randint(0, 2, N_bits)
symbols = 2 * bits - 1

# Upsample
M = samples_per_bit
upsampled = np.zeros(N_bits * M)
upsampled[::M] = symbols

# TX Filtering
tx_rrc = np.convolve(upsampled, h_rrc, mode='full')
tx_rect = np.convolve(upsampled, h_rect, mode='full')

EbN0_dBs = np.arange(-2, 13, 2)
ber_rrc = []
ber_rect = []
ber_theoretical = []

print("Starting Monte Carlo loops (N = 100,000 bits)...")
for EbN0_dB in EbN0_dBs:
    EbN0_linear = 10 ** (EbN0_dB / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * EbN0_linear))
    
    # RRC simulation
    noise_rrc = np.random.normal(0, sigma, len(tx_rrc))
    rx_rrc = tx_rrc + noise_rrc
    rx_rrc_filtered = np.convolve(rx_rrc, h_rrc, mode='full')
    delay_rrc = span_rrc * M
    sampled_rrc = rx_rrc_filtered[delay_rrc : delay_rrc + N_bits * M : M]
    decisions_rrc = np.where(sampled_rrc >= 0, 1, 0)
    ber_rrc.append(np.mean(decisions_rrc != bits))
    
    # Rectangular simulation
    noise_rect = np.random.normal(0, sigma, len(tx_rect))
    rx_rect = tx_rect + noise_rect
    rx_rect_filtered = np.convolve(rx_rect, h_rect, mode='full')
    delay_rect = M - 1
    sampled_rect = rx_rect_filtered[delay_rect : delay_rect + N_bits * M : M]
    decisions_rect = np.where(sampled_rect >= 0, 1, 0)
    ber_rect.append(np.mean(decisions_rect != bits))
    
    # Theoretical
    ber_theoretical.append(0.5 * erfc(np.sqrt(EbN0_linear)))
    
    print(f"  Eb/N0 = {EbN0_dB:2d} dB | Simulated RRC BER: {ber_rrc[-1]:.6f} | Simulated Rect BER: {ber_rect[-1]:.6f} | Theoretical BER: {ber_theoretical[-1]:.6f}")

# Plot BER curves
plt.figure(figsize=(10, 7))
plt.semilogy(EbN0_dBs, ber_theoretical, 'k-', linewidth=2.5, label="Theoretical BPSK")
plt.semilogy(EbN0_dBs, ber_rrc, 'o--', color="#008080", markersize=8, markeredgecolor='k', label="Simulated RRC MF")
plt.semilogy(EbN0_dBs, ber_rect, 's:', color="#000080", markersize=8, markeredgecolor='k', label="Simulated Rectangular MF")
plt.title("Layer 5: Bit Error Rate (BER) Comparison", fontsize=12, fontweight="bold")
plt.xlabel("Eb/N0 (dB)", fontsize=11)
plt.ylabel("Bit Error Rate (BER)", fontsize=11)
plt.grid(True, which="both", linestyle=":", alpha=0.6)
plt.ylim([1e-6, 1])
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("plots/layer5_ber.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer5_ber.png")

# Generate Received signals at Eb/N0 = 15 dB for a clean eye diagram
sigma_eye = np.sqrt(1.0 / (2.0 * 10**(15/10.0)))
rx_rrc_eye = tx_rrc + np.random.normal(0, sigma_eye, len(tx_rrc))
rx_rrc_filtered_eye = np.convolve(rx_rrc_eye, h_rrc, mode='full')

rx_rect_eye = tx_rect + np.random.normal(0, sigma_eye, len(tx_rect))
rx_rect_filtered_eye = np.convolve(rx_rect_eye, h_rect, mode='full')

# Eye Diagram Plot
num_traces = 100
start_symbol = 50
t_eye = np.arange(-M, M) / fs * 1000 # ms

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for k in range(start_symbol, start_symbol + num_traces):
    center_idx = k * M + delay_rrc
    trace = rx_rrc_filtered_eye[center_idx - M : center_idx + M]
    axes[0].plot(t_eye, trace, color="teal", alpha=0.25)
axes[0].axvline(0, color="red", linestyle=":", alpha=0.7, label="Sampling Instant (t=0)")
axes[0].title.set_text("Eye Diagram - RRC Matched Filter\n(Symmetric Cosine Transitions)")
axes[0].set_xlabel("Time Relative to Sampling Instant (ms)", fontsize=11)
axes[0].set_ylabel("Matched Filter Output (V)", fontsize=11)
axes[0].grid(True, linestyle=":", alpha=0.5)
axes[0].legend(loc="lower right")

for k in range(start_symbol, start_symbol + num_traces):
    center_idx = k * M + delay_rect
    trace = rx_rect_filtered_eye[center_idx - M : center_idx + M]
    axes[1].plot(t_eye, trace, color="navy", alpha=0.25)
axes[1].axvline(0, color="red", linestyle=":", alpha=0.7, label="Sampling Instant (t=0)")
axes[1].title.set_text("Eye Diagram - Rectangular Matched Filter\n(Linear Triangular Transitions)")
axes[1].set_xlabel("Time Relative to Sampling Instant (ms)", fontsize=11)
axes[1].set_ylabel("Matched Filter Output (V)", fontsize=11)
axes[1].grid(True, linestyle=":", alpha=0.5)
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig("plots/layer5_eye.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer5_eye.png\n")


# =============================================================================
# LAYER 6: SHANNON CAPACITY & SHANNON GAP ANALYSIS (CO6)
# =============================================================================
print("--- Layer 6: Shannon Capacity & Shannon Gap Analysis ---")
EbN0_db_range = np.linspace(-5, 20, 500)
EbN0_lin_range = 10 ** (EbN0_db_range / 10.0)

# Calculate capacities
B_rrc = (Rb / 2.0) * (1.0 + alpha_rrc)
snr_rrc = EbN0_lin_range * (Rb / B_rrc)
C_rrc = B_rrc * np.log2(1.0 + snr_rrc)

B_rect = Rb
snr_rect = EbN0_lin_range * (Rb / B_rect)
C_rect = B_rect * np.log2(1.0 + snr_rect)

# Plot Shannon Capacity
plt.figure(figsize=(10, 6))
plt.plot(EbN0_db_range, C_rrc, color="teal", linewidth=2.5, label=f"Shannon Capacity (RRC, B={B_rrc:.0f} Hz)")
plt.plot(EbN0_db_range, C_rect, color="navy", linewidth=2.5, linestyle="--", label=f"Shannon Capacity (Rect, B={B_rect:.0f} Hz)")
plt.axhline(Rb, color="red", linestyle=":", linewidth=2, label=f"Target Bit Rate (Rb = {Rb} bps)")
plt.title("Layer 6: Shannon Capacity vs Eb/N0", fontsize=12, fontweight="bold")
plt.xlabel("Eb/N0 (dB)", fontsize=11)
plt.ylabel("Capacity (bps)", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(fontsize=10, loc="upper left")
plt.tight_layout()
plt.savefig("plots/layer6_capacity.png", dpi=150)
plt.show()
plt.close()
print("Saved: plots/layer6_capacity.png")

# Shannon Gaps calculation
EbN0_target_lin = erfcinv(2e-5) ** 2
EbN0_target_db = 10 * np.log10(EbN0_target_lin)

# Gaps
eta_rrc = Rb / B_rrc
EbN0_limit_rrc_lin = (2 ** eta_rrc - 1) / eta_rrc
EbN0_limit_rrc_db = 10 * np.log10(EbN0_limit_rrc_lin)
gap_rrc = EbN0_target_db - EbN0_limit_rrc_db

eta_rect = Rb / B_rect
EbN0_limit_rect_lin = (2 ** eta_rect - 1) / eta_rect
EbN0_limit_rect_db = 10 * np.log10(EbN0_limit_rect_lin)
gap_rect = EbN0_target_db - EbN0_limit_rect_db

# Simulated values at 6 dB
idx_6db = np.where(EbN0_dBs == 6)[0][0]
sim_ber_rrc_6db = ber_rrc[idx_6db]
sim_ber_rect_6db = ber_rect[idx_6db]

print("\n" + "+" + "-"*74 + "+")
print(f"| {'Filter Type':^30} | {'BER at 6 dB':^18} | {'Shannon Gap (dB)':^18} |")
print("+" + "-"*74 + "+")
print(f"| {'RRC Matched Filter':<30} | {sim_ber_rrc_6db:^18.6f} | {gap_rrc:^18.2f} |")
print(f"| {'Rectangular Matched Filter':<30} | {sim_ber_rect_6db:^18.6f} | {gap_rect:^18.2f} |")
print("+" + "-"*74 + "+\n")


# =============================================================================
# PROJECT SUMMARY REPORT
# =============================================================================
print("=================== PROJECT VERIFICATION REPORT ===================")
ber_diffs = [abs(ber_rrc[i] - ber_theoretical[i]) / ber_theoretical[i] for i in range(len(EbN0_dBs)) if ber_theoretical[i] > 1e-4]
max_ber_diff = np.max(ber_diffs) if len(ber_diffs) > 0 else 0
ber_ok = max_ber_diff < 0.20
print(f"- BER curves within 20% of theoretical?     {'YES' if ber_ok else 'NO'} (Max error: {max_ber_diff:.2%})")
print(f"- Shannon gap computed?                   {'YES'} (RRC: {gap_rrc:.2f} dB, Rect: {gap_rect:.2f} dB)")
print(f"- Eye diagram plotted?                    {'YES'}")
print(f"- RRC vs rectangular comparison done?      {'YES'}")
print(f"- All 6 layers implemented?                {'YES'}")
print("===================================================================")
