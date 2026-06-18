import numpy as np
from scipy.special import erfc

# Parameters
fs = 100000
fc = 10000
Rb = 1000
Tb = 1 / Rb
M = int(fs * Tb)

# Let's generate a small number of bits first to test alignment
N = 1000
np.random.seed(42)
bits = np.random.randint(0, 2, N)
symbols = 2 * bits - 1

# 1. RRC Filter Implementation
alpha = 0.35
span = 10
n_rrc = np.arange(-span * M // 2, span * M // 2 + 1)
t_rrc = n_rrc / fs
h_rrc = np.zeros_like(t_rrc, dtype=float)

for i, ni in enumerate(n_rrc):
    if ni == 0:
        h_rrc[i] = (1.0 / np.sqrt(Tb)) * (1.0 - alpha + (4.0 * alpha / np.pi))
    elif np.isclose(abs(ni), Tb * fs / (4.0 * alpha)):
        term1 = np.sin(np.pi / (4.0 * alpha)) * (1.0 + 2.0 / np.pi)
        term2 = np.cos(np.pi / (4.0 * alpha)) * (1.0 - 2.0 / np.pi)
        h_rrc[i] = (alpha / np.sqrt(2.0 * Tb)) * (term1 + term2)
    else:
        x = ni / (fs * Tb)
        num = np.cos((1.0 + alpha) * np.pi * x) + np.sin((1.0 - alpha) * np.pi * x) / (4.0 * alpha * x)
        den = 1.0 - (4.0 * alpha * x) ** 2
        h_rrc[i] = (4.0 * alpha / (np.pi * np.sqrt(Tb))) * (num / den)

# Normalize RRC filter to unit energy
h_rrc = h_rrc / np.sqrt(np.sum(h_rrc**2))

# 2. Rectangular Filter Implementation
h_rect = np.ones(M) / np.sqrt(M)

# --- Simulate RRC ---
# Upsample
upsampled = np.zeros(N * M)
upsampled[::M] = symbols

# TX RRC Filtering (pulse shaping)
tx_rrc = np.convolve(upsampled, h_rrc, mode='full')

# RX RRC Filtering (matched filtering)
rx_rrc = np.convolve(tx_rrc, h_rrc, mode='full')

# Sampling point for RRC:
# Delay is 2 * L_half = span * M
delay_rrc = span * M
sampled_rrc = rx_rrc[delay_rrc : delay_rrc + N * M : M]

# Decisions
decisions_rrc = np.where(sampled_rrc >= 0, 1, 0)
errors_rrc = np.sum(decisions_rrc != bits)
print(f"RRC Noise-Free Errors: {errors_rrc} out of {N}")

# --- Simulate Rectangular ---
# TX Rectangular Filtering
tx_rect = np.convolve(upsampled, h_rect, mode='full')

# RX Rectangular Filtering
rx_rect = np.convolve(tx_rect, h_rect, mode='full')

# Sampling point for Rectangular:
# Since h_rect has length M, and its peak is at the end (index M-1).
# Total delay is M - 1
delay_rect = M - 1
# Wait! Let's check if the sampling points should be k*M + delay_rect
sampled_rect = rx_rect[delay_rect : delay_rect + N * M : M]

# Decisions
decisions_rect = np.where(sampled_rect >= 0, 1, 0)
errors_rect = np.sum(decisions_rect != bits)
print(f"Rectangular Noise-Free Errors: {errors_rect} out of {N}")

# Let's print some sample values of the received and sampled signals to see if they are close to 1
print(f"First 5 sampled RRC values (should be close to 1 or -1): {sampled_rrc[:5]}")
print(f"First 5 symbols: {symbols[:5]}")
print(f"First 5 sampled Rect values: {sampled_rect[:5]}")
