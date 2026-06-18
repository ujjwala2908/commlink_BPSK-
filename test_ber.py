import numpy as np
from scipy.special import erfc

# Parameters
fs = 100000
fc = 10000
Rb = 1000
Tb = 1 / Rb
M = int(fs * Tb)

# Generate bits
N = 100000
np.random.seed(42)
bits = np.random.randint(0, 2, N)
symbols = 2 * bits - 1

# Filters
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
h_rrc = h_rrc / np.sqrt(np.sum(h_rrc**2))

h_rect = np.ones(M) / np.sqrt(M)

# Upsample
upsampled = np.zeros(N * M)
upsampled[::M] = symbols

# TX signals
tx_rrc = np.convolve(upsampled, h_rrc, mode='full')
tx_rect = np.convolve(upsampled, h_rect, mode='full')

# Target Eb/N0 values in dB
EbN0_dBs = [0, 4, 8]

for EbN0_dB in EbN0_dBs:
    EbN0_linear = 10 ** (EbN0_dB / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * EbN0_linear))
    
    # 1. RRC simulation
    noise_rrc = np.random.normal(0, sigma, len(tx_rrc))
    rx_rrc = tx_rrc + noise_rrc
    rx_rrc_filtered = np.convolve(rx_rrc, h_rrc, mode='full')
    delay_rrc = span * M
    sampled_rrc = rx_rrc_filtered[delay_rrc : delay_rrc + N * M : M]
    decisions_rrc = np.where(sampled_rrc >= 0, 1, 0)
    ber_rrc = np.mean(decisions_rrc != bits)
    
    # 2. Rect simulation
    noise_rect = np.random.normal(0, sigma, len(tx_rect))
    rx_rect = tx_rect + noise_rect
    rx_rect_filtered = np.convolve(rx_rect, h_rect, mode='full')
    delay_rect = M - 1
    sampled_rect = rx_rect_filtered[delay_rect : delay_rect + N * M : M]
    decisions_rect = np.where(sampled_rect >= 0, 1, 0)
    ber_rect = np.mean(decisions_rect != bits)
    
    # Theoretical
    ber_theory = 0.5 * erfc(np.sqrt(EbN0_linear))
    
    print(f"Eb/N0 = {EbN0_dB} dB:")
    print(f"  Theoretical BER: {ber_theory:.6f}")
    print(f"  Simulated RRC BER: {ber_rrc:.6f} (Diff: {abs(ber_rrc - ber_theory)/ber_theory:.2%})")
    print(f"  Simulated Rect BER: {ber_rect:.6f} (Diff: {abs(ber_rect - ber_theory)/ber_theory:.2%})")
