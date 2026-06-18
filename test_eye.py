import numpy as np

# Parameters
fs = 100000
fc = 10000
Rb = 1000
Tb = 1 / Rb
M = int(fs * Tb)
N = 1000

bits = np.random.randint(0, 2, N)
symbols = 2 * bits - 1
upsampled = np.zeros(N * M)
upsampled[::M] = symbols

# RRC filter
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

# TX & RX
tx_rrc = np.convolve(upsampled, h_rrc, mode='full')
# Add a bit of noise (say, Eb/N0 = 15 dB)
EbN0_linear = 10 ** (15 / 10.0)
sigma = np.sqrt(1.0 / (2.0 * EbN0_linear))
noise = np.random.normal(0, sigma, len(tx_rrc))
rx_rrc = tx_rrc + noise
rx_rrc_filtered = np.convolve(rx_rrc, h_rrc, mode='full')

delay_rrc = span * M

# Now extract eye diagram traces
# We want 100 traces
num_traces = 100
start_bit = 100 # skip initial transient
t_trace = np.arange(-M, M) / fs # 2 symbol periods

traces_rrc = []
for k in range(start_bit, start_bit + num_traces):
    center_idx = k * M + delay_rrc
    trace = rx_rrc_filtered[center_idx - M : center_idx + M]
    traces_rrc.append(trace)

print(f"Extracted {len(traces_rrc)} traces. Trace length: {len(traces_rrc[0])}")
print("Successful!")
