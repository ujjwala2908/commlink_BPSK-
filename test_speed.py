import time
import numpy as np

N = 100000
M = 100
span = 10
L = span * M + 1

print("Generating random bits...")
bits = np.random.randint(0, 2, N)
symbols = 2 * bits - 1

print("Upsampling...")
upsampled = np.zeros(N * M)
upsampled[::M] = symbols

print("Generating filter...")
h = np.random.randn(L)

print("Starting convolution speed test...")
t0 = time.time()
out = np.convolve(upsampled, h, mode='full')
t1 = time.time()
print(f"Convolution completed in {t1 - t0:.4f} seconds. Output length: {len(out)}")
