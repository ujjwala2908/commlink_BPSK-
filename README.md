[README.md](https://github.com/user-attachments/files/29120576/README.md)
# CommLink-BPSK | Advanced Matched Filter (RRC)

A comprehensive 6-layer communication system simulation implementing BPSK (Binary Phase Shift Keying) with Root Raised Cosine (RRC) matched filtering for the **Mathematics for Communication Systems (MFCS)** course project.

## Project Overview

This project simulates a complete digital communication system pipeline from signal generation through performance analysis. It demonstrates fundamental communication theory concepts using BPSK modulation, matched filtering, and error rate analysis.

### Key Features
- **6-Layer Architecture**: Modular design covering signal representation to Shannon capacity analysis
- **Advanced Filtering**: Root Raised Cosine (RRC) FIR matched filter implementation
- **Performance Metrics**: BER (Bit Error Rate) derivation with Monte Carlo simulation
- **Visualization**: Comprehensive plots saved as image files for analysis
- **Jupyter & Script Support**: Available as both Python script and Jupyter Notebook

## System Architecture

The simulation implements 6 course outcomes (CO):

| Layer | Title | Description |
|-------|-------|-------------|
| **CO1** | Signal Representation | BPSK modulation and baseband/passband signal generation |
| **CO2** | Fourier Transform & Spectrum Analysis | FFT and frequency domain analysis of transmitted signals |
| **CO3** | LTI Channel & Matched Filter | Channel simulation and basic matched filtering |
| **CO4** | Root Raised Cosine (RRC) FIR Filter | Advanced matched filter implementation with RRC impulse response |
| **CO5** | BER Derivation & Monte Carlo Simulation | Theoretical and simulated bit error rate analysis |
| **CO6** | Shannon Capacity & Shannon Gap | Information theory limits and system performance comparison |

## Project Files

| File | Purpose |
|------|---------|
| `CommLink_BPSK_Batch8.py` | Main standalone Python implementation |
| `CommLink_BPSK_Batch8.ipynb` | Jupyter Notebook version with detailed explanations |
| `test_ber.py` | Bit Error Rate testing utilities |
| `test_eye.py` | Eye diagram generation and analysis |
| `test_simulation.py` | System simulation test suite |
| `test_speed.py` | Performance and speed benchmarking |
| `run_notebook_test.py` | Automated Jupyter Notebook execution |
| `generate_notebook.py` | Utility to generate notebook from script |
| `plots/` | Directory for all generated output plots |

## System Parameters

Default simulation parameters:

```
Sampling Frequency (fs)  = 100,000 Hz
Carrier Frequency (fc)   = 10,000 Hz
Bit Rate (Rb)            = 1,000 bps
Bit Period (Tb)          = 0.001 s
Samples per Bit (M)      = 100
```

## Requirements

- Python 3.7+
- NumPy
- SciPy
- Matplotlib
- Jupyter (for notebook execution)

### Installation

```bash
pip install numpy scipy matplotlib jupyter
```

## Usage

### Running the Script

```bash
python CommLink_BPSK_Batch8.py
```

This will generate all simulation layers and save plots to the `plots/` directory.

### Running the Jupyter Notebook

```bash
jupyter notebook CommLink_BPSK_Batch8.ipynb
```

### Running Tests

```bash
# Run BER analysis
python test_ber.py

# Generate eye diagrams
python test_eye.py

# Run full system simulation
python test_simulation.py

# Benchmark performance
python test_speed.py
```

## Output

The simulation generates the following outputs:

1. **Signal Plots**: Time-domain and frequency-domain representations
2. **Modulated Signals**: BPSK baseband and passband waveforms
3. **Channel Effects**: Distorted signal visualization
4. **Filtered Signals**: RRC matched filter output
5. **Eye Diagrams**: Signal quality assessment at sampling instants
6. **BER Curves**: Theoretical vs. simulated error rates
7. **Capacity Analysis**: Shannon capacity and gap metrics

All plots are saved to the `plots/` directory as image files.

## Key Concepts

### BPSK Modulation
Maps binary bits to phase shifts (0° and 180°) of a carrier signal.

### Root Raised Cosine (RRC) Filter
Implements a matched filter with raised cosine frequency response to minimize ISI (Inter-Symbol Interference) while maximizing SNR.

### Bit Error Rate (BER)
Theoretical Q-function based calculation compared against Monte Carlo simulation results.

### Shannon Capacity
Maximum information rate achievable over the channel, compared with system performance.

## Course Context

This project is part of the **Mathematics for Communication Systems** course, demonstrating practical applications of:
- Signal processing and filtering
- Fourier analysis
- Probability and statistics
- Information theory
- Numerical simulation

## Authors & Attribution

MFCS Course Project - Batch 8  
Advanced Communication Systems Simulation

## License

Academic use - Course project

---

For questions or modifications, refer to the inline documentation in `CommLink_BPSK_Batch8.py`.
