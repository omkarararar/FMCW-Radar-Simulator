# FMCW Radar Signal Processing Simulator

This repository contains a complete, from-scratch Python simulation of a Frequency-Modulated Continuous-Wave (FMCW) radar system's signal processing pipeline. It is a simulation-only project designed to demonstrate the fundamental DSP concepts of FMCW radar, including complex baseband chirp generation, channel delay and Doppler effects, 2D FFT range-Doppler processing, and Cell-Averaging Constant False Alarm Rate (CA-CFAR) detection. This project serves as a portfolio piece for RF and radar engineering roles, prioritizing readable, mathematically defensible code without reliance on high-level radar simulation libraries.

## Theory & Key Equations

FMCW radars measure range by transmitting a signal whose frequency linearly sweeps over time (a chirp). When this signal echoes off a target, it is delayed by the round-trip time. Mixing the received echo with the transmitted signal produces a "beat" signal with a constant frequency proportional to the target's range. 

* **Beat Frequency**: $f_{beat} = \frac{2 B R}{c T_{chirp}}$
  The beat frequency is directly proportional to target range $R$. Here, $B$ is the chirp bandwidth, $T_{chirp}$ is the chirp duration, and $c$ is the speed of light.
  
* **Range Resolution**: $\Delta R = \frac{c}{2B}$
  The ability to distinguish between two closely spaced targets in range is determined solely by the sweeping bandwidth $B$.

* **Velocity Resolution**: $\Delta v = \frac{c}{2 f_c N_{chirps} T_{chirp}}$
  Velocity is measured by observing the slow-time phase change across multiple chirps in a frame. The resolution depends on the carrier frequency $f_c$ and the total observation time of the frame ($N_{chirps} \times T_{chirp}$).

* **Radar Range Equation (Simplified)**: $SNR \propto \frac{1}{R^4}$
  The received signal power drops off with the fourth power of the target's distance $R$.

## Repository Structure

```
fmcw-radar-sim/
├── src/
│   ├── chirp.py          # Complex FMCW chirp signal generation
│   ├── channel.py        # Target echo and AWGN simulation
│   ├── processing.py     # Dechirp, 1D Range FFT, 2D Range-Doppler Map
│   ├── cfar.py           # 2D Cell-Averaging CFAR detector
│   └── radar_params.py   # Central dataclass for system specifications
├── scripts/
│   ├── run_chirp_inspect.py     # Plots the instantaneous baseband frequency of the TX chirp
│   ├── run_range_profile.py     # Simulates a single target and plots the 1D range profile
│   ├── run_range_doppler.py     # Simulates multiple targets and plots a 2D map with CFAR detections
│   └── run_resolution_study.py  # Plots empirical resolution vs system parameters
├── tests/
│   ├── test_range_res.py        # Verifies simulated range resolution against theoretical c/(2B)
│   ├── test_vel_res.py          # Verifies simulated velocity resolution
│   └── test_cfar_pfa.py         # Verifies the CFAR empirical false alarm rate matches the target PFA
├── plots/                       # Auto-generated output figures
└── requirements.txt             # Project dependencies
```

## How to Run

### Setup
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running Simulation Scripts
Each script is standalone. You can run them directly from the terminal to generate and save plots into the `plots/` directory:

```bash
python scripts/run_chirp_inspect.py
python scripts/run_range_profile.py
python scripts/run_range_doppler.py
python scripts/run_resolution_study.py
```

You can edit the constants at the top of each script to tweak target parameters like range, velocity, RCS, and SNR.

### Running Tests
The test suite verifies the mathematical correctness of the processing pipeline.
```bash
pytest tests/ -v
```

## Results

*The following plots are generated automatically by running the scripts above.*

### Single Target Range Profile
![Range Profile](plots/range_profile.png)
*Shows the 1D range FFT output for a single target, verifying the expected peak and resolution cell.*

### Range-Doppler Map with CFAR Overlay
![Range-Doppler Map](plots/range_doppler.png)
*Shows the 2D Range-Doppler heatmap with white circle markers indicating the locations of targets detected by the 2D CA-CFAR algorithm.*

### Parameter Resolution Study
![Resolution Study](plots/resolution_study.png)
*Plots the system's theoretical and simulated resolution curves against varying bandwidth and chirp counts.*

## Limitations vs Real Hardware

This simulation is intentionally idealized to focus on core DSP algorithms. In a physical radar system, the following non-ideal effects would also need to be considered and mitigated:

1. **Hardware Imperfections**: We assume perfectly linear frequency sweeps. Real VCOs/PLLs exhibit non-linearities requiring pre-distortion or digital compensation. Phase noise from the local oscillator is also neglected.
2. **Antenna Patterns**: The simulation uses a generic "RCS" scalar. It does not model the 3D antenna radiation pattern, multi-path fading, or elevation/azimuth angle-of-arrival (which would require a MIMO array simulation).
3. **ADC Limitations**: We assume ideal complex sampling with infinite dynamic range. Real ADCs introduce quantization noise, clipping, and anti-aliasing filter roll-offs.
4. **Clutter**: We model targets in pure AWGN. Real environments contain heavy ground clutter and interference from other RF sources, which requires moving target indication (MTI) filtering and more advanced CFAR variants (like OS-CFAR or CAGO-CFAR).
