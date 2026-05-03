# --- parameters (edit these) ---
SNR_DB = 20.0
TARGET_RANGE = 40.0  # metres
TARGET_VELOCITY = 0.0 # m/s
TARGET_RCS = 1.0
# --------------------------------

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.radar_params import RadarParams
from src.chirp import generate_chirp
from src.channel import simulate_targets
from src.processing import dechirp, range_fft, range_axis

if __name__ == "__main__":
    params = RadarParams()
    
    # Generate single TX chirp
    tx = generate_chirp(params)
    
    # Simulate RX
    targets = [{'range': TARGET_RANGE, 'velocity': TARGET_VELOCITY, 'rcs': TARGET_RCS}]
    rx = simulate_targets(tx, targets, params, snr_db=SNR_DB)
    
    # Processing pipeline
    beat = dechirp(rx, tx)
    spec = range_fft(beat, params)
    r_axis = range_axis(params)
    
    # Convert to dB
    spec_db = 20 * np.log10(np.abs(spec) + 1e-9)
    
    # Find peak
    peak_idx = np.argmax(np.abs(spec))
    measured_range = r_axis[peak_idx]
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(r_axis, spec_db, linewidth=1.5)
    plt.axvline(measured_range, color='red', linestyle='--', alpha=0.7)
    
    plt.annotate(
        f"Measured Range: {measured_range:.2f} m\nExp. Res: {params.range_res:.2f} m",
        xy=(measured_range, spec_db[peak_idx]),
        xytext=(measured_range + 5, spec_db[peak_idx] - 10),
        arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8)
    )
    
    plt.title('Single Target Range Profile')
    plt.xlabel('Range (m)')
    plt.ylabel('Magnitude (dB)')
    
    # Zoom in to see the peak clearly
    plt.xlim(0, 100)
    plt.ylim(np.max(spec_db) - 60, np.max(spec_db) + 5)
    plt.grid(True)
    
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'range_profile.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print("Saved to plots/range_profile.png")
