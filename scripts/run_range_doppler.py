# --- parameters (edit these) ---
SNR_DB = 20.0

# Target A
TARGET_A_RANGE = 30.0    # m
TARGET_A_VELOCITY = 5.0  # m/s
TARGET_A_RCS = 1.0

# Target B
TARGET_B_RANGE = 55.0    # m
TARGET_B_VELOCITY = -3.0 # m/s
TARGET_B_RCS = 0.6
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
from src.processing import range_doppler_map
from src.cfar import ca_cfar_2d

if __name__ == "__main__":
    params = RadarParams()
    
    # 1. Generate TX frame (N_chirps rows)
    tx_single = generate_chirp(params)
    tx_frame = np.tile(tx_single, (params.N_chirps, 1))
    
    # 2. Simulate RX frame with targets
    targets = [
        {'range': TARGET_A_RANGE, 'velocity': TARGET_A_VELOCITY, 'rcs': TARGET_A_RCS},
        {'range': TARGET_B_RANGE, 'velocity': TARGET_B_VELOCITY, 'rcs': TARGET_B_RCS}
    ]
    rx_frame = simulate_targets(tx_frame, targets, params, snr_db=SNR_DB)
    
    # 3. Process Range-Doppler Map
    rd_map_db, r_axis, v_axis = range_doppler_map(rx_frame, tx_frame, params)
    
    # 4. CFAR Detection
    # ca_cfar_2d expects linear power
    rd_map_linear = 10 ** (rd_map_db / 10.0)
    
    # We use a slightly higher PFA or smaller guard cells if needed, 
    # but defaults (pfa=1e-4) usually work well for SNR=20dB.
    detections = ca_cfar_2d(rd_map_linear, pfa=1e-4)
    
    # Get coordinates of detections
    # rd_map shape is (N_doppler, N_range)
    # So axis 0 is velocity, axis 1 is range
    det_dop_idx, det_rng_idx = np.where(detections)
    
    det_v = v_axis[det_dop_idx]
    det_r = r_axis[det_rng_idx]
    
    # 5. Plotting
    plt.figure(figsize=(10, 8))
    
    # Note: imshow plots origin at top-left by default. 
    # We want velocity on x-axis, range on y-axis.
    # rd_map_db is (doppler, range). So we need to transpose it to (range, doppler) for plotting.
    # Then extent will be [v_min, v_max, r_max, r_min]
    
    v_min, v_max = v_axis[0], v_axis[-1]
    r_min, r_max = r_axis[0], r_axis[-1]
    
    plt.imshow(
        rd_map_db.T, 
        aspect='auto', 
        origin='lower',
        extent=[v_min, v_max, r_min, r_max],
        cmap='viridis',
        vmin=np.max(rd_map_db) - 60, # 60 dB dynamic range
        vmax=np.max(rd_map_db)
    )
    
    plt.colorbar(label='Magnitude (dB)')
    
    # Overlay CFAR detections
    plt.scatter(det_v, det_r, facecolors='none', edgecolors='white', marker='o', s=100, linewidths=1.5, label='CFAR Detections')
    
    plt.title('Range-Doppler Map with CFAR Overlay')
    plt.xlabel('Velocity (m/s)')
    plt.ylabel('Range (m)')
    
    # Zoom into region of interest for better visibility
    plt.ylim(0, 100)
    plt.xlim(-10, 10)
    plt.legend(loc='upper right')
    
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'range_doppler.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print("Saved to plots/range_doppler.png")
