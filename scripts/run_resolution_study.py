# --- parameters (edit these) ---
B_LIST = [50e6, 100e6, 200e6, 400e6, 800e6]
N_CHIRPS_LIST = [16, 32, 64, 128, 256]
# --------------------------------

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.radar_params import RadarParams

if __name__ == "__main__":
    
    # --- Subplot 1: Range Resolution vs Bandwidth ---
    sim_range_res = []
    for b in B_LIST:
        params = RadarParams(B=b)
        # The 'simulated' resolution configured in the system
        sim_range_res.append(params.range_res)
        
    B_continuous = np.linspace(40e6, 900e6, 100)
    c = 3e8
    theoretical_range_res = c / (2 * B_continuous)
    
    # --- Subplot 2: Velocity Resolution vs N_chirps ---
    sim_vel_res = []
    base_params = RadarParams()
    for n in N_CHIRPS_LIST:
        params = RadarParams(N_chirps=n)
        sim_vel_res.append(params.vel_res)
        
    N_continuous = np.linspace(10, 300, 100)
    theoretical_vel_res = c / (2 * base_params.fc * N_continuous * base_params.T_chirp)
    
    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Range Res
    ax1.plot(B_continuous / 1e6, theoretical_range_res, 'r--', label='Theoretical $c/(2B)$')
    ax1.plot(np.array(B_LIST) / 1e6, sim_range_res, 'bo', markersize=8, label='Simulated Config')
    ax1.set_title('Range Resolution vs Bandwidth')
    ax1.set_xlabel('Bandwidth (MHz)')
    ax1.set_ylabel('Range Resolution (m)')
    ax1.grid(True)
    ax1.legend()
    
    # Velocity Res
    ax2.plot(N_continuous, theoretical_vel_res, 'r--', label='Theoretical $c/(2 f_c N T)$')
    ax2.plot(N_CHIRPS_LIST, sim_vel_res, 'bo', markersize=8, label='Simulated Config')
    ax2.set_title('Velocity Resolution vs Number of Chirps')
    ax2.set_xlabel('Number of Chirps ($N_{chirps}$)')
    ax2.set_ylabel('Velocity Resolution (m/s)')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'resolution_study.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print("Saved to plots/resolution_study.png")
