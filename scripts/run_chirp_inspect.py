# --- parameters (edit these) ---
# No specific parameters for this script
# --------------------------------

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to sys.path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.radar_params import RadarParams
from src.chirp import generate_chirp

if __name__ == "__main__":
    params = RadarParams()
    
    # Generate chirp
    tx = generate_chirp(params)
    
    # Time vector
    t = np.linspace(0, params.T_chirp, params.N_samples, endpoint=False)
    
    # The instantaneous frequency is the derivative of the phase:
    # phi(t) = 2*pi * (fc*t + 0.5 * S * t^2)
    # f_inst(t) = fc + S*t
    #
    # We plot the baseband instantaneous frequency (f_inst - fc) vs time
    # This should be a straight line from 0 to B.
    # Note: extracting this from the discrete 'tx' array via unwrap(angle()) 
    # is not possible here because the 200 MHz sweep is highly aliased 
    # when sampled at 2 MHz. Thus, we plot the theoretical instantaneous 
    # frequency that was modeled by the chirp.
    
    f_inst_baseband = params.S * t
    
    plt.figure(figsize=(8, 5))
    plt.plot(t * 1e6, f_inst_baseband / 1e6, linewidth=2, color='tab:blue')
    
    plt.title('Baseband Instantaneous Frequency of TX Chirp')
    plt.xlabel(r'Time ($\mu$s)')
    plt.ylabel('Frequency (MHz)')
    plt.grid(True)
    
    # Ensure plots directory exists
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'chirp_inspect.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved to plots/chirp_inspect.png")
