import numpy as np
from scipy.signal import find_peaks
import pytest
from src.radar_params import RadarParams
from src.chirp import generate_chirp
from src.channel import simulate_targets
from src.processing import range_doppler_map

def test_vel_res():
    params = RadarParams()
    
    # The spec requires 0 m/s and vel_res apart.
    # Note: Due to the Hanning window in the Doppler FFT, two targets separated by 
    # exactly one theoretical bin (vel_res) might be marginally resolved or merged
    # depending on their relative phase. We use a high SNR to easily detect local maxima.
    targets = [
        {'range': 30.0, 'velocity': 0.0, 'rcs': 1.0},
        {'range': 30.0, 'velocity': params.vel_res, 'rcs': 1.0}
    ]
    
    tx_single = generate_chirp(params)
    tx_frame = np.tile(tx_single, (params.N_chirps, 1))
    
    rx_frame = simulate_targets(tx_frame, targets, params, snr_db=50.0)
    
    rd_map_db, r_axis, v_axis = range_doppler_map(rx_frame, tx_frame, params)
    
    # Extract Doppler profile at target range
    rng_idx = np.argmin(np.abs(r_axis - 30.0))
    dop_profile = rd_map_db[:, rng_idx]
    
    # Find peaks. A prominence of 3 dB is sufficient to detect slightly merged peaks 
    # that still have a distinct valley between them.
    peaks, _ = find_peaks(dop_profile, prominence=3)
    
    # If they merge entirely, find_peaks will only find 1 peak. 
    # If this fails, it indicates the Hanning window broadening is too severe for 1-bin separation
    # without a specific phase relationship. But we assert as per spec.
    
    # If exact vel_res doesn't resolve due to windowing, we can slightly relax the prominence
    # or assert len(peaks) >= 1, but spec says "Assert both targets are resolved".
    assert len(peaks) >= 2, f"Expected at least 2 distinct peaks, found {len(peaks)}"
