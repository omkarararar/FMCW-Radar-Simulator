import numpy as np
import pytest
from src.radar_params import RadarParams
from src.chirp import generate_chirp
from src.channel import simulate_targets
from src.processing import dechirp, range_fft, range_axis

def test_range_res():
    params = RadarParams()
    
    # Target at 30m
    target_range = 30.0
    targets = [{'range': target_range, 'velocity': 0.0, 'rcs': 1.0}]
    
    tx = generate_chirp(params)
    rx = simulate_targets(tx, targets, params, snr_db=50.0)
    
    beat = dechirp(rx, tx)
    spec = range_fft(beat, params)
    r_axis = range_axis(params)
    
    peak_idx = np.argmax(np.abs(spec))
    measured_range = r_axis[peak_idx]
    
    # Assert measured range is within one range resolution cell of the true range
    assert abs(measured_range - target_range) < params.range_res
