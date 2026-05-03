import numpy as np
import pytest
from src.cfar import ca_cfar_2d

def test_cfar_pfa():
    target_pfa = 1e-4
    num_realizations = 1000
    
    # Range-Doppler map dimensions
    Nd = 64
    Nr = 512
    
    # For speed, we generate the noise directly in the linear power domain.
    # Complex Gaussian noise after an FFT remains Complex Gaussian.
    # The magnitude squared (linear power) follows an Exponential distribution.
    
    false_alarms = 0
    total_cells = 0
    
    # Guard and training cells used in default ca_cfar_2d
    Gd, Gr = 2, 2
    Td, Tr = 4, 4
    valid_cells_per_run = (Nd - 2 * (Gd + Td)) * (Nr - 2 * (Gr + Tr))
    
    for _ in range(num_realizations):
        # Generate complex noise
        noise = (np.random.randn(Nd, Nr) + 1j * np.random.randn(Nd, Nr)) / np.sqrt(2)
        
        # Convert to linear power
        rd_map_linear = np.abs(noise) ** 2
        
        # Run CFAR
        detections = ca_cfar_2d(rd_map_linear, pfa=target_pfa)
        
        false_alarms += np.sum(detections)
        total_cells += valid_cells_per_run
        
    empirical_pfa = false_alarms / total_cells
    
    error = abs(empirical_pfa - target_pfa) / target_pfa
    
    assert error < 0.2, f"Empirical PFA {empirical_pfa:.2e} deviates from target {target_pfa:.2e} by {error*100:.1f}%"
