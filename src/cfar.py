import numpy as np
from scipy.signal import convolve2d

def ca_cfar_2d(
    rd_map: np.ndarray,
    guard_cells: tuple = (2, 2),
    train_cells: tuple = (4, 4),
    pfa: float = 1e-4
) -> np.ndarray:
    """
    Cell-Averaging CFAR detector on the 2D range-Doppler map.
    
    Slide a 2D window over rd_map.
    For each cell under test (CUT):
      - Average power in training cells (exclude guard cells and CUT)
      - Compute threshold: T = alpha * noise_est
      - alpha derived from Pfa: alpha = train_N * (Pfa^(-1/train_N) - 1)
      
    Args:
        rd_map: Linear power map (not dB). Shape (N_doppler, N_range).
        guard_cells: (guard_doppler, guard_range)
        train_cells: (train_doppler, train_range)
        pfa: Probability of false alarm
        
    Returns:
        np.ndarray: Boolean mask of same shape as rd_map, True where target detected.
    """
    Gd, Gr = guard_cells
    Td, Tr = train_cells
    
    # Window dimensions
    Wd = 1 + 2 * Gd + 2 * Td
    Wr = 1 + 2 * Gr + 2 * Tr
    
    # Total number of training cells
    train_N = Wd * Wr - (1 + 2 * Gd) * (1 + 2 * Gr)
    
    # Threshold multiplier alpha
    alpha = train_N * (pfa ** (-1.0 / train_N) - 1)
    
    # Construct the CFAR kernel
    kernel = np.ones((Wd, Wr))
    
    # Zero out the guard cells and the CUT
    center_d = Wd // 2
    center_r = Wr // 2
    kernel[center_d - Gd : center_d + Gd + 1, center_r - Gr : center_r + Gr + 1] = 0
    
    # Normalize to compute the mean
    kernel = kernel / train_N
    
    # Compute noise estimate for all cells simultaneously using 2D convolution
    # boundary='wrap' is appropriate for Doppler (axis 0) if it's full PRF, 
    # but range is not cyclical. So we use 'symm' or 'fill'. 'symm' is safer.
    noise_est = convolve2d(rd_map, kernel, mode='same', boundary='symm')
    
    # Apply threshold
    threshold = alpha * noise_est
    detections = rd_map > threshold
    
    # Ignore edges where the window doesn't have full support
    # (Since convolve2d uses boundary conditions, it might cause false alarms at edges)
    detections[:Td + Gd, :] = False
    detections[-Td - Gd:, :] = False
    detections[:, :Tr + Gr] = False
    detections[:, -Tr - Gr:] = False
    
    return detections
