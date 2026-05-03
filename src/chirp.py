import numpy as np
from src.radar_params import RadarParams

def generate_chirp(params: RadarParams) -> np.ndarray:
    """
    Returns complex TX chirp signal of length N_samples.
    Instantaneous frequency sweeps linearly from fc to fc+B over T_chirp.
    
    Phase equation:
        phi(t) = 2 * pi * (fc * t + 0.5 * S * t^2)
        
    Args:
        params: RadarParams instance containing system specifications.
        
    Returns:
        np.ndarray: Complex numpy array of the chirp signal.
    """
    t = np.linspace(0, params.T_chirp, params.N_samples, endpoint=False)
    phi = 2 * np.pi * (params.fc * t + 0.5 * params.S * (t ** 2))
    return np.exp(1j * phi)
