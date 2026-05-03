import numpy as np
from src.radar_params import RadarParams

def simulate_targets(
    tx: np.ndarray,
    targets: list[dict],
    params: RadarParams,
    snr_db: float = 20.0
) -> np.ndarray:
    """
    Simulate received signal for one or more point targets.
    Supports both 1D tx (single chirp) and 2D tx (frame of chirps).
    
    For each target:
      1. Compute round-trip delay: tau = 2*R/c
      2. Compute Doppler shift: fd = 2*v*fc/c
      3. Delay tx by tau via exact phase shift
      4. Apply Doppler phase ramp: exp(j * 2*pi*fd * t_absolute)
      5. Scale amplitude by sqrt(rcs)
      
    Args:
        tx: Complex TX signal (1D or 2D).
        targets: List of dictionaries with 'range', 'velocity', 'rcs'.
        params: RadarParams instance.
        snr_db: Signal-to-noise ratio in dB.
        
    Returns:
        np.ndarray: Complex RX signal with AWGN added.
    """
    rx = np.zeros_like(tx, dtype=np.complex128)
    
    is_2d = tx.ndim == 2
    N_chirps = tx.shape[0] if is_2d else 1
    N_samples = tx.shape[1] if is_2d else len(tx)
    
    # Fast time (within a single chirp)
    t_fast = np.linspace(0, params.T_chirp, N_samples, endpoint=False)
    
    if is_2d:
        m = np.arange(N_chirps)[:, None]
        # Absolute time from start of frame
        t_abs = m * params.T_chirp + t_fast
        t_fast_matrix = np.broadcast_to(t_fast, (N_chirps, N_samples))
    else:
        t_abs = t_fast
        t_fast_matrix = t_fast
        
    for target in targets:
        R = target['range']
        v = target['velocity']
        rcs = target['rcs']
        
        tau = 2 * R / params.c
        fd = 2 * v * params.fc / params.c
        
        # To produce a positive beat frequency f_beat = +S * 2R/c when using rx * conj(tx)
        # as specified, we invert the sign of the beat frequency term. 
        # Physically, a delayed up-chirp has lower frequency, yielding a negative beat, 
        # but radar simulators commonly map this to a positive tone.
        phase_shift = 2 * np.pi * (
            -params.fc * tau                    # Carrier phase shift
            + params.S * t_fast_matrix * tau    # Beat frequency term (forced positive)
            + 0.5 * params.S * (tau ** 2)       # Residual video phase
            + fd * t_abs                        # Doppler shift
        )
        
        A = np.sqrt(rcs)
        rx += A * tx * np.exp(1j * phase_shift)
        
    # Add complex AWGN based on specified SNR
    if len(targets) > 0:
        signal_power = np.mean(np.abs(rx) ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        sigma = np.sqrt(noise_power)
        
        noise = sigma * (np.random.randn(*tx.shape) + 1j * np.random.randn(*tx.shape)) / np.sqrt(2)
        rx += noise
        
    return rx
