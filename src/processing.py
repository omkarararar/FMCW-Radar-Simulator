import numpy as np
from src.radar_params import RadarParams

def dechirp(rx: np.ndarray, tx: np.ndarray) -> np.ndarray:
    """
    Mix received signal with conjugate of TX to produce beat signal.
    Beat signal = rx * conj(tx)
    Result: single tone at f_beat = S * 2R/c for each target.
    
    Args:
        rx: Received complex signal
        tx: Transmitted complex signal
        
    Returns:
        np.ndarray: Beat signal
    """
    return rx * np.conj(tx)

def range_axis(params: RadarParams) -> np.ndarray:
    """
    Returns range in metres for each positive frequency bin in the range FFT.
    
    R = bin * c / (2 * B * N_fft_range / N_samples)
    """
    bin_idx = np.arange(params.N_fft_range // 2)
    # equivalent to: max_range / (N_fft_range / 2) * bin_idx ? 
    # spec equation: R = bin * c / (2 * B * N_fft_range / N_samples)
    return bin_idx * params.c / (2 * params.B * params.N_fft_range / params.N_samples)

def velocity_axis(params: RadarParams) -> np.ndarray:
    """
    Returns velocity in m/s for each bin in the Doppler FFT.
    Doppler axis is centered at 0 after fftshift.
    """
    # Doppler freq: fd = 2 * v * fc / c  => v = fd * c / (2 * fc)
    freqs = np.fft.fftfreq(params.N_fft_doppler, d=params.T_chirp)
    freqs_shifted = np.fft.fftshift(freqs)
    return freqs_shifted * params.c / (2 * params.fc)

def range_fft(beat: np.ndarray, params: RadarParams) -> np.ndarray:
    """
    1. Apply Hanning window: win = np.hanning(len(beat))
    2. FFT with zero-padding: np.fft.fft(beat * win, n=N_fft_range)
    3. Return only positive frequencies (one-sided spectrum)
    
    Args:
        beat: Beat signal (1D array for a single chirp)
        params: Radar parameters
        
    Returns:
        np.ndarray: One-sided range spectrum
    """
    win = np.hanning(beat.shape[-1])
    spec = np.fft.fft(beat * win, n=params.N_fft_range, axis=-1)
    
    if spec.ndim == 1:
        return spec[:params.N_fft_range // 2]
    else:
        return spec[:, :params.N_fft_range // 2]

def range_doppler_map(
    rx_frame: np.ndarray,
    tx: np.ndarray,
    params: RadarParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build full 2D range-Doppler matrix from N_chirps frames.
    
    1. Dechirp each chirp row
    2. Apply 2D window: outer product of Hanning windows (fast x slow time)
    3. 2D FFT: np.fft.fft2(beat_matrix * win2d, s=(N_fft_doppler, N_fft_range))
    4. FFT shift along Doppler axis to centre zero-velocity
    5. Convert to dB: 20*log10(|rd_map| + 1e-9)
    
    Args:
        rx_frame: shape (N_chirps, N_samples)
        tx: shape (N_chirps, N_samples) or (N_samples,)
        params: Radar parameters
        
    Returns:
        tuple: (rd_map_db, range_axis, velocity_axis)
    """
    beat_matrix = dechirp(rx_frame, tx)
    
    win_fast = np.hanning(params.N_samples)
    win_slow = np.hanning(params.N_chirps)
    win2d = np.outer(win_slow, win_fast)
    
    # 2D FFT
    # axis 0 = slow time (Doppler), axis 1 = fast time (Range)
    rd_map_complex = np.fft.fft2(beat_matrix * win2d, s=(params.N_fft_doppler, params.N_fft_range))
    
    # Take only positive range frequencies (one-sided spectrum)
    rd_map_complex = rd_map_complex[:, :params.N_fft_range // 2]
    
    # Shift Doppler axis to center zero velocity
    rd_map_complex = np.fft.fftshift(rd_map_complex, axes=0)
    
    # Convert to dB
    rd_map_db = 20 * np.log10(np.abs(rd_map_complex) + 1e-9)
    
    return rd_map_db, range_axis(params), velocity_axis(params)
