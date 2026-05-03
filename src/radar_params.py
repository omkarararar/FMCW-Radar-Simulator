from dataclasses import dataclass, field

@dataclass
class RadarParams:
    """
    Central parameter dataclass for the FMCW Radar Simulator.
    Contains system specifications and computes derived parameters.
    """
    fc: float = 24e9        # Carrier frequency: 24 GHz
    B: float = 200e6        # Bandwidth: 200 MHz
    T_chirp: float = 500e-6 # Chirp duration: 500 us
    N_chirps: int = 64      # Number of chirps per frame
    fs: float = 2e6         # ADC sample rate: 2 MHz (beat signal)
    N_fft_range: int = 512  # Range FFT size (zero-padded)
    N_fft_doppler: int = 64 # Doppler FFT size
    c: float = 3e8          # Speed of light
    
    # Derived parameters
    range_res: float = field(init=False)
    vel_res: float = field(init=False)
    max_range: float = field(init=False)
    max_vel: float = field(init=False)
    S: float = field(init=False) # chirp slope
    N_samples: int = field(init=False)
    
    def __post_init__(self) -> None:
        """
        Compute derived fields based on the base parameters.
        - range_res = c / (2 * B)
        - vel_res = c / (2 * fc * N_chirps * T_chirp)
        - max_range = (fs * c * T_chirp) / (2 * B)
        - max_vel = c / (4 * fc * T_chirp)
        - S = B / T_chirp
        """
        self.range_res = self.c / (2 * self.B)
        self.vel_res = self.c / (2 * self.fc * self.N_chirps * self.T_chirp)
        self.max_range = (self.fs * self.c * self.T_chirp) / (2 * self.B)
        self.max_vel = self.c / (4 * self.fc * self.T_chirp)
        self.S = self.B / self.T_chirp
        self.N_samples = int(self.fs * self.T_chirp)

if __name__ == "__main__":
    params = RadarParams()
    print("FMCW Radar Parameters:")
    print(f"Carrier Freq (fc): {params.fc / 1e9} GHz")
    print(f"Bandwidth (B):     {params.B / 1e6} MHz")
    print(f"Chirp Time (T):    {params.T_chirp * 1e6} us")
    print("-" * 30)
    print("Derived Specifications:")
    print(f"Range Resolution:  {params.range_res:.3f} m")
    print(f"Max Range:         {params.max_range:.3f} m")
    print(f"Velocity Res:      {params.vel_res:.3f} m/s")
    print(f"Max Velocity:      {params.max_vel:.3f} m/s")
    print(f"Samples per chirp: {params.N_samples}")
