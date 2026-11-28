"""
Time-Varying MIMO Channel Generator (3GPP TR 38.901-inspired).

Generates narrowband time-evolving MIMO channels based on a geometric
stochastic channel model (GSCM) with multiple rays, each having:
  - a fixed complex gain,
  - a Doppler shift determined by UE velocity and angle of arrival,
  - time-varying phase evolution.

The channel at time t is:
    H_t = sum_{l=1}^{L} alpha_l * a_r(phi_l,r) * a_t(phi_l,t)^H
          * exp(j * 2 pi f_d,l * t)
where:
  - L           : number of multipath rays,
  - alpha_l     : complex path gain,
  - a_r / a_t   : receive / transmit array steering vectors (ULA),
  - f_d,l       : Doppler frequency of ray l.

This is a simplified but faithful GSCM suitable for CSI extrapolation
studies; it captures the key time-varying statistics needed to evaluate
manifold-based subspace tracking.
"""

from __future__ import annotations

import numpy as np


class MIMOChannelGenerator:
    """Time-varying narrowband MIMO channel generator.

    Parameters
    ----------
    N_t : int
        Number of transmit (BS) antennas.
    N_r : int
        Number of receive (UE) antennas.
    n_rays : int
        Number of multipath components.
    velocity_kmh : float
        UE velocity in km/h (drives Doppler spread).
    carrier_freq_GHz : float
        Carrier frequency in GHz.
    sample_interval_s : float
        Time interval between consecutive channel snapshots (seconds).
    n_slots : int
        Total number of time snapshots to generate.
    rng : np.random.Generator or None
        Random number generator.
    """

    def __init__(
        self,
        N_t: int = 64,
        N_r: int = 4,
        n_rays: int = 8,
        velocity_kmh: float = 60.0,
        carrier_freq_GHz: float = 3.5,
        sample_interval_s: float = 1e-3,
        n_slots: int = 2000,
        rng: np.random.Generator | None = None,
    ):
        self.N_t = N_t
        self.N_r = N_r
        self.n_rays = n_rays
        self.velocity_kmh = velocity_kmh
        self.carrier_freq_GHz = carrier_freq_GHz
        self.sample_interval_s = sample_interval_s
        self.n_slots = n_slots
        self.rng = rng if rng is not None else np.random.default_rng(42)

        # Derived physical quantities
        c = 3e8  # speed of light
        self.lambda_ = c / (carrier_freq_GHz * 1e9)
        v_ms = velocity_kmh / 3.6
        self.f_d_max = v_ms / self.lambda_  # maximum Doppler

        self._generate_rays()

    def _ula_steering(self, n_antennas: int, angle: float) -> np.ndarray:
        """ULA steering vector for n_antennas with half-wavelength spacing."""
        d_lambda = 0.5  # half-wavelength spacing
        n = np.arange(n_antennas)
        return np.exp(-1j * 2 * np.pi * d_lambda * n * np.sin(angle))

    def _generate_rays(self) -> None:
        """Draw ray parameters (gains, angles, initial phases)."""
        rng = self.rng
        L = self.n_rays

        # Random path gains (Rayleigh-like): |alpha| ~ exp distribution
        gains_dB = rng.uniform(-10, 0, size=L)
        gains = 10.0 ** (gains_dB / 10.0)
        phases = rng.uniform(0, 2 * np.pi, size=L)
        self.alpha = gains * np.exp(1j * phases)

        # AoA at UE (receive) and AoD at BS (transmit)
        self.aoa = rng.uniform(-np.pi / 3, np.pi / 3, size=L)   # +/- 60 deg
        self.aod = rng.uniform(-np.pi / 3, np.pi / 3, size=L)

        # Doppler frequency per ray: f_d = f_d_max * cos(aoa)
        self.f_d = self.f_d_max * np.cos(self.aoa)

        # Pre-compute steering vectors
        self.a_rx = np.array([self._ula_steering(self.N_r, a) for a in self.aoa])
        self.a_tx = np.array([self._ula_steering(self.N_t, a) for a in self.aod])

    def generate(self) -> np.ndarray:
        """Generate the full time-series of channel matrices.

        Returns
        -------
        H : np.ndarray, shape (n_slots, N_r, N_t), complex128
        """
        L = self.n_rays
        T = self.n_slots
        dt = self.sample_interval_s
        t = np.arange(T) * dt  # (T,)

        # Doppler phase evolution: exp(j 2pi f_d_l * t)
        # shape: (L, T)
        doppler_phase = np.exp(1j * 2 * np.pi * self.f_d[:, None] * t[None, :])

        # Build H_t = sum_l alpha_l * a_rx_l * a_tx_l^H * doppler_phase_l(t)
        H = np.zeros((T, self.N_r, self.N_t), dtype=np.complex128)
        for l in range(L):
            # outer product a_rx (N_r,) x a_tx^* (N_t,) -> (N_r, N_t)
            ray_mat = np.outer(self.a_rx[l], self.a_tx[l].conj())  # (N_r, N_t)
            H += self.alpha[l] * ray_mat[None, :, :] * doppler_phase[l, :, None, None]

        # Add receiver noise (optional, SNR configurable in evaluation)
        return H

    def generate_with_noise(self, snr_db: float) -> np.ndarray:
        """Generate noisy channel observations (for pilot-based estimation)."""
        H_clean = self.generate()
        # Normalize channel energy
        H_clean /= np.linalg.norm(H_clean) / np.sqrt(H_clean.size)
        noise_var = 10 ** (-snr_db / 10.0)
        noise = np.sqrt(noise_var / 2) * (
            self.rng.standard_normal(H_clean.shape)
            + 1j * self.rng.standard_normal(H_clean.shape)
        )
        return H_clean + noise
#（注：内容由AI生成）
