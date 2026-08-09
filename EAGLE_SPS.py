"""Stellar Population Synthesis (SPS) analysis on galaxy simulation data."""

import pickle
import warnings
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from astropy.cosmology import Planck15

warnings.filterwarnings("ignore")


def SPS(file_to_load):
    """Calculate magnitudes, luminosities, and mass-to-light ratios."""
    f = file_to_load
    rr = f['pt4_coord']['rr_stars']
    mask30kpc = (rr <= 30)

    metallicity = f['pt4_metallicity'][:]
    SFT = f['pt4_age'][:]
    InitialMass = f['pt4_initialmass'][:]
    mass_stars = f['pt4_masses'][:]

    # Load pre-computed FSPS lookup tables.
    with open('mag_grid', 'rb') as file:
        magnitudes = pickle.load(file)
    with open('mass_grid', 'rb') as file:
        stellar_masses = pickle.load(file)

    metallicity_steps = np.linspace(-2, 0.5, 22)
    age_steps = np.linspace(-3.5, 1.15, 94)

    # Initialize interpolators for magnitudes and masses.
    mag_interp_func = RegularGridInterpolator(
        (metallicity_steps, age_steps), magnitudes, method='cubic'
    )
    mass_interp_func = RegularGridInterpolator(
        (metallicity_steps, age_steps), stellar_masses, method='cubic'
    )

    # Convert formation factor to age in Gigayears.
    star_age_Gyr = Planck15.lookback_time(1.0 / np.abs(SFT) - 1).to('Gyr').value
    metallicities = np.log10(metallicity / 0.0127)
    in_mass = InitialMass
    metallicity_clipped = np.clip(metallicities, -2.0, 0.5)

    min_log_age = -3.5
    tiny_age_threshold = 10 ** min_log_age
    tssp_values = np.where(
        star_age_Gyr < tiny_age_threshold, min_log_age, np.log10(star_age_Gyr)
    )

    # Calculate magnitude and FSPS mass by interpolation.
    points = np.column_stack((metallicity_clipped, tssp_values))
    m1_array = mag_interp_func(points)
    mass_array = mass_interp_func(points)

    total_magnitude_array = m1_array - 2.5 * np.log10(in_mass)

    # Convert magnitudes to luminosities within the 30 kpc aperture.
    mags_within = total_magnitude_array[mask30kpc]
    Lr = 10 ** (0.4 * (4.64 - mags_within))

    total_Ms_EAGLE = np.sum(mass_stars[mask30kpc])
    total_Ms_FSPS = np.sum(mass_array[mask30kpc] * in_mass[mask30kpc])
    rbandL = np.sum(Lr)

    # Compute mass-to-light ratios.
    M_to_L_ratio_EAGLE = total_Ms_EAGLE / rbandL
    M_to_L_ratio_FSPS = total_Ms_FSPS / rbandL

    return {
        'mag_r': np.array(total_magnitude_array),
        'r': rr,
        'LumSPS': rbandL,
        'StarMassEAGLE': total_Ms_EAGLE,
        'StarMassSPS': total_Ms_FSPS,
        'MLR_EAGLE': M_to_L_ratio_EAGLE,
        'MLR_SPS': M_to_L_ratio_FSPS,
        'EAGLE_Mstar_vector': mass_stars,
        'SPS_Mstar_vector': mass_array * in_mass
    }


def SPS_lum(frac, Re, mag, r):
    """Calculate total luminosity within a fraction of the effective radius."""
    w = np.where(r <= frac * Re)
    return np.sum(10 ** (0.4 * (4.64 - np.array(mag[w]))))


def mass_star(frac, Re, Mstar, r):
    """Calculate total stellar mass within a fraction of the effective radius."""
    w = np.where(r <= frac * Re)
    return np.sum(np.array(Mstar)[w])
