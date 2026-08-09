from math import pi
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'
plt.rcParams.update({'font.size': 12})
plt.rcParams['figure.autolayout'] = True


def slopes(r, rho):
    """Calculate linear regression slope of density profiles in log-log space."""
    try:
        r = np.array(r)
        rho = np.array(rho)

        # Mask zero values to avoid domain errors during log conversion.
        r = r[np.where(rho != 0)]
        rho = rho[np.where(rho != 0)]

        slope, intercept, r_val, p_val, std_err = stats.linregress(
            np.log10(r), np.log10(rho)
        )
        return slope, intercept, r_val, p_val, std_err
    except Exception:
        return 0, 0, 0, 0, 0


def single_component_slope(file_to_load, inner_r, outer_r, return_profile=False):
    """Compute radial mass density profiles and log-log slopes."""
    f = file_to_load

    phys_hmr = f['fields']['halfmassrad_stars'][()]
    if phys_hmr * inner_r < 0.8:
        phys_hmr = 2

    # Stellar Component
    dx_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
    dy_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
    dz_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
    rr_stars = np.sqrt(dx_stars**2 + dy_stars**2 + dz_stars**2)
    mass_stars = f['pt4_masses']

    # Dark Matter Component
    try:
        dx_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
        dy_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
        dz_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
        mass_dm = f['pt1_masses']
        rr_dm = np.sqrt(dx_dm**2 + dy_dm**2 + dz_dm**2)
    except Exception:
        mass_dm = np.zeros(len(mass_stars))
        rr_dm = np.zeros(len(rr_stars))

    # Gas Component
    try:
        dx_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
        dy_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
        dz_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
        mass_gas = f['pt0_masses']
        rr_gas = np.sqrt(dx_gas**2 + dy_gas**2 + dz_gas**2)
    except Exception:
        mass_gas = np.zeros(len(mass_stars))
        rr_gas = np.zeros(len(rr_stars))

    bin_m_stars = []
    bin_m_gas = []
    bin_m_dm = []

    rho_stars = []
    rho_gas = []
    rho_dm = []
    r_vol = []

    bin_num = 100
    delta = (np.log10(outer_r * phys_hmr) - np.log10(inner_r * phys_hmr)) / bin_num

    # Bin particles inside concentric spherical shells.
    for n in range(bin_num):
        with np.errstate(divide='ignore', invalid='ignore'):
            w_pt4 = np.where(
                (np.log10(rr_stars) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_stars) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )

            w_pt0 = np.where(
                (np.log10(rr_gas) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_gas) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )

            w_pt1 = np.where(
                (np.log10(rr_dm) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_dm) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )

            bin_m_stars.append(np.sum(mass_stars[w_pt4]))
            bin_m_gas.append(np.sum(mass_gas[w_pt0]))
            bin_m_dm.append(np.sum(mass_dm[w_pt1]))

            r_vol.append([
                np.log10(inner_r * phys_hmr) + n * delta,
                np.log10(inner_r * phys_hmr) + (n + 1) * delta
            ])

            # Volume integration: V = 4/3 * pi * (r_outer^3 - r_inner^3)
            Vol = (4 / 3) * pi * ((10 ** (r_vol[n][-1]))**3 - (10 ** (r_vol[n][0]))**3)

            rho_stars.append(bin_m_stars[n] / Vol)
            rho_gas.append(bin_m_gas[n] / Vol)
            rho_dm.append(bin_m_dm[n] / Vol)

    rho_all = np.array(rho_stars) + np.array(rho_gas) + np.array(rho_dm)

    # Compute average radial bins.
    rr = []
    for i in r_vol:
        rr.append(10 ** (np.mean(i)))

    if return_profile:
        return {
            'profile': {
                'rr': np.array(rr),
                'rho_star': np.array(rho_stars),
                'rho_gas': np.array(rho_gas),
                'rho_dm': np.array(rho_dm),
                'rho_all': rho_all
            },
            'slopes': {
                'gas': slopes(rr, rho_gas),
                'stars': slopes(rr, rho_stars),
                'dm': slopes(rr, rho_dm),
                'all': slopes(rr, rho_all)
            }
        }
    else:
        return {
            'gas': slopes(rr, rho_gas),
            'stars': slopes(rr, rho_stars),
            'dm': slopes(rr, rho_dm),
            'all': slopes(rr, rho_all)
        }


def delta_slopes(r, rho):
    """Calculate density profile slope using a two-point boundary evaluation."""
    try:
        r = np.array(r)
        rho = np.array(rho)

        r = r[np.where(rho != 0)]
        rho = rho[np.where(rho != 0)]

        return np.log10(rho[-1] / rho[0]) / np.log10(r[-1] / r[0])
    except Exception:
        return 0


def get_av_slope(file_to_load, inner_r, outer_r):
    """Compute average density profile slopes via the two-point method."""
    f = file_to_load
    phys_hmr = f['fields']['halfmassrad_stars'][()]

    dx_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
    dy_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
    dz_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
    rr_stars = np.sqrt(dx_stars**2 + dy_stars**2 + dz_stars**2)
    mass_stars = f['pt4_masses']

    try:
        dx_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
        dy_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
        dz_dm = (f['pt1_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
        mass_dm = f['pt1_masses']
        rr_dm = np.sqrt(dx_dm**2 + dy_dm**2 + dz_dm**2)
    except Exception:
        mass_dm = np.zeros(len(mass_stars))
        rr_dm = np.zeros(len(rr_stars))

    try:
        dx_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
        dy_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
        dz_gas = (f['pt0_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]
        mass_gas = f['pt0_masses']
        rr_gas = np.sqrt(dx_gas**2 + dy_gas**2 + dz_gas**2)
    except Exception:
        mass_gas = np.zeros(len(mass_stars))
        rr_gas = np.zeros(len(rr_stars))

    bin_m_stars = []
    bin_m_gas = []
    bin_m_dm = []

    rho_stars = []
    rho_gas = []
    rho_dm = []
    r_vol = []

    bin_num = 100
    delta = (np.log10(outer_r * phys_hmr) - np.log10(inner_r * phys_hmr)) / bin_num

    for n in range(bin_num):
        with np.errstate(divide='ignore', invalid='ignore'):
            w_pt4 = np.where(
                (np.log10(rr_stars) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_stars) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )
            w_pt0 = np.where(
                (np.log10(rr_gas) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_gas) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )
            w_pt1 = np.where(
                (np.log10(rr_dm) >= np.log10(inner_r * phys_hmr) + n * delta) &
                (np.log10(rr_dm) <= np.log10(inner_r * phys_hmr) + (n + 1) * delta)
            )

            bin_m_stars.append(np.sum(mass_stars[w_pt4]))
            bin_m_gas.append(np.sum(mass_gas[w_pt0]))
            bin_m_dm.append(np.sum(mass_dm[w_pt1]))

            r_vol.append([
                np.log10(inner_r * phys_hmr) + n * delta,
                np.log10(inner_r * phys_hmr) + (n + 1) * delta
            ])

            Vol = (4 / 3) * pi * ((10 ** (r_vol[n][-1]))**3 - (10 ** (r_vol[n][0]))**3)

            rho_stars.append(bin_m_stars[n] / Vol)
            rho_gas.append(bin_m_gas[n] / Vol)
            rho_dm.append(bin_m_dm[n] / Vol)

    rho_all = np.array(rho_stars) + np.array(rho_gas) + np.array(rho_dm)

    # Normalize radial components by circularized half-mass radius.
    rr = []
    for i in r_vol:
        rr.append(10 ** (np.mean(i)) / phys_hmr)

    return {
        'gas': delta_slopes(rr, rho_gas),
        'stars': delta_slopes(rr, rho_stars),
        'dm': delta_slopes(rr, rho_dm),
        'all': delta_slopes(rr, rho_all)
    }