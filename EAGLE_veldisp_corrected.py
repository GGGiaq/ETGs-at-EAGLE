from math import pi
import numpy as np
import scipy.special as sc


def Lum(r, n, Reff, Ieff):
    """Calculate luminosity using Sérsic profile."""
    # Sérsic parameter b_n approximation (Ciotti & Bertin 1999).
    bnz = 2 * n - 1/3 + 4 / (405 * n) + 46 / (25515 * n**2) + 131 / (1148175 * n**3) + 2194697 / (30690717750 * n**4)
    # Compute luminosity utilizing incomplete gamma function.
    return (10**(0.4 * 4.64)) * Ieff * np.exp(bnz) * Reff**2 * (2 * pi * n / (bnz**(2 * n))) * sc.gammainc(2 * n, bnz * (r / Reff)**(1 / n)) * sc.gamma(2 * n)


def sigma_ap(r, Reff, sigma_e, sigma_e_unc):
    """Calculate aperture velocity dispersion correction."""
    # Empirical scaling relation parameter.
    alpha = -0.066
    factor = (r / Reff)**alpha
    return factor * sigma_e


def los_sigma_corr(f, photometry):
    """Calculate corrected line-of-sight velocity dispersions for projections."""
    # Load coordinates relative to the potential center.
    dx_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 0]
    dy_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 1]
    dz_stars = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])[:, 2]

    v_x = f['pt4_velocities'][:, 0]
    v_y = f['pt4_velocities'][:, 1]
    v_z = f['pt4_velocities'][:, 2]

    # Projection 1 (x-axis)
    Reff_x = photometry[1]['R_eff_mod']
    Ieff_x = photometry[1]['I_eff_mod']
    n_x = photometry[1]['n']

    rp_x = np.sqrt(dy_stars**2 + dz_stars**2)
    # Annular bounds: 0.5 kpc < r < Reff
    w_x = np.where((0.5 <= rp_x) & (rp_x <= Reff_x))
    sig_e_x_unc = np.std(v_x[np.where(rp_x <= Reff_x)])
    sig_e_x = np.std(v_x[w_x])

    L_1kpc_x = Lum(0.5, n_x, Reff_x, Ieff_x)
    L_1kpc_re_x = Lum(Reff_x, n_x, Reff_x, Ieff_x) - Lum(0.5, n_x, Reff_x, Ieff_x)
    L_bin_x = Lum(Reff_x, n_x, Reff_x, Ieff_x)

    sigma_ap_x = sigma_ap(0.5, Reff_x, sig_e_x, sig_e_x_unc)
    # Apply analytical correction formula for luminosity weighting.
    sig_e_x_corr = np.sqrt((sig_e_x**2) * (L_1kpc_re_x / L_bin_x) * (1 - (L_1kpc_x / L_bin_x) * (1 / Reff_x)**(-0.132))**(-1))
    sigmas_x = [sig_e_x_corr, sig_e_x, sig_e_x_unc]

    # Projection 2 (y-axis)
    Reff_y = photometry[2]['R_eff_mod']
    Ieff_y = photometry[2]['I_eff_mod']
    n_y = photometry[2]['n']

    rp_y = np.sqrt(dz_stars**2 + dx_stars**2)
    w_y = np.where((0.5 <= rp_y) & (rp_y <= Reff_y))
    sig_e_y_unc = np.std(v_y[np.where(rp_y <= Reff_y)])
    sig_e_y = np.std(v_y[w_y])

    L_1kpc_y = Lum(0.5, n_y, Reff_y, Ieff_y)
    L_1kpc_re_y = Lum(Reff_y, n_y, Reff_y, Ieff_y) - Lum(0.5, n_y, Reff_y, Ieff_y)
    L_bin_y = Lum(Reff_y, n_y, Reff_y, Ieff_y)

    sigma_ap_y = sigma_ap(0.5, Reff_y, sig_e_y, sig_e_y_unc)
    sig_e_y_corr = np.sqrt((sig_e_y**2) * (L_1kpc_re_y / L_bin_y) * (1 - (L_1kpc_y / L_bin_y) * (1 / Reff_y)**(-0.132))**(-1))
    sigmas_y = [sig_e_y_corr, sig_e_y, sig_e_y_unc]

    # Projection 3 (z-axis)
    Reff_z = photometry[3]['R_eff_mod']
    Ieff_z = photometry[3]['I_eff_mod']
    n_z = photometry[3]['n']

    rp_z = np.sqrt(dx_stars**2 + dy_stars**2)
    w_z = np.where((0.5 <= rp_z) & (rp_z <= Reff_z))
    sig_e_z_unc = np.std(v_z[np.where(rp_z <= Reff_z)])
    sig_e_z = np.std(v_z[w_z])

    L_1kpc_z = Lum(0.5, n_z, Reff_z, Ieff_z)
    L_1kpc_re_z = Lum(Reff_z, n_z, Reff_z, Ieff_z) - Lum(0.5, n_z, Reff_z, Ieff_z)
    L_bin_z = Lum(Reff_z, n_z, Reff_z, Ieff_z)

    sigma_ap_z = sigma_ap(0.5, Reff_z, sig_e_z, sig_e_z_unc)
    sig_e_z_corr = np.sqrt((sig_e_z**2) * (L_1kpc_re_z / L_bin_z) * (1 - (L_1kpc_z / L_bin_z) * (0.5 / Reff_z)**(-0.132))**(-1))
    sigmas_z = [sig_e_z_corr, sig_e_z, sig_e_z_unc]

    return {'sigx': sigmas_x, 'sigy': sigmas_y, 'sigz': sigmas_z}