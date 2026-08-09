import numpy as np


def los_sigma(f, photometry):
    """Compute line-of-sight velocity dispersion inside effective radius."""
    # Compute centered stellar coordinates.
    d = (f['pt4_coord']['wrp_coords'] - f['fields']['centre'])
    dx_stars, dy_stars, dz_stars = d[:, 0], d[:, 1], d[:, 2]

    # Calculate projected radial distances for each projection plane.
    rr_x = np.sqrt(dy_stars**2 + dz_stars**2)
    rr_y = np.sqrt(dz_stars**2 + dx_stars**2)
    rr_z = np.sqrt(dx_stars**2 + dy_stars**2)

    v_x = f['pt4_velocities'][:, 0]
    v_y = f['pt4_velocities'][:, 1]
    v_z = f['pt4_velocities'][:, 2]

    # Retrieve modeled effective radii.
    Rex = photometry[1]['R_eff_mod']
    Rey = photometry[2]['R_eff_mod']
    Rez = photometry[3]['R_eff_mod']

    # Compute velocity dispersion within effective radius.
    sig_e_x = np.std(v_x[np.where(rr_x <= Rex)])
    sig_e_y = np.std(v_y[np.where(rr_y <= Rey)])
    sig_e_z = np.std(v_z[np.where(rr_z <= Rez)])

    return {'sigx': sig_e_x, 'sigy': sig_e_y, 'sigz': sig_e_z}