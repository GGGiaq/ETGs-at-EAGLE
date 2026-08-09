import warnings
from math import pi
import numpy as np
import scipy.special as sc
from scipy.optimize import differential_evolution

warnings.filterwarnings('ignore')


def galaxy_photometry(mag, file_to_load, MAX_FRACTION=3, errors=False):
    """Perform photometric analysis and Sersic profile fitting utilizing differential evolution."""
    f = file_to_load

    # Load coordinate offsets from potential center.
    dx_stars = (f['pt4_coord']['wrp_coords'][:, 0] - f['fields']['pos_x'])
    dy_stars = (f['pt4_coord']['wrp_coords'][:, 1] - f['fields']['pos_y'])
    dz_stars = (f['pt4_coord']['wrp_coords'][:, 2] - f['fields']['pos_z'])

    rr_X = np.sqrt(dy_stars**2 + dz_stars**2)
    rr_Y = np.sqrt(dx_stars**2 + dz_stars**2)
    rr_Z = np.sqrt(dx_stars**2 + dy_stars**2)

    # Filter stars within standard 30 kpc aperture.
    rr_X = rr_X[np.where(rr_X < 30)]
    rr_Y = rr_Y[np.where(rr_Y < 30)]
    rr_Z = rr_Z[np.where(rr_Z < 30)]

    if len(rr_X) == 0 or len(rr_Y) == 0 or len(rr_Z) == 0:
        galaxy_id = f['fields']['id']
        print(f'Galaxy with ID = {galaxy_id} is fully outside the 30 kpc aperture')
        return None

    phys_hmr = f['fields']['halfmassrad_stars'][()]
    SFR = f['fields']['sfr'][()]
    sub_hmr = f['fields']['sub_hmr'][()]
    sub_mass = f['fields']['mass'][()]
    star_mass = f['fields']['mass_stars'][()]

    def proj(projection):
        """Configure coordinates according to the selected projection plane."""
        if projection == 'Z':
            x = dx_stars
            y = dy_stars
            proj_r = rr_Z
            dx = x
            dy = y
            comb_mag = mag
            mag_r = comb_mag
        elif projection == 'Y':
            x = dz_stars
            y = dx_stars
            proj_r = rr_Y
            dx = x
            dy = y
            comb_mag = mag
            mag_r = comb_mag
        elif projection == 'X':
            x = dy_stars
            y = dz_stars
            proj_r = rr_X
            dx = x
            dy = y
            comb_mag = mag
            mag_r = comb_mag
        else:
            raise ValueError('Not a valid projection.')
        return [proj_r, dx, dy, mag_r]

    def iterative_luminosity_centroid(x, y, m, r_max, r_min, dr):
        """Iteratively compute the luminosity-weighted centroid of particles."""
        x_centroid = np.average(x, weights=m)
        y_centroid = np.average(y, weights=m)

        r = r_max
        while r > r_min:
            # Mask particles within decreasing radii thresholds.
            d = np.sqrt((x - x_centroid)**2 + (y - y_centroid)**2)
            mask = d < r

            x_masked = x[mask]
            y_masked = y[mask]
            m_masked = m[mask]

            if np.sum(m_masked) != 0:
                x_centroid = np.average(x_masked, weights=m_masked)
                y_centroid = np.average(y_masked, weights=m_masked)
            else:
                x_centroid = 0.0
                y_centroid = 0.0
            r -= dr
        return x_centroid, y_centroid

    def half_flux_radial_dist(flux_vec, radial_dist_vec):
        """Determine the circular aperture enclosing half of the total flux."""
        total_flux = np.sum(flux_vec)

        # Sort distances to compute cumulative flux profile.
        sorted_radial_dist_vec = np.sort(radial_dist_vec)
        sorted_flux_vec = flux_vec[np.argsort(radial_dist_vec)]
        cumulative_flux = np.cumsum(sorted_flux_vec)

        i = np.argmin(np.abs(cumulative_flux - total_flux / 2))
        effective_radius = sorted_radial_dist_vec[i]

        return effective_radius

    def sersic(r, I_e, r_e, n):
        """Evaluate Sersic surface brightness profile at radius r."""
        b_n = (2 * n - 1/3 + 4 / (405 * n) + 46 / (25515 * n**2) +
               131 / (1148175 * n**3) + 2194697 / (30690717750 * n**4))
        return I_e * np.exp(-b_n * ((r / r_e)**(1 / n) - 1))

    def Lum(r, Ieff, Reff, n):
        """Calculate integrated luminosity inside radius r for a Sersic profile."""
        bnz = (2 * n - 1/3 + 4 / (405 * n) + 46 / (25515 * n**2) +
               131 / (1148175 * n**3) + 2194697 / (30690717750 * n**4))
        return ((10**(0.4 * 4.64)) * Ieff * np.exp(bnz) * Reff**2 *
                (2 * pi * n / (bnz**(2 * n))) *
                sc.gammainc(2 * n, bnz * (r / Reff)**(1 / n)) * sc.gamma(2 * n))

    def chi_squared(params, r, sb, sb_err):
        """Calculate chi-squared metric for Sersic profile parameter optimization."""
        I_e, r_e, n = params
        sb_pred = sersic(r, I_e, r_e, n)
        residuals_val = sb - sb_pred

        if errors:
            chi_squared_value = np.sum(residuals_val ** 2 / sb_err**2) / (len(sb) - len(params))
        else:
            chi_squared_value = np.sum(residuals_val ** 2 / sb_pred)
        return chi_squared_value

    data = []
    structural_params = {
        'sub_hmr': sub_hmr,
        'star_hmr': phys_hmr,
        'sub_mass': sub_mass,
        'star_mass': star_mass,
        'SFR': SFR
    }
    data.append(structural_params)

    projec = ["X", "Y", "Z"]

    for i in projec:
        projections = proj(i)
        ri = projections[0]
        xi = projections[1]
        yi = projections[2]
        mag_r = projections[3]

        flux_r = 10**(-0.4 * mag_r)

        x_gc, y_gc = iterative_luminosity_centroid(
            xi, yi, flux_r, 0.1 * sub_hmr, 0.001 * sub_hmr, 1
        )

        # Calculate moments for isophotal ellipse parameterization.
        wgt = flux_r
        M_xx = sum(wgt * (xi - x_gc)**2) / sum(wgt)
        M_yy = sum(wgt * (yi - y_gc)**2) / sum(wgt)
        M_xy = sum(wgt * (xi - x_gc) * (yi - y_gc)) / sum(wgt)

        b = np.sqrt(M_xx + M_yy - np.sqrt((M_xx - M_yy)**2 + 4 * (M_xy ** 2)))
        a = np.sqrt(M_xx + M_yy + np.sqrt((M_xx - M_yy)**2 + 4 * (M_xy ** 2)))
        K = b / a

        phi = 0.5 * np.arctan2(2 * M_xy, (M_xx - M_yy))

        # Project coordinates onto the ellipse major and minor axes.
        x_prime = (xi - x_gc) * np.cos(phi) + (yi - y_gc) * np.sin(phi)
        y_prime = -(xi - x_gc) * np.sin(phi) + (yi - y_gc) * np.cos(phi)
        a_order = np.sqrt(x_prime**2 + y_prime**2 / K**2)

        a_e = half_flux_radial_dist(flux_r, a_order)
        b_e = K * a_e
        R_eff_dir = np.sqrt(a_e * b_e)

        # Segment minimum fitting boundaries based on circularized effective radius.
        if 0.7 <= R_eff_dir <= 2:
            r_min_values = [R_eff_dir]
        elif 2 <= R_eff_dir <= 10:
            r_min_values = np.linspace(0.4 * R_eff_dir, 0.5 * R_eff_dir, num=5)
        else:
            r_min_values = np.linspace(0.1 * R_eff_dir, 0.3 * R_eff_dir, num=5)

        r_min_list = []
        chi_squared_values = []
        results = []

        to_plot = []

        # Iterate Sersic fits over various inner radial boundaries.
        for r_min in r_min_values:
            if r_min < 1:
                r_min = 1

            radial_int = np.sqrt(K * x_prime**2 + y_prime**2 / K)
            r_max = MAX_FRACTION * R_eff_dir
            bin_num = 30

            bin_flux = []
            r_vol = []
            flux_err = []
            radial_err = []
            delta = np.abs(np.log10(r_max) - np.log10(r_min)) / bin_num

            # Bin stellar particles logarithmically.
            for n in range(bin_num):
                w_pt4 = np.where(
                    (np.log10(radial_int) >= np.log10(r_min) + n * delta) &
                    (np.log10(radial_int) < np.log10(r_min) + (n + 1) * delta)
                )

                bin_flux.append(np.sum(flux_r[w_pt4]))
                f_err = np.std(flux_r[w_pt4])

                r_bin = np.mean([
                    10**(np.log10(r_min) + n * delta),
                    10**(np.log10(r_min) + (n + 1) * delta)
                ])
                r_err = np.std([
                    10**(np.log10(r_min) + n * delta),
                    10**(np.log10(r_min) + (n + 1) * delta)
                ])

                flux_err.append(f_err)
                radial_err.append(r_err)
                r_vol.append([
                    10**(np.log10(r_min) + n * delta),
                    10**(np.log10(r_min) + (n + 1) * delta)
                ])

            rr = [np.mean(idx) for idx in r_vol]

            # Convert fluxes to surface brightness profiles.
            I_bin = [
                bin_flux[idx] / (pi * ((rr[idx + 1])**2 - (rr[idx])**2))
                for idx in range(len(bin_flux) - 1)
            ]

            wbins = np.where(np.array(I_bin) != 0)

            I = np.array(I_bin)[wbins]
            rr = np.array(rr)[wbins]
            rr_err = np.array(radial_err)[wbins]
            ff_err = np.array(flux_err)[wbins]

            I_err = np.sqrt(
                (-2 * I / rr**2)**2 * rr_err**2 +
                (1 / (np.pi * rr**2))**2 * ff_err**2
            )

            to_plot.append((I, rr))

            if len(rr) == 0:
                print(f'Projection along ({i}) gives an empty mask')
                continue

            bin_idx = np.argmin(np.abs(rr - R_eff_dir))
            I_eff_dir = I_bin[bin_idx]

            Ie0, Re0, n0 = I_eff_dir, 1 * R_eff_dir, 2.5

            if not np.isfinite(Ie0) or Ie0 <= 0:
                Ie0 = 1e6
            if not np.isfinite(Re0) or Re0 <= 0:
                Re0 = 2

            params0 = [Ie0, Re0, n0]
            bounds = [
                (0.2 * Ie0, 3 * Ie0),
                (0.2 * Re0, 5 * Re0),
                (0.4, 14)
            ]

            # Perform differential evolution global Sersic profile optimization.
            result_de = differential_evolution(
                chi_squared,
                bounds,
                args=(rr, I, I_err),
                strategy='best1bin',
                maxiter=200,
                popsize=5
            )
            best_params_de = result_de.x
            chi2_min_de = result_de.fun
            chi_squared_val = chi2_min_de / (len(I) - len(params0))

            chi_squared_values.append(chi_squared_val)
            r_min_list.append(r_min)
            results.append(best_params_de)

        if len(r_min_list) == 0:
            return None
        else:
            # Select optimization results yielding minimum chi-squared.
            w = np.where(np.array(chi_squared_values) == min(chi_squared_values))[0]
            result = np.array(results)[w][0]
            min_frac = np.array(r_min_list / R_eff_dir)[w]

            n_z = result[2]
            R_eff_mod_z = result[1]
            I_eff_mod_z = result[0]

            L = Lum(np.inf, I_eff_mod_z, R_eff_mod_z, n_z)

            data.append({
                'Projection': i,
                'K': K,
                'L': L,
                'n': result[2],
                'R_eff_mod': result[1],
                'I_eff_mod': result[0],
                'R_eff_dir': R_eff_dir,
                'I_eff_dir': I_eff_dir,
                'r_min': min_frac[0],
                'Chi_squared': min(chi_squared_values)
            })

    return data