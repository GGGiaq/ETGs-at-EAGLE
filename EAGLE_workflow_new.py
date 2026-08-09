from math import pi
import numpy as np
import scipy.special as sc
from EAGLE_reader import *
from EAGLE_get_slopes import *
from EAGLE_SPS import *
from EAGLE_photometry_de import galaxy_photometry as galaxy_photometry_de
from EAGLE_photometry import galaxy_photometry as galaxy_photometry_lin
from EAGLE_los_veldisp import *
from EAGLE_veldisp_corrected import *


def EAGLE_workflow(SnapNum, ID, SubGroupID=0, thresh=10.3, keep_LTG=True):
    """Execute analysis pipeline utilizing DE and LSQ fitting methods."""
    results = []

    # Retrieve SubHalo property records.
    subHaloData = readParticleData(ID, SnapNum, SubGroupID)

    if np.log10(subHaloData['fields']['mass_stars']) > thresh:
        pass
    else:
        return None

    # Calculate Stellar Population Synthesis (SPS) magnitudes.
    SPSresult = SPS(subHaloData)
    mag = SPSresult['mag_r']

    # Extract profiles using both Differential Evolution and Least-Squares.
    photometry_de = galaxy_photometry_de(mag, subHaloData)
    photometry_lin = galaxy_photometry_lin(mag, subHaloData)

    # Perform linear log-log component density fits.
    pl_slope_canonical = single_component_slope(subHaloData, 0.4, 4)
    pl_slope_2 = single_component_slope(subHaloData, 0.4, 2)
    av_slope = get_av_slope(subHaloData, 0.4, 2)

    for photometry in [photometry_de, photometry_lin]:
        if photometry is not None:
            if photometry == photometry_de:
                label = 'DE'
            else:
                label = 'lsq'

            # Determine line-of-sight velocity dispersion values.
            LOS_veldisp = los_sigma_corr(subHaloData, photometry)

            if SnapNum == 28:
                redshift = 0
            else:
                redshift = 0.1

            # Check structural and morphological constraints.
            is_etg1 = None
            for i in photometry[1:]:
                if i['n'] < 2:
                    is_etg1 = False
                    break
                is_etg1 = True

            # Check star formation rate threshold.
            is_etg2 = False
            sSFR = subHaloData['fields']['sfr'] / subHaloData['fields']['mass_stars']
            if np.log10(sSFR) <= -11:
                is_etg2 = True

            ETG = is_etg1 & is_etg2
            LTG = not is_etg2 and not is_etg1

            def Lum(r, Ieff, Reff, n):
                bnz = (2 * n - 1/3 + 4 / (405 * n) + 46 / (25515 * n**2) +
                       131 / (1148175 * n**3) + 2194697 / (30690717750 * n**4))

                return ((10**(0.4*4.64)) * Ieff * np.exp(bnz) * Reff**2 *
                        (2 * pi * n / (bnz**(2 * n))) *
                        sc.gammainc(2 * n, bnz * (r / Reff)**(1 / n)) * sc.gamma(2*n))

            def catalog_dict(num, proj_name):
                # Compute integrated luminosity components.
                lum_half_rad = Lum(
                    photometry[num]['R_eff_mod'], photometry[num]['I_eff_mod'],
                    photometry[num]['R_eff_mod'], photometry[num]['n']
                )
                lum_2half_rad = Lum(
                    2 * photometry[num]['R_eff_mod'], photometry[num]['I_eff_mod'],
                    photometry[num]['R_eff_mod'], photometry[num]['n']
                )

                cat_proj = {
                    'REDSHIFT': redshift,
                    'EAGLE_ID': ID,
                    'SUBGROUPNUM': SubGroupID,
                    'PROJECTION': (num - 1),
                    'SERSIC_IDX': photometry[num]['n'],
                    'HALFLIGHT_RAD': photometry[num]['R_eff_mod'],
                    'SERSIC_LUM': photometry[num]['L'],
                    'CHI-2': photometry[num]['Chi_squared'],
                    'LUM_HALFLIGHT_RAD': lum_half_rad,
                    'LUM_TWO_HALFLIGHT_RAD': lum_2half_rad,
                    'AXIS_RATIO': photometry[num]['K'],
                    'HALFLIGHT_BRIGHTNESS': photometry[num]['I_eff_mod'],
                    'HALFLIGHT_BRIGHTNESS_DIR': photometry[num]['I_eff_dir'],
                    'HALFLIGHT_RAD_DIR': photometry[num]['R_eff_dir'],
                    'MIN_FRAC': photometry[num]['r_min'],
                    'FITTING_METHOD': label,

                    'SERSIC_MASS_STAR': photometry[num]['L'] * SPSresult['MLR_EAGLE'],
                    'MASS_STAR_HALFLIGHT_RAD': lum_half_rad * SPSresult['MLR_EAGLE'],
                    'MASS_STAR_TWO_HALFLIGHT_RAD': lum_2half_rad * SPSresult['MLR_EAGLE'],

                    'MASS_GAS': subHaloData['fields']['mass_gas'],
                    'MASS_DM': subHaloData['fields']['mass_dm'],
                    'MASS_ALL': subHaloData['fields']['mass'],
                    'MASS_ALL_HMR': subHaloData['fields']['MassHMR'],
                    'HMRAD_STAR': subHaloData['fields']['halfmassrad_stars'],
                    'MASS_DM_HMR': subHaloData['fields']['DMMassHMR'],
                    'MASS_GAS_HMR': subHaloData['fields']['GasMassHMR'],
                    'MASS_STAR_HMR': subHaloData['fields']['StarMassHMR'],
                    'SPS_LUM': SPSresult['LumSPS'],
                    'MLR_EAGLE': SPSresult['MLR_EAGLE'],
                    'MASS_STAR_EAGLE': SPSresult['StarMassEAGLE'],
                    'MASS_STAR_FSPS': SPSresult['StarMassSPS'],
                    'MLR_SPS': SPSresult['MLR_SPS'],
                    'SFR': photometry[0]['SFR'],

                    'SPS_LUM_HALFLIGHT_RAD': SPS_lum(
                        1, photometry[num]['R_eff_mod'], SPSresult['mag_r'], SPSresult['r']
                    ),
                    'SPS_LUM_TWO_HALFLIGHT_RAD': SPS_lum(
                        2, photometry[num]['R_eff_mod'], SPSresult['mag_r'], SPSresult['r']
                    ),
                    'SPS_MASS_STAR_HALFLIGHT_RAD': mass_star(
                        1, photometry[num]['R_eff_mod'], SPSresult['SPS_Mstar_vector'], SPSresult['r']
                    ),
                    'SPS_MASS_STAR_TWO_HALFLGHT_RAD': mass_star(
                        2, photometry[num]['R_eff_mod'], SPSresult['SPS_Mstar_vector'], SPSresult['r']
                    ),
                    'EAGLE_MASS_STAR_HALFLIGHT_RAD': mass_star(
                        1, photometry[num]['R_eff_mod'], SPSresult['EAGLE_Mstar_vector'], SPSresult['r']
                    ),
                    'EAGLE_MASS_STAR_TWO_HALFLGHT_RAD': mass_star(
                        2, photometry[num]['R_eff_mod'], SPSresult['EAGLE_Mstar_vector'], SPSresult['r']
                    ),

                    'SLOPE_GAS': pl_slope_canonical['gas'][0],
                    'SLOPE_STAR': pl_slope_canonical['stars'][0],
                    'SLOPE_DM': pl_slope_canonical['dm'][0],
                    'SLOPE_ALL': pl_slope_canonical['all'][0],
                    'INTERCEPT_GAS': pl_slope_canonical['gas'][1],
                    'INTERCEPT_STAR': pl_slope_canonical['stars'][1],
                    'INTERCEPT_DM': pl_slope_canonical['dm'][1],
                    'INTERCEPT_ALL': pl_slope_canonical['all'][1],

                    'SLOPE_GAS_2': pl_slope_2['gas'][0],
                    'SLOPE_STAR_2': pl_slope_2['stars'][0],
                    'SLOPE_DM_2': pl_slope_2['dm'][0],
                    'SLOPE_ALL_2': pl_slope_2['all'][0],
                    'INTERCEPT_GAS_2': pl_slope_2['gas'][1],
                    'INTERCEPT_STAR_2': pl_slope_2['stars'][1],
                    'INTERCEPT_DM_2': pl_slope_2['dm'][1],
                    'INTERCEPT_ALL_2': pl_slope_2['all'][1],

                    'AV_SLOPE_GAS': av_slope['gas'],
                    'AV_SLOPE_STAR': av_slope['stars'],
                    'AV_SLOPE_DM': av_slope['dm'],
                    'AV_SLOPE_ALL': av_slope['all'],

                    'SIGMA_CORR': LOS_veldisp[f'sig{proj_name}'][0],
                    'SIGMA_DYN': None,
                    'SIGMA_EFF': LOS_veldisp[f'sig{proj_name}'][2],

                    'isETG': ETG,
                    'isLTG': LTG,
                }
                return cat_proj

            proj_x = catalog_dict(1, 'x')
            proj_y = catalog_dict(2, 'y')
            proj_z = catalog_dict(3, 'z')
            results.extend([proj_x, proj_y, proj_z])
        else:
            continue

    return results