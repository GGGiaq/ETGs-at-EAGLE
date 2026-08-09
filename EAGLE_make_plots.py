import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'
plt.rcParams['figure.autolayout'] = True

clean_cat_path = 'clean_csvs/clean_csv.csv'
catalog = pd.read_csv(clean_cat_path)

sigma_path = 'clean_csvs/tab_sigmatot_EAGLE_2025-11-14.csv'
sigma_csv = pd.read_csv(sigma_path)

TNG_path = 'VIRTUAL_ETG_JAN_2025.csv'
catalog_TNG = pd.read_csv(TNG_path)

# Map total and dynamical velocity dispersion values to catalog.
catalog['SIGMA_DYN'] = sigma_csv['logσdyn']
catalog['SIGMA_IMF11'] = np.log10(sigma_csv['σtot1δIMF1'])
catalog['SIGMA_IMF12'] = np.log10(sigma_csv['σtot1δIMF2'])
catalog['SIGMA_IMF21'] = np.log10(sigma_csv['σtot2δIMF1'])
catalog['SIGMA_IMF22'] = np.log10(sigma_csv['σtot2δIMF2'])

R_eff = np.array(catalog['HALFLIGHT_RAD'])
lums = np.array(catalog['SERSIC_LUM'])
masses = np.array(catalog['SERSIC_MASS_STAR'])
sigmas_corr = np.array(catalog['SIGMA_CORR'])
sigmas_dyn = np.array(catalog['SIGMA_DYN'])
I_e = np.log10(np.array(10**catalog['SERSIC_LUM'] / (2 * np.pi * (10**R_eff)**2)))

gamma_tot = -catalog['SLOPE_ALL']
gamma_gas = -catalog['SLOPE_GAS']
gamma_dm = -catalog['SLOPE_DM']
gamma_star = -catalog['SLOPE_STAR']
gamma_tot_p = catalog_TNG['SLOPE_ALL']

R_eff_p = np.array(catalog_TNG['HALFLIGHT_RAD'])
lums_p = np.array(catalog_TNG['SERSIC_LUM'])
masses_p = np.array(catalog_TNG['SERSIC_MASS_STAR'])
sigmas_corr_p = np.array(catalog_TNG['SIGMA_CORR'])
sigmas_dyn_p = np.array(catalog_TNG['SIGMA_DYN'])
I_e_p = np.log10(np.array(10**catalog_TNG['SERSIC_LUM'] / (2 * np.pi * (10**R_eff_p)**2)))


def add_binned_trend(ax, x, y, name, bins=5, color="orange"):
    """Add binned median trend points (scatter + line + error bars)."""
    x = np.array(x)
    y = np.array(y)

    # Compute bin boundaries and median trends.
    bin_edges = np.linspace(np.nanmin(x), np.nanmax(x), bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    y_median, y_low, y_high = [], [], []
    for i in range(bins):
        mask = (x >= bin_edges[i]) & (x < bin_edges[i+1])
        if np.any(mask):
            ybin = y[mask]
            y_median.append(np.nanmedian(ybin))
            y_low.append(np.nanpercentile(ybin, 16))
            y_high.append(np.nanpercentile(ybin, 84))
        else:
            y_median.append(np.nan)
            y_low.append(np.nan)
            y_high.append(np.nan)

    y_median = np.array(y_median)
    y_low = np.array(y_low)
    y_high = np.array(y_high)
    valid = ~np.isnan(y_median)

    # Plot binned trends with 16th and 84th percentile error bounds.
    ax.errorbar(
        bin_centers[valid], y_median[valid],
        yerr=[y_median[valid] - y_low[valid], y_high[valid] - y_median[valid]],
        fmt="o", color=color, ecolor=color, elinewidth=1.2, capsize=3,
        markersize=9, zorder=3, label=f"Trend for {name}"
    )
    ax.plot(bin_centers[valid], y_median[valid], color=color, lw=2)
    ax.legend()


out_folder = './figures'
if not os.path.exists(out_folder):
    os.mkdir(out_folder)

# Panel 1: Scaling Relations Comparison (EAGLE vs. TNG)
fig, axs = plt.subplots(2, 2, figsize=(16, 9))

x1, y1 = lums, R_eff
axs[0, 0].scatter(x1, y1, alpha=0.8, s=15, label='EAGLE')
axs[0, 0].scatter(lums_p, R_eff_p, alpha=0.05, s=10, color='g', label='TNG')
axs[0, 0].set_xlabel(r'$\log L[L_\odot]$')
axs[0, 0].set_ylabel(r'$\log R_{e} [kpc]$')
axs[0, 0].set_xlim()
axs[0, 0].legend()
add_binned_trend(axs[0, 0], x1, y1, 'EAGLE')
add_binned_trend(axs[0, 0], lums_p, R_eff_p, 'TNG', color='r')

x2, y2 = I_e, R_eff
axs[0, 1].scatter(x2, y2, alpha=0.8, s=15, label='EAGLE')
axs[0, 1].scatter(I_e_p, R_eff_p, alpha=0.05, s=10, color='g', label='TNG')
axs[0, 1].set_xlabel(r'$\log I_e[L_\odot/kpc^2]$')
axs[0, 1].set_ylabel(r'$\log R_{e} [kpc]$')
axs[0, 1].legend()
add_binned_trend(axs[0, 1], x2, y2, 'EAGLE')
add_binned_trend(axs[0, 1], I_e_p, R_eff_p, 'TNG', color='r')

x3, y3 = masses, R_eff
axs[1, 0].scatter(x3, y3, alpha=0.8, s=15, label='EAGLE')
axs[1, 0].scatter(masses_p, R_eff_p, alpha=0.05, s=10, color='g', label='TNG')
axs[1, 0].set_xlabel(r'$\log M_{\star}[M_\odot]$')
axs[1, 0].set_ylabel(r'$\log R_{e} [kpc]$')
axs[1, 0].legend()
add_binned_trend(axs[1, 0], x3, y3, 'EAGLE')
add_binned_trend(axs[1, 0], masses_p, R_eff_p, 'TNG', color='r')

x4, y4 = masses, sigmas_corr
axs[1, 1].scatter(x4, y4, alpha=0.5, s=15, label=r'EAGLE $\sigma_{corr}$')
axs[1, 1].scatter(masses, sigmas_dyn, alpha=0.5, s=15, marker='^', label=r'EAGLE $\sigma_{dyn}$')
axs[1, 1].set_xlabel(r'$\log M_{\star}[M_\odot]$')
axs[1, 1].set_ylabel(r'$\log \sigma_{e, corr} [km/s^2]$')
axs[1, 1].legend()
add_binned_trend(axs[1, 1], x4, y4, r'EAGLE $\sigma_{corr}$', color='violet')
add_binned_trend(axs[1, 1], masses_p, sigmas_corr_p, r'TNG $\sigma_{corr}$', color='purple')
add_binned_trend(axs[1, 1], masses, sigmas_dyn, r'EAGLE $\sigma_{dyn}$', color="#8F4102")
add_binned_trend(axs[1, 1], masses_p, sigmas_dyn_p, r'TNG $\sigma_{dyn}$', color='red')
fig.suptitle('Scaling Relations', fontsize=16)
plt.tight_layout()
plt.savefig(f'{out_folder}/scaling_relations.png')

# Panel 2: Total Slopes Relations (EAGLE vs. TNG)
fig, axs = plt.subplots(2, 2, figsize=(16, 9))

x1, y1 = masses, gamma_tot
axs[0, 0].scatter(x1, y1, alpha=0.8, s=15, label='EAGLE')
axs[0, 0].scatter(masses_p, gamma_tot_p, alpha=0.05, s=10, color='g', label='TNG')
axs[0, 0].set_xlabel(r'$\log M[M_\odot]$')
axs[0, 0].set_ylabel(r'$\gamma _{ALL}$')
axs[0, 0].set_xlim()
axs[0, 0].legend()
add_binned_trend(axs[0, 0], x1, y1, 'EAGLE')
add_binned_trend(axs[0, 0], masses_p, gamma_tot_p, 'TNG', color='r')

x2, y2 = R_eff, gamma_tot
axs[0, 1].scatter(x2, y2, alpha=0.8, s=15, label='EAGLE')
axs[0, 1].scatter(R_eff_p, gamma_tot_p, alpha=0.05, s=10, color='g', label='TNG')
axs[0, 1].set_xlabel(r'$\log R_e[kpc]$')
axs[0, 1].set_ylabel(r'$\gamma _{ALL}$')
axs[0, 1].legend()
add_binned_trend(axs[0, 1], x2, y2, 'EAGLE')
add_binned_trend(axs[0, 1], R_eff_p, gamma_tot_p, 'TNG', color='r')

x3, y3 = catalog['SERSIC_IDX'], gamma_tot
axs[1, 0].scatter(x3, y3, alpha=0.8, s=15, label='EAGLE')
axs[1, 0].scatter(catalog_TNG['SERSIC_IDX'], gamma_tot_p, alpha=0.05, s=10, color='g', label='TNG')
axs[1, 0].set_xlabel(r'$n$')
axs[1, 0].set_ylabel(r'$\gamma_{ALL}$')
axs[1, 0].legend()
add_binned_trend(axs[1, 0], x3, y3, 'EAGLE')
add_binned_trend(axs[1, 0], catalog_TNG['SERSIC_IDX'], gamma_tot_p, 'TNG', color='r')

x4, y4 = sigmas_corr, gamma_tot
axs[1, 1].scatter(x4, y4, alpha=0.5, s=15, label=r'EAGLE $\sigma_{corr}$')
axs[1, 1].scatter(sigmas_dyn, gamma_tot, alpha=0.5, s=15, marker='^', label=r'EAGLE $\sigma_{dyn}$')
axs[1, 1].set_xlabel(r'$\log \sigma_{e} [km/s^2]$')
axs[1, 1].set_ylabel(r'$\gamma_{ALL}$')
axs[1, 1].legend()
add_binned_trend(axs[1, 1], x4, y4, r'EAGLE $\sigma_{corr}$', color='violet')
add_binned_trend(axs[1, 1], sigmas_corr_p, gamma_tot_p, r'TNG $\sigma_{corr}$', color='purple')
add_binned_trend(axs[1, 1], sigmas_dyn, gamma_tot, r'EAGLE $\sigma_{dyn}$', color="#8F4102")
add_binned_trend(axs[1, 1], sigmas_dyn_p, gamma_tot_p, r'TNG $\sigma_{dyn}$', color='red')
fig.suptitle('Total Slopes Relations', fontsize=16)
plt.tight_layout()

plt.savefig(f'{out_folder}/total_slopes.png')

# Plot comparison of chi-squared distribution between fitting algorithms.
'''
plt.scatter(R_eff, np.log10(chi_2), label='DE', alpha=0.2)
plt.scatter(catalog['HALFLIGHT_RAD'], np.log10(catalog['CHI-2']), label='lsq', alpha=0.2)
plt.xlabel(r'$\log R_e [kpc]$')
plt.ylabel(r'$\log \chi^2$')
plt.legend()
plt.title(r'$\chi^2$ for different fitting meth.')
plt.savefig(f'{out_folder}/chi-2_confront.png')
'''