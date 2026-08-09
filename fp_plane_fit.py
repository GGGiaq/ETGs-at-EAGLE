import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import linregress
from sklearn.decomposition import PCA


def plane_fit(X, n_bootstrap=500, fit_method='orthogonal', random_state=69,
              initial_guess=[2, 1, -10], plot=False, threshold_sigma=2.6,
              sigma_label='\log\sigma_{\\rm e, \delta IMF}', colormap=None):
    """Fit a 3D plane using PCA or least-squares, with bootstrap uncertainties."""
    def fit_fp_orthogonal(X_sub):
        # Orthogonal fit using PCA principal components.
        pca = PCA(n_components=3)
        pca.fit(X_sub)
        n1, n2, n3 = pca.components_[-1]
        a = -n2 / n1
        b = -n3 / n1
        c = np.mean(X_sub[:, 0]) - a * np.mean(X_sub[:, 1]) - b * np.mean(X_sub[:, 2])
        return a, b, c

    def model_func(params, x, y, z):
        a, b, c = params
        return z - a * x - b * y - c

    def fit_fp_direct(X_sub):
        x, y, z = X_sub[:, 1], X_sub[:, 2], X_sub[:, 0]
        return least_squares(model_func, initial_guess, args=(x, y, z)).x

    # Run bootstrap iteration to capture fit parameters uncertainty.
    np.random.seed(random_state)
    bs = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(X), len(X), replace=True)
        sample = X[idx]
        if fit_method == 'orthogonal':
            bs.append(fit_fp_orthogonal(sample))
        else:
            bs.append(fit_fp_direct(sample))
    bs = np.array(bs)
    a_mean, b_mean, c_mean = bs.mean(axis=0)
    a_err, b_err, c_err = bs.std(axis=0)
    Delta_vals = 4 * bs[:, 1] + bs[:, 0] + 2
    Delta_mean, Delta_err = Delta_vals.mean(), Delta_vals.std()

    log_re, log_sigma, mean_sb = X[:, 0], X[:, 1], X[:, 2]
    y_pred = a_mean * log_sigma + b_mean * mean_sb + c_mean
    slope, intercept, *_ = linregress(log_re, y_pred)
    y_fit = slope * log_re + intercept
    resid = y_pred - y_fit
    std_resid = np.std(resid)

    mask = np.abs(resid) > threshold_sigma * std_resid

    # Execute final fit excluding detected outliers.
    Xc = X[~mask]
    if fit_method == 'orthogonal':
        a_mean, b_mean, c_mean = fit_fp_orthogonal(Xc)
    else:
        a_mean, b_mean, c_mean = fit_fp_direct(Xc)
    bs2 = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(Xc), len(Xc), replace=True)
        if fit_method == 'orthogonal':
            bs2.append(fit_fp_orthogonal(Xc[idx]))
        else:
            bs2.append(fit_fp_direct(Xc[idx]))
    bs2 = np.array(bs2)

    # Compute Root Mean Square Error (RMSE) values using out-of-bag validation.
    rmse_list = []
    for i in range(n_bootstrap):
        idx = np.random.choice(len(Xc), len(Xc), replace=True)
        oob_mask = np.ones(len(Xc), dtype=bool)
        oob_mask[np.unique(idx)] = False
        oob_data = Xc[oob_mask]
        if len(oob_data) == 0:
            continue
        if fit_method == 'orthogonal':
            a_, b_, c_ = fit_fp_orthogonal(Xc[idx])
            pred = a_ * oob_data[:, 1] + b_ * oob_data[:, 2] + c_
            true = oob_data[:, 0]
            rmse = np.sqrt(np.mean((true - pred) ** 2 / (1 + a_**2 + b_**2)))
        else:
            a_, b_, c_ = fit_fp_direct(Xc[idx])
            pred = a_ * oob_data[:, 1] + b_ * oob_data[:, 2] + c_
            true = oob_data[:, 0]
            rmse = np.sqrt(np.mean((true - pred) ** 2))
        rmse_list.append(rmse)
    rmse_mean = np.mean(rmse_list)
    rmse_std = np.std(rmse_list)

    a_err, b_err, c_err = bs2.std(axis=0)
    Delta_vals2 = 4 * bs2[:, 1] + bs2[:, 0] + 2
    Delta_mean, Delta_err = Delta_vals2.mean(), Delta_vals2.std()

    results = {
        'a_mean': a_mean, 'b_mean': b_mean, 'c_mean': c_mean,
        'a_error': a_err, 'b_error': b_err, 'c_error': c_err,
        'Delta': Delta_mean, 'Delta_error': Delta_err,
        'RMSE': rmse_mean, 'RMSE_error': rmse_std
    }

    if plot:
        plt.figure(figsize=(4, 4), dpi=200)
        if fit_method == 'orthogonal':
            plt.title('Orthogonal fits', fontsize=18)
        else:
            plt.title('Direct fits', fontsize=18)
        if colormap is not None:
            plt.scatter(
                log_re[~mask], y_pred[~mask], c=colormap.values[~mask], cmap='inferno',
                s=25, marker='o', edgecolors='k', alpha=1, linewidths=0.2
            )
            cb = plt.colorbar()
            cb.ax.tick_params(labelsize=18)
            cb.ax.set_ylabel('Age [Gyrs]', fontsize=25)
        else:
            plt.scatter(
                log_re[~mask], y_pred[~mask], s=25, c='orangered', marker='o',
                edgecolors='k', alpha=1, linewidths=0.2, label='Data'
            )
        plt.scatter(
            log_re[mask], y_pred[mask], s=25, c='yellowgreen', marker='o',
            edgecolors='k', alpha=1, linewidths=0.2, label='Outliers'
        )
        min_x, max_x = log_re.min(), log_re.max()

        def line(x, offset=0):
            return slope * x + intercept + offset

        plt.plot([min_x, max_x], [line(min_x), line(max_x)], 'k-', lw=2.5, label='Best-fit')
        plt.plot([min_x, max_x], [line(min_x, std_resid), line(max_x, std_resid)], 'k--', lw=2.5)
        plt.plot(
            [min_x, max_x], [line(min_x, -std_resid), line(max_x, -std_resid)],
            'k--', lw=2.5, label='1$\\sigma$ interval'
        )
        plt.plot(
            [min_x, max_x], [line(min_x, threshold_sigma * std_resid),
                             line(max_x, threshold_sigma * std_resid)], 'k:', lw=2.5
        )
        plt.plot(
            [min_x, max_x], [line(min_x, -threshold_sigma * std_resid),
                             line(max_x, -threshold_sigma * std_resid)], 'k:', lw=2.5,
            label=f'{threshold_sigma}$\\sigma$ interval'
        )
        bins = np.linspace(log_re.min(), max_x, 11)
        centers = 0.5 * (bins[:-1] + bins[1:])
        med = [np.median(y_pred[(log_re >= bins[idx]) & (log_re < bins[idx + 1])]) for idx in range(len(centers))]
        plt.plot(centers, med, color='slategrey', lw=2, label='Median Trend')
        txt = (f"$a={a_mean:.3f}\\pm{a_err:.3f}$\n"
               f"$b={b_mean:.3f}\\pm{b_err:.3f}$\n"
               f"$c={c_mean:.3f}\\pm{c_err:.3f}$")
        plt.text(
            0.95, 0.05, txt, transform=plt.gca().transAxes,
            fontsize=10, ha='right', va='bottom',
            bbox=dict(facecolor='white', alpha=0.7)
        )
        plt.xlabel('$\\log R_{\\rm e}$ [kpc]', fontsize=18)
        plt.ylabel('$a' + str(sigma_label) + ' + b\\log \\langle I_{\\rm e} \\rangle + c$', fontsize=18)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=8)
        plt.savefig('figures/fp_fit$' + str(sigma_label) + '$' + str(fit_method) + '.pdf')
        plt.show()

    return results


def plane_fit_compare(X1, X2, X3, method='direct', n_bootstrap=500, random_state=69,
                      initial_guess=[2, 1, -10], plot=True, threshold_sigma=2.6,
                      sigma_labels=[r'\log\sigma_{\rm e, corr}', r'\log\sigma_{\rm e, \delta IMF}', r'\log\sigma_{\rm e, JAM}'],
                      colormap=None, labels=None):
    """Compare plane fits across three datasets and plot edge-on projections."""
    if labels is None:
        labels = ["Dataset 1", "Dataset 2", "Dataset 3"]

    assert method in ['direct', 'orthogonal'], "Method must be 'direct' or 'orthogonal'"

    result1 = plane_fit(
        X1, n_bootstrap, method, random_state, initial_guess, False, threshold_sigma, colormap
    )
    result2 = plane_fit(
        X2, n_bootstrap, method, random_state, initial_guess, False, threshold_sigma, colormap
    )
    result3 = plane_fit(
        X3, n_bootstrap, method, random_state, initial_guess, False, threshold_sigma, colormap
    )

    if not plot:
        return {labels[0]: result1, labels[1]: result2, labels[2]: result3}

    datasets = [
        (X1[:, 0], X1[:, 1], X1[:, 2], result1, labels[0]),
        (X2[:, 0], X2[:, 1], X2[:, 2], result2, labels[1]),
        (X3[:, 0], X3[:, 1], X3[:, 2], result3, labels[2])
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200)

    for idx, ax in enumerate(axes):
        log_re, log_sigma, mean_sb, res, title = datasets[idx]

        y_pred = (res['a_mean'] * log_sigma + res['b_mean'] * mean_sb + res['c_mean'])
        slope, intercept, *_ = linregress(log_re, y_pred)
        y_fit = slope * log_re + intercept
        resid = y_pred - y_fit
        std_resid = np.std(resid)
        mask_out = np.abs(resid) > threshold_sigma * std_resid

        log_re_clean = log_re[~mask_out]
        y_pred_clean = y_pred[~mask_out]

        # Calculate density using 2D histogram bins.
        H, xedges, yedges = np.histogram2d(log_re_clean, y_pred_clean, bins=20)
        x_indices = np.clip(np.digitize(log_re_clean, xedges) - 1, 0, len(xedges) - 2)
        y_indices = np.clip(np.digitize(y_pred_clean, yedges) - 1, 0, len(yedges) - 2)
        point_densities = H[x_indices, y_indices]

        norm = plt.Normalize(np.min(point_densities), np.max(point_densities))
        cmap = plt.cm.coolwarm if colormap is None else plt.get_cmap(colormap)
        colors = cmap(norm(point_densities))

        ax.scatter(log_re_clean, y_pred_clean, color='black', s=50, alpha=1.0, edgecolors='none')
        ax.scatter(log_re_clean, y_pred_clean, color=colors, s=35, alpha=0.7, edgecolors='none')
        ax.scatter(log_re[mask_out], y_pred[mask_out], color='black', s=50, alpha=1.0, edgecolors='none')
        ax.scatter(
            log_re[mask_out], y_pred[mask_out], color='grey', s=35, alpha=1.0,
            edgecolors='none', label='Outliers'
        )

        x0, x1 = log_re.min(), log_re.max()

        def L(x, off=0):
            return slope * x + intercept + off

        ax.plot([x0, x1], [L(x0), L(x1)], 'k-', lw=2.5, label='Best-fit')
        ax.plot([x0, x1], [L(x0, std_resid), L(x1, std_resid)], 'k--', lw=1.5)
        ax.plot([x0, x1], [L(x0, -std_resid), L(x1, -std_resid)], 'k--', lw=1.5, label=r'$1\sigma$')
        ax.plot(
            [x0, x1], [L(x0, threshold_sigma * std_resid), L(x1, threshold_sigma * std_resid)],
            'k:', lw=1.5, label=fr'{threshold_sigma}$\sigma$'
        )
        ax.plot([x0, x1], [L(x0, -threshold_sigma * std_resid), L(x1, -threshold_sigma * std_resid)], 'k:', lw=1.5)

        txt = (
            fr"$a={res['a_mean']:.3f}\pm{res['a_error']:.3f}$" "\n"
            fr"$b={res['b_mean']:.3f}\pm{res['b_error']:.3f}$" "\n"
            fr"$c={res['c_mean']:.3f}\pm{res['c_error']:.3f}$"
        )
        ax.text(
            0.97, 0.03, txt, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=18, bbox=dict(facecolor='white', alpha=0.8)
        )

        ax.set_xlabel(r'$\log R_{\rm e}\,[\mathrm{kpc}]$', fontsize=22)
        y_label = r'$a\,' + sigma_labels[idx] + r' + b\,\log\langle I_{\rm e}\rangle + c$'
        ax.set_ylabel(y_label, fontsize=22)
        ax.tick_params(labelsize=16)

    axes[-1].legend(fontsize=18, loc='upper left', frameon=False)
    method_str = f"{method}_fit"
    fname = f"figures/comparison_{method_str}_triple.pdf"
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.suptitle('Direct fits' if method == 'direct' else 'Orthogonal fits', fontsize=22)
    plt.savefig(fname)
    plt.show()

    return {labels[0]: result1, labels[1]: result2, labels[2]: result3}


'''def plane_fit_compare(X1, X2,
                     method='direct',
                     n_bootstrap=500,
                     random_state=69,
                     initial_guess=[2, 1, -10],
                     plot=True,
                     threshold_sigma=2.6,
                     sigma_labels=[r'\log\sigma_{\rm e, corr}', r'\log\sigma_{\rm e, \delta IMF}'],
                     colormap=None,
                     labels=None):
    """
    Runs the same fit method (direct or orthogonal) on two different datasets,
    plotting edge-on projections side-by-side with enhanced data point visualization
    where colors represent point density.
    
    Parameters:
    -----------
    X1, X2 : numpy arrays
        Input data arrays to compare, each with shape (n_samples, 3)
    method : str
        Either 'direct' or 'orthogonal' to specify fitting method
    n_bootstrap : int
        Number of bootstrap iterations for uncertainty estimation
    random_state : int
        Random seed for reproducibility
    initial_guess : list
        Initial parameters for optimization [a, b, c]
    plot : bool
        Whether to generate plots
    threshold_sigma : float
        Threshold for outlier detection in standard deviations
    sigma_label : str
        LaTeX formatted label for sigma term
    colormap : str or None
        Optional colormap name for density visualization
    labels : list of str or None
        Labels for the two datasets, defaults to ["Dataset 1", "Dataset 2"]
    
    Returns:
    --------
    dict with results for both datasets
    """
    if labels is None:
        labels = ["Dataset 1", "Dataset 2"]
    
    # Make sure method is valid
    assert method in ['direct', 'orthogonal'], "Method must be 'direct' or 'orthogonal'"
    
    # Run the plane_fit function for both datasets
    result1 = plane_fit(X1, n_bootstrap, method, random_state,
                       initial_guess, False, threshold_sigma, colormap)
    result2 = plane_fit(X2, n_bootstrap, method, random_state,
                       initial_guess, False, threshold_sigma, colormap)

    if not plot:
        return {labels[0]: result1, labels[1]: result2}

    # Extract coordinates from both datasets
    log_re1, log_sigma1, mean_sb1 = X1[:, 0], X1[:, 1], X1[:, 2]
    log_re2, log_sigma2, mean_sb2 = X2[:, 0], X2[:, 1], X2[:, 2]
    
    # Create figure for side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=200)
    
    # Data and results for plotting
    data_pairs = [(log_re1, log_sigma1, mean_sb1, result1, labels[0]),
                  (log_re2, log_sigma2, mean_sb2, result2, labels[1])]
    i = 0
    for ax, (log_re, log_sigma, mean_sb, res, title) in zip(axes, data_pairs):
        # Predictions & residuals
        y_pred = (res['a_mean'] * log_sigma
                  + res['b_mean'] * mean_sb
                  + res['c_mean'])
        slope, intercept, *_ = linregress(log_re, y_pred)
        y_fit = slope * log_re + intercept
        resid = y_pred - y_fit
        std_resid = np.std(resid)
        mask_out = np.abs(resid) > threshold_sigma * std_resid

        # Calculate point density using a 2D histogram - only for non-outlier points
        non_outlier_indices = ~mask_out
        log_re_clean = log_re[non_outlier_indices]
        y_pred_clean = y_pred[non_outlier_indices]
        
        H, xedges, yedges = np.histogram2d(log_re_clean, y_pred_clean, bins=20)
        # Get density value for each non-outlier point
        x_indices = np.digitize(log_re_clean, xedges) - 1
        x_indices = np.clip(x_indices, 0, len(xedges)-2)
        y_indices = np.digitize(y_pred_clean, yedges) - 1
        y_indices = np.clip(y_indices, 0, len(yedges)-2)
        point_densities = H[x_indices, y_indices]
        
        # Normalize densities for colormapping
        norm = plt.Normalize(np.min(point_densities), np.max(point_densities))
        colors = plt.cm.coolwarm(norm(point_densities))  # viridis gives yellow-green-blue gradient
        
        # Shadow effect - plot slightly larger dark points underneath (non-outliers only)
        ax.scatter(log_re_clean, y_pred_clean,
                  color='black',
                  marker='o',
                  s=50,
                  alpha=1.0,
                  edgecolors='none')
        
        # Main colored scatter points on top (non-outliers only)
        ax.scatter(log_re_clean, y_pred_clean,
                  color=colors,  # Now colors array matches exactly with our filtered points
                  marker='o',
                  s=35,
                  alpha=0.7,
                  edgecolors='none',
                  )
        
        # Shadow effect to outliers- plot slightly larger dark points underneath (non-outliers only)
        ax.scatter(log_re[mask_out], y_pred[mask_out],
                  color='black',
                  marker='o',
                  s=50,
                  alpha=1.0,
                  edgecolors='none')
        
        # Outliers as solid black dots
        ax.scatter(log_re[mask_out], y_pred[mask_out],
                  color='grey',
                  s=35,
                  alpha=1.0,
                  marker='o',
                  label='Outliers')

        # Best-fit line & sigma bands
        x0, x1 = log_re.min(), log_re.max()
        def L(x, off=0): return slope * x + intercept + off

        ax.plot([x0, x1], [L(x0), L(x1)], 'k-', lw=2.5, label='Best-fit')
        ax.plot([x0, x1], [L(x0, std_resid), L(x1, std_resid)], 'k--', lw=1.5)
        ax.plot([x0, x1], [L(x0, -std_resid), L(x1, -std_resid)], 'k--', lw=1.5, label=r'$1\sigma$')
        ax.plot([x0, x1], [L(x0, threshold_sigma * std_resid),
                           L(x1, threshold_sigma * std_resid)],
                'k:', lw=1.5, label=fr'{threshold_sigma}$\sigma$')
        ax.plot([x0, x1], [L(x0, -threshold_sigma * std_resid),
                           L(x1, -threshold_sigma * std_resid)],
                'k:', lw=1.5)

        # Coefficient annotations
        txt = (
            fr"$a={res['a_mean']:.3f}\pm{res['a_error']:.3f}$" "\n"
            fr"$b={res['b_mean']:.3f}\pm{res['b_error']:.3f}$" "\n"
            fr"$c={res['c_mean']:.3f}\pm{res['c_error']:.3f}$"
        )
        ax.text(0.97, 0.03, txt,
                transform=ax.transAxes,
                ha='right', va='bottom',
                fontsize=18,
                bbox=dict(facecolor='white', alpha=0.8))

        #ax.set_title(f"{title} ({method} fit)", fontsize=16)
        ax.set_xlabel(r'$\log R_{\rm e}\,[\mathrm{kpc}]$', fontsize=22)

        # Y-label via concatenation (no f-string backslashes)
        y_label = (
            r'$a\,'
            + sigma_labels[i]
            + r' + b\,\log\langle I_{\rm e}\rangle + c$'
        )
        ax.set_ylabel(y_label, fontsize=22)
        ax.tick_params(labelsize=16)
        i+=1
    # Legend and save
    axes[1].legend(fontsize=18, loc='upper left', frameon=False)
    #clean_lbl = sigma_label.replace('\\','').replace('{','').replace('}','').replace(' ','_')
    method_str = f"{method}_fit"
    #dataset_str = f"{labels[0]}_{labels[1]}".replace(" ", "_")
    fname = f"figures/comparison_{method_str}.pdf"
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if method == 'direct':
        fig.suptitle('Direct fits', fontsize=22)
    elif method == 'orthogonal':
        fig.suptitle('Orthogonal fits', fontsize=22)
    else:
        raise ValueError('Invalid fitting method.')
    plt.savefig(fname)
    plt.show()

    return {labels[0]: result1, labels[1]: result2}'''
