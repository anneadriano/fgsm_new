'''
Comapres simulated data and real data
Need to take only debris from real light curves
Takes 5000 points from each dataset and plots pdf
'''

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.stats import ks_2samp

points = 1000

sim_data_path = '/home/anne/scripts/fgsm/data_all/X.pt' # normalized
real_data_path = '/home/anne/scripts/fgsm/data_all/X_all.pt' # normalized
labels_path = '/home/anne/scripts/fgsm/data_all/y_all.pt' # normalized

# real_data_path = '/home/anne/scripts/depAI_proj/data/X_all_unorm.pt' # unnormalized
# labels_path = '/home/anne/scripts/depAI_proj/data/y_all.pt' # unnormalized

save_loc = '/home/anne/scripts/fgsm/figures/'

def ks_test(sim, real, points):
    # # --- subsample 5000 points ---
    rng = np.random.default_rng(42)  # seed for reproducibility
    n = points
    sim_samp = rng.choice(sim, size=min(n, sim.size), replace=False)
    real_samp = rng.choice(real, size=min(n, real.size), replace=False)

    res = ks_2samp(sim_samp, real_samp, alternative='two-sided', mode='auto')

    return res

def ks_test_stable(sim, real, n_samples=points, n_repeats=100, seed=42):
    rng = np.random.default_rng(seed)
    d_stats = []
    p_vals = []

    for _ in range(n_repeats):
        sim_samp = rng.choice(sim, size=min(n_samples, sim.size), replace=False)
        real_samp = rng.choice(real, size=min(n_samples, real.size), replace=False)
        
        res = ks_2samp(sim_samp, real_samp, alternative='two-sided', mode='auto')
        d_stats.append(res.statistic)
        p_vals.append(res.pvalue)

    # summarize results
    summary = {
        "D_stat_median": np.median(d_stats),
        "D_stat_min": np.min(d_stats),
        "D_stat_max": np.max(d_stats),
        "pval_median": np.median(p_vals),
        "pval_min": np.min(p_vals),
        "pval_max": np.max(p_vals)
    }
    return d_stats, p_vals, summary

def plot_ecdfs(sim, real, n_samples=points, seed=42, show_ks=True, title=None):
    """
    Plot empirical CDFs (ECDFs) for two datasets (simulated vs. real).
    
    Parameters
    ----------
    sim : array-like
        Simulated data values (1D or multi-D; will be flattened).
    real : array-like
        Real data values (1D or multi-D; will be flattened).
    n_samples : int, optional
        Number of points to subsample from each dataset for plotting (default 1000).
        If a dataset has fewer points, all available points are used.
    seed : int, optional
        Random seed for reproducibility of subsampling.
    show_ks : bool, optional
        If True, compute the two-sample KS test and annotate the D gap on the plot.
    title : str or None, optional
        Optional plot title.

    Returns
    -------
    ks_result : dict or None
        If show_ks=True, returns {"D": float, "pvalue": float, "x_at_D": float}.
        Otherwise returns None.
    """
    # Flatten and clean
    sim = np.asarray(sim).ravel()
    real = np.asarray(real).ravel()
    sim = sim[np.isfinite(sim)]
    real = real[np.isfinite(real)]

    # Subsample
    rng = np.random.default_rng(seed)
    n_sim = min(n_samples, sim.size)
    n_real = min(n_samples, real.size)
    sim_s = rng.choice(sim, size=n_sim, replace=False)
    real_s = rng.choice(real, size=n_real, replace=False)

    # ECDF helper
    def ecdf(x):
        x_sorted = np.sort(x)
        y = np.arange(1, x_sorted.size + 1) / x_sorted.size
        return x_sorted, y

    x_sim, y_sim = ecdf(sim_s)
    x_real, y_real = ecdf(real_s)

    # Plot ECDFs
    plt.figure(figsize=(7, 5))
    plt.step(x_sim, y_sim, where='post', label='Simulated', linewidth=2)
    plt.step(x_real, y_real, where='post', label='Real', linewidth=2, color='red')

    plt.xlabel('Value')
    plt.ylabel('Empirical CDF')
    if title:
        plt.title(title)
    else:
        plt.title(f'ECDFs (n={n_sim} vs. n={n_real})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f'/home/anne/scripts/fgsm/figures/ecdf.png', dpi=400, bbox_inches='tight')

    ks_info = None
    if show_ks:
        # Compute KS test and annotate the maximum vertical gap D
        res = ks_2samp(sim_s, real_s, alternative='two-sided', mode='auto')

        # To find where the max vertical gap occurs, evaluate both ECDFs on a common grid
        grid = np.sort(np.unique(np.concatenate([x_sim, x_real])))
        # ECDF values at grid (right-continuous ECDF)
        def ecdf_at(x_sorted, y, grid):
            # For each grid value, find last index where x_sorted <= grid
            idx = np.searchsorted(x_sorted, grid, side='right') - 1
            idx = np.clip(idx, -1, len(y)-1)
            out = np.zeros_like(grid, dtype=float)
            mask = idx >= 0
            out[mask] = y[idx[mask]]
            return out

        y_sim_g = ecdf_at(x_sim, y_sim, grid)
        y_real_g = ecdf_at(x_real, y_real, grid)
        diffs = np.abs(y_sim_g - y_real_g)
        i_max = np.argmax(diffs)
        x_at_D = grid[i_max]
        D = diffs[i_max]

        # Vertical annotation line
        plt.vlines(x_at_D, y_sim_g[i_max], y_real_g[i_max], colors='k', linestyles='--', alpha=0.8)
        # Text box
        plt.text(x_at_D + 0.4, (y_sim_g[i_max] + y_real_g[i_max]) / 2,
                 f'D = {D:.3f}\np = {res.pvalue:.2e}',
                 ha='left', va='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.savefig(f'/home/anne/scripts/fgsm/figures/ecdf.png', dpi=400, bbox_inches='tight')
        ks_info = {"D": float(res.statistic), "pvalue": float(res.pvalue), "x_at_D": float(x_at_D)}

    plt.tight_layout()
    return ks_info


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------

sim_data = torch.load(sim_data_path).float()[:,:,0]
real_data = torch.load(real_data_path).float()
real_labels = torch.load(labels_path).long()

print('Simulated data shape:', sim_data.shape)
print('Real data shape:', real_data.shape)
print('Labels shape:', real_labels.shape)

# Take only debris from real data
real_data_deb = real_data[real_labels == 0] #0 for debris, 1 for satellites
real_data_sat = real_data[real_labels == 1] #1 for satellites
print('Real debris data shape:', real_data_deb.shape)

# Flatten and convert to np
sim_data_flat = sim_data.flatten().numpy()
real_sat_flat = real_data_sat.flatten().numpy()
real_deb_flat = real_data_deb.flatten().numpy()

print('Simulated data points:', sim_data_flat.shape)
print('Real debris data points:', real_deb_flat.shape)

# perform KS test
# res = ks_test(sim_data_flat, real_deb_flat, points)
# d_stats, p_vals, summary = ks_test_stable(sim_data_flat, real_deb_flat)

# print("\n--- KS TEST RESULTS (100 repeats, n=1000) ---")
# print("Median D:", summary["D_stat_median"])
# print("D range: [{:.4f}, {:.4f}]".format(summary["D_stat_min"], summary["D_stat_max"]))
# print("Median p-value:", summary["pval_median"])
# print("p-value range: [{:.2e}, {:.2e}]".format(summary["pval_min"], summary["pval_max"]))
# print('---------------------------------------------\n')

ks_info = plot_ecdfs(sim_data_flat, real_deb_flat, n_samples=1000, seed=42, show_ks=True,
                     title="Simulated vs Real Light Curves — ECDFs")
print(ks_info)  # {'D': 0.xxx, 'pvalue': y.yyE-zz, 'x_at_D': value}



