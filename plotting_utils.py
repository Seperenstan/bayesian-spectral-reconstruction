import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import pandas as pd
from analysis_utils import omega_to_wavelength, wavelength_to_omega
sns.set(style="darkgrid")
c_nm_fs = 299792458 * 1e-6 

def plot_toy_data(x_values, y_values, noise_level, fit=None, fit_degree=None, x_fit=None, y_fit=None):

    plt.figure(figsize=(6, 4))

    plt.plot(
        x_values, y_values, 'o',
        markersize=4,
        color='black',
        label='Toy Data'
    )

    if fit is not None:
        assert fit_degree is not None, "fit_degree must be provided if fit is given"
        assert x_fit is not None, "x_fit must be provided if fit is given"
        assert y_fit is not None, "y_fit must be provided if fit is given"
        label = f'Polynomial fit (degree {fit_degree})'
        plt.plot(x_fit, y_fit, 'r-', linewidth=2, label=label)

    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title(f'Toy Data with Noise Level = {noise_level}', fontsize=14, weight='bold')
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_log_likelihood_complexity(x_values, y_values, degree_range, log_likelihoods):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(degree_range, log_likelihoods, marker='o')
    ax[0].set_xlabel('Polynomial Degree')
    ax[0].set_ylabel('Log Likelihood')
    ax[0].set_title('Log Likelihood vs Polynomial Degree')

    ax[1].plot(degree_range[2:], log_likelihoods[2:], marker='o')
    ax[1].set_xlabel('Polynomial Degree')
    ax[1].set_ylabel('Log Likelihood')
    ax[1].set_title('Log Likelihood vs Polynomial Degree (Zoomed In)')
    ax[1].set_xticks(range(3, max(degree_range), 5))
    ax[1].set_xticklabels(range(3, max(degree_range), 5))

    plt.tight_layout()
    plt.show()

    selected_degrees = [3, 5, 15, 25]
    x_fit = np.linspace(np.min(x_values), np.max(x_values), 1000)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.flatten()

    for i, degree in enumerate(selected_degrees):
        fit = np.polyfit(x_values, y_values, degree)
        y_fit = np.polyval(fit, x_fit)

        axs[i].plot(x_fit, y_fit, 'r-', label=f'Polynomial fit (degree {degree})')
        axs[i].plot(x_values, y_values, 'o', label='Data')
        axs[i].legend()
        axs[i].set_title(f'Degree {degree} Fit')
        axs[i].set_xlabel('x')
        axs[i].set_ylabel('y')

    plt.tight_layout()
    plt.show()
    return fig, axs

def plot_train_test_likelihoods(results_dict, include_summary=False):
    
    train_mean = results_dict['train_mean']
    train_std = results_dict['train_std']
    test_mean = results_dict['test_mean']
    test_std = results_dict['test_std']
    degrees = results_dict['degrees']
    n_samples = results_dict['n_samples']
    train_all = results_dict['train_likelihoods_all']
    test_all = results_dict['test_likelihoods_all']
    
    n_runs = len(train_all)
    n_plot_runs = min(n_runs, 9)

    fig, axes = plt.subplots(3, 3, figsize=(13, 10))  # Smaller subplots
    fig.suptitle(f'Train/Test Likelihood per Split (n={n_samples}, runs={n_runs})', fontsize=15)
    
    for run in range(n_plot_runs):
        row, col = divmod(run, 3)
        ax = axes[row, col]
        ax.plot(degrees, train_all[run], 'o-', label='Train', color='steelblue')
        ax.plot(degrees, test_all[run], 's--', label='Test', color='indianred')
        ax.set_title(f'Run {run+1}', fontsize=10)
        ax.set_xlabel('Degree')
        ax.set_ylabel('Log Likelihood')
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8)
    
    for i in range(n_plot_runs, 9):
        fig.delaxes(axes.flatten()[i])
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    if include_summary:
        plt.figure(figsize=(9, 6))
        plt.errorbar(degrees, train_mean, yerr=train_std, fmt='o-', color='steelblue',
                    label='Train (avg)', capsize=4, lw=2)
        plt.errorbar(degrees, test_mean, yerr=test_std, fmt='s--', color='indianred',
                    label='Test (avg)', capsize=4, lw=2)
        plt.xlabel('Polynomial Degree')
        plt.ylabel('Log Likelihood')
        plt.title(f'Average Log Likelihood Over {n_runs} Splits')
        plt.legend()
        plt.grid(True)
        plt.show()
def plot_split_ratio_results(results_dict, n_samples=50, noise_level=5):
    n_plots = len(results_dict)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    axes = axes.flatten()
    
    for i, (label, result) in enumerate(results_dict.items()):
        degrees = result['degrees']
        train_mean = result['train_mean']
        train_std = result['train_std']
        test_mean = result['test_mean']
        test_std = result['test_std']
        test_size = result['test_size']
        
        ax = axes[i]
        ax.errorbar(degrees, train_mean, yerr=train_std, fmt='o-b',
                    label=f'Train (n={int(n_samples * (1 - test_size))})', 
                    capsize=3, alpha=0.8)
        ax.errorbar(degrees, test_mean, yerr=test_std, fmt='s--r', 
            label=f'Test (n={int(n_samples * test_size)})', capsize=3, alpha=0.8)

        
        # Annotate the LL difference per degree
        for d, train_ll, test_ll in zip(degrees, train_mean, test_mean):
            diff = test_ll - train_ll  # or abs() if you prefer magnitude only
            ax.annotate(f'{diff:.1e}',  
                        (d, (train_ll + test_ll) / 2), 
                        textcoords="offset points",
                        xytext=(0, 15), 
                        ha='center',
                        fontsize=9,
                        color='black')
        diff_patch = mpatches.Patch(color='gray', alpha=0.0, label='Δ = Test LL - Train LL (annotated)')
        ax.legend(handles=ax.get_legend_handles_labels()[0] + [diff_patch],
          labels=ax.get_legend_handles_labels()[1] + [diff_patch.get_label()])
        ax.set_title(label)
        ax.set_xlabel('Polynomial Degree')
        ax.set_ylabel('Log Likelihood')
    
    plt.suptitle(f'Effect of Train/Test Split Ratios (Total n={n_samples}, noise={noise_level})', 
                 fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

def plot_bayesian_model_comparison(results):
    prior_variances = list(results.keys())
    degrees = list(next(iter(results.values())).keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    for i, prior_var in enumerate(prior_variances[:3]):
        log_marginal_likelihoods = [results[prior_var][deg] for deg in degrees]
        ax = axes[i//2, i%2] if i < 2 else axes[1, 0]
        ax.plot(degrees, log_marginal_likelihoods, 'o-', linewidth=2, markersize=8)
        ax.set_xlabel('Polynomial Degree')
        ax.set_ylabel('Log Marginal Likelihood')
        ax.set_title(f'Model Selection (Prior Variance = {prior_var})')

        optimal_degree = degrees[np.argmax(log_marginal_likelihoods)]
        ax.axvline(optimal_degree, color='red', linestyle='--', alpha=0.7,
                   label=f'Optimal: degree {optimal_degree}')
        ax.legend()

    ax = axes[1, 1]
    for prior_var in prior_variances:
        log_marginal_likelihoods = [results[prior_var][deg] for deg in degrees]
        ax.plot(degrees, log_marginal_likelihoods, 'o-', linewidth=2,
                label=f'Prior var = {prior_var}')

    ax.set_xlabel('Polynomial Degree')
    ax.set_ylabel('Log Marginal Likelihood')
    ax.set_title('Effect of Prior Variance on Model Selection')
    ax.legend()

    plt.tight_layout()
    plt.show()
def plot_bayesian_fit(analysis_result, true_coeffs=None, coeffs_are_fitted=False, ax_pair=None, sigma_prior=None):
    x = analysis_result['x']
    y = analysis_result['y']
    x_pred = analysis_result['x_pred']
    y_pred_mean = analysis_result['y_pred_mean']
    y_pred_std = analysis_result['y_pred_std']
    param_means = analysis_result['param_means']
    param_stds = analysis_result['param_stds']
    degree = analysis_result['model'].degree

    if ax_pair is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    else:
        ax1, ax2 = ax_pair

    ax1.scatter(x, y, alpha=0.6, color='navy', s=30, label='Observed data')
    ax1.plot(x_pred, y_pred_mean, 'crimson', linewidth=2, label='Posterior mean')
    ax1.fill_between(x_pred, y_pred_mean - 2*y_pred_std, y_pred_mean + 2*y_pred_std,
                     color='crimson', alpha=0.2, label='95% confidence interval')
    ax1.set_xlabel('x', fontsize=10)
    ax1.set_ylabel('y', fontsize=10)
    if sigma_prior is not None:
        ax1.set_title(rf'Bayesian Fit with $\sigma_{{\mathrm{{prior}}}}$ = {sigma_prior}', fontsize=12)
    else:
        ax1.set_title(f'Degree {degree} Fit', fontsize=12)
    ax1.legend(fontsize=9)

    param_names = [rf'${{p_{i}}}\ (x^{i})$' for i in range(degree + 1)]
    y_pos = np.arange(len(param_names))
    ax2.errorbar(param_means, y_pos, xerr=2 * param_stds, fmt='o', capsize=4,
                 label='Estimate ± 2 std')

    if true_coeffs is not None:
        true_vals = true_coeffs[:degree + 1]
        y_pos_tv = y_pos[:len(true_vals)]
        ax2.plot(true_vals, y_pos_tv, 'x', markersize=6, color='red',
                 label='True coefficients' if not coeffs_are_fitted else 'np.polyfit coefficients')
        for i, val in enumerate(true_vals):
            ax2.annotate(f'{val:.2f}', (val, y_pos_tv[i]), xytext=(5, 10),
                         textcoords='offset points', fontsize=8, color='red')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(param_names, fontsize=10)
    ax2.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.4)
    ax2.set_xlabel('Parameter value', fontsize=10)
    ax2.set_title('Posterior Parameters', fontsize=12)
    ax2.legend(fontsize=9)

    if ax_pair is None:
        plt.tight_layout()
        return fig, (ax1, ax2)

def print_bayesian_summary(analysis_result, true_coeffs=None):
    degree = analysis_result['model'].degree
    param_means = analysis_result['param_means']
    param_stds = analysis_result['param_stds']
    log_marginal_likelihood = analysis_result['log_marginal_likelihood']

    print(f"Polynomial degree: {degree}")
    print(f"Log marginal likelihood: {log_marginal_likelihood:.2f}")
    print("\nParameter estimates (mean ± 2*std):")
    for i, (mean, std) in enumerate(zip(param_means, param_stds)):
        print(rf"  p_{i} (x**{i}): {mean:8.3f} ± {2*std:.3f}")
    if true_coeffs is not None:
        print("\nTrue coefficients:")
        for i, coeff in enumerate(true_coeffs[:degree + 1]):
            print(rf"  p_{i} (x**{i}): {coeff:8.3f}")


def plot_synthetic_data(freq_grid, delay_grid, true_spectrum, noisy_intensity,spectrum_is_in_wavelength=False,
                        title="Synthetic Spectrum and Measured Intensities", figsize=(8, 4)):
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight='bold')
    lambda_grid = omega_to_wavelength(freq_grid)
    jacobian = np.abs(freq_grid**2 / (2 * np.pi * c_nm_fs ))
    if spectrum_is_in_wavelength:
        x_grid = lambda_grid
        ax[0].set_xlabel("Wavelength (λ)")
        true_spectrum = true_spectrum
        ax[0].set_xlabel("Wavelength (λ)")
    else:
        x_grid = freq_grid
        true_spectrum = true_spectrum
        ax[0].set_xlabel("Angular Frequency (ω)")
    
    ax[0].plot(x_grid, true_spectrum, 'r-', linewidth=2)
    ax[0].set_title("Ground Truth Spectrum")
    ax[0].set_ylabel("Spectral Intensity (a.u.)")
    ax[0].grid(True)

    ax[1].plot(delay_grid, noisy_intensity, label="Noisy Measurement", alpha=0.6)
    ax[1].set_title("Simulated Intensity Measurements")
    ax[1].set_xlabel("Delay (τ)")
    ax[1].set_ylabel("Measured Intensity (a.u.)")
    ax[1].legend()
    ax[1].grid(True)

    plt.tight_layout()
    return fig, ax
from matplotlib.ticker import FuncFormatter

def plot_grid_search_results(
    log_ml_results,
    sigma_vals,
    length_scale_vals,
    figsize=(8, 6),
    cmap="magma"
):
    sigma_vals = sorted(sigma_vals)
    length_scale_vals = sorted(length_scale_vals)

    df = pd.DataFrame(index=sigma_vals, columns=length_scale_vals, dtype=float)

    for (sigma, l), value in log_ml_results.items():
        df.loc[sigma, l] = value

    plt.figure(figsize=figsize)
    ax = sns.heatmap(
        df,
        cmap=cmap,
        annot=True,
        fmt=".1e",
        cbar_kws={"label": "Log Marginal Likelihood"}
    )

    ax.set_xlabel("Length Scale (l)")
    ax.set_ylabel("Sigma (σ)")
    ax.set_title("Log Marginal Likelihood Grid Search Heatmap")


    cbar = ax.collections[0].colorbar
    cbar.formatter = FuncFormatter(lambda val, _: f"{val:.1e}")
    cbar.update_ticks()

    plt.tight_layout()
    plt.show()
def compare_log_ml_curves(log_ml_small, log_ml_regular, sigma, length_scale_vals, delays_small_sample, delays_regular_sample):
    def dict_to_df(data):
        index = [key[1] for key in data.keys()]
        columns = [key[0] for key in data.keys()]
        df = pd.DataFrame(data=list(data.values()), index=index, columns=[columns[0]])
        return df

    df_small = dict_to_df(log_ml_small)
    df_regular = dict_to_df(log_ml_regular)


    if sigma in df_small.columns:
        y_small = df_small[sigma] 
    else:
        raise ValueError(f"Sigma {sigma} not found in df_small columns: {df_small.columns}")

    if sigma in df_regular.columns:
        y_regular = df_regular[sigma]
    else:
        raise ValueError(f"Sigma {sigma} not found in df_regular columns: {df_regular.columns}")
    optimal_idx_small = np.nanargmax(y_small)
    optimal_l_small = length_scale_vals[optimal_idx_small]

    optimal_idx_regular = np.nanargmax(y_regular)
    optimal_l_regular = length_scale_vals[optimal_idx_regular]

    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    axs[0].plot(length_scale_vals, y_small, marker="o", linestyle="-", color="firebrick")
    axs[0].axvline(optimal_l_small, color="firebrick", linestyle=":", label=f"Optimal l = {optimal_l_small:.2e}")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Length Scale (l)")
    axs[0].set_ylabel("Log Marginal Likelihood")
    axs[0].set_title(f"Small Sample with size {len(delays_small_sample)}")
    axs[0].legend()
    axs[0].grid(True, which="both", ls="--", lw=0.5)

    axs[1].plot(length_scale_vals, y_regular, marker="s", linestyle="--", color="navy")
    axs[1].axvline(optimal_l_regular, color="navy", linestyle=":", label=f"Optimal l = {optimal_l_regular:.2e}")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Length Scale (l)")
    axs[1].set_title(f"Regular Sample with size {len(delays_regular_sample)}")
    axs[1].legend()
    axs[1].grid(True, which="both", ls="--", lw=0.5)

    plt.tight_layout()
    plt.show()
def plot_reconstruction_comparison(comparison_dict, true_delays, true_intensities):
    model_names = [name for name in comparison_dict if name != 'summary']
    colors = ['red', 'blue', 'green', 'orange', 'purple']

    fig = plt.figure(figsize=(14, 4))
    gs = GridSpec(1, 2, width_ratios=[4, 1], figure=fig)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax1.plot(true_delays, true_intensities, 'k-', linewidth=2, label='True', alpha=0.5)
    for i, name in enumerate(model_names):
        res = comparison_dict[name]
        ax1.plot(res['eval_delays'], res['predicted'], 
                 color=colors[i % len(colors)], label=name, alpha=0.8)
        if res['predicted_std'] is not None:
            ax1.fill_between(res['eval_delays'],
                             res['predicted'] - 2 * res['predicted_std'],
                             res['predicted'] + 2 * res['predicted_std'],
                             color=colors[i % len(colors)], alpha=0.2)

    ax1.set_xlabel('Delay (fs)')
    ax1.set_ylabel('Intensity (a.u.)')
    ax1.set_title('Reconstruction Comparison')
    ax1.set_xlim(-60, 60)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    rmses = [comparison_dict['summary'][name] for name in model_names]
    x_pos = np.arange(len(model_names)) * 0.5
    bar_width = 0.3

    ax2.bar(x_pos, rmses, width=bar_width, color=colors[:len(model_names)], alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.set_ylabel('RMSE')
    ax2.set_title('Reconstruction Error (RMSE)')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)

    for i, v in enumerate(rmses):
        ax2.text(x_pos[i], v + 0.01 * max(rmses), f"{v:.2e}", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.show()
    return fig, (ax1, ax2)


def plot_spectrum_comparison(model, omegas,scale_factor=1.0, ground_truth_spectrum=None, 
                             title="Bayesian RBF Spectrum Reconstruction", figsize=(10, 6), 
                              spectrum_is_in_wavelength=True, include_std=True):
    if not model.fitted:
        raise ValueError("Model must be fitted first.")
    
    S_omega = model.mu_post
    predicted_interferogram = model.R @ S_omega
    S_omega *= scale_factor
    omega_grid = model.freq_grid

    std_omega = np.sqrt(np.diag(model.Sigma_post))  

    lambda_grid = omega_to_wavelength(omega_grid)
    wls = omega_to_wavelength(omegas)
    jacobian = np.abs(omega_grid**2 / (2 * np.pi * c_nm_fs))  # dω/dλ
    jacobian_gt = np.abs(omegas**2 / (2 * np.pi * c_nm_fs))  # dω/dλ for ground truth
    S_lambda = S_omega * jacobian
    std_lambda = std_omega * jacobian  # Uncertainty in λ-domain

    if ground_truth_spectrum is not None:
        if spectrum_is_in_wavelength:
            gt_lambda = ground_truth_spectrum
            inverse_jacobian = 1 / jacobian_gt
            gt_w = ground_truth_spectrum * inverse_jacobian
        else:
            gt_lambda = ground_truth_spectrum * jacobian_gt
            gt_w = ground_truth_spectrum

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1, 1], hspace=0.4, wspace=0.3)

    ax_omega = fig.add_subplot(gs[0, 0])
    ax_omega.plot(omega_grid, S_omega, 'b-', linewidth=2, label='Posterior Mean')
    if include_std:
        ax_omega.fill_between(omega_grid, S_omega - std_omega, S_omega + std_omega, color='blue', alpha=0.3, label='±1σ')
    if ground_truth_spectrum is not None:
        ax_omega.plot(omegas, gt_w, 'r--', linewidth=2, label='Ground Truth')
    ax_omega.set_xlabel(r'Angular Frequency $\omega$ (rad/fs)')
    ax_omega.set_ylabel(r'Spectrum S($\omega$) (a.u.)')
    ax_omega.set_title('Spectrum (Angular Frequency)')
    ax_omega.legend()
    ax_omega.set_xlim(0, np.max(omega_grid))

    ax_lambda = fig.add_subplot(gs[0, 1])
    ax_lambda.plot(lambda_grid, S_lambda, 'b-', linewidth=2, label='Posterior Mean')
    if include_std:
        ax_lambda.fill_between(lambda_grid, S_lambda - std_lambda, S_lambda + std_lambda, color='blue', alpha=0.3, label='±1σ')
    if ground_truth_spectrum is not None:
        ax_lambda.plot(wls, gt_lambda, 'r--', linewidth=2, label='Ground Truth')
    ax_lambda.set_xlabel('Wavelength (nm)')
    ax_lambda.set_ylabel(r'Spectrum S($\lambda$) (a.u.)')
    ax_lambda.set_title('Spectrum (Wavelength)')
    ax_lambda.legend()

    ax_intensity = fig.add_subplot(gs[1, :])
    ax_intensity.plot(model.delay_grid, predicted_interferogram, 'g-', linewidth=2, label='Predicted')
    ax_intensity.plot(model.delay_grid, model.y, 'k.', markersize=2.5, label='Observed', alpha=0.7)
    ax_intensity.set_xlabel('Delay (fs)')
    ax_intensity.set_ylabel('Intensity (a.u.)')
    ax_intensity.set_title('Interferogram Comparison')
    ax_intensity.legend()

    fig.suptitle(f"{title} with log-ML {model.marginal_likelihood():2f}", fontsize=14, fontweight='bold')

    return fig, (ax_omega, ax_lambda, ax_intensity)
