"""
Regenerate the figures used in the README and the portfolio.

This script does no modelling of its own. It imports the project's own code
(models.py and analysis_utils.py), runs the same pipeline as the notebook, and
re-renders the results in a dark theme so they match the rest of the portfolio.
Run from the repo root:

    python make_figures.py

Writes themed PNGs into figures/.
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import analysis_utils as A
from models import BayesianRBF

# --- site theme -------------------------------------------------------------
BG = "#0f1420"
TEXT = "#e6edf6"
MUTED = "#9aa7b8"
SPINE = "#3a465c"
TEAL = "#2dd4bf"
VIOLET = "#a78bfa"
AMBER = "#fbbf24"

mpl.rcParams.update({
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": SPINE,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#1d2536",
    "axes.grid": True,
    "font.size": 12,
    "legend.frameon": False,
    "figure.dpi": 130,
})

TRUE_COEFFS = np.array([1, 1, 1, -10])  # x^0, x^1, x^2, x^3 (decoded toy cubic)


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)


os.makedirs("figures", exist_ok=True)


# --- figure 1: model selection ----------------------------------------------
def fig_model_selection():
    """Left: held-out likelihood exposes overfitting. Right: the Bayesian
    evidence peaks at a finite degree on its own. Both from analysis_utils."""
    np.random.seed(0)
    tt = A.analyze_train_test_split(n_samples=40, noise_level=25, n_runs=12, max_degree=10)
    degrees = list(tt["degrees"])

    ev = A.analyze_bayesian_models(min_degree=3, max_degree=12,
                                   prior_variances=[0.1, 1.0, 10.0], noise_std=25)
    colors = {0.1: TEAL, 1.0: VIOLET, 10.0: AMBER}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    a1.plot(degrees, tt["train_mean"], "-o", color=TEAL, lw=2, ms=5, label="Train")
    a1.plot(degrees, tt["test_mean"], "-s", color=VIOLET, lw=2, ms=5, label="Test (held out)")
    a1.set_xlabel("Polynomial degree"); a1.set_ylabel("Log-likelihood / point")
    a1.set_title("Maximum likelihood overfits", fontsize=13)
    a1.legend()

    for pv, row in ev.items():
        degs = list(row.keys())
        a2.plot(degs, [row[d] for d in degs], "-o", lw=2, ms=4,
                color=colors[pv], label=f"prior var = {pv}")
    a2.set_xlabel("Polynomial degree"); a2.set_ylabel("Log marginal likelihood")
    a2.set_title("Bayesian evidence picks complexity", fontsize=13)
    a2.legend(fontsize=9)
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig("figures/model-selection.png", bbox_inches="tight")
    plt.close(fig)
    print("model selection: done")


# --- figure 2: Bayesian coefficient posterior -------------------------------
def fig_coefficients():
    """Degree-3 posterior: predictive band + recovered coefficients vs truth."""
    np.random.seed(42)
    r = A.analyze_bayesian_fit(degree=3, prior_variance=1.0, noise_std=25, n_samples=50)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3),
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    a1.plot(r["x"], r["y"], "o", color=MUTED, ms=5, alpha=0.8, label="Noisy data")
    a1.plot(r["x_pred"], r["y_pred_mean"], color=VIOLET, lw=2.2, label="Posterior mean")
    a1.fill_between(r["x_pred"], r["y_pred_mean"] - 2 * r["y_pred_std"],
                    r["y_pred_mean"] + 2 * r["y_pred_std"], color=VIOLET, alpha=0.2,
                    lw=0, label="95% predictive band")
    xg = np.linspace(r["x"].min(), r["x"].max(), 200)
    a1.plot(xg, np.polynomial.polynomial.polyval(xg, TRUE_COEFFS), color=TEAL,
            lw=1.8, ls="--", label="True cubic")
    a1.set_xlabel("x"); a1.set_ylabel("y")
    a1.set_title("Degree-3 Bayesian fit", fontsize=13)
    a1.legend(fontsize=9)

    means, stds = r["param_means"], r["param_stds"]
    ypos = np.arange(len(means))
    a2.errorbar(means, ypos, xerr=2 * stds, fmt="o", color=VIOLET, capsize=5,
                lw=2, ms=7, label="Posterior $\\pm 2\\sigma$")
    a2.plot(TRUE_COEFFS, ypos, "X", color=TEAL, ms=11, label="True value")
    a2.set_yticks(ypos); a2.set_yticklabels([f"$p_{i}$" for i in ypos])
    a2.axvline(0, color=SPINE, lw=1, ls=":")
    a2.set_xlabel("Coefficient value")
    a2.set_title("Recovered coefficients", fontsize=13)
    a2.legend(fontsize=9)
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig("figures/bayesian-coefficients.png", bbox_inches="tight")
    plt.close(fig)
    print("coefficients: posterior mean", np.round(means, 2), "true", TRUE_COEFFS)


# --- figure 3: synthetic spectrum reconstruction ----------------------------
def fig_synthetic():
    d, omega, S, I = A.generate_synthetic_data(n_delays=200)
    m = BayesianRBF(d, omega, sigma=30, length_scale=5)
    m.fit(I)
    rec = m.mu_post
    std = np.sqrt(np.diag(m.Sigma_post))
    pred = m.R @ rec

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4),
                                 gridspec_kw={"width_ratios": [1, 1.1]})
    a1.plot(omega, S, color=TEAL, lw=2.5, label="Ground truth")
    a1.plot(omega, rec, color=VIOLET, lw=2, ls="--", label="Posterior mean")
    a1.fill_between(omega, rec - 2 * std, rec + 2 * std, color=VIOLET, alpha=0.22,
                    lw=0, label="95% credible band")
    a1.set_xlabel("Angular frequency $\\omega$ (rad/fs)")
    a1.set_ylabel("Spectral intensity (a.u.)")
    a1.set_title("Recovered spectrum", fontsize=13)
    a1.legend()

    a2.plot(d, I, ".", color=MUTED, ms=2.5, alpha=0.6, label="Measured interferogram")
    a2.plot(d, pred, color=TEAL, lw=1.3, label="Forward model $R\\,\\hat S$")
    a2.set_xlabel("Delay $\\tau$ (fs)"); a2.set_ylabel("Intensity (a.u.)")
    a2.set_title("Interferogram fit", fontsize=13)
    a2.legend()
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig("figures/synthetic-reconstruction.png", bbox_inches="tight")
    plt.close(fig)
    print("synthetic: corr(rec, truth) =", round(np.corrcoef(rec, S)[0, 1], 4))


# --- real data: shared fit --------------------------------------------------
def _fit_real():
    ed = A.load_interferogram_data()
    delays, intensity = ed["delays"], ed["intensity"]
    omega_grid, wls, spectrum_gt = ed["omega_grid"], ed["wls"], ed["spectrum_gt"]
    noise = A.estimate_noise_from_edges(intensity, edge_count=200)
    m = BayesianRBF(delays, omega_grid, sigma=1000, length_scale=1e-3, noise_std=noise)
    m.fit(intensity_measurements=intensity)
    # spectrum into the wavelength domain (Jacobian dw/dlambda), then normalize
    lam = A.omega_to_wavelength(omega_grid)
    jac = np.abs(omega_grid ** 2 / (2 * np.pi * A.c_nm_fs))
    S_lam = m.mu_post * jac
    std_lam = np.sqrt(np.diag(m.Sigma_post)) * jac
    norm = S_lam.max()
    return m, delays, intensity, lam, S_lam / norm, std_lam / norm, wls, spectrum_gt


# --- figure 4: real FTS reconstruction --------------------------------------
def fig_real():
    m, delays, intensity, lam, S_lam, std_lam, wls, gt = _fit_real()
    pred = m.R @ m.mu_post
    gt_n = gt / gt.max()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4),
                                 gridspec_kw={"width_ratios": [1, 1.1]})
    a1.plot(wls, gt_n, color=TEAL, lw=1.4, alpha=0.8, label="Reference spectrum")
    a1.plot(lam, S_lam, color=VIOLET, lw=2.4, label="Posterior mean")
    a1.fill_between(lam, S_lam - 2 * std_lam, S_lam + 2 * std_lam, color=VIOLET,
                    alpha=0.22, lw=0, label="95% credible band")
    a1.set_xlim(600, 1000)
    a1.set_xlabel("Wavelength (nm)"); a1.set_ylabel("Spectral intensity (a.u.)")
    a1.set_title("Recovered spectrum from real FTS data", fontsize=13)
    a1.legend(fontsize=9)

    a2.plot(delays, intensity, ".", color=MUTED, ms=2, alpha=0.5,
            label="Measured interferogram")
    a2.plot(delays, pred, color=TEAL, lw=1.0, label="Forward model $R\\,\\hat S$")
    a2.set_xlim(-30, 30)
    a2.set_xlabel("Delay $\\tau$ (fs)"); a2.set_ylabel("Intensity (a.u.)")
    a2.set_title("Interferogram fit", fontsize=13)
    a2.legend(fontsize=9)
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig("figures/real-reconstruction.png", bbox_inches="tight")
    plt.close(fig)
    print("real: fit corr =", round(np.corrcoef(pred, intensity)[0, 1], 4),
          "| peak wl =", round(lam[np.argmax(S_lam)], 1), "nm")


# --- figure 5: hyperparameter evidence grid search --------------------------
def fig_hyperparameters():
    ed = A.load_interferogram_data()
    delays, intensity, omega_grid = ed["delays"], ed["intensity"], ed["omega_grid"]
    mask = (delays >= -400) & (delays <= 400)
    sigma_vals = np.array([10, 100, 1000, 10000, 100000], float)
    length_vals = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    _, best, results = A.grid_search_log_evidence(
        delays[mask], omega_grid, intensity[mask], sigma_vals, length_vals)

    grid = np.full((len(sigma_vals), len(length_vals)), np.nan)
    for (s, l), v in results.items():
        grid[np.where(sigma_vals == s)[0][0], np.where(length_vals == l)[0][0]] = v

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    im = ax.pcolormesh(np.arange(len(length_vals) + 1), np.arange(len(sigma_vals) + 1),
                       grid, cmap="magma", shading="flat")
    bi = np.where(sigma_vals == best[0])[0][0]
    bj = np.where(length_vals == best[1])[0][0]
    ax.plot(bj + 0.5, bi + 0.5, "o", color=TEAL, ms=16, mfc="none", mew=2.4)
    ax.annotate("Evidence peak", (bj + 0.5, bi + 0.5), xytext=(10, 12),
                textcoords="offset points", color=TEAL, fontsize=11, fontweight="bold")
    ax.set_xticks(np.arange(len(length_vals)) + 0.5)
    ax.set_xticklabels([f"$10^{{{int(np.log10(l))}}}$" for l in length_vals])
    ax.set_yticks(np.arange(len(sigma_vals)) + 0.5)
    ax.set_yticklabels([f"$10^{{{int(np.log10(s))}}}$" for s in sigma_vals])
    ax.set_xlabel("RBF length scale  $\\ell$")
    ax.set_ylabel("Prior magnitude  $\\sigma$")
    ax.set_title("Log evidence over prior hyperparameters", fontsize=13)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Log marginal likelihood", color=TEXT)
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig("figures/hyperparameter-evidence.png", bbox_inches="tight")
    plt.close(fig)
    print("hyperparameters: best sigma=%g length=%g" % best)


# --- figure 6: adaptive sampling (honest comparison) ------------------------
def fig_adaptive():
    """Run the project's adaptive sampler and the random baseline, then compare
    reconstruction RMSE. On this data the two are close: information gain does
    not translate into a lower RMSE, which is the honest finding from the lab."""
    np.random.seed(0)
    ed = A.load_interferogram_data()
    delays, intensity, omega_grid = ed["delays"], ed["intensity"], ed["omega_grid"]

    n_steps = 500
    m_rand = A.run_adaptive_sampling(delays=delays, intensity=intensity,
                                     omega_grid=omega_grid, n_steps=n_steps,
                                     sampling_strategy="random")
    m_opt = A.run_adaptive_sampling(delays=delays, intensity=intensity,
                                    omega_grid=omega_grid, n_steps=n_steps,
                                    sampling_strategy="optimal")
    comp = A.compare_models_rmse({"Random": m_rand, "Information-driven": m_opt},
                                 delays, intensity)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4),
                                 gridspec_kw={"width_ratios": [2.3, 1]})
    # sort the true interferogram for a clean line
    order = np.argsort(delays)
    a1.plot(delays[order], intensity[order], color=MUTED, lw=1.2, alpha=0.6,
            label="Measured interferogram")
    for name, col in [("Random", AMBER), ("Information-driven", TEAL)]:
        r = comp[name]
        a1.plot(r["eval_delays"], r["predicted"], color=col, lw=1.6, alpha=0.9,
                label=f"{name} ({n_steps} delays)")
    a1.set_xlim(-60, 60)
    a1.set_xlabel("Delay $\\tau$ (fs)"); a1.set_ylabel("Intensity (a.u.)")
    a1.set_title(f"Reconstruction after {n_steps} adaptive measurements", fontsize=13)
    a1.legend(fontsize=9)

    names = ["Random", "Information-driven"]
    rmses = [comp["summary"][n] for n in names]
    a2.bar([0, 1], rmses, color=[AMBER, TEAL], width=0.6, alpha=0.9)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["Random", "Info-\ndriven"])
    a2.set_ylabel("Reconstruction RMSE")
    a2.set_title("Final RMSE", fontsize=13)
    for i, v in enumerate(rmses):
        a2.text(i, v, f"{v:.0f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig("figures/adaptive-sampling.png", bbox_inches="tight")
    plt.close(fig)
    print("adaptive: rmse random=%.1f info-driven=%.1f"
          % (comp["summary"]["Random"], comp["summary"]["Information-driven"]))


# --- cover: clean hero of the real reconstruction ---------------------------
def fig_cover():
    m, delays, intensity, lam, S_lam, std_lam, wls, gt = _fit_real()
    gt_n = gt / gt.max()
    mask = (lam >= 600) & (lam <= 1000)

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.fill_between(lam[mask], (S_lam - 2 * std_lam)[mask], (S_lam + 2 * std_lam)[mask],
                    color=VIOLET, alpha=0.25, lw=0)
    gtm = (wls >= 600) & (wls <= 1000)
    ax.plot(wls[gtm], gt_n[gtm], color=TEAL, lw=1.6, alpha=0.55)
    ax.plot(lam[mask], S_lam[mask], color=VIOLET, lw=3.0)
    ax.set_xlim(600, 1000)
    ax.set_ylim(top=1.32)
    ax.set_xlabel("Wavelength (nm)", fontsize=15)
    ax.set_ylabel("Spectral intensity (a.u.)", fontsize=15)
    ax.text(0.025, 0.93, "Bayesian spectral reconstruction",
            transform=ax.transAxes, fontsize=20, fontweight="bold", color=TEXT)
    ax.text(0.025, 0.86, "Gaussian-process prior  ·  posterior mean and uncertainty",
            transform=ax.transAxes, fontsize=13, color=MUTED)
    style(ax)
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig("figures/cover.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_model_selection()
    fig_coefficients()
    fig_synthetic()
    fig_real()
    fig_hyperparameters()
    fig_adaptive()
    fig_cover()
    print("done")
