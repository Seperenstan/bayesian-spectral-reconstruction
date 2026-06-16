# Bayesian Spectral Reconstruction

Recovering an optical spectrum from a Fourier Transform Spectroscopy
measurement, framed as Bayesian inference. The reconstruction comes with an
honest uncertainty band, the model complexity is chosen by the data through the
marginal likelihood, and the measurement itself can be steered toward the delays
that should tell you the most.

![Recovered spectrum from the real FTS measurement](figures/real-reconstruction.png)

## The idea

A Fourier Transform Spectrometer never measures a spectrum directly. It measures
an *interferogram*: the intensity of two recombined light paths as a function of
the delay between them. For a spectrum S(ω) the relationship is

```
I(τ) = ∫ S(ω) (1 + cos(τω)) dω
```

which is linear in S, so on a discrete grid it is just a matrix product
`I = R S`. Recovering S from I is therefore a linear inverse problem, and it is
ill posed: noise and a finite delay range leave many spectra that explain the
data about equally well.

The whole project treats that inversion as Bayesian linear regression. The same
conjugate Gaussian machinery shows up three times, building from a toy
polynomial, to a synthetic spectrum, to the real measurement.

## Part I: model selection as Occam's razor

Before touching the spectrum I looked at a simpler question with the same shape:
given noisy samples of an unknown polynomial, what degree should I fit?

Maximum likelihood is no help. A higher degree always fits the training points
better, so the likelihood just keeps climbing and happily memorizes the noise.
Splitting off a test set exposes it: the training fit keeps improving while the
held-out likelihood falls off a cliff once the model starts overfitting.

The Bayesian answer needs no held-out data. Putting a Gaussian prior on the
coefficients makes the *marginal likelihood* (the evidence, with the parameters
integrated out) tractable in closed form, and the evidence has a built-in
preference for simpler models. Unlike the plain likelihood it does not climb
forever with degree, and how strongly it favours simplicity depends on the prior
variance.

![Maximum likelihood overfits; the Bayesian evidence does not](figures/model-selection.png)

Bayesian inference also gives more than a point estimate. The posterior is a full
distribution over the coefficients, so the fit carries a predictive band and each
coefficient comes with an uncertainty. On data from a known cubic the degree-3
posterior pins the dominant cubic term tightly while the lower-order terms stay
uncertain, and their true values still sit inside the 2σ bars. A degree-7 model
adds flexibility it does not need: the extra coefficients come out wide and
centred near zero.

![Posterior fit and recovered coefficients with uncertainties](figures/bayesian-coefficients.png)

## Part II: reconstructing the spectrum

The spectrum lives on a frequency grid, so the natural prior is one that says
neighbouring frequencies are correlated and the spectrum is smooth. That is a
Gaussian process with a radial basis function covariance,

```
Σ_ij = σ² exp( −(ω_i − ω_j)² / 2ℓ² )
```

with a magnitude σ and a correlation length ℓ. With this prior the posterior
over the spectrum is Gaussian, so I get a closed form posterior mean (the
reconstruction) and posterior covariance (the uncertainty) in one shot. The
noise level is estimated from the quiet edges of the interferogram.

I checked the method first on synthetic data with a known three-line spectrum.
The posterior mean recovers all three peaks and the credible band reports where
the limited delay range leaves the spectrum less constrained.

![Synthetic three-line spectrum recovered from its interferogram](figures/synthetic-reconstruction.png)

The prior hyperparameters are chosen by the evidence rather than by hand. A grid
search over σ and ℓ scores each pair by the log marginal likelihood, the same
criterion used for the polynomial degree in Part I. The evidence is flat across a
wide range of small length scales and prefers short correlation lengths here; the
optimum sits at the edge of the searched grid, so a finer or `optuna`-style
search would be the next step.

![Log evidence over the RBF hyperparameters](figures/hyperparameter-evidence.png)

### The real measurement

The dataset is a real femtosecond FTS trace: a calibrated delay grid and a
reference spectrum, with the light centred near 770 nm. Following the notebook,
the fit uses delays in [-200, 200] fs and a 200-point frequency grid spanning
600 to 1000 nm. Units matter: with delays in femtoseconds the angular frequency
is in rad/fs (`c_nm_fs = 299792458e-6`). The Gaussian process smooths through the
measurement noise, the posterior mean recovers the spectral envelope around
770 nm, and folding it back through R reproduces the measured interferogram burst
at correlation 0.99. The recovered amplitude needs a constant scale factor to sit
on the reference (a unit-conversion issue I flag but did not fully chase down), so
the comparison above is normalized and about the shape, not the absolute scale.

## Adaptive sampling

Because the posterior carries a full covariance, it can say where it is still
uncertain, which in principle turns measurement into a decision. The mutual
information between a measurement at delay τ and the spectrum is

```
I(y_τ ; S) = ½ log( 1 + R_τ Σ_post R_τᵀ / σ² )
```

so picking the next delay that maximizes it is "measure where you are least
sure". Each new sample updates the posterior with a rank-one (Sherman-Morrison)
step, cheap enough to redo the selection every time.

I compared this information-driven schedule against picking delays at random.
The honest result: on this data the two are close, and the information-driven
strategy does not beat random on reconstruction RMSE. Maximizing information gain
about the spectrum is not the same objective as minimizing interferogram RMSE,
and with this much signal the random baseline is already hard to beat.

![Information-driven sampling does not beat random here](figures/adaptive-sampling.png)

## Running it

```bash
pip install -r requirements.txt
jupyter notebook   # open spectral_reconstruction.ipynb and run top to bottom
python make_figures.py   # regenerate the themed figures in this README
```

The notebook is the report: it derives the maths and calls into the modules
below. `make_figures.py` imports the same `models.py` and `analysis_utils.py` and
only restyles the results for this README, so the figures come from the same code
the notebook runs.

## What's here

```
spectral_reconstruction.ipynb   The report: derivations + results, top to bottom
models.py                        BayesianPolynomialRegression and BayesianRBF
analysis_utils.py                Data, log-likelihood, evidence, grid search, adaptive sampling
plotting_utils.py                Plotting helpers used by the notebook
make_figures.py                  Themed figures for the README, from the modules above
interferogram_spectrum.npz       Real FTS measurement (delays, interferogram, wavelengths, reference)
figures/                         Generated figures
requirements.txt
```

## Notes

- The forward operator and both Bayesian models are built from plain NumPy linear
  algebra, so the inference stays visible: a prior covariance, a noise model, and
  the conjugate Gaussian posterior.
- The evidence does the model selection throughout: the polynomial degree in
  Part I and the prior smoothness in Part II.
- Built as a lab project for the AI in Physics lab (Group C) at LMU Munich, summer
  term 2025. The Bayesian models, analysis, and report here are my own work.
