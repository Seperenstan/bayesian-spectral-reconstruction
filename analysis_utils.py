import numpy as np
from sklearn.model_selection import train_test_split
import base64
from models import BayesianPolynomialRegression, BayesianRBF
from itertools import product
c_nm_fs = 299792458 * 1e-6 
import numpy as np
from scipy import interpolate
from tqdm import tqdm
def generate_toy_data(n_samples=1000, noise_std=1):
    """
    Generate synthetic (x, y) data using a hidden polynomial-based function with Gaussian noise.

    Parameters
    ----------
    n_samples : int, optional
        Number of samples to generate (default is 1000).
    noise_std : float, optional
        Standard deviation of the Gaussian noise added to the data (default is 1).

    Returns
    -------
    np.ndarray
        Array of shape (n_samples, 2) where each row is an (x, y) pair.
    """

    # Generate x values
    # x_values = np.linspace(-5, 5, n_samples)
    x_values = np.random.rand(n_samples) * 10 - 5
    x_values = x_values[np.argsort(x_values)]

    #encoded_function = b'eF92YWx1ZXMgKiAoMSArIG5wLnNpbih4X3ZhbHVlcykqKjIpICsgbnAucmFuZG9tLm5vcm1hbCgwLCBub2lzZV9zdGQsIG5fc2FtcGxlcyk='
    
    encoded_function = b'MSArIDEqeF92YWx1ZXMgKyAxKnhfdmFsdWVzKioyIC0xMCp4X3ZhbHVlcyoqMyArIG5wLnJhbmRvbS5ub3JtYWwoMCwgbm9pc2Vfc3RkLCBuX3NhbXBsZXMp'
    y_values = eval(base64.b64decode(encoded_function).decode('utf-8'))
    
    # Stack x and y values into a single array
    toy_data = np.column_stack((x_values, y_values))

    return toy_data

def log_likelihood(fit, x, y, noise_std):
    """
    Compute the log-likelihood of the observed data under a Gaussian noise model and polynomial fit.

    Parameters
    ----------
    fit : np.ndarray
        Coefficients of the fitted polynomial.
    x : np.ndarray
        Input x-values.
    y : np.ndarray
        Observed y-values.
    noise_std : float
        Standard deviation of the assumed Gaussian noise.

    Returns
    -------
    float
        Log-likelihood of the data given the polynomial model.
    """
    residuals = y - np.polyval(fit, x)
    return -0.5 * np.sum((residuals / noise_std) ** 2) - len(x) * np.log(noise_std * np.sqrt(2 * np.pi))

def analyze_train_test_split(n_samples=25, noise_level=5, max_degree=15, n_runs=6):
    """
    Analyze the generalization ability of polynomial regression models using train/test splits.

    Repeats random train/test splits and fits polynomials of increasing degree to evaluate
    training and test log-likelihood.

    Parameters
    ----------
    n_samples : int, optional
        Number of data samples per run (default is 25).
    noise_level : float, optional
        Standard deviation of noise added to data (default is 5).
    max_degree : int, optional
        Maximum polynomial degree to fit (default is 15).
    n_runs : int, optional
        Number of random splits to evaluate (default is 6).

    Returns
    -------
    dict
        Dictionary containing mean/std of train/test log-likelihoods for each degree.
    """
    
    train_likelihoods_all = []
    test_likelihoods_all = []
    degrees = range(3, max_degree + 1)
    
    for run in range(n_runs):
        toy_data = generate_toy_data(n_samples=n_samples, noise_std=noise_level)
        x_values = toy_data[:, 0]
        y_values = toy_data[:, 1]
        
        x_train, x_test, y_train, y_test = train_test_split(
            x_values, y_values, test_size=0.3, random_state=run
        )
        
        train_likelihoods = []
        test_likelihoods = []
        
        for degree in degrees:
            fit = np.polyfit(x_train, y_train, degree)
            
            train_ll = log_likelihood(fit, x_train, y_train, noise_level) / len(y_train)
            train_likelihoods.append(train_ll)

            test_ll = log_likelihood(fit, x_test, y_test, noise_level) / len(y_test)
            test_likelihoods.append(test_ll)
        train_likelihoods_all.append(train_likelihoods)
        test_likelihoods_all.append(test_likelihoods)
        
    train_mean = np.mean(train_likelihoods_all, axis=0)
    train_std = np.std(train_likelihoods_all, axis=0)
    test_mean = np.mean(test_likelihoods_all, axis=0)
    test_std = np.std(test_likelihoods_all, axis=0)
    
    
    train_test_split_results = {
        'train_mean': train_mean,
        'train_std': train_std,
        'test_mean': test_mean,
        'test_std': test_std,
        'degrees': degrees,
        'train_likelihoods_all': train_likelihoods_all,
        'test_likelihoods_all': test_likelihoods_all,
        'n_samples': n_samples,
    }
    return train_test_split_results

def analyze_different_split_ratios(n_samples=50, noise_level=5, n_runs=30, max_degree=8):
    """
    Compare how different train/test split ratios affect model generalization.

    Evaluates mean and standard deviation of log-likelihoods over multiple random splits
    for each ratio and polynomial degree.

    Parameters
    ----------
    n_samples : int, optional
        Number of total data samples (default is 50).
    noise_level : float, optional
        Standard deviation of added noise (default is 5).
    n_runs : int, optional
        Number of random train/test splits per ratio (default is 30).
    max_degree : int, optional
        Maximum polynomial degree (default is 8).

    Returns
    -------
    dict
        Dictionary keyed by split ratio label containing training/test log-likelihood statistics.
    """
    from sklearn.model_selection import train_test_split

    split_ratios = [
        (0.2, "80/20 split"),
        (0.5, "50/50 split"),
        (0.8, "20/80 split"),
    ]
    degrees = range(3, max_degree + 1)
    
    results = {}
    
    for test_size, label in split_ratios:
        train_all, test_all = [], []

        for run in range(n_runs):
            toy_data = generate_toy_data(n_samples=n_samples, noise_std=noise_level)
            x_values, y_values = toy_data[:, 0], toy_data[:, 1]
            
            x_train, x_test, y_train, y_test = train_test_split(
                x_values, y_values, test_size=test_size, random_state=run
            )
            
            train_ll, test_ll = [], []
            for degree in degrees:
                fit = np.polyfit(x_train, y_train, degree)
                train_ll.append(log_likelihood(fit, x_train, y_train, noise_level)/ len(y_train))
                test_ll.append(log_likelihood(fit, x_test, y_test, noise_level)/ len(y_test))
            
            train_all.append(train_ll)
            test_all.append(test_ll)
        
        results[label] = {
            'train_all': np.array(train_all),
            'test_all': np.array(test_all),
            'train_mean': np.mean(train_all, axis=0),
            'train_std': np.std(train_all, axis=0),
            'test_mean': np.mean(test_all, axis=0),
            'test_std': np.std(test_all, axis=0),
            'degrees': list(degrees),
            'test_size': test_size,
        }

    return results

def analyze_bayesian_models(min_degree=3, max_degree=8, prior_variances=[0.1, 1.0, 10.0], noise_std=25, n_samples=25):
    """
    Compute log marginal likelihoods for Bayesian polynomial regression models
    with different prior variances and model complexities.

    Parameters
    ----------
    min_degree : int, optional
        Minimum polynomial degree (default is 3).
    max_degree : int, optional
        Maximum polynomial degree (default is 8).
    prior_variances : list of float, optional
        List of prior variances to evaluate (default is [0.1, 1.0, 10.0]).
    noise_std : float, optional
        Standard deviation of Gaussian noise in data (default is 25).
    n_samples : int, optional
        Number of data points (default is 25).

    Returns
    -------
    dict
        Nested dictionary with structure:
        {
            prior_variance: {
                degree: log_marginal_likelihood,
                ...
            },
            ...
        }
    """
    np.random.seed(42)
    toy_data = generate_toy_data(n_samples=n_samples, noise_std=noise_std)
    x = toy_data[:, 0]
    y = toy_data[:, 1]
    degrees = range(min_degree, max_degree + 1)
    results = {}

    for prior_var in prior_variances:
        results[prior_var] = {}
        for degree in degrees:
            model = BayesianPolynomialRegression(degree, prior_variance=prior_var, noise_std=noise_std)
            model.fit(x, y)
            results[prior_var][degree] = model.marginal_likelihood()
    return results
def analyze_bayesian_fit(degree=3, prior_variance=1.0, noise_std=5.0, n_samples=25):
    """
    Fit a Bayesian polynomial regression model and return predictive statistics.

    Parameters
    ----------
    degree : int, optional
        Degree of the polynomial model (default is 3).
    prior_variance : float, optional
        Prior variance of the weights (default is 1.0).
    noise_std : float, optional
        Standard deviation of the Gaussian noise (default is 5.0).
    n_samples : int, optional
        Number of data points (default is 25).

    Returns
    -------
    dict
        Dictionary with the fitted model, predictions, posterior statistics, and log marginal likelihood.
    """
    # Generate synthetic data
    toy_data = generate_toy_data(n_samples=n_samples, noise_std=noise_std)
    x = toy_data[:, 0]
    y = toy_data[:, 1]
    model = BayesianPolynomialRegression(degree, prior_variance=prior_variance, noise_std=noise_std)
    model.fit(x, y)

    x_pred = np.linspace(x.min() - 1, x.max() + 1, 300)
    y_pred_mean, y_pred_std = model.predict(x_pred)

    return {
        'model': model,
        'x_pred': x_pred,
        'y_pred_mean': y_pred_mean,
        'y_pred_std': y_pred_std,
        'param_means': model.mu_post,
        'param_stds': np.sqrt(np.diag(model.Sigma_post)),
        'log_marginal_likelihood': model.marginal_likelihood(),
        'x': x,
        'y': y}

def omega_to_wavelength(omega_grid):
    """
    Convert angular frequency values to wavelength.

    Parameters
    ----------
    omega_grid : array-like
        Array of angular frequency values [rad/fs].

    Returns
    -------
    np.ndarray
        Wavelength values [nm] corresponding to input frequencies.
    """
    # ω = 2πc/λ  =>  λ = 2πc/ω
    return 2 * np.pi * c_nm_fs / np.array(omega_grid)


def wavelength_to_omega(wavelength_grid):
    """
    Convert wavelength values to angular frequency.

    Parameters
    ----------
    wavelength_grid : array-like
        Array of wavelength values [nm].

    Returns
    -------
    np.ndarray
        Angular frequency values [rad/fs] corresponding to input wavelengths.
    """
    # λ = 2πc/ω  =>  ω = 2πc/λ
    return 2 * np.pi * c_nm_fs / np.array(wavelength_grid)
def generate_synthetic_data(n_freqs=100, n_delays=80, noise_std=0.1, seed=42):
    """
    Generate synthetic 2D dataset (delay vs frequency) for Bayesian spectral inference.

    Simulates intensity measurements as a function of delay and frequency with added Gaussian noise.

    Parameters
    ----------
    n_freqs : int, optional
        Number of frequency bins (default is 100).
    n_delays : int, optional
        Number of delay bins (default is 80).
    noise_std : float, optional
        Standard deviation of added Gaussian noise (default is 0.1).
    seed : int, optional
        Random seed for reproducibility (default is 42).

    Returns
    -------
    tuple
        (delay_grid, freq_grid, true_spectrum, intensities)
        where:
            delay_grid : np.ndarray
                1D array of delay values.
            freq_grid : np.ndarray
                1D array of frequency values.
            true_spectrum : np.ndarray
                Ground truth spectral intensity values.
            intensities : np.ndarray
                Noisy simulated measurements (delay x frequency).
    """
    np.random.seed(seed)

    freq_grid = np.linspace(10, 1000, n_freqs)

    delay_grid = np.linspace(0, 200, n_delays)

    def gaussian(x, mu, sigma, amp):
        return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    true_spectrum = (
        gaussian(freq_grid, 300, 50, 1.0) +
        gaussian(freq_grid, 600, 30, 0.8) +
        gaussian(freq_grid, 800, 20, 0.6)
    )

    tau = delay_grid[:, np.newaxis]
    omega = freq_grid[np.newaxis, :]
    dw = np.diff(freq_grid, append=freq_grid[-1])
    R = (1 + np.cos(tau * omega)) * dw

    clean_intensity = R @ true_spectrum
    noisy_intensity = clean_intensity + np.random.normal(0, noise_std, size=clean_intensity.shape)

    return delay_grid, freq_grid, true_spectrum, noisy_intensity
def load_interferogram_data(
    path="interferogram_spectrum.npz",
    cut_delays=True,
    delay_range=(-200, 200),
    scale_factor=2e21,
    lambda_min=600,
    lambda_max=1000,
    n_omega=200
):
    """
    Loads and preprocesses interferogram data.

    Args:
        path (str): Path to the .npz file containing interferogram data.
        cut_delays (bool): Whether to restrict delays to a range.
        delay_range (tuple): Min and max delay values in fs.
        scale_factor (float): Scaling factor for intensity (applied externally if needed).
        lambda_min (float): Min wavelength in nm for frequency grid.
        lambda_max (float): Max wavelength in nm for frequency grid.
        n_omega (int): Number of points in omega grid.

    Returns:
        dict: Contains delays, intensity, wavelengths, ground truth spectrum,
              omegas, omega_grid, and scale_factor.
    """

    data = np.load(path)
    delays = data['taus_calibrated'].copy()
    intensity = data['trace'].copy()
    wls = data['wls'].copy()
    spectrum_gt = data['reconstructed_spectrum']
    
    if cut_delays:
        mask = (delays >= delay_range[0]) & (delays <= delay_range[1])
        delays = delays[mask]
        intensity = intensity[mask]

    omegas = wavelength_to_omega(wls)
    omega_min = 2 * np.pi * c_nm_fs / lambda_max
    omega_max = 2 * np.pi * c_nm_fs / lambda_min
    omega_grid = np.linspace(omega_min, omega_max, n_omega)

    return {
        'delays': delays,
        'intensity': intensity,
        'wls': wls,
        'spectrum_gt': spectrum_gt,
        'omegas': omegas,
        'omega_grid': omega_grid,
        'scale_factor': scale_factor,
    }
def estimate_noise_from_edges(intensity_measurements, edge_count=200):
    """
    Estimate the noise standard deviation from edge values of the intensity data.

    Args:
        intensity_measurements (np.ndarray): 1D array of intensity measurements.
        edge_count (int): Number of samples to use from each edge.

    Returns:
        float: Estimated noise standard deviation.
    """
    if len(intensity_measurements) < 2 * edge_count:
        raise ValueError("Not enough data points for the requested edge_count.")
    edge_values = np.concatenate([
        intensity_measurements[:edge_count],
        intensity_measurements[-edge_count:]
    ])
    edge_detrended = edge_values - np.mean(edge_values)
    noise_std = np.std(edge_detrended)
    return noise_std

def grid_search_log_evidence(delay_grid, freq_grid, intensities,
                              sigma_vals, length_scale_vals,
                              verbose=False):
    """
    Grid search for optimal σ and length_scale using marginal likelihood.

    Returns:
        best_model: BayesianRBF instance with best parameters.
        best_params: Tuple (sigma, length_scale).
        log_ml_results: Dict with keys as param tuples and values as log marginal likelihoods.
    """
    best_log_ml = -np.inf
    best_params = (None, None)
    best_model = None
    log_ml_results = {}

    param_grid = list(product(sigma_vals, length_scale_vals))

    for sigma, length_scale in tqdm(param_grid, desc="Grid search"):
        model = BayesianRBF(delay_grid, freq_grid, sigma=sigma, length_scale=length_scale)
        try:
            model.fit(intensities)
            log_ml = model.marginal_likelihood()
            log_ml_results[(sigma, length_scale)] = log_ml
        except np.linalg.LinAlgError:
            if verbose:
                print(f"⚠️ Numerical error for σ={sigma}, l={length_scale}")
            continue

        if verbose:
            print(f"σ={sigma:.3f}, l={length_scale:.6f} → log ML: {log_ml:.2f}")

        if log_ml > best_log_ml:
            best_log_ml = log_ml
            best_params = (sigma, length_scale)
            best_model = model

    print(f"Best log ML: {best_log_ml:.2f} with σ={best_params[0]}, l={best_params[1]}")

    return best_model, best_params, log_ml_results

def compute_R_row(tau, freq_grid):
    """
    Compute a row of the R operator for a given delay.

    Returns:
        np.ndarray: Shape (n_freqs,)
    """
    omega = freq_grid
    dw = np.diff(freq_grid)
    dw = np.append(dw, dw[-1]) if len(dw) > 0 else np.array([1.0])
    
    R_tau = (1 + np.cos(tau * omega)) * dw
    return R_tau

def bayesian_sequential_update(model, tau, y_tau):
    """
    Sequential Bayesian update for a new observation (tau, y_tau).
    """
    R_tau = compute_R_row(tau, model.freq_grid)
    mu_post, Sigma_post = model.mu_post, model.Sigma_post
    sigma_y_sq = model.noise_std**2
    
    if R_tau.ndim == 1:
        R_tau = R_tau.reshape(1, -1)
    
    denominator = R_tau @ Sigma_post @ R_tau.T + sigma_y_sq  # Scalar
    
    numerator_cov = Sigma_post @ R_tau.T @ R_tau @ Sigma_post
    Sigma_post_new = Sigma_post - numerator_cov / denominator
    
    prediction_error = y_tau - R_tau @ mu_post
    numerator_mean = Sigma_post @ R_tau.T * prediction_error
    mu_post_new = mu_post + (numerator_mean / denominator).flatten()
    
    model.mu_post = mu_post_new
    model.Sigma_post = Sigma_post_new
    
    if model.R is None:
        model.R = R_tau
    else:
        model.R = np.vstack((model.R, R_tau))
    
    if model.y is None:
        model.y = np.array([y_tau])
    else:
        model.y = np.append(model.y, y_tau)
    
    return mu_post_new, Sigma_post_new

def calculate_information_gain(model, tau):
    """
    Calculate the expected information gain from a potential measurement at delay tau.
    
    Parameters:
    -----------
    model : BayesianRBF
        The current Bayesian spectral model.
    tau : float
        The proposed delay for the next measurement.
        
    Returns:
    --------
    info_gain : float
        Expected information gain from measuring at tau.
    """
    Sigma_post = model.Sigma_post
    sigma_y2 = model.noise_std**2
    
    R_tau = compute_R_row(tau, model.freq_grid).reshape(1, -1)  # shape (1, n)
    
    var_pred = R_tau @ Sigma_post @ R_tau.T 
    
    info_gain = 0.5 * np.log(1 + var_pred.item() / sigma_y2)
    
    return info_gain
def tau_optimal_sampling(model,taus_array):
    """
    Perform optimal sampling by selecting the next delay with maximum information gain.
    
    Parameters:
    -----------
    taus_array : array_like
        Array of available delays to sample from.
        
    Returns:
    --------
    tau_optimal : float
        The delay that maximizes information gain.
    """
    info_gains = [calculate_information_gain(model, tau) for tau in taus_array]
    tau_optimal = taus_array[np.argmax(info_gains)]
    
    return tau_optimal

def calculate_reconstruction_rmse(model, true_delays, true_intensities):
    """
    Calculate RMSE and reconstruction curve for a model.
    """
    eval_delays = model.delay_grid
    predicted_intensities, predicted_std = model.predict_intensity(return_std=True)

    # Sort by delay since the prediction order may not match true delays
    sorted_idx = np.argsort(eval_delays)
    eval_delays = eval_delays[sorted_idx]
    predicted_intensities = predicted_intensities[sorted_idx]
    predicted_std = predicted_std[sorted_idx]

    # Interpolate true intensities to eval_delays
    if not np.array_equal(eval_delays, true_delays):
        interp_func = interpolate.interp1d(true_delays, true_intensities, 
                                           kind='linear', fill_value='extrapolate')
        true_interp = interp_func(eval_delays)
    else:
        true_interp = true_intensities

    residuals = predicted_intensities - true_interp
    rmse = np.sqrt(np.mean(residuals**2))

    return {
        'rmse': rmse,
        'predicted': predicted_intensities,
        'predicted_std': predicted_std,
        'eval_delays': eval_delays
    }

def compare_models_rmse(models_dict, true_delays, true_intensities):
    """
    Compare RMSE across multiple models.
    """
    results = {}
    summary = {}

    for name, model in models_dict.items():
        result = calculate_reconstruction_rmse(model, true_delays, true_intensities)
        results[name] = result
        summary[name] = result['rmse']
    
    results['summary'] = summary
    return results

def run_adaptive_sampling(delays, intensity, omega_grid, n_steps=1000, 
                                   sigma=1, length_scale=0.05, noise_std=0.01, 
                                   sampling_strategy='optimal'):
    """
    Initializes a BayesianRBF model and performs sequential adaptive sampling.

    Parameters:
    - delays: np.ndarray, available delay times
    - intensity: np.ndarray, observed intensities corresponding to delays
    - omega_grid: np.ndarray, frequency grid
    - n_steps: int, number of adaptive sampling steps
    - sigma, length_scale, noise_std: float, hyperparameters for the BayesianRBF
    - sampling_strategy: str, 'optimal' or 'random'
    - model_class: callable, class used to instantiate the model (e.g., BayesianRBF)

    Returns:
    - model: fitted model with posterior mean and covariance
    """

    model = BayesianRBF(delays, omega_grid, sigma=sigma, length_scale=length_scale, noise_std=noise_std)
    model.create_RBF_prior(n_params=model.freq_grid.shape[0])
    model.Sigma_post = model.Sigma_prior
    model.mu_post = model.mu_prior


    taus_array = np.copy(delays)
    used_taus = np.empty(0)

    for step in tqdm(range(n_steps)):
        if len(taus_array) == 0:
            print("No more delays to sample.")
            break

        if sampling_strategy == 'optimal':
            tau_star = tau_optimal_sampling(model, taus_array)
        elif sampling_strategy == 'random':
            tau_star = np.random.choice(taus_array)
        else:
            raise ValueError("Invalid sampling strategy. Choose 'optimal' or 'random'.")

        idx = np.where(taus_array == tau_star)[0][0]
        bayesian_sequential_update(model, tau_star, intensity[idx])

        # Remove selected tau from pool
        taus_array = np.delete(taus_array, idx)
        used_taus = np.append(used_taus, tau_star)

    model.fitted = True
    model.delay_grid = used_taus

    return model