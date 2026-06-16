import numpy as np

class BayesianPolynomialRegression:
    """
    Bayesian polynomial regression with a diagonal Gaussian prior over coefficients.

    Attributes:
        degree (int): Degree of the polynomial.
        prior_variance (float): Variance of the prior distribution (assumed diagonal).
        noise_std (float): Standard deviation of observation noise.
        fitted (bool): Indicates whether the model has been fitted.
    """

    def __init__(self, degree, prior_variance=1.0, noise_std=1.0):
        """
        Initialize the BayesianPolynomialRegression model.

        Parameters:
            degree (int): Degree of the polynomial.
            prior_variance (float): Variance of the prior distribution.
            noise_std (float): Standard deviation of Gaussian noise in observations.
        """
        self.degree = degree
        self.prior_variance = prior_variance
        self.noise_std = noise_std
        self.fitted = False

    def create_design_matrix(self, x):
        """
        Create a polynomial design matrix for input data x.

        Parameters:
            x (array-like): Input data of shape (n_samples,).

        Returns:
            np.ndarray: Design matrix of shape (n_samples, degree + 1).
        """
        X = np.zeros((len(x), self.degree + 1))
        for i in range(self.degree + 1):
            X[:, i] = x**i
        return X

    def create_prior(self, n_params):
        """
        Create a Gaussian prior with zero mean and diagonal covariance.

        Parameters:
            n_params (int): Number of parameters (polynomial coefficients).

        Returns:
            Tuple[np.ndarray, np.ndarray]: Mean vector and covariance matrix of the prior.
        """
        mu_prior = np.zeros(n_params)
        Sigma_prior = np.eye(n_params) * self.prior_variance
        return mu_prior, Sigma_prior

    def fit(self, x, y):
        """
        Fit the Bayesian regression model using conjugate prior.

        Parameters:
            x (array-like): Training input data of shape (n_samples,).
            y (array-like): Target values of shape (n_samples,).
        """
        X = self.create_design_matrix(x)
        n_params = X.shape[1]

        mu_prior, Sigma_prior = self.create_prior(n_params)
        Sigma_y = np.eye(len(y)) * (self.noise_std**2)

        Sigma_prior_inv = np.linalg.inv(Sigma_prior)
        Sigma_y_inv = np.linalg.inv(Sigma_y)

        self.Sigma_post = np.linalg.inv(Sigma_prior_inv + X.T @ Sigma_y_inv @ X)
        self.mu_post = self.Sigma_post @ (X.T @ Sigma_y_inv @ y + Sigma_prior_inv @ mu_prior)

        # Store for marginal likelihood calculation
        self.X = X
        self.y = y
        self.mu_prior = mu_prior
        self.Sigma_prior = Sigma_prior
        self.fitted = True

    def predict(self, x_pred, return_std=True):
        """
        Predict the output for new inputs, optionally returning uncertainty.

        Parameters:
            x_pred (array-like): New input data of shape (n_samples,).
            return_std (bool): If True, also return standard deviation of predictions.

        Returns:
            np.ndarray: Predicted mean values.
            np.ndarray (optional): Predicted standard deviations.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")

        X_pred = self.create_design_matrix(x_pred)
        y_pred_mean = X_pred @ self.mu_post

        if return_std:
            pred_var = np.diag(X_pred @ self.Sigma_post @ X_pred.T) + self.noise_std**2
            return y_pred_mean, np.sqrt(pred_var)
        else:
            return y_pred_mean

    def marginal_likelihood(self):
        """
        Compute the log marginal likelihood (model evidence).

        Returns:
            float: Log marginal likelihood. Returns -inf if computation fails or matrix is not positive definite.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")

        X, y = self.X, self.y
        n = len(y)
        noise_var = self.noise_std**2
        K = X @ self.Sigma_prior @ X.T + noise_var * np.eye(n)

        sign, log_det_K = np.linalg.slogdet(K)
        if sign <= 0:
            return -np.inf

        try:
            alpha = np.linalg.solve(K, y)
            quadratic_form = y.T @ alpha

            term1 = -0.5 * n * np.log(2 * np.pi)
            term2 = -0.5 * log_det_K
            term3 = -0.5 * quadratic_form

            return term1 + term2 + term3

        except np.linalg.LinAlgError:
            return -np.inf

class BayesianRBF():
    """
    Bayesian regression with an RBF (Gaussian Process) prior for spectral estimation.
    
    This model assumes a linear relationship between the frequency-domain spectrum and 
    time-domain intensity measurements via a forward operator matrix `R`. The prior over 
    the spectrum is modeled using a Gaussian Process with a radial basis function (RBF) kernel.
    """
    def __init__(self, delay_grid, freq_grid, sigma=1.0, length_scale=0.05, noise_std=0.1):
        """
        Initialize the Bayesian RBF model.
        
        Parameters:
            delay_grid (np.ndarray): Array of delay times (shape: [n_delays]).
            freq_grid (np.ndarray): Array of frequency points (shape: [n_freqs]).
            sigma (float): Signal variance for the RBF kernel.
            length_scale (float): Length scale for the RBF kernel.
            noise_std (float): Standard deviation of observation noise.
        """
        self.sigma = sigma
        self.length_scale = length_scale 
        self.delay_grid = delay_grid
        self.freq_grid = freq_grid
        self.noise_std = noise_std
        self.fitted = False
        self.R = None
        self.mu_post = None  
        self.Sigma_post = None  
        self.mu_prior = None  
        self.Sigma_prior = None
        self.y = None  # Store intensity measurements for fitting  
    def create_R_operator(self):
        """
        Construct the forward model matrix R based on the delay and frequency grids.
        
        R relates the spectrum to time-domain intensity via cosine interference.
        
        Returns:
            np.ndarray: Forward operator matrix R of shape (n_delays, n_freqs).
        """
        tau = self.delay_grid[:, np.newaxis]  # shape (n_delays, 1)
        omega = self.freq_grid[np.newaxis, :]  # shape (1, n_freqs)

        dw = np.diff(self.freq_grid)
        dw = np.append(dw, dw[-1]) if len(dw) > 0 else np.array([1.0])  # shape (n_freqs,)
        
        R = (1 + np.cos(tau * omega)) * dw  # broadcasted to (n_delays, n_freqs)
        self.R = R
        return R
    
    def create_RBF_prior(self, n_params):
        """
        Construct a zero-mean Gaussian prior with RBF kernel for the spectrum.
        
        Parameters:
            n_params (int): Number of frequency bins (i.e., number of parameters).
        
        Returns:
            tuple:
                - mu_prior (np.ndarray): Mean vector (zeros) of shape (n_params,).
                - Sigma_prior (np.ndarray): Covariance matrix of shape (n_params, n_params).
        """
        mu_prior = np.zeros(n_params) 
        freq = self.freq_grid[:n_params]
        diff = freq[:, np.newaxis] - freq[np.newaxis, :]  # shape (n_params, n_params)
        Sigma_prior = self.sigma**2 * np.exp(-0.5 * (diff**2) / self.length_scale**2)
        self.mu_prior = mu_prior
        self.Sigma_prior = Sigma_prior
        return mu_prior, Sigma_prior
    
    
    def fit(self, intensity_measurements):
        """
        Fit the posterior distribution over the spectrum using conjugate Bayesian regression.
        
        Parameters:
            intensity_measurements (np.ndarray): Observed intensity values at delay points.
        """
        R = self.create_R_operator()
        prior_size = self.freq_grid.shape[0]
        mu_prior, Sigma_prior = self.create_RBF_prior(prior_size)
        
        Sigma_y = np.eye(len(intensity_measurements)) * (self.noise_std**2)
        Sigma_prior_inv = np.linalg.inv(Sigma_prior + 1e-8 * np.eye(prior_size)) 
        Sigma_y_inv = np.linalg.inv(Sigma_y)
        
        self.Sigma_post = np.linalg.inv(Sigma_prior_inv + R.T @ Sigma_y_inv @ R)

        self.mu_post = self.Sigma_post @ (R.T @ Sigma_y_inv @ intensity_measurements + Sigma_prior_inv @ mu_prior)
        
        self.R = R
        self.y = intensity_measurements
        self.mu_prior = mu_prior
        self.Sigma_prior = Sigma_prior
        self.fitted = True

    def predict_spectrum(self, return_std=True):
        """
        Predict the frequency-domain spectrum from the fitted posterior.
        
        Parameters:
            return_std (bool): If True, also return the standard deviation of predictions.
        
        Returns:
            np.ndarray: Mean of predicted spectrum.
            np.ndarray (optional): Standard deviation of predicted spectrum.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        spectrum_mean = np.maximum(self.mu_post, 1e-12)  # Ensure positivity
        if return_std:
            spectrum_std = np.sqrt(np.diag(self.Sigma_post))
            return spectrum_mean, spectrum_std
    
        return spectrum_mean
    
    def predict_intensity(self, delay_points=None, return_std=True):
        """
        Predict intensity at specified delay points using the posterior spectrum.
        
        Parameters:
            delay_points (np.ndarray or None): Delay times to predict intensity for. 
                                               If None, use the training delay grid.
            return_std (bool): If True, return standard deviation of predicted intensities.
        
        Returns:
            np.ndarray: Mean predicted intensity.
            np.ndarray (optional): Standard deviation of predicted intensity.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        if delay_points is None:
            delay_points = self.delay_grid
            R_pred = self.R
        else:
            # Create R operator for prediction points
            tau_pred = delay_points[:, np.newaxis]
            omega = self.freq_grid[np.newaxis, :]
            dw = np.diff(self.freq_grid)
            dw = np.append(dw, dw[-1]) if len(dw) > 0 else np.array([1.0])
            R_pred = (1 + np.cos(tau_pred * omega)) * dw
        
        spectrum_mean = np.maximum(self.mu_post, 1e-12)
        intensity_mean = R_pred @ spectrum_mean
        
        if return_std:
            intensity_var = np.diag(R_pred @ self.Sigma_post @ R_pred.T) + self.noise_std**2
            return intensity_mean, np.sqrt(intensity_var)
        
        return intensity_mean
    
    def marginal_likelihood(self):
        """
        Compute the log marginal likelihood (evidence) of the observed data under the model.
        
        This evaluates how well the model explains the data, balancing fit and complexity.
        
        Returns:
            float: Log marginal likelihood. Returns -inf if the covariance matrix is invalid.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
            
        R, y = self.R, self.y
        n = len(y)
        # Marginal covariance matrix: K = X @ Sigma_prior @ X.T + noise_var * I
        noise_var = self.noise_std**2
        K = R @ self.Sigma_prior @ R.T + noise_var * np.eye(n)
        
        # Assume zero prior mean (μ₀ = 0)
        # Log marginal likelihood: log P(y|M_n) = -½n log(2π) - ½log|K| - ½y^T K⁻¹ y
        
        # Use slogdet for numerical stability
        sign, log_det_K = np.linalg.slogdet(K)
        if sign <= 0:
            return -np.inf  # Invalid covariance matrix
        
        try:
            alpha = np.linalg.solve(K, y)
            quadratic_form = y.T @ alpha
            
            term1 = -0.5 * n * np.log(2 * np.pi)    # Normalization constant
            term2 = -0.5 * log_det_K                # Model complexity penalty
            term3 = -0.5 * quadratic_form           # Data fit term
            
            log_ml = term1 + term2 + term3
            
            return log_ml
    
        except np.linalg.LinAlgError:
            return -np.inf 