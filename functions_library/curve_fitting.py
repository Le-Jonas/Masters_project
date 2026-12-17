from iminuit import Minuit
import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import fftconvolve
from scipy.stats import chi2
import matplotlib.pyplot as plt
from . import misc_functions as _misc_
from . import plotting_funcs as _plotting_

def fit_function(
    data : ArrayLike, 
    bins : int | ArrayLike, 
    function : callable, 
    initial_guess : ArrayLike, 
    limits : ArrayLike | None = None,
    save_path : str | None = None,
    data_truth : tuple[ArrayLike, ArrayLike] | None = None,
    infobox : bool = True,
) -> tuple[ArrayLike, ArrayLike, float]:
    """
    Fit a function to the binned, normalized distribution of data.

    Arguments:
    - data (array-like): The samples to histogram and fit.
    - bins (int or array-like): The number of bins or the bin edges.
    - function (callable): The function to fit.
    - initial_guess (array-like): Initial values for the function parameters.

    Keywords:
    - limits (array-like or None): Bounds for the fit parameters. If None,
      parameters are unbounded.
    - save_path (str or None): If provided, save a plot of the histogram and
      fit to this path.
    - data_truth (tuple or None): Optional ``(signal_predictions,
      background_predictions, cut_value)`` data shown in the plot inset.
    - infobox (bool): Whether to show fit statistics on the saved plot.
      Defaults to True.

    Returns:
    - tuple: ``(parameters, errors, chi_squared, success)``. ``success`` is
      1 if Minuit converged without reaching its call limit or EDM threshold,
      otherwise 0.
    """
    counts, bin_edges = np.histogram(data, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_widths = np.diff(bin_edges)
    sample_size = counts.sum()
    norm_const = 1 / (sample_size * bin_widths)
    hist = counts * norm_const
    hist_errors = np.sqrt(counts) * norm_const
    fit_mask = counts > 0

    def _binned_likelihood(*parameters):
        """
        Calculate the negative log-likelihood for the fit of the function to the histogrammed data.

        Arguments:
        - parameters (array-like): The parameters for the function.

        Returns:
        - float: The negative log-likelihood value.
        """
        likelihood = np.asarray(
            function(bin_centers, *parameters),
            dtype=float,
        )

        valid = (
            fit_mask
            & np.isfinite(likelihood)
            & (likelihood > 0)
        )
        if not np.all(valid[fit_mask]):
            return 1e100

        neg_log_likelihood = -np.sum(counts[valid] * np.log(likelihood[valid]))

        return neg_log_likelihood

    parameter_names = [
        f"parameter_{index}"
        for index in range(len(initial_guess))
    ]

    minimizer = Minuit(
        _binned_likelihood,
        *initial_guess,
        name=parameter_names,
    )
    if limits is not None:
        minimizer.limits = limits
        
    minimizer.errordef = Minuit.LIKELIHOOD
    minimizer.migrad(ncall=10000)



    chi2_val = np.sum(((hist[fit_mask] - function(bin_centers[fit_mask], *minimizer.values)) / hist_errors[fit_mask]) ** 2)

    if save_path is not None:
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.errorbar(
            bin_centers,
            hist / norm_const,
            yerr= hist_errors / norm_const,
            fmt="o",
            color="black",
            label="Data"
        )
        ax.plot(
            bin_centers,
            function(bin_centers, *minimizer.values) / norm_const,
            color="red",
            label="Fit"
        )
        ax.set_xlabel("Z Mass [GeV]")
        ax.set_ylabel("Count")

        if data_truth:
            z_predictions, bkg_predictions, cut_value = data_truth
            truth_bins = np.arange(-10.05, 10.05, 0.1)
            inset = ax.inset_axes([0.10, 0.66, 0.32, 0.32])
            inset.hist(z_predictions, bins=truth_bins, alpha=0.5, label="Z Predictions", color="blue", histtype="stepfilled", zorder=2)
            inset.hist(bkg_predictions, bins=truth_bins, alpha=0.5, label="Background Predictions", color="green", histtype="stepfilled", zorder=2)
            inset.axvline(cut_value, color="red", linestyle="--", label="Cut Value", zorder=3)
            inset.set_yscale("log")
            inset.set_ylim(1e1, 5e5)
            inset.set_xlim(np.min(bkg_predictions), np.max(z_predictions))
            inset.legend()
            inset.set_xlabel("Z-PID")
            inset.set_ylabel("Count")

        P_chi2 = 1 - chi2.cdf(chi2_val, df=np.sum(fit_mask) - len(initial_guess))
        if infobox:
            info = (
                f"N_sig = {int(minimizer.values[0] * len(data)):d} ± {int(minimizer.errors[0] * len(data)):d}\n"
                f"N_bkg = {int((1 - minimizer.values[0]) * len(data)):d} ± {int((1 - minimizer.values[0]) * len(data) * minimizer.errors[0]):d}\n"
                f"Delta M (CB) = {minimizer.values[1]:.2f} ± {minimizer.errors[1]:.4f}\n"
                f"Sigma (CB) = {minimizer.values[2]:.2f} ± {minimizer.errors[2]:.4f}\n"
                f"Alpha (CB) = {minimizer.values[3]:.2f} ± {minimizer.errors[3]:.4f}\n"
                f"n (CB) = {minimizer.values[4]:.2f} ± {minimizer.errors[4]:.4f}\n"
                f"Decay Constant = {minimizer.values[5]:.2f} ± {minimizer.errors[5]:.4f}\n"
                f"P(χ^2 = {chi2_val:.2f}, N_df = {np.sum(fit_mask) - len(initial_guess)}) = {P_chi2:.4f}"
            )

            ax.text(0.95, 0.95, info, transform=ax.transAxes, fontsize=10, va='top', ha='right', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))
    
        _plotting_.save_plot(save_path, fig)
        plt.close()

    if minimizer.fmin.is_above_max_edm or minimizer.fmin.has_reached_call_limit:
        return np.asarray(minimizer.values), np.asarray(minimizer.errors), chi2_val, 0
        #raise RuntimeError(
        #    f"Minuit failed to find a minimum: {minimizer.fmin}"
        #)

    return np.asarray(minimizer.values), np.asarray(minimizer.errors), chi2_val, 1

def fit_data_to_mc(
    data : ArrayLike,
    MC_sig : ArrayLike,
    MC_bkg : ArrayLike,
    bins : int | ArrayLike,
    premade_hists : bool = False,
    save_path : str | None = None,
) -> tuple[float, float, float]:
    """
    Fit data to a normalized mixture of signal and background templates.

    Arguments:
    - data (array-like): The data to fit.
    - MC_sig (array-like): The signal Monte Carlo simulation.
    - MC_bkg (array-like): The background Monte Carlo simulation.
    - bins (int or array-like): The number of bins or the bin edges.
    Keywords:
    - premade_hists (bool): If True, ``MC_sig`` and ``MC_bkg`` are bin counts
      corresponding to ``bins``; otherwise they are samples to histogram.
    - save_path (str or None): If provided, save a plot of the data and fitted
      mixture to this path.

    Returns:
    - tuple: ``(signal_fraction, error, chi_squared, success)``. The signal
      fraction is constrained to ``[0, 1]``; ``success`` is 1 on convergence
      and 0 if Minuit reports a failed fit.
    """
    
    if premade_hists:
        counts_sig = MC_sig
        counts_bkg = MC_bkg
    else:
        counts_sig, _ = np.histogram(MC_sig, bins=bins)
        counts_bkg, _ = np.histogram(MC_bkg, bins=bins)

    counts_data, bin_edges = np.histogram(data, bins=bins)
    bin_widths = np.diff(bin_edges)
    sample_size_data = counts_data.sum()
    norm_const = 1 / (sample_size_data * bin_widths)
    hist_data = counts_data * norm_const
        
    sample_size_sig = counts_sig.sum()
    sample_size_bkg = counts_bkg.sum()
    
    hist_sig = counts_sig / (sample_size_sig * bin_widths)
    hist_bkg = counts_bkg / (sample_size_bkg * bin_widths)

    data_err = np.sqrt(counts_data) / (sample_size_data * bin_widths)

    valid = counts_data > 0

    def _chi2_sig_frac(sig_frac):
        """
        Calculate the chi-squared value for the fit of data to a combination of signal and background.

        Arguments:
        - sig_frac (float): The fraction of signal in the combined model.

        Returns:
        - float: The chi-squared value.
        """
        expected = sig_frac * hist_sig + (1.0 - sig_frac) * hist_bkg
        residuals = (hist_data[valid] - expected[valid]) / data_err[valid]
        return np.sum(residuals ** 2)

    minimizer = Minuit(
        _chi2_sig_frac,
        0.5,
        name=("sig_frac",),
    )
    minimizer.errordef = Minuit.LEAST_SQUARES
    minimizer.limits = [(0.0, 1.0)]
    minimizer.migrad(ncall=10000)
    if save_path is not None:
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.errorbar(
            bin_edges[:-1] + bin_widths / 2,
            hist_data,
            yerr=data_err,
            fmt="o",
            color="black",
            label="Data"
        )
        ax.plot(
            bin_edges[:-1] + bin_widths / 2,
            minimizer.values[0] * hist_sig + (1.0 - minimizer.values[0]) * hist_bkg,
            color="red",
            label="Fit"
        )
        ax.set_xlabel("Z Mass [GeV (or MeV)]")
        ax.set_ylabel("Normalized Count")

        _plotting_.save_plot(save_path, fig)
        plt.close()

    if minimizer.fmin.is_above_max_edm or minimizer.fmin.has_reached_call_limit:
        return float(minimizer.values[0]), float(minimizer.errors[0]), float(minimizer.fval), 0
        #raise RuntimeError(
        #    f"Minuit failed to find a minimum: {minimizer.fmin}"
        #)

    return float(minimizer.values[0]), float(minimizer.errors[0]), float(minimizer.fval), 1

def gaussian(x : ArrayLike, mean : float, stddev : float) -> ArrayLike:
    """
    Normalized Gaussian distribution.

    Arguments:
    - x (array-like): The input values.
    - mean (float): The mean of the Gaussian distribution.
    - stddev (float): The standard deviation of the Gaussian distribution.

    Returns:
    - array-like: The values of the Gaussian distribution at the input values.
    """
    return 1 / (np.sqrt(2 * np.pi) * stddev) * np.exp(
        -((x - mean) ** 2) / (2 * stddev ** 2)
    )



def crystal_ball_left(x : ArrayLike, mean : float, stddev : float, alpha : float, n : float) -> ArrayLike:
    """
    Crystal Ball shape with a power-law tail on the low-x side.

    Arguments:
    - x (array-like): The input values.
    - mean (float): The mean of the Gaussian core.
    - stddev (float): The standard deviation of the Gaussian core.
    - alpha (float): The point where the power-law tail begins.
    - n (float): The exponent of the power-law tail.

    Returns:
    - array-like: The values of the Crystal Ball function at the input values.
    """
    x = np.asarray(x, dtype=float)
    z = (x - mean) / stddev
    alpha = abs(alpha)

    A = (n / alpha) ** n * np.exp(-alpha ** 2 / 2)
    B = n / alpha - alpha
    tail_base = np.maximum(B - z, np.finfo(float).eps)

    shape = np.empty_like(z, dtype=float)
    gaussian_mask = z > -alpha
    shape[gaussian_mask] = np.exp(-z[gaussian_mask] ** 2 / 2)
    non_gaussian_mask = np.logical_not(gaussian_mask)
    shape[non_gaussian_mask] = A * tail_base[non_gaussian_mask] ** (-n)

    return shape / (np.sqrt(2 * np.pi) * stddev)



def breit_wigner(x : ArrayLike, mass : float, width : float) -> ArrayLike:
    """
    Normalized non-relativistic Breit-Wigner distribution.

    Arguments:
    - x (array-like): The input values.
    - mass (float): The mass parameter of the Breit-Wigner distribution.
    - width (float): The width parameter of the Breit-Wigner distribution.

    Returns:
    - array-like: The values of the Breit-Wigner distribution at the input values.
    """
    half_width = width / 2
    return 1 / np.pi * half_width / (
        (x - mass) ** 2 + half_width ** 2
    )

def exponential_decay(x : ArrayLike, amplitude : float, decay_constant : float, x_range : tuple | None = None) -> ArrayLike:
    """
    Exponential decay function.

    Arguments:
    - x (array-like): The input values.
    - amplitude (float): The amplitude of the exponential decay.
    - decay_constant (float): The decay constant of the exponential decay.
    - x_range (tuple | None): The normalization interval ``(x_min, x_max)``.
      If None, the minimum and maximum of ``x`` are used.

    Returns:
    - array-like: The values of the exponential decay function at the input values.
    """
    x = np.asarray(x, dtype=float)

    if x_range is not None:
        x_min, x_max = x_range
    else:
        x_min = np.min(x)
        x_max = np.max(x)

    normalization = (
        np.exp(-decay_constant * x_min)
        - np.exp(-decay_constant * x_max)
    )
    if normalization == 0:
        return np.zeros_like(x)

    normalized_decay = decay_constant * np.exp(-decay_constant * x) / normalization
    return amplitude * normalized_decay


def breit_wigner_crystal_ball(
    x : ArrayLike, 
    amplitude : float, 
    mean_bw : float, 
    width_bw : float,
    delta_m : float, 
    sigma_cb : float, 
    alpha_cb : float, 
    n_cb : float,
    x_range : tuple | None = None,
) -> ArrayLike:
    """
    Breit-Wigner convolved with a low-mass Crystal Ball response.

    Arguments:
    - x (array-like): The input values.
    - amplitude (float): The amplitude of the Breit-Wigner distribution.
    - mean_bw (float): The mean of the Breit-Wigner distribution.
    - delta_m (float): The mass difference between the Breit-Wigner and Crystal Ball distributions.
    - width_bw (float): The width of the Breit-Wigner distribution.
    - sigma_cb (float): The standard deviation of the Crystal Ball distribution.
    - alpha_cb (float): The alpha parameter of the Crystal Ball distribution.
    - n_cb (float): The n parameter of the Crystal Ball distribution.
    - x_range (tuple | None): The interval over which to normalize the
      signal. If None, the full convolution grid is used.
    Returns:
    - array-like: The values of the convolved distribution at the input values.
    """
    x = np.asarray(x, dtype=float)
    step = 0.02
    bw_grid = np.arange(40.0, 151.0 + step, step)
    response_grid = np.arange(-110.0, 111.0 + step, step)

    bw_values = breit_wigner(bw_grid, mean_bw + delta_m, width_bw)
    response_values = crystal_ball_left(
        response_grid, 0.0, sigma_cb, alpha_cb, n_cb
    )
    response_values /= np.trapezoid(response_values, response_grid)

    convolution = fftconvolve(bw_values, response_values, mode="full") * step
    convolution_grid = (
        bw_grid[0]
        + response_grid[0]
        + np.arange(convolution.size) * step
    )

    if x_range is None:
        normalization = np.trapezoid(convolution, convolution_grid)
    else:
        x_min, x_max = x_range
        if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min >= x_max:
            raise ValueError("x_range must contain finite, increasing bounds")

        interior_grid = convolution_grid[
            (convolution_grid > x_min) & (convolution_grid < x_max)
        ]
        normalization_grid = np.concatenate(([x_min], interior_grid, [x_max]))
        normalization_values = np.interp(
            normalization_grid,
            convolution_grid,
            convolution,
            left=0.0,
            right=0.0,
        )
        normalization = np.trapezoid(normalization_values, normalization_grid)

    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("Signal normalization must be finite and positive")

    result = np.interp(x, convolution_grid, convolution, left=0.0, right=0.0)
    return amplitude * result / normalization


def crystal_ball_double(
    x : ArrayLike, 
    mean : float, 
    stddev : float, 
    alpha_left : float, 
    n_left : float, 
    alpha_right : float, 
    n_right : float,
) -> ArrayLike:
    """
    Crystal Ball shape with independent low- and high-x power-law tails.
    
    Arguments:
    - x (array-like): The input values.
    - mean (float): The mean of the Crystal Ball distribution.
    - stddev (float): The standard deviation of the Crystal Ball distribution.
    - alpha_left (float): The alpha parameter of the left tail.
    - n_left (float): The n parameter of the left tail.
    - alpha_right (float): The alpha parameter of the right tail.
    - n_right (float): The n parameter of the right tail.

    Returns:
    - array-like: The values of the Crystal Ball distribution at the input values.
    """
    z = (x - mean) / stddev
    alpha_left = abs(alpha_left)
    alpha_right = abs(alpha_right)

    A_left = (n_left / alpha_left) ** n_left * np.exp(-alpha_left ** 2 / 2)
    B_left = n_left / alpha_left - alpha_left
    A_right = (n_right / alpha_right) ** n_right * np.exp(-alpha_right ** 2 / 2)
    B_right = n_right / alpha_right - alpha_right

    shape = np.empty_like(z, dtype=float)
    left_mask = z <= -alpha_left
    right_mask = z >= alpha_right
    core_mask = ~(left_mask | right_mask)

    shape[left_mask] = A_left * np.maximum(
        B_left - z[left_mask], np.finfo(float).eps
    ) ** (-n_left)
    shape[core_mask] = np.exp(-z[core_mask] ** 2 / 2)
    shape[right_mask] = A_right * np.maximum(
        B_right + z[right_mask], np.finfo(float).eps
    ) ** (-n_right)

    return shape / (np.sqrt(2 * np.pi) * stddev)



def true_data_fit(
    x : ArrayLike, 
    amplitude_sig : float, 
    mean_bw : float, 
    width_bw : float, 
    delta_m : float,
    sigma_cb : float, 
    alpha_cb : float, 
    n_cb : float, 
    decay_constant : float,
    x_range : tuple | None = None,
) -> ArrayLike:
    """
    Function that combines a Breit-Wigner convolved with a Crystal Ball function and an exponential decay function, weighted by their respective amplitudes.

    Arguments:
    - x (array-like): The input values.
    - amplitude_sig (float): The fraction of the signal component. The
      background fraction is calculated as ``1 - amplitude_sig``.
    - mean_bw (float): The mean of the Breit-Wigner distribution.
    - width_bw (float): The width of the Breit-Wigner distribution.
    - delta_m (float): The mass difference between the Breit-Wigner and Crystal Ball distributions.
    - sigma_cb (float): The sigma parameter of the Crystal Ball distribution.
    - alpha_cb (float): The alpha parameter of the Crystal Ball distribution.
    - n_cb (float): The n parameter of the Crystal Ball distribution.
    - decay_constant (float): The decay constant of the exponential decay function.
    - x_range (tuple | None): The normalization interval passed to the
      background exponential. If None, it is inferred from ``x``.

    Returns:
    - array-like: The values of the fitted distribution at the input values.
    """
    amplitude_bkg = 1.0 - amplitude_sig
    if x_range is None:
        x_range = (float(np.min(x)), float(np.max(x)))

    return (
        breit_wigner_crystal_ball(
            x,
            amplitude_sig,
            mean_bw,
            width_bw,
            delta_m,
            sigma_cb,
            alpha_cb,
            n_cb,
            x_range=x_range,
        )
        + exponential_decay(x, amplitude_bkg, decay_constant, x_range=x_range)
    )

def kde_estimate(kernel_func, data, mesh, h, mesh_dim : int = 1):
    """
    Evaluate a kernel density estimate on a one- or multi-dimensional mesh.

    Arguments:
        kernel_func: Callable that evaluates the kernel at distances and
            bandwidth ``h``.
        data: Sample coordinates; for multiple dimensions, provide one array
            per dimension.
        mesh: Evaluation coordinates. For multiple dimensions, provide one
            mesh array per dimension.
        h: Kernel bandwidth.
        mesh_dim: Number of dimensions represented by ``mesh`` and ``data``.

    Returns:
        The mean kernel value at each mesh point.
    """
    if mesh_dim == 1:
        dist = mesh[..., None] - data
    else:
        dist_squared = 0
        for i in range(mesh_dim):
            dist_squared += (mesh[i][..., None] - data[i])**2
        dist = np.sqrt(dist_squared)
    normal = kernel_func(dist, h)
    if mesh_dim == 1:
        return np.sum(normal, axis=1)/len(data)
    else:
        return np.sum(normal, axis=mesh_dim)/len(data[0])

def epafunc(x, h):
    """
    Evaluate the one-dimensional Epanechnikov kernel.

    Arguments:
        x: Distances at which to evaluate the kernel.
        h: Kernel bandwidth.

    Returns:
        Kernel values, zero outside the bandwidth.
    """
    mask = np.abs(x) <= h
    return 0.75 * (1 - (x/h)**2)*mask / h 
def gauss_func(x, h):
    """
    Evaluate a normalized Gaussian kernel.

    Arguments:
        x: Distances at which to evaluate the kernel.
        h: Kernel bandwidth.

    Returns:
        Gaussian kernel values.
    """
    return (1/(h*np.sqrt(2*np.pi))) * np.exp(-0.5 * (x/h)**2)
def KDE(x, h, func, data):
    """
    Estimate a periodic one-dimensional density, wrapping distances over
    24 hours.

    Arguments:
        x: Evaluation points in seconds.
        h: Kernel bandwidth.
        func: Kernel function accepting distances and bandwidth.
        data: Sample points in seconds.

    Returns:
        Estimated density at each point in ``x``.
    """
    diff = np.min([(x[:, None] - data)%(24*3600), (data - x[:, None])%(24*3600)], axis=0)
    normal = func(diff, h)
    return np.mean(normal, axis=1)
def epafunc2D(x, h):
    """
    Evaluate a radially symmetric two-dimensional Epanechnikov kernel.

    Arguments:
        x: Radial distances.
        h: Kernel bandwidth.

    Returns:
        Kernel values, zero outside the bandwidth.
    """
    mask = np.abs(x) <= h
    return (2/(np.pi*h**2)) * (1 - (x/h)**2)*mask
def KDE_2D(mesh, h, func, data):
    """
    Evaluate a two-dimensional kernel density estimate on ``mesh``.

    Arguments:
        mesh: Two coordinate mesh arrays.
        h: Kernel bandwidth.
        func: Radial kernel function accepting distances and bandwidth.
        data: Pair of sample-coordinate arrays.

    Returns:
        Estimated density at each point of the mesh.
    """
    dist = np.sqrt((mesh[0][:, :, None] - data[0])**2 + (mesh[1][:, :, None] - data[1])**2)
    normal = func(dist, h)
    return np.sum(normal, axis=2)/len(data[0])

def width_at_half_max(x : ArrayLike, bins : int | ArrayLike = 100, n_bootstrap : int = 250, rng = None, save_path : str | None = None) -> float:
    """
    Calculate the full width at half maximum (FWHM) of a distribution.

    Arguments:
        x: The x-coordinates of the distribution.
        bins: The number of bins to use for the histogram.

    Returns:
        The FWHM value.
    """
    def calculate_fwhm(x, bins, save_path : str | None = None):
        counts, bin_edges = np.histogram(x, bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        indices = np.flatnonzero(counts >= np.max(counts) / 2)
        if len(indices) < 2:
            return 0.0

        

        if save_path is not None:
            bin_widths = np.diff(bin_edges)
            y_err = np.sqrt(counts)

            fig, ax = plt.subplots(figsize=(12, 9))
            ax.errorbar(
                bin_edges[:-1] + bin_widths / 2,
                counts,
                yerr=y_err,
                fmt="o",
                color="black",
                label="Data"
            )
            ax.axvline(
                bin_centers[indices[0]],
                color="red",
                linestyle="--",
                label="FWHM Left Edge"
            )
            ax.axvline(
                bin_centers[indices[-1]],
                color="red",
                linestyle="--",
                label="FWHM Right Edge"
            )
            ax.set_xlabel("Z Mass [GeV (or MeV)]")
            ax.set_ylabel("Count")

            _plotting_.save_plot(save_path, fig)
            plt.close()

        return bin_centers[indices[-1]] - bin_centers[indices[0]]

    fwhm = calculate_fwhm(x, bins, save_path=save_path)
    generator = np.random.default_rng(rng)
    bootstrap_fwhms = [calculate_fwhm(generator.choice(x, size=len(x), replace=True), bins) for _ in range(n_bootstrap)]
    low, high = np.quantile(bootstrap_fwhms, [0.136, 0.864])
    return fwhm, (float(low), float(high))

    