import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt
from pathlib import Path
from iminuit import Minuit
from scipy.stats import chi2

from .curve_fitting import fit_function, fit_data_to_mc, true_data_fit

def _get_truth_totals(predictions : ArrayLike, truth : ArrayLike, origin_atlas : ArrayLike, z_masses_truth : ArrayLike | None = None, n_total : int = 200, bins : int | list[float] = np.arange(54.95, 135.05, 0.1),) -> tuple[np.ndarray[int], np.ndarray[int], int, int]:
    """
    Count truth-positive and truth-negative samples across prediction cuts.

    Arguments:
    - predictions: Prediction scores for each sample.
    - truth: Boolean or binary truth labels.
    - origin_atlas: Boolean or binary cut-based labels.
    - z_masses_truth: Optional truth masses, used to retain samples inside
      ``bins``.

    Keywords:
    - n_total: Number of equally spaced thresholds over ``[-10, 10]``.
      Default is 200.
    - bins: Optional mass range used when ``z_masses_truth`` is provided.

    Returns:
    - tuple: ``(true_positives, false_positives, cut_true_positives,
      cut_false_positives)``. The first two values are arrays with one count
      per threshold.
    """
    if bins is not None and z_masses_truth is not None:
        mass_in_range = (z_masses_truth > bins[0]) & (z_masses_truth < bins[-1])
        truth = truth[mass_in_range]
        origin_atlas = origin_atlas[mass_in_range]
        predictions = predictions[mass_in_range]

    N_tp_cut = (truth * origin_atlas).sum()
    N_fp_cut = ((1 - truth) * origin_atlas).sum()
        
    N_tp = np.zeros(n_total)
    N_fp = np.zeros(n_total)
    prediction_values = np.linspace(-10, 10, n_total)
    for i in range(n_total):
        predicted_labels = (predictions > prediction_values[i]).astype(bool)
        N_tp[i] = (truth * predicted_labels).sum()
        N_fp[i] = ((1 - truth) * predicted_labels).sum()
    return N_tp, N_fp, N_tp_cut, N_fp_cut

def _get_totals_from_distribution(
    predictions : ArrayLike,
    data_masses : ArrayLike,
    mc_signal_hist : ArrayLike | None = None, 
    mc_background_hist : ArrayLike | None = None,
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    n_total : int = 200,
    plotting_path : str | Path | None = None,
    save_namespace : str | None = None,
    data_truth : ArrayLike | None = None,
    mc_signal_limit : int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate signal and background counts after each prediction threshold by
    fitting the selected mass distribution.

    Arguments:
    - predictions: Prediction scores for the samples.
    - data_masses: Mass values corresponding to the predictions.
    - mc_signal_hist: Optional signal template histogram.
    - mc_background_hist: Optional background template histogram.

    Keywords:
    - bins: Histogram edges or bin count for mass fitting.
    - n_total: Number of prediction thresholds to evaluate. Default is 200.
    - plotting_path: Directory for fit plots and fit-parameter summary.
    - save_namespace: Optional name prefix for per-threshold plots.
    - data_truth: Optional truth labels used to separate signal/background
      prediction distributions in fit plots.
    - mc_signal_limit: Optional maximum number of truth-signal samples to use.

    Returns:
    - tuple: Arrays of fitted signal and background counts. Thresholds with
      fewer than 1,000 selected samples or failed fits are omitted.
    """
    N_tp = np.zeros(n_total)
    N_fp = np.zeros(n_total)
    keep_indices = np.zeros(n_total, dtype=bool)
    prediction_values = np.linspace(-10, 10, n_total)

    if mc_signal_hist is None or mc_background_hist is None:
        use_fit_template = False

    if not use_fit_template:
        def fit_pdf(x, amplitude_sig, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant):
            return true_data_fit(x, amplitude_sig, 91.188, 2.4955, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant, x_range=(bins[0], bins[-1]))

    initial_guess = [0.2, 0.0, 0.1, 1.5, 0.5, 0.05]
    saved_fit_vals = []
    saved_fit_errors = []
    saved_chi2 = []

    if data_truth is not None and mc_signal_limit is not None:
        data_truth = np.array(data_truth, dtype=bool)

        z_predictions = predictions[data_truth][:mc_signal_limit]
        bkg_predictions = predictions[~data_truth]
        comb_predictions = (z_predictions, bkg_predictions)
        predictions = np.concatenate((z_predictions, bkg_predictions))

        z_data_masses = data_masses[data_truth][:mc_signal_limit]
        bkg_data_masses = data_masses[~data_truth]
        data_masses = np.concatenate((z_data_masses, bkg_data_masses))

        z_truth = data_truth[data_truth][:mc_signal_limit]
        bkg_truth = data_truth[~data_truth]
        data_truth = np.concatenate((z_truth, bkg_truth))

    elif data_truth is not None:
        data_truth = np.array(data_truth, dtype=bool)
        z_predictions = predictions[data_truth]
        bkg_predictions = predictions[~data_truth]
        comb_predictions = (z_predictions, bkg_predictions)
    else:
        comb_predictions = None

    t = 0
    for i in range(n_total):
        predicted_labels = (predictions > prediction_values[i]).astype(bool)
        z_masses = data_masses[predicted_labels]
        data_size = len(z_masses)
        if data_size < 1000:
            t += 1
            continue

        fit_exclusion_mask = (z_masses > bins[0]) & (z_masses < bins[-1])
        z_masses = z_masses[fit_exclusion_mask]
        data_fit_size = len(z_masses)
        
        if save_namespace is not None:
            plot_name = f"fits/{save_namespace}_threshold_{i}.png"
            plot_path = f"{plotting_path}/{plot_name}"
        else:
            plot_path = None

        if use_fit_template:
            fit_vals = fit_data_to_mc(z_masses, mc_signal_hist, mc_background_hist, bins, premade_hists=True, save_path=plot_path)
            signal_strength = fit_vals[0]
            saved_fit_vals.append(fit_vals[0])
            saved_fit_errors.append(fit_vals[1])
            saved_chi2.append(fit_vals[2])

        else:
            data_truth_i = (*comb_predictions, prediction_values[i]) if data_truth is not None else None
            fit_vals = fit_function(z_masses, bins, fit_pdf, initial_guess=initial_guess, limits=[(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0), (0.0, 5.0)], save_path=plot_path, data_truth=data_truth_i)
            initial_guess = fit_vals[0]  # Use the fitted values as the initial guess for the next iteration
            signal_strength = initial_guess[0]

            saved_fit_vals.append(fit_vals[0])
            saved_fit_errors.append(fit_vals[1])
            saved_chi2.append(fit_vals[2])

        
        keep_indices[i] = fit_vals[-1] == 1

        N_tp[i] = signal_strength * data_fit_size
        N_fp[i] = (1 - signal_strength) * data_fit_size


    saved_fit_vals = np.array(saved_fit_vals).T
    saved_fit_errors = np.array(saved_fit_errors).T
    saved_chi2 = np.array(saved_chi2)

    parameter_names = ["Amplitude (Signal)", "Delta M (CB)", "Sigma (CB)", "Alpha (CB)", "n (CB)", "Decay Constant"]
    fig, axes = plt.subplots(saved_fit_vals.shape[0] + 1, 1, figsize=(10, 40))
    axes[0].set_title("Fitted Parameters")
    for j in range(0, saved_fit_vals.shape[0]):
        axes[j].errorbar(range(len(saved_fit_vals[j])), saved_fit_vals[j], yerr=saved_fit_errors[j], label=parameter_names[j], fmt='o', capsize=5)
        axes[j].set_ylabel(parameter_names[j], fontsize=12)
        axes[j].grid(linestyle='--', alpha=0.5)
    axes[-1].plot(saved_chi2, label="Chi-squared")
    axes[-1].set_ylabel("Chi-squared")
    axes[-1].grid(linestyle='--', alpha=0.5)
    axes[-1].set_xlabel("Threshold Index")
    plt.tight_layout()
    plot_name = f"{save_namespace}_fit_parameters.png"
    plot_path = f"{plotting_path}/{plot_name}"
    save_plot(plot_path, fig)
    plt.close()

    N_tp = N_tp[keep_indices]
    N_fp = N_fp[keep_indices]

    print(f"Fit failed for {n_total - keep_indices.sum() - t} out of {n_total} thresholds.")
    print(f"Fit not initialized for {t} thresholds due to insufficient data points (<1000).")

    return N_tp, N_fp

def _get_cut_totals_from_distribution(
    mc_truth_masses : ArrayLike,
    mc_origin : ArrayLike,
    data_origin : ArrayLike,
    data_masses : ArrayLike,
    mc_signal_hist : ArrayLike | None = None, 
    mc_background_hist : ArrayLike | None = None,
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    plotting_path : str | Path | None = None,
    mc_origin_truth : ArrayLike | None = None,
    mc_signal_limit : int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate cut-selected signal and background counts for MC and data.

    Arguments:
    - mc_truth_masses: Truth mass values for MC samples.
    - mc_origin: Boolean or binary MC cut selection.
    - data_origin: Boolean or binary data cut selection.
    - data_masses: Mass values for data samples.
    - mc_signal_hist: Optional MC signal template histogram.
    - mc_background_hist: Optional MC background template histogram.

    Keywords:
    - bins: Histogram edges or bin count for mass fitting.
    - plotting_path: Optional directory for MC and data fit plots.
    - mc_origin_truth: Optional MC truth-origin labels used with
      ``mc_signal_limit`` to cap the signal sample.
    - mc_signal_limit: Optional maximum number of signal MC samples to use.

    Returns:
    - tuple: ``(mc_signal_count, mc_background_count, data_signal_count,
      data_background_count)`` from the respective mass fits.
    """
    if mc_signal_hist is None or mc_background_hist is None:
        use_fit_template = False

    if not use_fit_template:
        def fit_pdf(x, amplitude_sig, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant):
            return true_data_fit(x, amplitude_sig, 91.188, 2.4955, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant, x_range=(bins[0], bins[-1]))

    if mc_origin_truth is not None and mc_signal_limit is not None:
        sig_mc_origin = mc_origin[mc_origin_truth][:mc_signal_limit]
        bkg_mc_origin = mc_origin[~mc_origin_truth]
        mc_origin = np.concatenate((sig_mc_origin, bkg_mc_origin))

        sig_mc_truth_masses = mc_truth_masses[mc_origin_truth][:mc_signal_limit]
        bkg_mc_truth_masses = mc_truth_masses[~mc_origin_truth]
        mc_truth_masses = np.concatenate((sig_mc_truth_masses, bkg_mc_truth_masses))


    z_masses_mc = mc_truth_masses[mc_origin] #mc_masses[mc_origin]
    z_masses_mc = z_masses_mc

    fit_exclusion_mask = (z_masses_mc > bins[0]) & (z_masses_mc < bins[-1])
    z_masses_mc = z_masses_mc[fit_exclusion_mask]
    mc_fit_size = len(z_masses_mc)

    if plotting_path is not None:
        plot_name = f"fits/mc_cut_threshold.png"
        plot_path = f"{plotting_path}/{plot_name}"
    else:
        plot_path = None

    if use_fit_template:
        fit_vals = fit_data_to_mc(z_masses_mc, mc_signal_hist, mc_background_hist, bins, premade_hists=True)
        signal_strength = fit_vals[0]
    else:
        fit_vals = fit_function(z_masses_mc, bins, fit_pdf, initial_guess=[0.9, 0.0, 1.0, 1.0, 1.0, 0.5], limits=[(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0), (0.0, 5.0)], save_path=plot_path)
        signal_strength = fit_vals[0][0]

    N_tp_mc = signal_strength * mc_fit_size
    N_fp_mc = (1 - signal_strength) * mc_fit_size

    z_masses_data = data_masses[data_origin] #Data does not have known masses. Perhaps predicted masses better than atlas masses?
    z_masses_data = z_masses_data
    data_size = len(z_masses_data)

    fit_exclusion_mask = (z_masses_data > bins[0]) & (z_masses_data < bins[-1])
    z_masses_data = z_masses_data[fit_exclusion_mask]
    data_fit_size = len(z_masses_data)
    
    if plotting_path is not None:
        plot_name = f"fits/data_cut_threshold.png"
        plot_path = f"{plotting_path}/{plot_name}"
    else:
        plot_path = None

    if use_fit_template:
        fit_vals = fit_data_to_mc(z_masses_data, mc_signal_hist, mc_background_hist, bins, premade_hists=True)
        signal_strength = fit_vals[0]
    else:
        fit_vals = fit_function(z_masses_data, bins, fit_pdf, initial_guess=[0.9, 0.0, 1.0, 1.0, 1.0, 0.5], limits=[(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0), (0.0, 5.0)], save_path=plot_path)
        signal_strength = fit_vals[0][0]

    N_tp_data = signal_strength * data_fit_size
    N_fp_data = (1 - signal_strength) * data_fit_size

    return N_tp_mc, N_fp_mc, N_tp_data, N_fp_data


def save_plot(path : str | Path, fig : plt.Figure, dpi : int = 300) -> None:
    """
    Save a matplotlib figure to a specified path with a given DPI.
    The function ensures that the parent directory exists before saving the figure.

    Arguments:
        path (str | Path): The path to save the figure to.
        fig (plt.Figure): The matplotlib figure to save.

    Keywords:        
        dpi (int, optional): The DPI of the saved figure. Defaults to 300.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')


def create_pseudo_roc_curve(
    origin_predictions_path : tuple[str] | tuple[Path],
    mass_atlas_path : tuple[str] | tuple[Path],
    origin_atlas_path : tuple[str] | tuple[Path],
    mc_origin_truth_path : str | Path,
    mc_mass_truth_path : str | Path,
    plotting_path : str | Path,
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    n_total : int = 200,
    save_namespace : list[str] | list[None] = [None, None],
    template_z_masses_path : tuple[str] | tuple[Path] | None = None,
    mc_signal_limit : int | None = None,
) -> tuple[np.ndarray[int], np.ndarray[int], np.ndarray[int], np.ndarray[int], np.ndarray[int], np.ndarray[int], int, int]:
    """
    Build and plot a pseudo-ROC comparison from saved prediction and mass data.

    Arguments:
    - origin_predictions_path: ``(mc_path, data_path)`` for origin prediction
      CSV files.
    - mass_atlas_path: ``(mc_path, data_path)`` for atlas mass CSV files. The
      MC path is currently unused.
    - origin_atlas_path: ``(mc_path, data_path)`` for cut-based origin labels.
    - mc_origin_truth_path: CSV path for MC truth-origin labels.
    - mc_mass_truth_path: CSV path for MC truth masses.
    - plotting_path: Directory in which the pseudo-ROC plot and fit outputs
      are saved.

    Keywords:
    - bins: Histogram bin count or edges used by the mass fits. Default is 100.
    - n_total: Number of prediction thresholds. Default is 200.
    - save_namespace: Optional ``(mc_name, data_name)`` pair for fit plot
      filenames. Defaults to ``[None, None]``.
    - template_z_masses_path: Optional ``(signal_path, background_path)``
      pair of template mass files.
    - mc_signal_limit: Optional limit on signal MC samples used in fits.

    Returns:
    - tuple: Six ``(signal_count, background_count)`` pairs: MC truth
      threshold counts, MC cut counts, MC fitted threshold counts, MC fitted
      cut counts, data fitted threshold counts, and data fitted cut counts.
    """
    print(f"Creating pseudo ROC curve with {n_total} thresholds.")
    print(f"Loading the relevant data...")
    mc_origin_predictions = np.loadtxt(origin_predictions_path[0], delimiter=',', dtype=float)
    data_origin_predictions = np.loadtxt(origin_predictions_path[1], delimiter=',', dtype=float)

    #mc_z_masses = np.loadtxt(mass_atlas_path[0], delimiter=',') #Depreciated, I will still have it here in case of later use.
    data_z_masses = np.loadtxt(mass_atlas_path[1], delimiter=',', dtype=float)

    mc_origin_atlas = np.loadtxt(origin_atlas_path[0], delimiter=',', dtype=float) > 0.5
    data_origin_atlas = np.loadtxt(origin_atlas_path[1], delimiter=',', dtype=float) > 0.5

    mc_origin_truth = np.loadtxt(mc_origin_truth_path, delimiter=',', dtype=float) > 0.5
    mc_mass_truth = np.loadtxt(mc_mass_truth_path, delimiter=',', dtype=float)


    print(f"Getting base truth totals for MC files...")
    N_tp_mc, N_fp_mc, N_tp_cut, N_fp_cut = _get_truth_totals(
        mc_origin_predictions,
        mc_origin_truth,
        mc_origin_atlas,
        z_masses_truth = mc_mass_truth,
        n_total=n_total,
        bins=bins,
    )

    if template_z_masses_path:
        print(f"Histogramming the predicted Z masses for precomputed MC files...")
        temp_z_masses = np.loadtxt(template_z_masses_path[0], max_rows=1_000_000)
        sig_z_mass_hist, _ = np.histogram(temp_z_masses, bins=bins)
        temp_z_masses = np.loadtxt(template_z_masses_path[1], max_rows=1_000_000)
        bkg_z_mass_hist, _ = np.histogram(temp_z_masses, bins=bins)
    else:
        sig_z_mass_hist, bkg_z_mass_hist = None, None

    print(f"Fitting the MC Z mass distributions...")
    N_tp_fit_mc, N_fp_fit_mc = _get_totals_from_distribution(
        mc_origin_predictions,
        mc_mass_truth,
        data_truth = mc_origin_truth,
        mc_signal_hist = sig_z_mass_hist,
        mc_background_hist = bkg_z_mass_hist,
        bins=bins,
        n_total=n_total,
        plotting_path=plotting_path,
        save_namespace=save_namespace[0],
        mc_signal_limit=mc_signal_limit,
    )

    print(f"Fitting the data Z mass distributions...")
    N_tp_fit_data, N_fp_fit_data = _get_totals_from_distribution(
        data_origin_predictions,
        data_z_masses,
        mc_signal_hist = sig_z_mass_hist,
        mc_background_hist = bkg_z_mass_hist,
        bins=bins,
        n_total=n_total,
        plotting_path=plotting_path,
        save_namespace=save_namespace[1],
    )

    N_tp_cut_mc, N_fp_cut_mc, N_tp_cut_data, N_fp_cut_data = _get_cut_totals_from_distribution(
        mc_mass_truth,
        mc_origin_atlas,
        data_origin_atlas,
        data_z_masses,
        mc_signal_hist = sig_z_mass_hist,
        mc_background_hist = bkg_z_mass_hist,
        bins=bins,
        plotting_path=plotting_path,
        mc_signal_limit=mc_signal_limit,
        mc_origin_truth = mc_origin_truth
    )

    print(f"Pseudo ROC curve creation complete. Plotting results.")
    pseudo_roc_plot_path = Path(plotting_path) / "pseudo_roc_curve.png"
    fig = plt.figure(figsize=(8, 6))
    plt.plot(N_fp_mc/N_fp_cut, N_tp_mc/N_tp_cut, '.', color='blue', label='True pseudo ROC')
    plt.plot(N_fp_fit_mc/N_fp_cut_mc, N_tp_fit_mc/N_tp_cut_mc, '.', color='orange', label='MC Fitted pseudo ROC')
    plt.plot(N_fp_fit_data/N_fp_cut_data, N_tp_fit_data/N_tp_cut_data, '.', color='green', label='Data Fitted pseudo ROC')
    plt.axhline(1, color='black', linestyle='--', label='Cut True Positive Rate')
    plt.axvline(1, color='black', linestyle='--', label='Cut False Positive Rate')
    plt.xlabel('False Positive Rate (Normalized to Cut)')
    plt.ylabel('True Positive Rate (Normalized to Cut)')
    plt.xlim(0.0, 2.0)
    plt.ylim(0.0, 2.0)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    save_plot(pseudo_roc_plot_path, fig)
    plt.close()

    return (N_tp_mc, N_fp_mc), (N_tp_cut, N_fp_cut), (N_tp_fit_mc, N_fp_fit_mc), (N_tp_cut_mc, N_fp_cut_mc), (N_tp_fit_data, N_fp_fit_data), (N_tp_cut_data, N_fp_cut_data)

def _create_std_values(
    predictions : ArrayLike,
    std_predictions : ArrayLike,
    truth : ArrayLike,
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    std_bins : int = 4,
    plotting_path : str | Path | None = None,
    mc : bool = True
):
    """
    Fit mass-resolution widths across quantiles of prediction uncertainty.

    Arguments:
    - predictions: Predicted mass values.
    - std_predictions: Per-sample prediction uncertainties used to form
      quantile bins.
    - truth: Boolean or binary labels selecting signal samples.

    Keywords:
    - bins: Histogram edges or bin count for mass fitting.
    - std_bins: Number of uncertainty intervals between the 5th and 95th
      percentiles. Default is 4.

    Returns:
    - tuple: ``(observed_stds, binned_stds)``. Each row of ``observed_stds``
      contains a fitted Breit-Wigner width and its error; each row of
      ``binned_stds`` contains the uncertainty-quantile midpoint and half-span.
    """
    nan_mask = ~np.isnan(predictions) & ~np.isnan(std_predictions)
    predictions = predictions[nan_mask]
    std_predictions = std_predictions[nan_mask]
    truth = truth[nan_mask]

    quantiles = np.linspace(0.03, 0.97, std_bins + 1)
    quantile_values = np.quantile(std_predictions, quantiles)

    if mc:
        def fit_pdf(x, delta_m, sigma_cb, alpha_cb, n_cb):
            return true_data_fit(x, 1, 91.188, 2.4955, delta_m, sigma_cb, alpha_cb, n_cb, 0, x_range=(bins[0], bins[-1]))
    else:
        def fit_pdf(x, amplitude, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant):
            return true_data_fit(x, amplitude, 91.188, 2.4955, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant, x_range=(bins[0], bins[-1]))

    sigma_true = []
    sigma_fit = []
    binned_stds = []
    last_quantile = 0.0
    for quantile in quantile_values:
        if quantile == quantile_values[0]:
            continue 
        if quantile == quantile_values[-1]:
            mask = (std_predictions > last_quantile) & (predictions > 1.0)
        else:
            mask = (std_predictions > last_quantile) & (std_predictions <= quantile) & (predictions > 1.0)

        masked_predictions = predictions[mask]
        std_predictions_masked = std_predictions[mask]
        truth_masked = truth[mask]

        if len(masked_predictions) < 1000:
            print(f"Insufficient data points ({len(masked_predictions)}) for quantile {quantile:.2f}. Skipping this bin.")
            last_quantile = quantile
            continue

        quant_median = np.median(std_predictions_masked)
        truth_diff = truth_masked - masked_predictions
        truth_std = np.std(truth_diff)

        
        save_path = f"{plotting_path}/quantile_{quant_median:.2f}.png" if plotting_path is not None else None
        if mc:
            guess = [0.0, 0.1, 1.5, 0.8]
            fitted_params = fit_function(masked_predictions, bins, fit_pdf, initial_guess=guess, limits=[(-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0)], save_path=save_path, infobox = False)
        else:
            guess = [1.0, 0.0, 0.1, 1.5, 0.8, 0.3]
            fitted_params = fit_function(masked_predictions, bins, fit_pdf, initial_guess=guess, limits=[(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0), (0.0, 5.0)], save_path=save_path, infobox = False)
        
        if fitted_params[-1] != 1:
            print(f"Fit failed for quantile {quant_median:.2f}. Skipping this bin.")
            last_quantile = quantile
            continue
        index = 1 if mc else 2
        sigma_fit.append([fitted_params[0][index], fitted_params[1][index]])

        #width, (low, high) = width_at_half_max(masked_predictions, bins=bins, save_path=save_path)
        #error = (high - low) / 2
        #observed_stds.append([width, error])

        sigma_true.append(truth_std)
        binned_stds.append(quant_median)
        last_quantile = quantile

    sigma_true = np.array(sigma_true)
    sigma_fit = np.array(sigma_fit)
    binned_stds = np.array(binned_stds)

    return sigma_true, sigma_fit, binned_stds

def get_std_plot(
    predictions : tuple[str] | tuple[Path],
    std_predictions : tuple[str] | tuple[Path],
    truth : tuple[str] | tuple[Path],
    truth_origin : tuple[str] | tuple[Path],
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    plotting_path : str | Path | None = None,
    std_bins : int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit mass-resolution widths across quantiles of prediction uncertainty.

    Arguments:
    - predictions: Predicted mass values.
    - std_predictions: Per-sample prediction uncertainties used to form
      quantile bins.
    - truth_origin: Boolean or binary labels selecting signal samples.

    Keywords:
    - bins: Histogram edges or bin count for mass fitting.
    - plotting_path: Optional directory for per-quantile fits and the summary
      plot.
    - std_bins: Number of uncertainty intervals between the 5th and 95th
      percentiles. Default is 4.

    Returns:
    - tuple: ``(observed_stds, binned_stds)``. Each row of ``observed_stds``
      contains a fitted Breit-Wigner width and its error; each row of
      ``binned_stds`` contains the uncertainty-quantile midpoint and half-span.
    """
    predictions_mc = np.loadtxt(predictions[0], delimiter=',', dtype=float)
    predictions_data = np.loadtxt(predictions[1], delimiter=',', dtype=float)
    std_predictions_mc = np.loadtxt(std_predictions[0], delimiter=',', dtype=float)
    std_predictions_data = np.loadtxt(std_predictions[1], delimiter=',', dtype=float)
    truth_mc = np.loadtxt(truth[0], delimiter=',', dtype=float)
    truth_data = np.loadtxt(truth[1], delimiter=',', dtype=float)
    truth_origin_mc = np.loadtxt(truth_origin[0], delimiter=',', dtype=float) > 0.5
    truth_origin_data = np.loadtxt(truth_origin[1], delimiter=',', dtype=float) > 0.5

    predictions_mc = predictions_mc[truth_origin_mc]
    std_predictions_mc = std_predictions_mc[truth_origin_mc]
    truth_mc = truth_mc[truth_origin_mc]

    predictions_data = predictions_data[truth_origin_data]
    std_predictions_data = std_predictions_data[truth_origin_data]
    truth_data = truth_data[truth_origin_data]

    plotting_path = Path(plotting_path) if plotting_path is not None else None
    mc_path = plotting_path / "std_fit_mc" if plotting_path is not None else None
    data_path = plotting_path / "std_fit_data" if plotting_path is not None else None

    sigma_true_mc, sigma_fit_mc, sigma_pred_mc = _create_std_values(predictions_mc, std_predictions_mc, truth_mc, bins=bins, std_bins=std_bins, plotting_path=mc_path, mc=True)
    sigma_true_data, sigma_fit_data, sigma_pred_data = _create_std_values(predictions_data, std_predictions_data, truth_data, bins=bins, std_bins=std_bins, plotting_path=data_path, mc=False)


    def _chi2_true(m):
        return np.sum((sigma_true_mc * m - sigma_pred_mc) ** 2)
    minimizer = Minuit(_chi2_true, m=1.0)
    Minuit.errordef = Minuit.LEAST_SQUARES
    minimizer.migrad(ncall=10000)
    m_true = minimizer.values['m']

    def _chi2_fit_mc(m):
        return np.sum(((sigma_fit_mc[:,0][:-1] * m - sigma_pred_mc[:-1]) / (sigma_fit_mc[:,1][:-1] * m)) ** 2)
    minimizer = Minuit(_chi2_fit_mc, m=1.0)
    Minuit.errordef = Minuit.LEAST_SQUARES
    minimizer.migrad(ncall=10000)
    m_fit_mc = minimizer.values['m']

    def _chi2_fit_data(m):
        return np.sum(((sigma_fit_data[:,0][1:-1] * m - sigma_pred_data[1:-1])/(sigma_fit_data[:,1][1:-1] * m)) ** 2)
    minimizer = Minuit(_chi2_fit_data, m=1.0)
    Minuit.errordef = Minuit.LEAST_SQUARES
    minimizer.migrad(ncall=10000)
    m_fit_data = minimizer.values['m']

    if plotting_path is not None:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(sigma_true_mc*m_true, sigma_pred_mc, '.', label=f'MC Predicted Sigma; m={m_true:.2f}', color='deepskyblue')
        ax.errorbar(sigma_fit_mc[:,0][:-1]*m_fit_mc, sigma_pred_mc[:-1], xerr=sigma_fit_mc[:, 1][:-1], fmt='.', ecolor='navy', color='cornflowerblue', capsize=2, label=f'MC Fitted Sigma; m={m_fit_mc:.2f}')
        ax.errorbar(sigma_fit_data[:,0][1:-1]*m_fit_data, sigma_pred_data[1:-1], xerr=sigma_fit_data[:, 1][1:-1], fmt='.', ecolor='red', color='coral', capsize=2, label=f'Data Fitted Sigma; m={m_fit_data:.2f}')
        ax.plot([0, 16], [0, 16], 'k--', label='y=x')

        ax.set_xlabel('Observed Prediction Error (GeV) * m')
        ax.set_ylabel('Quantile Mean Predicted std (GeV)')
        ax.set_title('Observed vs Predicted Mass Resolution')

        handles, labels = ax.get_legend_handles_labels()
        order = [0, 2, 3, 1]
        ax.legend([handles[idx] for idx in order], [labels[idx] for idx in order])
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_xlim(left=0, right = 16)
        ax.set_ylim(bottom=0, top = 16)
        save_plot(plotting_path / "std_plot.png", fig)
        plt.close()

    return 1

def _create_peak_histogram(
    z_masses : ArrayLike,
    ax : plt.Axes, 
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    bottom : bool = False,
    left : bool = False
) -> None:
    """
    Create a histogram of Z mass values and fit it with a Breit-Wigner and Crystal Ball function.

    Arguments:
    - z_masses: Array of Z mass values to histogram and fit.
    - ax: Matplotlib Axes object to plot on.

    Keywords:
    - bins: Histogram bin count or edges for the Z mass distribution.

    Returns:
    - None
    """
    hist, bin_edges = np.histogram(z_masses, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    def fit_pdf(x, amplitude_sig, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant):
        return true_data_fit(x, amplitude_sig, 91.188, 2.4955, delta_m, sigma_cb, alpha_cb, n_cb, decay_constant, x_range=(bins[0], bins[-1]))

    initial_guess = [0.95, 0, 2.5, 0.5, 1.5, 0.05]
    fit_vals = fit_function(z_masses, bins, fit_pdf, initial_guess=initial_guess, limits=[(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.0, 10.0), (0.0, 5.0)], save_path=None)


    P_chi2 = 1 - chi2.cdf(fit_vals[2], df=len(hist) - len(initial_guess))
    info = (
        f"Delta m (CB) = {fit_vals[0][1]:.2f} ± {fit_vals[1][1]:.4f}\n"
        f"Sigma (CB) = {fit_vals[0][2]:.2f} ± {fit_vals[1][2]:.4f}\n"
        f"P(χ^2 = {fit_vals[2]:.2f}, N_df = {len(hist) - len(initial_guess)}) = {P_chi2:.4f}"
        )

    pdf_vals = fit_pdf(bin_centers, *fit_vals[0])
    pdf_vals *= hist.sum() * np.diff(bin_edges)

    ax.plot(bin_centers, hist, drawstyle='steps-mid', label='Z Mass Histogram', color='black', zorder=2)
    ax.plot(bin_centers, pdf_vals, label='Fitted Distribution', color='red', zorder=3)
    ax.text(0.95, 0.95, info, transform=ax.transAxes, fontsize=10, va='top', ha='right', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))
    if bottom:
        ax.set_xlabel('Z Mass (GeV)', fontsize=16)
    if left:
        ax.set_ylabel('Frequency', fontsize=16)
    ax.grid(linestyle='--', alpha=0.7)
    return 1

def create_4_peaks_plot(
    z_predictions : tuple[str] | tuple[Path],
    z_atlas : tuple[str] | tuple[Path],
    origin_predictions : tuple[str] | tuple[Path],
    origin_atlas : tuple[str] | tuple[Path],
    bins : int | list[float] = np.arange(54.95, 135.05, 0.1),
    plotting_path : str | Path | None = None,
) -> None:
    """
    Create 4 histogram plots comparing ML predicted and atlas Z mass distributions
    for both signal and background samples.

    Arguments:
    - z_predictions: Tuple of paths to predicted Z mass CSV files (MC, Data).
    - z_atlas: Tuple of paths to atlas Z mass CSV files (MC, Data).
    - origin_predictions: Tuple of paths to predicted origin CSV files (MC, Data).
    - origin_atlas: Tuple of paths to atlas origin CSV files (MC, Data).

    Keywords:
    - bins: Histogram bin count or edges for the Z mass distributions.
    - plotting_path: Optional directory to save the 4-peak plot.

    Returns:
    - None
    """
    mc_z_predictions = np.loadtxt(z_predictions[0], delimiter=',', dtype=float)
    data_z_predictions = np.loadtxt(z_predictions[1], delimiter=',', dtype=float)
    
    mc_z_atlas = np.loadtxt(z_atlas[0], delimiter=',', dtype=float)
    data_z_atlas = np.loadtxt(z_atlas[1], delimiter=',', dtype=float)

    mc_origin_predictions = np.loadtxt(origin_predictions[0], delimiter=',', dtype=float) > 0.5
    data_origin_predictions = np.loadtxt(origin_predictions[1], delimiter=',', dtype=float) > 0.5

    mc_origin_atlas = np.loadtxt(origin_atlas[0], delimiter=',', dtype=float) > 0.5
    data_origin_atlas = np.loadtxt(origin_atlas[1], delimiter=',', dtype=float) > 0.5

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle('MC Z Mass Distributions: ML Predictions vs ATLAS Cuts', fontsize=28)
    _create_peak_histogram(mc_z_predictions[mc_origin_predictions], axes[0, 0], bins=bins, left=True)
    axes[0, 0].set_title('ML Z Mass and ML PID', fontsize=20)
    _create_peak_histogram(mc_z_predictions[mc_origin_atlas], axes[0, 1], bins=bins)
    axes[0, 1].set_title('ML Z Mass and ATLAS PID', fontsize=20)
    _create_peak_histogram(mc_z_atlas[mc_origin_predictions], axes[1, 0], bins=bins, bottom=True, left=True)
    axes[1, 0].set_title('ATLAS Z Mass and ML PID', fontsize=20)
    _create_peak_histogram(mc_z_atlas[mc_origin_atlas], axes[1, 1], bins=bins, bottom=True)
    axes[1, 1].set_title('ATLAS Z Mass and ATLAS PID', fontsize=20)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    if plotting_path:
        plot_path = Path(plotting_path) / "4_peak_plot_mc.png"
        save_plot(plot_path, fig)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle('Data Z Mass Distributions: ML Predictions vs ATLAS Cuts', fontsize=28)
    _create_peak_histogram(data_z_predictions[data_origin_predictions], axes[0, 0], bins=bins, left=True)
    axes[0, 0].set_title('ML Z Mass and ML PID', fontsize=20)
    _create_peak_histogram(data_z_predictions[data_origin_atlas], axes[0, 1], bins=bins)
    axes[0, 1].set_title('ML Z Mass and ATLAS PID', fontsize=20)
    _create_peak_histogram(data_z_atlas[data_origin_predictions], axes[1, 0], bins=bins, bottom=True, left=True)
    axes[1, 0].set_title('ATLAS Z Mass and ML PID', fontsize=20)
    _create_peak_histogram(data_z_atlas[data_origin_atlas], axes[1, 1], bins=bins, bottom=True)
    axes[1, 1].set_title('ATLAS Z Mass and ATLAS PID', fontsize=20)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    if plotting_path:
        plot_path = Path(plotting_path) / "4_peak_plot_data.png"
        save_plot(plot_path, fig)
    plt.close()    

    return 1
