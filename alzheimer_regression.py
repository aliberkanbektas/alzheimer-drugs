"""Reproduce every table and figure of the dementia-drug QSPR study.

The study asks where the high correlations between degree-based topological
indices and physicochemical properties actually come from. For each of the
26 x 6 = 156 index-target pairs the script fits a simple linear regression and
then applies three checks that the raw correlation coefficient alone does not
provide:

1. A baseline model whose only predictor is heavy atom count, which shows how
   much of the fit is explained by molecular size alone (Table 3).
2. Partial correlation with heavy atom count held constant, tested at n - 3
   degrees of freedom and corrected for 156 simultaneous tests with the
   Benjamini-Hochberg procedure (Table 2).
3. Leverage and Cook's distance, which reveal whether a single observation
   determines the regression (Table 2, and the summary counts).

Running
-------
Open the file in an editor and press Run. All settings live in the
CONFIGURATION block below; no command-line arguments are used.

Requirements
------------
numpy, pandas, scipy, scikit-learn, matplotlib, seaborn

Input
-----
``alzheimer_drugs.csv`` as produced by ``alzheimer_smiles.py``.

Output
------
``qspr_results_full.csv``      one row per index-target pair, all statistics
``table2_best_per_target.csv`` best index per target (paper Table 2)
``table3_baseline.csv``        heavy atom count baseline (paper Table 3)
``fig1_scatter.png/.pdf``      best index per target, with regression line
``fig2_heatmap.png/.pdf``      Pearson against partial correlation
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to file without requiring a display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import pearsonr, spearmanr, t as t_distribution  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

# =============================================================================
# CONFIGURATION — edit this block only
# =============================================================================

INPUT_CSV = "alzheimer_drugs.csv"

#: Column holding the compound name; used for labels and influence reporting.
NAME_COLUMN = "drug"

#: Variable whose effect is removed when computing partial correlations.
CONTROL_VARIABLE = "HeavyAtomCount"

#: Compound examined separately because of its high leverage.
HIGH_LEVERAGE_COMPOUND = "ergoloid mesylates"

#: Criterion used to pick the best index per target: "Q2_LOO" or "R2".
#: Q2 is preferred because it measures prediction rather than fit.
SELECTION_CRITERION = "Q2_LOO"

FIGURE_DPI = 300
WRITE_PDF = True

# =============================================================================

INDEX_NAMES = [
    "M1", "M2", "mM2", "F", "ISI", "H", "SC", "HZ", "ReM3", "AZ", "SDD",
    "Sombor", "Red. Sombor", "Mod. Sombor", "Red. Mod. Sombor",
    "BSO1", "BSO2", "Elliptic Sombor", "Euler Sombor",
    "GA", "R", "RR", "ABC", "N", "RRR", "RM2",
]

TARGET_NAMES = ["MolWt", "MolMR", "LabuteASA", "MolVolume", "MolLogP", "TPSA"]

#: Conventional thresholds used when summarising influence diagnostics.
COOKS_DISTANCE_THRESHOLD = 1.0

plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------

def partial_correlation(x: np.ndarray, y: np.ndarray,
                        control: np.ndarray) -> tuple[float, float]:
    """Correlate two variables after removing the linear effect of a third.

    Each variable is regressed on the control variable and the residuals are
    correlated. This answers whether an index carries information about a
    target beyond what the control variable already explains.

    The significance test uses n - 3 degrees of freedom, not the n - 2 of an
    ordinary correlation, because one covariate has been eliminated. With seven
    observations this is the difference between 4 and 5 degrees of freedom and
    changes which coefficients reach nominal significance.

    Parameters
    ----------
    x, y : ndarray
        The two variables to correlate.
    control : ndarray
        Variable whose linear effect is removed from both.

    Returns
    -------
    tuple of (float, float)
        Partial correlation coefficient and its two-sided p-value.
    """
    n = len(x)
    residual_x = x - np.polyval(np.polyfit(control, x, 1), control)
    residual_y = y - np.polyval(np.polyfit(control, y, 1), control)
    coefficient, _ = pearsonr(residual_x, residual_y)

    degrees_of_freedom = n - 3
    if abs(coefficient) >= 1.0:
        return coefficient, 0.0
    t_statistic = coefficient * np.sqrt(degrees_of_freedom / (1.0 - coefficient**2))
    p_value = 2.0 * t_distribution.sf(abs(t_statistic), degrees_of_freedom)
    return coefficient, p_value


def leave_one_out_and_influence(x: np.ndarray, y: np.ndarray,
                                names: np.ndarray) -> dict[str, float | str]:
    """Cross-validate a simple linear regression and measure point influence.

    Two distinct questions are answered. Leave-one-out cross-validation gives
    Q2, the predictive counterpart of R2, which turns negative when the model
    predicts worse than the target mean. Cook's distance measures how far the
    fitted coefficients move when a single observation is deleted; values above
    1 indicate that one point is driving the regression.

    Parameters
    ----------
    x, y : ndarray
        Predictor and target, one value per compound.
    names : ndarray
        Compound names, aligned with ``x`` and ``y``.

    Returns
    -------
    dict
        Q2_LOO, RMSE_LOO, MAE_LOO, Max_CookD, Max_Leverage and the name of the
        most influential compound.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)

    predictions = np.zeros(n)
    for i in range(n):
        held_in = np.arange(n) != i
        model = LinearRegression().fit(x[held_in].reshape(-1, 1), y[held_in])
        predictions[i] = model.predict(x[i].reshape(1, -1))[0]

    residual_sum = np.sum((y - predictions) ** 2)
    total_sum = np.sum((y - np.mean(y)) ** 2)

    # Influence diagnostics are computed on the full-data fit, not the LOO fits.
    full_model = LinearRegression().fit(x.reshape(-1, 1), y)
    residuals = y - full_model.predict(x.reshape(-1, 1))
    n_parameters = 2  # slope and intercept
    mean_squared_error = np.sum(residuals**2) / (n - n_parameters)

    x_mean = np.mean(x)
    sum_of_squares_x = np.sum((x - x_mean) ** 2)
    leverage = (1.0 / n) + ((x - x_mean) ** 2) / sum_of_squares_x
    cooks_distance = (residuals**2 / (n_parameters * mean_squared_error)) * \
                     (leverage / ((1.0 - leverage) ** 2))

    most_influential = int(np.argmax(cooks_distance))
    return {
        "Q2_LOO": 1.0 - residual_sum / total_sum,
        "RMSE_LOO": float(np.sqrt(np.mean((y - predictions) ** 2))),
        "MAE_LOO": float(np.mean(np.abs(y - predictions))),
        "Max_CookD": float(cooks_distance[most_influential]),
        "Max_Leverage": float(leverage[most_influential]),
        "Top_Influential": names[most_influential],
    }


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Convert p-values to false discovery rate q-values.

    Controlling the family-wise error rate with Bonferroni is very conservative
    across 156 tests. The Benjamini-Hochberg step-up procedure instead controls
    the expected proportion of false positives among the rejected hypotheses,
    which is the appropriate criterion for a screening study of this kind.

    Parameters
    ----------
    p_values : ndarray
        Uncorrected p-values, in any order.

    Returns
    -------
    ndarray
        q-values in the same order as the input.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    # Enforce monotonicity so a q-value never falls below a smaller-rank one.
    scaled = np.minimum.accumulate(scaled[::-1])[::-1]
    scaled = np.clip(scaled, 0.0, 1.0)

    q_values = np.empty_like(scaled)
    q_values[order] = scaled
    return q_values


# -----------------------------------------------------------------------------
# Analysis
# -----------------------------------------------------------------------------

def analyse_all_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """Run the full battery of statistics on every index-target pair.

    Parameters
    ----------
    data : DataFrame
        One row per compound, with the index and target columns present.

    Returns
    -------
    DataFrame
        One row per pair, with correlation, cross-validation, partial
        correlation and influence statistics, plus multiple-testing
        corrections applied across all rows.
    """
    names = data[NAME_COLUMN].values
    control = data[CONTROL_VARIABLE].values
    without_outlier = data[data[NAME_COLUMN] != HIGH_LEVERAGE_COMPOUND]

    rows = []
    for index_name in INDEX_NAMES:
        for target_name in TARGET_NAMES:
            pearson_r, pearson_p = pearsonr(data[index_name], data[target_name])
            spearman_rho, _ = spearmanr(data[index_name], data[target_name])
            partial_r, partial_p = partial_correlation(
                data[index_name].values, data[target_name].values, control)
            r_without_outlier, _ = pearsonr(without_outlier[index_name],
                                            without_outlier[target_name])
            diagnostics = leave_one_out_and_influence(
                data[index_name].values, data[target_name].values, names)

            rows.append({
                "Index": index_name,
                "Target": target_name,
                "Pearson_r": pearson_r,
                "R2": pearson_r**2,
                "p_val": pearson_p,
                "Spearman_rho": spearman_rho,
                "Partial_r_HeavyAtom": partial_r,
                "Partial_p_df4": partial_p,
                "Pearson_no_outlier": r_without_outlier,
                "R2_no_outlier": r_without_outlier**2,
                **diagnostics,
            })

    results = pd.DataFrame(rows)
    results["p_Bonferroni"] = np.clip(results["p_val"] * len(results), 0.0, 1.0)
    results["p_BH_FDR"] = benjamini_hochberg(results["p_val"].values)
    results["Partial_p_BH_FDR"] = benjamini_hochberg(results["Partial_p_df4"].values)
    return results


def baseline_comparison(data: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Compare the best topological index with a heavy-atom-count baseline.

    This is the central control of the study. If counting heavy atoms explains
    a target as well as the best of 26 indices does, then those indices carry
    no information about that target beyond molecular size.

    Parameters
    ----------
    data : DataFrame
        Compound-level data.
    results : DataFrame
        Output of :func:`analyse_all_pairs`.

    Returns
    -------
    DataFrame
        One row per target with both R2 values and their difference.
    """
    rows = []
    for target_name in TARGET_NAMES:
        baseline_r, _ = pearsonr(data[CONTROL_VARIABLE], data[target_name])
        best = results[results.Target == target_name].nlargest(1, SELECTION_CRITERION).iloc[0]
        rows.append({
            "Target": target_name,
            "Baseline_R2": baseline_r**2,
            "Best_index": best["Index"],
            "Best_index_R2": best["R2"],
            "Difference": best["R2"] - baseline_r**2,
        })
    return pd.DataFrame(rows)


def best_per_target(results: pd.DataFrame) -> pd.DataFrame:
    """Select the single best index for each target (paper Table 2)."""
    rows = [results[results.Target == t].nlargest(1, SELECTION_CRITERION).iloc[0]
            for t in TARGET_NAMES]
    columns = ["Target", "Index", "R2", "Q2_LOO", "Partial_r_HeavyAtom",
               "Partial_p_df4", "Partial_p_BH_FDR", "Max_CookD", "Top_Influential"]
    return pd.DataFrame(rows)[columns].reset_index(drop=True)


def print_summary(results: pd.DataFrame) -> None:
    """Print the aggregate counts quoted in the abstract and conclusion."""
    n_tests = len(results)
    print("\n" + "=" * 68)
    print("SUMMARY")
    print("=" * 68)
    print(f"  index-target pairs tested          : {n_tests}")
    print(f"  mean R2                            : {results.R2.mean():.3f}")
    print(f"  raw Pearson p < 0.05               : {(results.p_val < 0.05).sum()}/{n_tests}")
    print(f"  surviving Bonferroni               : {(results.p_Bonferroni < 0.05).sum()}/{n_tests}")
    print(f"  surviving BH-FDR                   : {(results.p_BH_FDR < 0.05).sum()}/{n_tests}")
    print(f"  partial correlation, raw p < 0.05  : {(results.Partial_p_df4 < 0.05).sum()}/{n_tests}")
    print(f"  partial correlation, BH-FDR        : {(results.Partial_p_BH_FDR < 0.05).sum()}/{n_tests}")
    print(f"  mean |partial r|                   : {results.Partial_r_HeavyAtom.abs().mean():.3f}")
    print(f"  Cook's D > {COOKS_DISTANCE_THRESHOLD:.0f}                     : "
          f"{(results.Max_CookD > COOKS_DISTANCE_THRESHOLD).sum()}/{n_tests}")
    print("  most influential compound, by count:")
    for name, count in results.Top_Influential.value_counts().items():
        print(f"      {name:22s} {count}")
    dropped = ((results.R2 - results.R2_no_outlier).abs() > 0.1).sum()
    print(f"  R2 shifting by >0.1 without {HIGH_LEVERAGE_COMPOUND}: {dropped}/{n_tests}")


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

#: Hand-tuned label offsets, in points, for compounds whose labels would
#: otherwise overlap in a given panel.
LABEL_OFFSETS = {
    ("MolWt", "memantine"): (4, -11), ("MolWt", "tacrine"): (4, 5),
    ("MolMR", "memantine"): (4, -11), ("MolMR", "tacrine"): (4, 5),
    ("LabuteASA", "memantine"): (4, -11), ("LabuteASA", "tacrine"): (4, 5),
    ("MolVolume", "memantine"): (4, -11), ("MolVolume", "tacrine"): (4, 5),
    ("MolVolume", "rivastigmine"): (4, -11), ("MolVolume", "galantamine"): (4, 6),
    ("MolLogP", "tacrine"): (4, -11), ("MolLogP", "rivastigmine"): (4, 5),
    ("TPSA", "rivastigmine"): (-4, 6), ("TPSA", "memantine"): (4, -11),
    ("TPSA", "tacrine"): (4, 6), ("TPSA", "galantamine"): (4, 5),
    ("TPSA", "donepezil"): (4, -11),
}


def plot_scatter_panels(data: pd.DataFrame, results: pd.DataFrame,
                        output_stem: Path) -> None:
    """Draw one scatter panel per target against its best index.

    The point of the figure is the arrangement rather than the fit: in every
    panel except MolLogP the six smaller compounds form a cluster and the
    seventh sits alone at the far end, which is what makes the regression line
    depend on a single observation.

    Parameters
    ----------
    data : DataFrame
        Compound-level data.
    results : DataFrame
        Output of :func:`analyse_all_pairs`.
    output_stem : Path
        Path without extension; ``.png`` and optionally ``.pdf`` are written.
    """
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    axes = axes.flatten()

    for position, target_name in enumerate(TARGET_NAMES):
        best = results[results.Target == target_name].nlargest(1, SELECTION_CRITERION).iloc[0]
        index_name = best["Index"]
        x = data[index_name].values.reshape(-1, 1)
        y = data[target_name].values

        model = LinearRegression().fit(x, y)
        line_x = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)

        axis = axes[position]
        axis.scatter(x, y, color="#1f4e79", s=50, zorder=3)
        axis.plot(line_x, model.predict(line_x), color="#c00000", linewidth=1.5, zorder=2)

        span = x.max() - x.min()
        for _, row in data.iterrows():
            offset = LABEL_OFFSETS.get((target_name, row[NAME_COLUMN]), (4, 3))
            # Right-align labels near the right edge so they stay inside the axes.
            alignment = "left"
            if span > 0 and (row[index_name] - x.min()) / span > 0.82:
                alignment, offset = "right", (-4, offset[1])
            axis.annotate(row[NAME_COLUMN], (row[index_name], row[target_name]),
                          textcoords="offset points", xytext=offset,
                          fontsize=7, ha=alignment)

        axis.set_title(f"{target_name} vs. {index_name}\n"
                       f"R² = {best['R2']:.3f} | Q²_LOO = {best['Q2_LOO']:.3f}")
        axis.set_xlabel(index_name)
        axis.set_ylabel(target_name)
        axis.margins(x=0.13, y=0.10)
        axis.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{output_stem}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    if WRITE_PDF:
        plt.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_correlation_heatmaps(results: pd.DataFrame, output_stem: Path) -> None:
    """Draw raw Pearson and partial correlations side by side.

    The contrast is the main result of the study: the left panel is almost
    uniformly dark for the size-related targets, and the right panel, with
    heavy atom count held constant, is not.

    Parameters
    ----------
    results : DataFrame
        Output of :func:`analyse_all_pairs`.
    output_stem : Path
        Path without extension; ``.png`` and optionally ``.pdf`` are written.
    """
    pearson = results.pivot(index="Index", columns="Target",
                            values="Pearson_r").loc[INDEX_NAMES, TARGET_NAMES]
    partial = results.pivot(index="Index", columns="Target",
                            values="Partial_r_HeavyAtom").loc[INDEX_NAMES, TARGET_NAMES]

    figure, axes = plt.subplots(1, 2, figsize=(13, 8.5), sharey=True)
    shared = dict(annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                  linewidths=0.4, annot_kws={"size": 7.5})

    sns.heatmap(pearson, cbar=False, ax=axes[0], **shared)
    axes[0].set_title("Pearson Correlation (r)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Topological Index")

    sns.heatmap(partial, cbar_kws={"label": "Correlation"}, ax=axes[1], **shared)
    axes[1].set_title(f"Partial Correlation (ctrl: {CONTROL_VARIABLE}, df = n - 3)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig(f"{output_stem}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    if WRITE_PDF:
        plt.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(figure)


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    """Run the analysis and write every table and figure used in the paper."""
    folder = Path(__file__).parent
    input_path = folder / INPUT_CSV
    if not input_path.is_file():
        print(f"ERROR: {INPUT_CSV} not found in {folder}.")
        print("Run alzheimer_smiles.py first, or place the CSV next to this script.")
        return

    data = pd.read_csv(input_path)
    missing = [c for c in INDEX_NAMES + TARGET_NAMES + [NAME_COLUMN, CONTROL_VARIABLE]
               if c not in data.columns]
    if missing:
        print(f"ERROR: columns missing from {INPUT_CSV}: {missing}")
        return

    print(f"Loaded {len(data)} compounds from {input_path.name}")
    print(f"Testing {len(INDEX_NAMES)} indices x {len(TARGET_NAMES)} targets "
          f"= {len(INDEX_NAMES) * len(TARGET_NAMES)} pairs\n")

    results = analyse_all_pairs(data)
    results.to_csv(folder / "qspr_results_full.csv", index=False)

    table2 = best_per_target(results)
    table2.to_csv(folder / "table2_best_per_target.csv", index=False)
    print("TABLE 2 — best index per target "
          f"(selected by {SELECTION_CRITERION})\n")
    print(table2.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    table3 = baseline_comparison(data, results)
    table3.to_csv(folder / "table3_baseline.csv", index=False)
    print(f"\n\nTABLE 3 — {CONTROL_VARIABLE} baseline against the best index\n")
    print(table3.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print_summary(results)

    plot_scatter_panels(data, results, folder / "fig1_scatter")
    plot_correlation_heatmaps(results, folder / "fig2_heatmap")

    print("\nWritten:")
    for name in ["qspr_results_full.csv", "table2_best_per_target.csv",
                 "table3_baseline.csv", "fig1_scatter.png", "fig2_heatmap.png"]:
        print(f"  {folder / name}")


if __name__ == "__main__":
    main()
