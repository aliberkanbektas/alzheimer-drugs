"""QSPR modelling of dementia drugs with degree-based topological indices.

For each of the 26 degree-based topological indices and each of the six
physical properties computed by ``alzheimer_smiles.py``, this script fits the
simple linear regression model

    P = a * TI + b

by ordinary least squares, where ``P`` is the physical property and ``TI`` the
topological index. Every model is evaluated by the Pearson correlation
coefficient, the coefficient of determination and its adjusted form, the
standard error of the estimate, the Fisher statistic with its significance
level, and the cross-validated coefficient of determination obtained by
leave-one-out cross-validation. For each property the index giving the highest
cross-validated coefficient is reported as the best descriptor.

The script reproduces every table and figure of the paper.

Running
-------
Open the file in an editor and press Run. All settings live in the
CONFIGURATION block below; no command-line arguments are used.

Requirements
------------
numpy, pandas, scipy, matplotlib

Input
-----
``alzheimer_drugs.csv`` as produced by ``alzheimer_smiles.py``.

Output
------
``qspr_results_full.csv``        one row per index-property pair, all statistics
``table2_indices.csv``           index values per compound (paper Table 2)
``table3_models.csv``            regression equations (paper Table 3)
``table4_statistics.csv``        statistical criteria (paper Table 4)
``table5_top3.csv``              three best indices per property (paper Table 5)
``fig1_correlation.png``         correlation heat map (paper Figure 1)
``fig2_observed_predicted.png``  observed against predicted (paper Figure 2)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to file without requiring a display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import linregress, spearmanr  # noqa: E402

# =============================================================================
# CONFIGURATION - edit this block only
# =============================================================================

INPUT_CSV = "alzheimer_drugs.csv"

#: Column holding the compound name; used for table and figure labels.
NAME_COLUMN = "drug"

#: Criterion used to select the best index per property: "Q2" or "R2".
#: Q2 is preferred because it measures prediction rather than fit.
SELECTION_CRITERION = "Q2"

#: Acceptance thresholds commonly applied in the QSPR literature.
R2_THRESHOLD = 0.6
Q2_THRESHOLD = 0.5

#: Number of leading indices listed per property in Table 5.
TOP_N = 3

FIGURE_DPI = 300
WRITE_PDF = True

# =============================================================================

#: The 26 degree-based topological indices, in the order used in the paper.
INDEX_NAMES = [
    "M1", "M2", "mM2", "RM2", "ReM3", "HZ", "AZ", "F", "ISI", "H", "SC", "SDD",
    "Sombor", "Red. Sombor", "Mod. Sombor", "Red. Mod. Sombor",
    "Elliptic Sombor", "Euler Sombor", "BSO1", "BSO2", "GA",
    "R", "RR", "RRR", "ABC", "N",
]

#: The six physical properties used as dependent variables.
TARGET_NAMES = ["MolWt", "MolMR", "LabuteASA", "MolVolume", "TPSA", "MolLogP"]

#: Labels used in the figures, with subscripts typeset in mathtext.
PRETTY = {
    "M1": "M$_1$", "M2": "M$_2$", "mM2": "$^m$M$_2$", "RM2": "RM$_2$",
    "ReM3": "ReM$_3$", "BSO1": "BSO$_1$", "BSO2": "BSO$_2$",
    "Sombor": "SO", "Red. Sombor": "SO$_{red}$", "Mod. Sombor": "SO$_{mod}$",
    "Red. Mod. Sombor": "SO$_{rm}$", "Elliptic Sombor": "ESO",
    "Euler Sombor": "EuSO",
}

#: Plain-text labels used in the CSV tables and the regression equations.
PLAIN = {
    "Sombor": "SO", "Red. Sombor": "SO_red", "Mod. Sombor": "SO_mod",
    "Red. Mod. Sombor": "SO_rm", "Elliptic Sombor": "ESO",
    "Euler Sombor": "EuSO",
}


def label(name: str, pretty: bool = False) -> str:
    """Return the display label of an index."""
    return PRETTY.get(name, name) if pretty else PLAIN.get(name, name)


# -----------------------------------------------------------------------------
# Regression
# -----------------------------------------------------------------------------


def leave_one_out_predictions(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Predict each observation from a model fitted without that observation.

    Parameters
    ----------
    x, y:
        Predictor and response, of equal length n.

    Returns
    -------
    numpy.ndarray
        The n predictions, the i-th obtained from the model fitted on the
        other n - 1 observations.
    """
    n = len(x)
    predicted = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        fit = linregress(x[keep], y[keep])
        predicted[i] = fit.intercept + fit.slope * x[i]
    return predicted


def fit_model(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit ``y = a * x + b`` and return its goodness-of-fit statistics.

    The returned dictionary holds the regression coefficient and intercept,
    the Pearson and Spearman correlation coefficients, the coefficient of
    determination and its adjusted form, the standard error of the estimate,
    the root mean squared error, the Fisher statistic with its significance
    level, and the cross-validated coefficient of determination.
    """
    n = len(x)
    fit = linregress(x, y)
    fitted = fit.intercept + fit.slope * x

    residual_ss = float(((y - fitted) ** 2).sum())
    total_ss = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - residual_ss / total_ss
    adjusted = 1.0 - (1.0 - r_squared) * (n - 1) / (n - 2)
    standard_error = float(np.sqrt(residual_ss / (n - 2)))

    predicted = leave_one_out_predictions(x, y)
    press = float(((y - predicted) ** 2).sum())
    q_squared = 1.0 - press / total_ss

    return {
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "r": float(fit.rvalue),
        "rho": float(spearmanr(x, y).statistic),
        "R2": r_squared,
        "R2adj": adjusted,
        "Q2": q_squared,
        "s": standard_error,
        "RMSE": float(np.sqrt(residual_ss / n)),
        "F": float(r_squared / (1.0 - r_squared) * (n - 2)),
        "p": float(fit.pvalue),
        "fitted": fitted,
        "predicted": predicted,
    }


def run_all_models(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit every index-property pair and collect the results.

    Returns
    -------
    tuple
        A data frame with one row per pair, and a dictionary mapping
        ``(property, index)`` to the fitted and cross-validated predictions,
        which the figures require.
    """
    rows = []
    curves = {}
    for target in TARGET_NAMES:
        y = data[target].to_numpy(dtype=float)
        for index_name in INDEX_NAMES:
            x = data[index_name].to_numpy(dtype=float)
            result = fit_model(x, y)
            curves[(target, index_name)] = (result.pop("fitted"),
                                            result.pop("predicted"))
            rows.append({"target": target, "index": index_name, **result})
    return pd.DataFrame(rows), curves


def equation(target: str, index_name: str, slope: float, intercept: float) -> str:
    """Format a regression equation for printing."""
    digits = 4 if abs(slope) < 1 else 3
    sign = "+" if intercept >= 0 else "-"
    return (f"{target} = {slope:.{digits}f} * {label(index_name)} "
            f"{sign} {abs(intercept):.3f}")


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------


def figure_correlation(results: pd.DataFrame, path: Path) -> None:
    """Draw the heat map of Pearson coefficients (paper Figure 1)."""
    matrix = results.pivot(index="index", columns="target", values="r")
    matrix = matrix.loc[INDEX_NAMES, TARGET_NAMES]
    values = matrix.to_numpy()

    figure, axes = plt.subplots(figsize=(5.6, 8.6))
    colours = LinearSegmentedColormap.from_list(
        "blues", ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"])
    image = axes.imshow(values, cmap=colours, vmin=0, vmax=1, aspect="auto")

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            axes.text(column, row, f"{value:.3f}", ha="center", va="center",
                      fontsize=7.5, color="white" if value > 0.75 else "black")

    axes.set_xticks(range(len(TARGET_NAMES)))
    axes.set_xticklabels(TARGET_NAMES, rotation=30, ha="right")
    axes.set_yticks(range(len(INDEX_NAMES)))
    axes.set_yticklabels([label(name, pretty=True) for name in INDEX_NAMES])
    axes.tick_params(length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)

    bar = figure.colorbar(image, ax=axes, fraction=0.04, pad=0.03)
    bar.set_label("Pearson r")
    bar.outline.set_visible(False)

    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=FIGURE_DPI)
    if WRITE_PDF:
        figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def figure_observed_predicted(data: pd.DataFrame, best: pd.DataFrame,
                              curves: dict, path: Path) -> None:
    """Draw observed against fitted and cross-validated values (Figure 2)."""
    figure, axes = plt.subplots(3, 2, figsize=(6.3, 8.4))

    for panel, target in zip(axes.flat, TARGET_NAMES):
        index_name = best.loc[target, "index"]
        fitted, predicted = curves[(target, index_name)]
        observed = data[target].to_numpy(dtype=float)

        low = min(observed.min(), fitted.min(), predicted.min())
        high = max(observed.max(), fitted.max(), predicted.max())
        pad = (high - low) * 0.08

        panel.plot([low - pad, high + pad], [low - pad, high + pad],
                   color="#888888", lw=0.9, ls="--", zorder=1)
        panel.scatter(observed, fitted, s=30, color="#2171b5", zorder=3,
                      label="Fitted")
        panel.scatter(observed, predicted, s=30, facecolors="none",
                      edgecolors="#cb181d", lw=1.1, zorder=3,
                      label="LOO predicted")

        panel.set_xlim(low - pad, high + pad)
        panel.set_ylim(low - pad, high + pad)
        panel.set_title(
            f"{target} ~ {label(index_name, pretty=True)}   "
            f"(R$^2$ = {best.loc[target, 'R2']:.3f}, "
            f"Q$^2$ = {best.loc[target, 'Q2']:.3f})", fontsize=9)
        panel.set_xlabel("Observed", fontsize=9)
        panel.set_ylabel("Predicted", fontsize=9)
        panel.tick_params(labelsize=8)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)

    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=FIGURE_DPI)
    if WRITE_PDF:
        figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    """Run the analysis and write every table and figure of the paper."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10,
    })

    data = pd.read_csv(INPUT_CSV)
    data = data.sort_values("HeavyAtomCount").reset_index(drop=True)
    compounds = data[NAME_COLUMN].tolist()

    print(f"{len(compounds)} compounds, {len(INDEX_NAMES)} indices, "
          f"{len(TARGET_NAMES)} properties "
          f"({len(INDEX_NAMES) * len(TARGET_NAMES)} models)\n")

    results, curves = run_all_models(data)
    results.to_csv("qspr_results_full.csv", index=False)

    # Table 2: index values per compound.
    table2 = pd.DataFrame({"Index": [label(name) for name in INDEX_NAMES]})
    for position, compound in enumerate(compounds):
        table2[compound] = data.loc[position, INDEX_NAMES].to_numpy(dtype=float).round(3)
    table2.to_csv("table2_indices.csv", index=False)

    # Best index per property, by the configured criterion.
    criterion = SELECTION_CRITERION
    best = (results.loc[results.groupby("target")[criterion].idxmax()]
            .set_index("target").loc[TARGET_NAMES])

    # Table 3: regression equations.
    table3 = pd.DataFrame({
        "Property": TARGET_NAMES,
        "Index": [label(best.loc[t, "index"]) for t in TARGET_NAMES],
        "Regression equation": [
            equation(t, best.loc[t, "index"], best.loc[t, "slope"],
                     best.loc[t, "intercept"]) for t in TARGET_NAMES],
    })
    table3.to_csv("table3_models.csv", index=False)

    # Table 4: statistical criteria.
    table4 = pd.DataFrame({
        "Property": TARGET_NAMES,
        "Index": [label(best.loc[t, "index"]) for t in TARGET_NAMES],
        "r": best["r"].round(4).to_numpy(),
        "R2": best["R2"].round(4).to_numpy(),
        "R2adj": best["R2adj"].round(4).to_numpy(),
        "Q2": best["Q2"].round(4).to_numpy(),
        "s": best["s"].round(2).to_numpy(),
        "F": best["F"].round(2).to_numpy(),
        "p": [f"{value:.2e}" for value in best["p"]],
    })
    table4.to_csv("table4_statistics.csv", index=False)

    # Table 5: the leading indices per property.
    rows = []
    for target in TARGET_NAMES:
        leading = (results[results.target == target]
                   .sort_values(criterion, ascending=False).head(TOP_N))
        row = {"Property": target}
        for rank, (_, entry) in enumerate(leading.iterrows(), start=1):
            row[f"{rank}. index"] = label(entry["index"])
            row[f"{rank}. R2/Q2"] = f"{entry['R2']:.3f} / {entry['Q2']:.3f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv("table5_top3.csv", index=False)

    figure_correlation(results, Path("fig1_correlation"))
    figure_observed_predicted(data, best, curves, Path("fig2_observed_predicted"))

    # Console summary.
    print("Table 3 - regression equations")
    for _, row in table3.iterrows():
        print(f"  {row['Regression equation']}")

    print("\nTable 4 - statistical criteria")
    print(f"  {'Property':<11}{'Index':<9}{'r':>8}{'R2':>8}{'R2adj':>8}"
          f"{'Q2':>9}{'s':>8}{'F':>10}{'p':>11}")
    for _, row in table4.iterrows():
        print(f"  {row['Property']:<11}{row['Index']:<9}{row['r']:>8.4f}"
              f"{row['R2']:>8.4f}{row['R2adj']:>8.4f}{row['Q2']:>9.4f}"
              f"{row['s']:>8.2f}{row['F']:>10.2f}{row['p']:>11}")

    accepted = [t for t in TARGET_NAMES
                if best.loc[t, "R2"] > R2_THRESHOLD
                and best.loc[t, "Q2"] > Q2_THRESHOLD]
    print(f"\nModels meeting R2 > {R2_THRESHOLD} and Q2 > {Q2_THRESHOLD}: "
          f"{len(accepted)} of {len(TARGET_NAMES)} ({', '.join(accepted)})")

    print("\nTable 5 - leading indices per property")
    for row in rows:
        parts = [f"{row[f'{rank}. index']} ({row[f'{rank}. R2/Q2']})"
                 for rank in range(1, TOP_N + 1)]
        print(f"  {row['Property']:<11}" + "   ".join(parts))

    print("\nWritten: qspr_results_full.csv, table2_indices.csv, "
          "table3_models.csv, table4_statistics.csv, table5_top3.csv, "
          "fig1_correlation.png, fig2_observed_predicted.png")


if __name__ == "__main__":
    main()
