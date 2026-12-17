# Topological Indices and Physicochemical Properties of Dementia Drugs

Code and data for the study *Topological Indices and Physicochemical Properties
of Dementia Drugs: A Preliminary Study on Correlation Inflation in Small
Datasets*.

The study computes 26 degree-based topological indices for seven FDA/EMA-approved
dementia drugs and tests them against six physicochemical descriptors — 156
index–target pairs in total. Raw correlations look strong (130 of 156 significant
at p < 0.05, mean R² = 0.787), but three controls show where that strength comes
from:

| Control | Result |
| --- | --- |
| Heavy atom count as the only predictor | R² = 0.999 for molecular weight and Labute surface area, **exceeding the best index** |
| Partial correlation, heavy atom count held constant | **0 of 156** survive Benjamini–Hochberg correction |
| Cook's distance | exceeds D > 1 in **126 of 156** regressions; one compound is most influential in 137 |

The conclusion is that in this dataset the indices encode molecular size and
little else, and that high correlations in small samples arise from a size
effect combined with a single high-leverage observation.

## Files

| File | Purpose |
| --- | --- |
| `alzheimer_smiles.py` | Fetches structures from PubChem, computes the 26 indices and the RDKit descriptors, writes `alzheimer_drugs.csv` |
| `alzheimer_regression.py` | Runs the full analysis; writes every table and figure used in the paper |
| `alzheimer_drugs.csv` | Computed dataset (7 compounds × 41 features) |
| `requirements.txt` | Package versions |

## Running

Both scripts are configured through a `CONFIGURATION` block at the top of the
file and take no command-line arguments — open and run.

```bash
pip install -r requirements.txt
python alzheimer_smiles.py       # optional: regenerates alzheimer_drugs.csv
python alzheimer_regression.py   # reproduces all tables and figures
```

`alzheimer_smiles.py` needs network access to PubChem and takes about a minute,
most of it spent on 3D conformer generation for molecular volume. The committed
`alzheimer_drugs.csv` lets you skip it.

## Outputs

| File | Contents |
| --- | --- |
| `qspr_results_full.csv` | One row per index–target pair: Pearson, Spearman, R², Q²(LOO), partial correlation, Bonferroni and FDR corrections, leverage, Cook's distance |
| `table2_best_per_target.csv` | Best index per target (paper Table 2) |
| `table3_baseline.csv` | Heavy atom count baseline (paper Table 3) |
| `fig1_scatter.png` | Each target against its best index (paper Figure 1) |
| `fig2_heatmap.png` | Pearson against partial correlation (paper Figure 2) |

The summary counts quoted in the abstract are printed to the console.

## Notes on the implementation

**Index naming.** `R` is the sum of √(d(u)·d(v)) and `RR` its reciprocal form.
Part of the literature assigns these two names the other way round, so the
formulas in `edge_based_indices` — not the labels — are binding. `N` is the
Nirmala index, Σ√(d(u) + d(v)), not the Narumi–Katayama index.

**Undefined terms.** The augmented Zagreb index is undefined on an edge with
d(u) + d(v) = 2, and the reduced modified Sombor index when both endpoints have
degree one. Both contribute zero; neither case occurs in this dataset.

**Index selection.** The best index per target is chosen by cross-validated Q²
rather than R², since Q² measures prediction rather than fit. For five of the
six targets the two criteria agree; for molar refractivity they differ
marginally (RR, R² = 0.9922 against H, R² = 0.9919). Set `SELECTION_CRITERION`
to `"R2"` to switch.

**Salts.** Several drugs are supplied as salts. Only the largest organic
fragment is retained before any index is computed.

**Formula verification.** `alzheimer_smiles.py` runs a self-test at startup,
checking the index formulas against three graphs whose values can be derived by
hand (P₃, C₃ and K₂).

## Limitations

All six target variables are computed from structure rather than measured:
molar refractivity and logP come from the Wildman–Crippen atomic contribution
model, TPSA from the Ertl fragment model, LabuteASA from Labute's
approximation, and molecular volume from a single optimised conformer.
Experimental boiling and flash points were considered, but these compounds
decompose before boiling and the database records are predictions, not
measurements.

Seven compounds suffice to demonstrate the mechanism but not to establish a
general claim about degree-based indices.

## Citation

Bektaş, A. B. (2026). *Topological indices and physicochemical properties of
dementia drugs: A preliminary study on correlation inflation in small datasets.*
14th International Marmara Scientific Research and Innovation Congress,
Istanbul, 25–26 December 2026.
