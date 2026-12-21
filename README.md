# QSPR Modelling of Dementia Drugs with Degree-Based Topological Indices

Code and data for the study *QSPR Modelling of Dementia Drugs with Degree-Based
Topological Indices*.

Twenty-six degree-based topological indices are computed on the
hydrogen-suppressed molecular graph of seven FDA/EMA-approved dementia drugs and
regressed against six physical properties — 156 index–property pairs in total.
For each property the index giving the highest leave-one-out cross-validated
coefficient of determination is reported as the best descriptor.

| Property | Best index | R² | Q² (LOO) |
| --- | --- | --- | --- |
| MolWt | BSO₁ | 0.9973 | 0.9901 |
| MolMR | H | 0.9919 | 0.9858 |
| LabuteASA | BSO₁ | 0.9976 | 0.9903 |
| MolVolume | BSO₁ | 0.9965 | 0.9934 |
| TPSA | ReM₃ | 0.9171 | 0.4590 |
| MolLogP | SO_rm | 0.3029 | −0.5271 |

Four of the six models satisfy the usual acceptance criteria (R² > 0.6 and
Q² > 0.5) by a wide margin. Topological polar surface area is fitted well but
predicted less well, and the octanol–water partition coefficient is not modelled
by any of the indices examined — a property governed by atom type and functional
group polarity rather than by the connectivity of the molecular graph.

## Files

| File | Purpose |
| --- | --- |
| `alzheimer_smiles.py` | Fetches structures from PubChem, computes the 26 indices and the RDKit descriptors, writes `alzheimer_drugs.csv` |
| `alzheimer_regression.py` | Fits all 156 models and writes every table and figure of the paper |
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
| `qspr_results_full.csv` | One row per index–property pair: slope, intercept, Pearson r, Spearman ρ, R², R²adj, Q²(LOO), s, RMSE, F, p |
| `table2_indices.csv` | Index values per compound (paper Table 2) |
| `table3_models.csv` | Regression equations (paper Table 3) |
| `table4_statistics.csv` | Statistical criteria for the six models (paper Table 4) |
| `table5_top3.csv` | The three leading indices per property (paper Table 5) |
| `fig1_correlation.png` | Pearson coefficients, all indices against all properties (paper Figure 1) |
| `fig2_observed_predicted.png` | Observed against fitted and cross-validated values (paper Figure 2) |

The summary table and the model counts are also printed to the console.

## Notes on the implementation

**Index naming.** `R` is the sum of √(d(u)·d(v)) and `RR` its reciprocal form.
Part of the literature assigns these two names the other way round, so the
formulas in `edge_based_indices` — not the labels — are binding. `N` is the
Nirmala index, Σ√(d(u) + d(v)), not the Narumi–Katayama index.

**Undefined terms.** The augmented Zagreb index is undefined on an edge with
d(u) + d(v) = 2, and the reduced modified Sombor index when both endpoints have
degree one. Both contribute zero; neither case occurs in this dataset.

**Index selection.** The best index per property is chosen by cross-validated Q²
rather than R², since Q² measures prediction rather than fit. For five of the
six properties the two criteria agree; for molar refractivity they differ
marginally (RR, R² = 0.9922 against H, R² = 0.9919). Set `SELECTION_CRITERION`
to `"R2"` to switch.

**Salts.** Several drugs are supplied as salts. Only the largest organic
fragment is retained before any index is computed.

**Formula verification.** `alzheimer_smiles.py` runs a self-test at startup,
checking the index formulas against three graphs whose values can be derived by
hand (P₃, C₃ and K₂).

## Limitations

All six properties used as dependent variables are computed from structure
rather than measured: molar refractivity and logP come from the Wildman–Crippen
atomic contribution model, TPSA from the Ertl fragment model, LabuteASA from
Labute's approximation, and molecular volume from a single optimised conformer.
Experimental boiling and flash points were considered, but these compounds
decompose before boiling and the available database records are predictions
rather than measurements.

Seven compounds are the complete set of approved small-molecule agents in this
therapeutic class, but a sample of this size restricts the generality of the
conclusions, and the models should be applied within the range of molecular size
covered by the dataset.

## Citation

Bektaş, A. B., Kara Şen, Y., & Sağlam Özkan, Y. (2026). *QSPR modelling of
dementia drugs with degree-based topological indices.* 14th International
Marmara Scientific Research and Innovation Congress, Istanbul, 25–26 December
2026.
