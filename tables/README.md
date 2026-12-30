# Numbers behind the tables and figures

`python tables/check.py` writes all files of this folder except this page and the program itself.

| File | In the paper | Comes from |
|---|---|---|
| `numbers.csv` | every number that is compared | all sources below |
| `table-C2-four-groups.csv` | Table C.2, Figure 5a | `artifacts/prospective_v2` |
| `table-C3-exchanged-backgrounds.csv` | Table C.3, Figure 5b | `artifacts/prospective_v2` |
| `text-C2-other-rules.csv` | Appendix C.2, other rules for the selection | `artifacts/prospective_v2` |
| `text-C2-ways-to-calculate-the-share.csv` | Appendix C.2, other ways to calculate the share | `reanalysis/matrix_constructions` |
| `table-C4-different-nuisances.csv` | Table C.4 | `artifacts/w2_audit/diagnostics` |
| `table-C5-group-found-by-the-search.csv` | Table C.5, Figure 5c | `artifacts/hidden_slice_corrected_v2` |
| `table-B1-75-audits.csv` | Table B.1, one row for each audit | `artifacts/w2_audit` |
| `table-C6-training-on-fixed-features.csv` | Tables 1 and C.6 | averages in `reports/original_runs.md` |

The curves of Figures 3 and 4 are calculated by [`data.py`](../paper/source/figures/data.py), which also writes them as text files (`.dat`) beside the figures.

`numbers.csv` also covers the tables of the long version of the paper, whose names begin with "Long version".

## Differences in the last digit

Two rows of the paper come from original runs whose files were not kept, and the saved records differ from them in the last digit.

- Ordinary training on fixed features (Tables 1 and C.6): the report gives a largest loss of 1.968 ± 0.004 (paper: 1.969 ± 0.007) and slightly narrower intervals for the other values.
- Waterbirds in Table C.4: the saved run is a repetition of the original one. It gives 0.265 for the true labels (paper: 0.266) and 0.481 for the random nuisance and without projection (paper: 0.482).
