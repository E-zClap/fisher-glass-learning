# Later analyses of the saved results

These analyses use the records in `artifacts`. No network is trained again.

| Folder | Question (Appendix C.2 of the paper) | Command |
|---|---|---|
| `matched_selectors` | Would other rules have selected another group? | `python scripts/reproduce_retained_tables.py` |
| `matrix_constructions` | Does the choice depend on how the information is calculated? | the same command |
| `four_way_swap` | Does one number for a whole network predict its largest fall in accuracy? | `python reanalysis/four_way_swap/reanalyse.py` |
| `flip_prediction` | Can one predict which birds will be misclassified? | `python reanalysis/flip_prediction/aggregate.py` (`refit.py` fits the predictions again) |
| `supporting_contrasts` | Differences to the weakest known group; certificates with and without the ridge | `python reanalysis/supporting_contrasts/recompute.py` |
| `statistical_reporting` | Classes and overlaps of the groups that the search found | `python scripts/reproduce_retained_tables.py` |
| `classification_mechanism` | Checks of the formulas in Appendix A.4 | `python reanalysis/classification_mechanism/verify.py` |

The commands need NumPy and SciPy (`pip install -r requirements-replay.txt`). In the files, `erm` is ordinary training, `fisher_glass` training with the penalty, and `prospective_v2` the main runs with the seeds 22 to 26. `prospective_v1` are the first runs with the seeds 17 to 21, on which the rule for the selection was developed.
