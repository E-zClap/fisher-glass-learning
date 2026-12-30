# Averages of the original runs

The results of the single seeds of these runs are no longer available. The rows below are copied from the reports that were written at the time of the runs. Values after `+/-` are nominal 95 % intervals over five seeds, except in the section on the training of all layers, where they are standard deviations.

## Simulations with five seeds

300,000 groups with one source of information (Section 4 and Appendix C.1 of the paper).

| Metric | Mean +/- CI |
|---|---:|
| Accuracy | 0.94538 +/- 0.00005 |
| Worst 5% accuracy | 0.88672 +/- 0.00000 |
| Loss-CVaR | 0.26188 +/- 0.00010 |
| Raw Fisher minimum | 1.00000 +/- 0.00000 |
| Projected Fisher 1% quantile | 1.23e-5 +/- 2.63e-7 |
| Fisher-Glass certificate | 1.22e-8 +/- 5.28e-9 |
| Tail exponent beta | 0.498 +/- 0.003 |
| Reserve certificate | 0.01260 +/- 0.000001 |

## Simulations with several sources

Exponent of the inverse information for K independent sources (Table C.1).

| K | Beta estimate |
|---:|---:|
| 1 | 0.499 +/- 0.003 |
| 2 | 1.000 +/- 0.009 |
| 3 | 1.508 +/- 0.015 |

## Simulations with other densities near zero

Single runs (Table C.1).

| Gamma | Theoretical beta | Estimated beta | Fisher-Glass certificate |
|---:|---:|---:|---:|
| 1 | 0.5 | 0.509 | 1.21e-8 |
| 2 | 1.0 | 0.985 | 2.60e-4 |
| 4 | 2.0 | 2.001 | 0.0138 |

## Known groups in CivilComments

Appendix C.3.

| Metric | Mean +/- CI |
|---|---:|
| Overall accuracy | 0.8610 +/- 0.0022 |
| Worst-group accuracy | 0.4375 +/- 0.0064 |
| Group loss-CVaR | 0.9981 +/- 0.0117 |
| Fisher-Glass certificate | 0.4995 +/- 0.0011 |
| Inverse-loss p95 | 1.8075 +/- 0.0025 |
| Reserve certificate | 0.5514 +/- 0.0013 |
| Weakest-identifiability slice | `muslim/y=0` |
| Worst-accuracy slice | `black/y=0` |

## Known groups in Waterbirds

Appendix C.3. The classifier is the same for all seeds.

| Metric | Value |
|---|---:|
| Overall accuracy | 0.7711 |
| Worst-group accuracy | 0.5654 |
| Group loss-CVaR | 1.7407 |
| Fisher-Glass certificate | 0.1650 |
| Inverse-loss p95 | 5.9014 |
| Reserve certificate | 0.1823 |
| Weakest-identifiability slice | `y=0/background=0` |
| Worst-accuracy slice | `y=1/background=0` |

## Training on fixed features

Tables 1 and C.6. `Inv p95` is the 95th percentile of the inverse information.

| Method | Avg acc | Worst-group acc | Loss-CVaR | FG cert | Inv p95 |
|---|---:|---:|---:|---:|---:|
| ERM | 0.772 +/- 0.000 | 0.557 +/- 0.002 | 1.968 +/- 0.004 | 0.198 +/- 0.000 | 4.865 +/- 0.012 |
| Fisher-Glass | 0.804 +/- 0.002 | 0.563 +/- 0.003 | 1.866 +/- 0.025 | 0.399 +/- 0.006 | 2.458 +/- 0.035 |
| Group DRO | 0.809 +/- 0.003 | 0.673 +/- 0.003 | 1.143 +/- 0.021 | 0.233 +/- 0.003 | 4.104 +/- 0.057 |
| Group DRO + FG | 0.806 +/- 0.009 | **0.694 +/- 0.013** | **0.855 +/- 0.082** | **0.614 +/- 0.059** | **1.629 +/- 0.167** |
| JTT | 0.774 +/- 0.001 | 0.541 +/- 0.002 | 2.167 +/- 0.004 | 0.234 +/- 0.001 | 4.127 +/- 0.013 |
| Loss-CVaR | 0.782 +/- 0.001 | 0.521 +/- 0.003 | 2.427 +/- 0.041 | 0.233 +/- 0.002 | 4.172 +/- 0.027 |

## Training of all layers

Group DRO with different strengths of the penalty (Appendix C.6). The first table gives Group DRO without the penalty, from the runs for the strength 0.0001.

| Method | Avg acc | Worst-group acc | Loss-CVaR | FG cert | Inv p95 |
|---|---:|---:|---:|---:|---:|
| Group DRO | 0.854 | 0.532 | 0.925 | 0.259 | 3.683 |

| Lambda | Avg acc | Worst-group acc | Loss-CVaR | FG cert | Inv p95 |
|---:|---:|---:|---:|---:|---:|
| 0.00005 | **0.797 +/- 0.062** | 0.566 +/- 0.058 | 0.733 +/- 0.061 | 0.393 +/- 0.059 | 2.491 +/- 0.340 |
| 0.0001 | 0.795 +/- 0.102 | 0.577 +/- 0.083 | 0.733 +/- 0.110 | 0.502 +/- 0.166 | 2.100 +/- 0.582 |
| 0.0003 | 0.699 +/- 0.097 | **0.588 +/- 0.087** | **0.653 +/- 0.064** | 0.614 +/- 0.189 | 1.712 +/- 0.462 |
| 0.001 | 0.627 +/- 0.079 | 0.499 +/- 0.018 | 0.710 +/- 0.012 | 0.786 +/- 0.124 | 1.285 +/- 0.199 |
| 0.003 | 0.577 +/- 0.045 | 0.486 +/- 0.066 | 0.717 +/- 0.036 | **0.817 +/- 0.068** | **1.216 +/- 0.101** |
| 0.01 | 0.479 +/- 0.165 | 0.227 +/- 0.167 | 1.031 +/- 0.416 | 0.809 +/- 0.076 | 1.234 +/- 0.115 |

## Choice of examples, before any example is added

The classifier to which the examples are added. It is the same for all seeds.

| Metric | Value |
|---|---:|
| Average test accuracy | 0.782 |
| Worst-group test accuracy | 0.525 |
| Fisher-Glass certificate | 0.209 |
| inverse-Fisher p95 | 4.683 |
| Weakest Fisher-Glass slice | landbird/land |

## Choice of examples, full shift

Gain in the accuracy of the worst group when 1 %, 2 % or 5 % of new examples are chosen by the product of score and loss (Hybrid) or by the loss alone (High-loss).

| Budget | Hybrid worst-group gain | High-loss worst-group gain |
|---:|---:|---:|
| 1% | +0.0452 | +0.0327 |
| 2% | +0.0685 | +0.0576 |
| 5% | +0.0794 | +0.0701 |

## Choice of examples, strength of the shift 0.25

Gains in the certificate and in the accuracy of the worst group.

| Budget | Hybrid certificate gain | High-loss certificate gain | Hybrid worst-group gain | High-loss worst-group gain |
|---:|---:|---:|---:|---:|
| 1% | +0.0308 | +0.0411 | +0.0405 | +0.0576 |
| 2% | +0.0366 | +0.0477 | +0.0717 | +0.0763 |
| 5% | +0.0521 | +0.0590 | +0.0888 | +0.1012 |

## Choice of examples, strength of the shift 0.5

Gains in the certificate and in the accuracy of the worst group.

| Budget | Hybrid certificate gain | High-loss certificate gain | Hybrid worst-group gain | High-loss worst-group gain |
|---:|---:|---:|---:|---:|
| 1% | +0.0205 | +0.0328 | +0.0639 | +0.0436 |
| 2% | +0.0300 | +0.0446 | +0.0561 | +0.0483 |
| 5% | +0.0417 | +0.0437 | +0.0654 | +0.0857 |

## Choice of examples, strength of the shift 1

Gains in the certificate and in the accuracy of the worst group.

| Budget | Hybrid certificate gain | High-loss certificate gain | Hybrid worst-group gain | High-loss worst-group gain |
|---:|---:|---:|---:|---:|
| 1% | +0.0317 | +0.0603 | +0.0452 | +0.0327 |
| 2% | +0.0452 | +0.0581 | +0.0685 | +0.0576 |
| 5% | +0.0606 | +0.0630 | +0.0794 | +0.0701 |

## Choice of examples, strength of the shift 1.5

Gains in the certificate and in the accuracy of the worst group.

| Budget | Hybrid certificate gain | High-loss certificate gain | Hybrid worst-group gain | High-loss worst-group gain |
|---:|---:|---:|---:|---:|
| 1% | +0.0662 | +0.1018 | +0.0748 | +0.0763 |
| 2% | +0.0826 | +0.1006 | +0.0872 | +0.0981 |
| 5% | +0.1159 | +0.1137 | +0.0997 | +0.1231 |

## Choice of examples, other rules at full shift

`fg_tail_rank_x_loss_rank_swap` is the product of the ranks, `fg_tail_x_uncertainty_swap` the product with p(1-p). The last two columns are averages over the selected candidates.

| Budget | Selector | certificate gain | worst-group gain | selected tail gain | selected loss |
|---:|---|---:|---:|---:|---:|
| 1% | `fg_tail_x_loss_swap` | +0.0317 | +0.0452 | 1.046 | 8.159 |
| 1% | `high_loss_swap` | +0.0603 | +0.0327 | 0.471 | 11.913 |
| 1% | `fg_tail_transverse_swap` | +0.0045 | +0.0062 | 2.946 | 0.176 |
| 1% | `random_swap` | +0.0040 | +0.0059 | 0.529 | 0.737 |
| 2% | `fg_tail_x_loss_swap` | +0.0452 | +0.0685 | 0.777 | 6.842 |
| 2% | `high_loss_swap` | +0.0581 | +0.0576 | 0.450 | 9.038 |
| 2% | `fg_tail_transverse_swap` | +0.0098 | +0.0280 | 2.402 | 0.303 |
| 2% | `random_swap` | +0.0147 | +0.0084 | 0.513 | 0.972 |
| 5% | `fg_tail_x_loss_swap` | +0.0606 | +0.0794 | 0.557 | 4.245 |
| 5% | `high_loss_swap` | +0.0630 | +0.0701 | 0.403 | 4.794 |
| 5% | `fg_tail_transverse_swap` | +0.0340 | +0.0358 | 1.691 | 1.038 |
| 5% | `random_swap` | +0.0309 | +0.0184 | 0.576 | 1.023 |

| Budget | Selector | certificate gain | worst-group gain | selected tail gain | selected loss |
|---:|---|---:|---:|---:|---:|
| 1% | `fg_tail_rank_x_loss_rank_swap` | +0.0287 | +0.0545 | 1.329 | 5.953 |
| 1% | `fg_tail_x_uncertainty_swap` | +0.0012 | +0.0156 | 1.073 | 0.778 |
| 2% | `fg_tail_rank_x_loss_rank_swap` | +0.0326 | +0.0654 | 1.200 | 3.946 |
| 2% | `fg_tail_x_uncertainty_swap` | +0.0073 | +0.0171 | 0.808 | 0.748 |
| 5% | `fg_tail_rank_x_loss_rank_swap` | +0.0516 | +0.0607 | 0.965 | 2.270 |
| 5% | `fg_tail_x_uncertainty_swap` | +0.0230 | +0.0312 | 0.643 | 0.793 |
