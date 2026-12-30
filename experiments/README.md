# Run the experiments again

All commands start from the main folder of the repository and write to `build/`, so that the saved results stay as they are. New runs can differ slightly from the old ones, depending on the library versions and the hardware.

## Preparation

Python 3.9 or newer, and for the training of whole networks a PyTorch version for your GPU.

```
pip install -r requirements.txt
python scripts/prepare_waterbirds.py --root data/wilds
```

The second command downloads Waterbirds and checks that it is complete. For CivilComments:

```
python -c "from wilds import get_dataset; get_dataset(dataset='civilcomments', root_dir='data/wilds', download=True)"
```

The exchange of the backgrounds also needs the masks of the birds:

```
python experiments/prospective_nuisance_shift/fetch_cub_masks.py --out-dir data/cub_segmentations --metadata data/wilds/waterbirds_v1.0/metadata.csv
```

## Simulated populations (Section 4, Appendix C.1)

```
python scripts/run_synthetic_reproduction.py
```

No data are needed. The curves of Figures 2 and 3 come from `python paper/source/figures/data.py`.

## Exchanged backgrounds (Section 6, Appendix C.2)

Five networks with ordinary training and 15 with the penalty, seeds 22 to 26. The original runs used a single H100.

```
bash experiments/prospective_nuisance_shift/run_all.sh --skip-download \
  --seeds "22 23 24 25 26" --epochs 50 --batch-size 32 --lr 0.0001 \
  --methods "erm fisher_glass" --fg-lambdas "0.003 0.01 0.03" \
  --selection-statistic projected_over_raw --groups "0 1 2 3" --draws 2 \
  --max-per-group 0 --device cuda --out-dir build/exchanged_backgrounds
```

Without these options, the program uses the settings of the first runs (seeds 17 to 21, 20 epochs), which are not those of the paper.

## Search for groups that nobody has named (Section 6, Appendix C.4)

```
ROOT_DIR=data/wilds OUT_DIR=build/search DEVICE=cuda ALLOW_MODEL_DOWNLOAD=1 DOWNLOAD=0 \
  SEEDS="17 18 19 20 21" bash experiments/waterbirds_hidden_slice/run_all.sh
```

The labels of the backgrounds are opened only after all groups have been frozen and measured. The same program also tries to repair the group (Appendix C.6).

## Training on fixed features (Section 7, Appendix C.5)

```
python experiments/waterbirds_fisher_glass_training.py --root-dir data/wilds \
  --cache build/features/waterbirds.npz --device cpu --batch-size 64 --seeds 17 18 19 20 21 \
  --epochs 1200 --lr 0.01 --weight-decay 0.0001 --alpha 0.95 --fg-alpha 0.75 --ridge 0.001 --eps 1e-8 \
  --fg-lambdas 0.01 0.03 0.1 0.3 --gdro-fg-lambdas 0.01 0.03 0.1 0.3 --selection-worst-tolerance 0.02 \
  --jtt-upweight 20 --output build/training_on_fixed_features.json
```

## Training of all layers with different strengths of the penalty (Appendix C.6)

```
for strength in 0.00005 0.0001 0.0003 0.001 0.003 0.01; do
  BENCHMARKS=waterbirds METHODS="group_dro group_dro_fisher_glass" SEEDS="17 18 19 20 21" \
  EPOCHS=10 BATCH_SIZE=128 EVAL_BATCH_SIZE=512 DEVICE=cuda DOWNLOAD=0 ALLOW_MODEL_DOWNLOAD=1 RESUME=0 \
  FG_LAMBDA="$strength" OUTPUT="build/strength/waterbirds_$strength.json" LOG_PATH="build/strength/$strength.log" \
  bash experiments/run_full_end_to_end_suite.sh
done
```

## Strength of the penalty without group labels (Appendix C.6)

```
bash experiments/waterbirds_group_free_lambda/run_all.sh
```

This uses the features that the search above has prepared. The variables at the beginning of the file set the folders.

## Audits of known groups (Appendix C.3) and lower bounds (Appendix B.4)

```
python experiments/multiseed_fisher_glass_diagnostics.py --root-dir data/wilds --seeds 11 12 13 14 15 \
  --civilcomments-seeds 13 14 15 16 17 --waterbirds-seeds 17 18 19 20 21 --synthetic-n-env 300000 \
  --out-dir build/known_groups --summary-output build/known_groups/summary.json
bash experiments/run_w2_ridge_exact_audit.sh
```

## Choice of examples (Appendix C.6)

```
python experiments/waterbirds_counterfactual_antidote.py --root-dir data/wilds --cache build/features/waterbirds.npz \
  --device cpu --batch-size 64 --seeds 17 18 19 20 21 --trainer sklearn --objective erm --max-iter 1000 \
  --alpha 0.95 --ridge 0.001 --eps 1e-8 --gamma 1.0 --budgets 0.01 0.02 0.05 \
  --selectors fg_tail_x_loss_swap high_loss_swap fg_tail_transverse_swap \
  --output build/choice_of_examples.json --summary-csv build/choice_of_examples.csv
```

Here `gamma` is the strength of the shift (0.25, 0.5, 1 and 1.5 in the long version of the paper), `fg_tail_x_loss_swap` the product of the score and the loss, `high_loss_swap` the loss alone, and `fg_tail_transverse_swap` the score alone.
