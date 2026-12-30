# Fisher-Glass Learning

**Classification Bounds and Subpopulation Audits**
El Mustapha Mansouri, Institute of Science Tokyo. Accepted and presented at NeurIPS 2026 (Main Track).

[Paper](paper/fisher-glass-learning.pdf) · [arXiv](https://arxiv.org/abs/2611.12702) · [Long version with all details](paper/fisher-glass-learning-long.pdf) · [Numbers behind the tables](tables) · [Run the experiments](experiments)

![Right for different reasons](paper/figure-1.png)

A classifier that should tell cows from camels can do so by the background, because most cows stand on pastures and most camels in deserts. This paper shows how to measure what the data say about the object itself, beyond what the background explains. This remaining information decides how much the examples are worth for learning. It can be certified from a finite sample, and it points to groups that are classified accurately and still depend on the background.

## Check a number

```
python tables/check.py
```

This needs only Python. It calculates the numbers of the paper again from the saved results, compares them with the printed values, and writes one text file for every table. [`tables/numbers.csv`](tables/numbers.csv) lists every number that is compared, with its place in the paper and its source.

| To see | Open |
|---|---|
| the values for single seeds | the files in [`tables`](tables), one for each table of the paper |
| the records of the single runs | [`artifacts`](artifacts) |
| the later analyses of these records | [`reanalysis`](reanalysis) |
| the averages of the runs whose single results are lost | [`reports`](reports) |

For the original simulations, the original training, the original audits of known groups and the choice of examples, the results of single seeds are no longer available. For these, the repository contains the averages and the programs to run them again.

## Run an experiment again

[`experiments`](experiments) contains the programs, the exact commands and the preparation of the data. The simulation and the training on fixed features run on an ordinary computer. The training of whole networks needs a GPU.

The data sets and the pretrained networks are not part of this repository. [`DATA_SOURCES.md`](DATA_SOURCES.md) says where they come from and which terms apply.

## Citation

```bibtex
@inproceedings{mansouri2026fisherglass,
  title     = {Fisher-Glass Learning: Classification Bounds and Subpopulation Audits},
  author    = {Mansouri, El Mustapha},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

The programs are available under the [MIT license](LICENSE). It does not cover the text and the figures of the paper, the NeurIPS style file, the two photographs, or the data sets and pretrained networks of others.
