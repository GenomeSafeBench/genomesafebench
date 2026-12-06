# GenomeSafeBench

Code and run records for **GenomeSafeBench: Membership-Inference Auditing of Synthetic Single-Cell Expression Data**, by Ushashi Bhattacharjee and Tirtho Roy (Iowa State University). The paper was accepted at the Third Workshop on Synthetic & Adversarial ForEnsics (SAFE 2027), held with AAAI-27.

- Paper: https://openreview.net/forum?id=a55hvCfbs0
- Project page: https://genomesafebench.github.io

GenomeSafeBench trains four generator families (GAN, VAE, a diffusion model and an autoregressive Transformer) on single-cell RNA-seq panels under four training mechanisms (no protection, global gradient clipping, adaptive clipping and DP-SGD). It then attacks each generator with a model-access loss attack and a release-only nearest-neighbour attack.

## What is in this repository

```
genomesafe/      the benchmark package
  data.py          load a panel; log1p and per-feature min-max scaling fitted on training cells only; splits
  models.py        GAN, VAE, diffusion model (TabDDPM-style), causal autoregressive Transformer
  privacy.py       none / clip / adaptive / DP-SGD (Opacus)
  train.py         shared trainer; records time, peak memory, epsilon and status
  attacks.py       membership-inference attacks: loss, population-calibrated loss, nearest neighbour
  metrics.py       gene-mean and HVG correlation, PCA Wasserstein distance, detection AUC
  run.py           one configuration -> results/runs/<tag>.json
  aggregate.py     run records -> all_runs.csv
sweeps/
  gen_configs.py   writes configs.tsv (one line per run)
  configs.tsv      the 784 configurations of the sweep
  main.sbatch      resumable Slurm array over configs.tsv
results/
  runs/            748 run records, one JSON file per run
  all_runs.csv     the same records as one table
  dataset_census.csv  cells, features and classes per dataset
analysis/          scripts that recompute every number, table and figure in the paper from results/
```

`recommend.py`, `figures.py` and `tables.py` in `genomesafe/` come from an earlier version of the project and are not used for the paper.

## The runs

`results/` holds all 748 runs from the sweep: the 736 completed runs reported in the paper and 12 failed runs, which are kept with their error messages. 36 configurations in `configs.tsv` were not run; `analysis/reanalyse_runs.py` lists them in `analysis/output/missing_runs.csv`. Each record holds the configuration, training time and memory, the privacy accountant's epsilon (DP-SGD runs only), the fidelity and detection metrics, and the AUC and advantage of each attack. Per-cell attack scores were not saved.

## Reproduce the paper's numbers from the runs

This step needs no GPU and no data.

```bash
pip install -r requirements.txt
python analysis/reanalyse_runs.py         # cohorts, paired comparisons, ranges -> analysis/output/
python analysis/build_figures.py          # Figures 2-4 -> figures/, main and dataset tables -> analysis/output/
python analysis/make_supplement_tables.py # supplementary tables, then checks the numbers quoted in the paper
```

The last script prints `PASS` or `FAIL` for each number quoted in the paper and exits with code 1 if any check fails.

## Train and attack the generators

The datasets are public scRNA-seq panels prepared with the genomap preprocessing (Islam and Xing, *Nature Communications* 14:679, 2023). They are not redistributed here. Put each dataset in its own folder, with `expression.csv.gz` (cells x features, first column the cell id), `labels.csv` (cell id, label) and, where available, `split.csv` (cell id, `train` or `test`). Point the code at that folder:

```bash
export GSB_DATA_ROOT=/path/to/singlecell_genomap
python sweeps/gen_configs.py                    # writes sweeps/configs.tsv
python -m genomesafe.run --model VAE --dataset xin --privacy dp \
    --clip 1.0 --noise 1.0 --seed 0 --epochs 100 --batch 64 --out results/runs
sbatch sweeps/main.sbatch                       # the whole sweep on Slurm (set the account first)
python -m genomesafe.aggregate --runs results/runs --out results
```

The runs in the paper used a shared GPU partition with several GPU types, so training times are comparable only within an architecture.

## Citation

```bibtex
@inproceedings{bhattacharjee2027genomesafebench,
  title     = {GenomeSafeBench: Membership-Inference Auditing of Synthetic Single-Cell Expression Data},
  author    = {Bhattacharjee, Ushashi and Roy, Tirtho},
  booktitle = {AAAI 2027 Workshop on Synthetic \& Adversarial ForEnsics (SAFE)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=a55hvCfbs0}
}
```

## Licence

The code is released under the MIT License (see `LICENSE`). The run records in `results/` are released under CC BY 4.0.
