# Synthetic studies

Requirements: Python 3.9+, `numpy`, `scipy`, `pandas`, `tqdm`.

To reproduce Figure 1:

```bash
python main.py --out results/H1
```

Results (coverage and width of MEL-OPE, Betting-IW, Betting-DR and MOPE) are written to `results/H1/`. Use `--workers` to set the number of parallel processes.
