# Real-data applications

Requirements: Python 3.9+, `numpy`, `scipy`, `pandas`, `tqdm`. The data are in `data/`.

To reproduce Figure 4 (MMLU):

```bash
python main.py mmlu --data data/mmlu.jsonl --r 2 --tmax 16384 --report_every 250 --out results/MMLU
```

To reproduce Figure 5 (HotpotQA):

```bash
python main.py hotpotqa --data data/hotpotqa.jsonl --r 3 --report_every 100 --out results/HotpotQA
```

To reproduce MuSiQue Experiment:

```bash
python main.py musique --data data/musique.jsonl --r 2 --report_every 250 --out results/MuSiQue
```

Results (coverage, width and confidence sequences of MEL-OPE, Betting-DR, Betting-IW and MOPE) are written to `results/`. Use `--workers` to set the number of parallel processes.
