# Baselines: optimizer changes for rare keys

Score on this pack's test: loss on the true Zipf 1 key distribution at 16,384 keys after 3,000 steps (lower is better). Tuned Muon (lr 0.01) gives 0.497; sampling rare keys more often (Zipf 0.4 with importance weights) gives 0.187.

| # | Method | Source (arXiv) | What it changes | How to run it here | Score (16,384 keys) |
|---|---|---|---|---|---|
| 1 | Adam | Kingma and Ba 2014 (arXiv:1412.6980) | Adam on the hidden matrices | `--opt adam --lr 0.01` | 0.544 |
| 2 | NorMuon | Li et al. 2025 (arXiv:2510.05491) | per-row second moment after orthogonalization | `--opt normuon --lr 0.02` | 0.484 |
| 3 | Class-balanced loss weight | Cui et al. 2019 (arXiv:1901.05555) | loss weight freq^-0.3 | `--opt muon --lr 0.01 --lw 0.3` | 0.519 |
| 4 | AdEMAMix slow EMA on Muon | Pagliardini et al. 2024 (arXiv:2409.03137) | adds 2 x slow gradient EMA (0.999) | `--opt muon --lr 0.01 --alpha3 2 --ema3 0.999` | 0.461 |
| 5 | SAGA per-key gradient table | Defazio et al. 2014 (arXiv:1407.0202) | stored gradient per key, c = 0.5 | `--opt sag --lr 0.02 --sagc 0.5` | 0.369 |
| — | Tempered sampling (data-side reference) | Zucchet et al. 2025 (arXiv:2503.21676) | samples keys at Zipf 0.4, importance weights | `--opt muon --lr 0.01 --salpha 0.4` | 0.187 |

All rows run testbed/rf.py with `--K 16384`; grid.jsonl holds the exact commands and expected values.
