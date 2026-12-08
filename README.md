<!-- starter-top:start -->
# Rare Keys Need More Views, Not a Different Optimizer

**Paper starter** · Memory, facts and context · no GPU needed · reproduce check: 9 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When a model memorizes keys with Zipf frequencies, how much of the loss on rare keys can an optimizer change recover, and how much needs rare keys sampled more often?

**Result:** At 16,384 keys, sampling rare keys more often lowers loss from 0.497 to 0.187, and the best optimizer-only change (a per-key gradient table, SAGA) recovers 41% of that gap.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/rare-keys-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/rare-keys-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/rare-keys-conf-starter
cd rare-keys-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Run every command from `testbed/`; each run appends one JSON line to `testbed/results.jsonl` and takes 5-10 s on a laptop CPU. The three base runs at 16,384 keys: Muon (expected 0.497), the per-key gradient table SAGA (0.369) and tempered sampling (0.187):

`cd testbed && python3 rf.py --K 16384 --opt muon --lr 0.01 --tag base_muon && python3 rf.py --K 16384 --opt sag --lr 0.02 --sagc 0.5 --tag base_sag && python3 rf.py --K 16384 --opt muon --lr 0.01 --salpha 0.4 --tag base_temper`

Each row also holds accuracy by how often a key was seen (`accb`) and by how long ago (`c5-20_ago...`).

**A SAGA-like table without key identity.** Store gradients per hashed input or per cluster of inputs instead of per key; does it keep most of the 0.128 gain at 16,384 keys? `--sagmask shuf` (gradients stored under the wrong key, 0.605) is the lower bound. The table lives in the `SAG` branch of `rf.py`; index it by `hash(key) % B` for B = 256, 1024, 4096 and compare with `base_sag`.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Rare Keys Need More Views, Not a Different Optimizer".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
At 16,384 keys, sampling rare keys more often lowers loss from 0.497 to 0.187, and the best optimizer-only change (a per-key gradient table, SAGA) recovers 41% of that gap.

| Path | What it is |
|---|---|
| `PAPER.md, PAPER.pdf` | Paper source and the paper (two-column ICML preprint). |
| `direction/` | The question and findings (DIRECTION.md), closest papers (LITERATURE.md), next ideas (IDEAS.md). |
| `baselines/` | Published methods to compare against and how they score here. |
| `testbed/` | Training and evaluation code. |
| `runs/` | Every run of the study, one JSON row each. |
| `analysis/` | Scripts that turn runs into the tables and figures. |
| `figs/` | Figures used in the paper. |
| `grid.jsonl, reproduce.sh` | The check protocol: reruns the grid and compares each result with the study's row. |
| `paper/, paper-conf/` | PDF build script and arXiv source. |

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
