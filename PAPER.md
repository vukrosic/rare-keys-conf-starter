# Rare Keys Need More Views, Not a Different Optimizer

## Abstract

When a small network memorizes 16,384 keys with Zipf frequencies, sampling rare keys more often (with importance weights, so the objective is unchanged) lowers loss from 0.497 to 0.187, while the best optimizer-only change, a per-key gradient table (SAGA), reaches 0.369 and recovers 41% of that gap. We trained a 2-layer MLP for 3,000 steps on fixed random key vectors with random classes and compared Muon at 4 learning rates against Adam, NorMuon, exact orthogonalization, a slow momentum term (AdEMAMix), loss reweighting, SAGA, and tempered sampling at 3 key counts. Muon variants move loss by under 0.013 and AdEMAMix by 0.036. Rare keys are both learned weakly per view (22% correct for keys seen 1-4 times, even within 300 steps of the last view) and forgotten (keys seen 5-20 times fall from 82% to 20% after 1,000 steps). The closest work, Zucchet et al. (2025), showed how fact frequency shapes when language models learn facts; we add a side-by-side count of optimizer fixes against the sampling fix. Limits: small scale, synthetic keys, 3,000 steps.

![](figs/fig1_main.png)

**Figure 1.** Sampling rare keys more often lowers loss more than any optimizer change at every key count. (a) Loss on the true (Zipf 1) key distribution against the number of keys. (b) Accuracy at 16,384 keys, grouped by how many times a key is expected to be seen in 3,000 steps of batch 128 under Zipf 1. Settings: MLP 128 to 512 to 64, RMSNorm, linear head to 256 classes, 3,000 steps, batch 128.

## 1 Introduction

Language models see most facts rarely: fact frequencies in text follow a long tail, and a fact seen a few times in training is often not recalled (Kandpal et al. 2023; Zucchet et al. 2025). Two kinds of fix exist. The optimizer can be changed so that each rare view counts for more or is forgotten less: a slow momentum term (Pagliardini et al. 2024), per-row normalization (NorMuon), a stored gradient per example (Defazio et al. 2014). Or the data can be changed so that rare items are seen more often. The second changes the data mix, which is not always possible; the first is free to try, but how much it can recover has not been measured against the second on the same task.

We ask: on a memorization task with Zipf key frequencies, how much of the loss on rare keys can an optimizer change recover, compared with sampling rare keys more often? We find:

1. **Sampling closes far more of the gap than any optimizer change.** At 16,384 keys, tempered sampling (Zipf 0.4 with importance weights) gives 0.187 against 0.497 for tuned Muon. SAGA gives 0.369, AdEMAMix 0.461, NorMuon 0.484, exact orthogonalization 0.495, Adam 0.544 (Section 3.1).
2. **The optimizer share grows with the key count.** SAGA recovers 39% of the sampling gap at 8,192 keys, 41% at 16,384 and 59% at 32,768, where sampling itself gains less (0.957 to 0.748) (Section 3.2).
3. **Rare keys are learned weakly and then forgotten.** Under Muon, keys seen 1-4 times are right 22% of the time even within 300 steps of their last view; keys seen 5-20 times are right 82% within 300 steps and 20% after 1,000 steps (Section 3.3).

Who it is for: anyone deciding whether to tune the optimizer or reweight the data when a model misses long-tail facts.

## 2 Setup

**Task.** K keys, each a fixed random 128-dimensional vector of norm 11.3, each with a random class among 256. Training samples keys with probability proportional to rank to the power -1 (Zipf 1). Loss is cross-entropy on the class; the reported loss is the expected loss under the same Zipf 1 distribution, computed over all keys, so it weights keys by how often they occur.

**Model and optimizers.** An MLP 128 to 512 to 64 with SiLU, RMSNorm on the output, and a linear head to 256 classes (114,688 parameters). The two hidden matrices use the optimizer under test; the head uses Adam at lr 0.003. 3,000 steps, batch 128, 20% linear cooldown, momentum 0.95. About 3-10 s per run on one CPU thread.

**Methods.** Muon at lr 0.005-0.03; Adam; NorMuon (per-row second moment after orthogonalization); exact polar factor (SVD) in place of Newton-Schulz; Muon plus a slow EMA of the gradient (decay 0.999, weight 2 or 5), as in AdEMAMix; loss weights proportional to frequency to the power -0.3 or -0.6; SAGA, which stores each key's last gradient and adds the table mean minus the stored gradient (correction weight c = 0.5 or 1); tempered sampling at Zipf 0.2-0.8 with importance weights, so the expected loss is still under Zipf 1.

**Runs.** 37 new runs, all on one CPU thread, plus 49 earlier runs of the same code on two threads, used for the SAGA controls in Section 3.3.

## 3 Results

| Method | 8,192 keys | 16,384 keys | 32,768 keys |
|---|---|---|---|
| 1. Adam (Kingma and Ba 2014) | 0.117 | 0.544 | 1.011 |
| Muon, lr 0.01 (Jordan et al. 2024) | 0.097 | 0.497 | 0.957 |
| 2. NorMuon, lr 0.02 (Li et al. 2025) | – | 0.484 | – |
| 3. Loss weight freq^-0.3 (Cui et al. 2019) | – | 0.519 | – |
| 4. Muon + slow EMA, AdEMAMix (Pagliardini et al. 2024) | 0.065 | 0.461 | 0.932 |
| 5. Muon + per-key gradient table, SAGA (Defazio et al. 2014) | 0.060 | 0.369 | 0.833 |
| **Tempered sampling, Zipf 0.4 (data-side)** | **0.001** | **0.187** | **0.748** |
| Tempered sampling + SAGA | – | 0.170 | – |

**Table 1.** Loss on the true Zipf 1 key distribution after 3,000 steps; lower is better. Muon's best lr at 16,384 keys is 0.02 (0.487); lr 0.005 / 0.03 give 0.536 / 0.492. Exact orthogonalization gives 0.495. Adam's best of lr 0.003 / 0.01 / 0.03 is shown.

### 3.1 Optimizer changes against sampling

At 16,384 keys the gap between tuned Muon and tempered sampling is 0.310. Muon's learning rate, NorMuon and exact orthogonalization each move loss by at most 0.013. AdEMAMix with weight 2 recovers 0.036 and weight 5 recovers 0.013. Loss reweighting raises the accuracy on keys seen under 5 times (0.25 to 0.30) but raises the total loss (0.519, and 0.627 at power -0.6), because it shifts capacity away from frequent keys. SAGA with c = 0.5 recovers 0.128; c = 1 recovers 0.103, and SAGA on Adam reaches 0.420 against Adam's 0.544. Tempered sampling is best at Zipf 0.4 (0.187); 0.2 / 0.6 / 0.8 give 0.211 / 0.214 / 0.302.

### 3.2 How the gap changes with the key count

At 8,192 keys sampling solves the task (0.001) and SAGA recovers 0.037 of the 0.096 gap (39%). At 32,768 keys the network cannot store every key; sampling gains 0.209 and SAGA 0.124 (59%). Once capacity binds, the remaining loss is a capacity limit that no sampling rule removes, and the optimizer change keeps a larger share.

### 3.3 Why rare keys are lost

Under Muon at 16,384 keys, keys seen 5-20 times are right 82% of the time when last seen within 300 steps, 71% at 300-1,000 steps and 20% at 1,000-2,000 steps. Keys seen 1-4 times are right 22% within 300 steps and 6% after 1,000. SAGA raises these to 91% / 79% / 40% and 40% / 14%, so a per-key gradient table helps both learning and keeping a key. In the earlier runs, a SAGA table kept only for keys seen under 20 times gives 0.374 (all keys: 0.369), only for keys seen 20 or more times gives 0.480, and a shuffled table that stores gradients under the wrong key gives 0.605: the gain comes from the rare keys' stored gradients.

### 3.4 Forgetting and the scale knobs

Figure 2a draws the Section 3.3 numbers as curves. Under both methods, accuracy on keys seen 5-20 times falls from above 80% to 20-40% once a key has gone 1,000 steps unseen; keys seen 1-4 times start lower and fall too. SAGA lifts every point on both curves by 7-20 points, so the stored gradient helps a key while it is still being seen and after it stops.

Figure 2b repeats the Muon and SAGA pair under three scale knobs from the earlier runs (two CPU threads, Muon lr 0.01, SAGA lr 0.02). SAGA cuts the loss by 25% at the base setting (0.489 to 0.369), by 34% with twice the steps (0.297 to 0.196), by 30% with a hidden width of 1,024 (0.302 to 0.210), and by 13% at 32,768 keys (0.957 to 0.833). Doubling the steps lowers Muon's loss by 0.192, more than SAGA does at the base length (0.120), and doubling the width lowers it by 0.188; both are cases of more views or more room per key, the same lever as tempered sampling. The absolute SAGA gain stays between 0.09 and 0.12 on all four settings.

![](figs/fig2_forget_knobs.png)

**Figure 2.** (a) Accuracy at 16,384 keys against the steps since a key was last seen, for keys seen 5-20 times (solid) and 1-4 times (dashed); Muon lr 0.01 against Muon + SAGA (lr 0.02, c = 0.5). (b) Loss on the true key distribution for Muon and Muon + SAGA at the base setting and under three scale knobs; labels give SAGA's relative cut. Made by `analysis/fig2.py`.

### 3.5 How far to flatten sampling, and how tuned the baselines are

Figure 3a sweeps the sampling exponent at 16,384 keys. Flattening from 1.0 to 0.8 already removes 0.195 of Muon's 0.497, more than any optimizer change in Table 1. The best exponent is 0.4 (0.187); going further, to 0.2, costs 0.024, likely because the frequent keys, which carry most of the Zipf 1 weight, are then seen too rarely. SAGA on top of 0.4 lowers the loss again, to 0.170, so the two help on different keys: tempered sampling gives rare keys more views, and SAGA makes each view count for more.

Figure 3b shows the learning-rate sweeps behind the baselines. Muon's loss changes by 0.049 across lr 0.005 to 0.03 and is lowest at 0.02 (0.487); Adam's is lowest at 0.01 (0.544); NorMuon at 0.02 gives 0.484. All of them stay above 0.48, while tempered sampling at the default Muon rate reaches 0.187. A better-tuned optimizer does not close the gap that sampling closes.

![](figs/fig3_sampling_lr.png)

**Figure 3.** 16,384 keys. (a) Loss on the true key distribution against the sampling exponent; 1.0 samples keys at their true Zipf 1 frequency, and lower values sample rare keys more often, with importance weights. Squares: Muon + SAGA at exponents 0.4 and 1.0. (b) Learning-rate sweeps of the hidden-matrix optimizer for Muon, Adam and NorMuon; the dashed line is tempered sampling at exponent 0.4. Made by `analysis/fig3.py` from `runs/new.jsonl`.

## 4 Related work

**Closest.** Zucchet et al. (2025) studied how language models learn facts over training, showing that imbalanced fact frequencies slow learning and that data schedules change it. The gap this paper takes: a side-by-side count, on one memorization task, of how much loss optimizer changes recover against sampling rare keys more often, and a split of the loss into weak learning per view and forgetting.

**Others.** Kandpal et al. 2023: language models struggle on long-tail knowledge. Defazio et al. 2014: SAGA. Pagliardini et al. 2024: AdEMAMix. Li et al. 2025: NorMuon. Cui et al. 2019: class-balanced loss.

## 5 Limits and open questions

All runs are small scale: one MLP of 114,688 parameters, synthetic random keys, 3,000 steps, one CPU. SAGA needs a gradient table entry per key, which exists only when key identity is known; in language data it is not. Tempered sampling needs the frequency of each item, which is also unknown for facts in text. No run above 20M parameters and no GPU check. Open questions are in direction/IDEAS.md.

## References

- Cui, Y., Jia, M., Lin, T.-Y., Song, Y., and Belongie, S. Class-balanced loss based on effective number of samples. arXiv:1901.05555, 2019.
- Defazio, A., Bach, F., and Lacoste-Julien, S. SAGA: A fast incremental gradient method with support for non-strongly convex composite objectives. arXiv:1407.0202, 2014.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024.
- Kandpal, N., Deng, H., Roberts, A., Wallace, E., and Raffel, C. Large language models struggle to learn long-tail knowledge. arXiv:2211.08411, 2023.
- Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. arXiv:1412.6980, 2014.
- Li, Z., et al. NorMuon: Making Muon more efficient and scalable. arXiv:2510.05491, 2025.
- Pagliardini, M., Ablin, P., and Grangier, D. The AdEMAMix optimizer: Better, faster, older. arXiv:2409.03137, 2024.
- Zucchet, N., Bornschein, J., Chan, S., Lampinen, A., Pascanu, R., and De, S. How do language models learn facts? Dynamics, curricula and hallucinations. arXiv:2503.21676, 2025.
