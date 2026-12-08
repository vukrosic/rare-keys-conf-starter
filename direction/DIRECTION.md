# Research direction

- Question (one sentence): When a model memorizes keys with Zipf frequencies, how much of the loss on rare keys can an optimizer change recover, and how much needs rare keys sampled more often?
- One-sentence result: At 16,384 keys, sampling rare keys more often lowers loss from 0.497 to 0.187, and the best optimizer-only change (a per-key gradient table, SAGA) recovers 41% of that gap.
- Findings: 37 new runs at 3 key counts; Muon variants move loss by under 0.013, AdEMAMix by 0.036; SAGA's share grows from 39% (8,192 keys) to 59% (32,768 keys); rare keys are learned weakly (22% right within 300 steps for keys seen 1-4 times) and forgotten (82% to 20% after 1,000 steps for keys seen 5-20 times).
- Who it is for (one sentence): Anyone deciding whether to tune the optimizer or reweight the data when a model misses long-tail facts.
- What is not shown yet: an optimizer fix that needs no key identity, language data, models above 20M parameters, a GPU check.
