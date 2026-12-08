# Open questions, most useful first

Run every command from `testbed/`; each run appends one JSON line to `testbed/results.jsonl` and takes 5-10 s on a laptop CPU. The three base runs at 16,384 keys: Muon (expected 0.497), the per-key gradient table SAGA (0.369) and tempered sampling (0.187):

`cd testbed && python3 rf.py --K 16384 --opt muon --lr 0.01 --tag base_muon && python3 rf.py --K 16384 --opt sag --lr 0.02 --sagc 0.5 --tag base_sag && python3 rf.py --K 16384 --opt muon --lr 0.01 --salpha 0.4 --tag base_temper`

Each row also holds accuracy by how often a key was seen (`accb`) and by how long ago (`c5-20_ago...`).

1. **A SAGA-like table without key identity.** Store gradients per hashed input or per cluster of inputs instead of per key; does it keep most of the 0.128 gain at 16,384 keys? `--sagmask shuf` (gradients stored under the wrong key, 0.605) is the lower bound. The table lives in the `SAG` branch of `rf.py`; index it by `hash(key) % B` for B = 256, 1024, 4096 and compare with `base_sag`.
2. **Facts in language data.** Repeat the comparison with entity-attribute facts at Zipf frequencies inside text, scoring only the fact tokens. This needs a new data path.
3. **Capacity sweep.** Add `--hid 256`, `--hid 512` and `--hid 1024` to the Muon and SAGA base runs at `--K 32768`: is the larger SAGA share there a capacity effect? At 16,384 keys, `--hid 1024` already lowers Muon from 0.497 to 0.302.
4. **Longer training.** Add `--steps 6000` and `--steps 12000` to `base_muon`: does forgetting of rare keys (`c5-20_ago1000`) shrink once the learning rate is low for longer?
5. **Replay buffers.** Replay keys not seen for 1,000 steps (a data-side fix that needs no frequency estimate) against `base_temper`. The sampling line in `rf.py` is the place to add it.
