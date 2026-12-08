"""Figure 3 from runs/new.jsonl, 16,384 keys: (a) loss against the sampling exponent (1.0 = the true Zipf 1 sampling),
with and without SAGA; (b) the learning-rate sweeps behind the Muon and Adam baselines."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {json.loads(l)["tag"]: json.loads(l)["val"] for l in open("runs/new.jsonl")}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
T = [(0.2, "m_temper0.2"), (0.4, "m_temper0.4"), (0.6, "m_temper0.6"), (0.8, "m_temper0.8"), (1.0, "m_muon_lr0.01")]
ax[0].plot([x for x, _ in T], [R[t] for _, t in T], "o-", color="#2ca02c", lw=2, label="Muon, tempered sampling")
ax[0].plot([0.4, 1.0], [R["m_temper0.4_sag"], R["m_sag_lr0.02_c0.5"]], "s", color="#dd8452", ms=8, label="Muon + SAGA (lr 0.02)")
ax[0].set_xlabel("sampling exponent (1.0 = sample keys at their true frequency)"); ax[0].set_ylabel("loss on the true key distribution")
ax[0].set_title("(a) how far to flatten sampling, 16,384 keys"); ax[0].legend(fontsize=7, frameon=False)
for opt, col, mk in [("muon", "#4c72b0", "o"), ("adam", "#888888", "s"), ("normuon", "#8172b3", "^")]:
    pts = sorted((float(t.split("lr")[-1]), v) for t, v in R.items() if t.startswith(f"m_{opt}_lr"))
    ax[1].plot([x for x, _ in pts], [y for _, y in pts], mk + "-", color=col, lw=1.8, label=opt.replace("muon", "Muon").replace("adam", "Adam").replace("norMuon", "NorMuon"))
    print(opt, pts)
ax[1].axhline(R["m_temper0.4"], color="#2ca02c", ls="--", lw=1.2, label="tempered sampling 0.4 (Muon lr 0.01)")
ax[1].set_xscale("log"); ax[1].set_xticks([0.003, 0.005, 0.01, 0.02, 0.03]); ax[1].set_xticklabels(["0.003", "0.005", "0.01", "0.02", "0.03"]); ax[1].minorticks_off(); ax[1].set_xlabel("learning rate of the hidden matrices"); ax[1].set_ylabel("loss on the true key distribution")
ax[1].set_title("(b) optimizer learning-rate sweeps, 16,384 keys"); ax[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig("figs/fig3_sampling_lr.png", dpi=150)
print("temper", [(x, R[t]) for x, t in T], R["m_temper0.4_sag"])
