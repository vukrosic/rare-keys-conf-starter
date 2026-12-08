"""Figure 2: (a) accuracy by steps since a key was last seen, for keys seen 1-4 and 5-20 times, Muon against Muon + SAGA
at 16,384 keys (runs/new.jsonl); (b) Muon against Muon + SAGA under the scale knobs of the earlier runs
(runs/source_results.jsonl, two CPU threads): base, 6,000 steps, hidden width 1,024, 32,768 keys."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {json.loads(l)["tag"]: json.loads(l) for l in open("runs/new.jsonl")}
S = {}
for l in open("runs/source_results.jsonl"):
    r = json.loads(l); S.setdefault((r["tag"], r["opt"], r["lr"]), r["val"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
bins = ["ago0", "ago300", "ago1000"]; xl = ["0-300", "300-1,000", "1,000-2,000"]
for t, lab, col in [("m_muon_lr0.01", "Muon", "#4c72b0"), ("m_sag_lr0.02_c0.5", "Muon + SAGA", "#dd8452")]:
    for c, ls, nm in [("c5-20", "-", "seen 5-20 times"), ("c1-5", "--", "seen 1-4 times")]:
        y = [R[t]["rec"][f"{c}_{b}"][0] for b in bins]
        ax[0].plot(range(3), y, "o" + ls, color=col, label=f"{lab}, {nm}", lw=1.8)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(xl); ax[0].set_xlabel("steps since the key was last seen (of 3,000)")
ax[0].set_ylabel("accuracy, 16,384 keys"); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("(a) rare keys fade after they stop being seen")
K = [("16,384 keys\n3,000 steps", ("k16", "muon", 0.01), ("k16sag", "sag", 0.02)),
     ("6,000\nsteps", ("knob_s6k", "muon", 0.01), ("knob_s6k", "sag", 0.02)),
     ("hidden\n1,024", ("knob_h1k", "muon", 0.01), ("knob_h1k", "sag", 0.02)),
     ("32,768\nkeys", ("knob_k32", "muon", 0.01), ("knob_k32", "sag", 0.02))]
w = 0.38
for i, (lab, m, s) in enumerate(K):
    a, b = S[m], S[s]
    ax[1].bar(i - w / 2, a, w, color="#4c72b0", label="Muon" if i == 0 else None)
    ax[1].bar(i + w / 2, b, w, color="#dd8452", label="Muon + SAGA" if i == 0 else None)
    ax[1].text(i + w / 2, b + 0.02, f"-{(a - b) / a:.0%}", ha="center", fontsize=8)
    print(lab.replace("\n", " "), a, b, round(a - b, 4), round((a - b) / a, 3))
ax[1].set_xticks(range(len(K))); ax[1].set_xticklabels([k[0] for k in K], fontsize=8)
ax[1].set_ylabel("loss on the true key distribution"); ax[1].legend(fontsize=7, frameon=False)
ax[1].set_title("(b) the SAGA gain under scale knobs")
plt.tight_layout(); plt.savefig("figs/fig2_forget_knobs.png", dpi=150)
