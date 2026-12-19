"""Damping test on the reference model: Deep's B1.4 K-1.6e-4 run (alpha 0.05, steps 400k-900k) vs the same
step-400k restart run with alpha = 1 (in.run, from in.template). Usage:
python -I damping_test_plot.py <Deep FeSkyrmion_new_run.dump> traj.dump.gz damping_test.png
"""
import sys, numpy as np
sys.path.insert(0, "/data/faiz/MagneticMaterialsAI/src/spin_dynamics/skyrmion")
import analyze_film as af
from make_video import read_frames
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = 254.55844
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for label, path, col in [("α = 0.05 (Deep's run)", sys.argv[1], "#1f6fb4"), ("α = 1 (same restart, only α changed)", sys.argv[2], "#d9480f")]:
    st, rev, asp = [], [], []
    for step, pos, s in read_frames(path):
        st.append((step - 400000) * 0.5e-3); rev.append((s[:, 2] < 0).mean())
        try:
            rw = af.radius_and_wall(pos, s, L, L, 0.5); asp.append(af.shape(pos, s, L, L, np.array(rw["centre"]))[0])
        except Exception: asp.append(np.nan)
    axs[0].plot(st, rev, color=col, lw=2, label=label); axs[1].plot(st, asp, color=col, lw=2)
axs[0].set_ylabel("reversed fraction of film"); axs[1].set_ylabel("aspect ratio of reversed domain")
axs[1].axhline(1.1, color="0.6", ls="--", lw=1); axs[1].text(5, 1.13, "round-gate limit 1.1", fontsize=8, color="0.4")
for ax in axs:
    ax.set_xlabel("time since step-400k restart (ps)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e6", lw=0.6)
axs[0].legend(fontsize=8, frameon=False)
fig.suptitle("Reference model (100×100 square lattice), B = 1.4 T, K = −1.6e-4 eV: damping test", fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=200); print(sys.argv[3])
