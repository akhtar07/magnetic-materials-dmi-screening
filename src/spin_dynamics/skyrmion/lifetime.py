"""Lifetime of skyrmions at finite temperature (temperature_runs.py output).

Per frame of the full-film dump: topological charge Q of the neighbour-smoothed spin field (one pass of
averaging each spin with its six neighbours, which removes most single-site thermal noise), the reversed area of
the smoothed field (R_eff = sqrt(area / pi)), and the skyrmion centre. Thermo gives pe and M_z.

Lifetime t_life: the first frame from which the smoothed |Q| stays below 0.5 to the end of the run. Event:
  "survived"  |Q| ~ 1 to the end;
  "collapsed" Q -> 0 with the reversed area gone;
  "strip-out" the reversed region spreads into stripes / a labyrinth: the reversed area of the twice-smoothed
              field (running 11-frame median) ends above AREA_GROW x its initial value (median of the first 5
              frames); t_life is the first frame from which the running median stays above that level.
              Calibrated on the mp-754090 B1.7 2-15 K runs against the rendered frames: visual strip-outs grow
              2.3-6.1x, round skyrmions 1.0-1.2x. Rejected: single-pass area with a 3x threshold (false alarms
              for small breathing skyrmions at 15 K) and the gyration aspect ratio (a multi-direction labyrinth
              is isotropic, aspect ~1); the aspect ratio is still reported.
  "nucleation" |Q| reaches 1.5 or more (thermally created extra skyrmions).
alpha = 1, so times are alpha = 1 times, not physical ones.

Usage: python -I lifetime.py <material> <out_dir> [workers=8]
Writes runs/<material>/temperature/<out_dir>/lifetime_summary.csv, lifetime_timeseries.csv, lifetime_<tag>.png
"""
import csv
import gzip
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_film as af  # noqa: E402
import skyrmion_film as sf  # noqa: E402
from stability import thermo  # noqa: E402

AREA_GROW = 1.6


def frames(path):
    with gzip.open(path, "rt") as f:
        while True:
            if not f.readline():
                return
            step = int(f.readline()); f.readline()
            n = int(f.readline())
            for _ in range(5): f.readline()
            a = np.loadtxt([f.readline() for _ in range(n)])
            s = a[np.argsort(a[:, 0]), 1:4]
            yield step, s / np.linalg.norm(s, axis=1)[:, None]


def lattice(meta):
    nx = int(round(meta["Lx"] / meta["a"])); ny = meta["N"] // nx
    pos, Lx, Ly = sf.triangular(nx, ny, meta["a"])
    tri = af.triangles_triangular(nx, ny)
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    e = np.unique(np.sort(e, axis=1), axis=0)            # each nearest-neighbour bond once
    return pos, Lx, Ly, tri, e


def smooth(s, e):
    m = s.copy()
    np.add.at(m, e[:, 0], s[e[:, 1]]); np.add.at(m, e[:, 1], s[e[:, 0]])
    return m / np.linalg.norm(m, axis=1)[:, None]


def one(wd):
    meta = json.loads((wd.parents[2] / "model.json").read_text())
    pt = json.loads((wd / "point.json").read_text()) | json.loads((wd / "temperature.json").read_text())
    dt = float(re.search(r"^timestep (\S+)", (wd / "in.relax").read_text(), re.M).group(1))
    pos, Lx, Ly, tri, e = lattice(meta)
    site = Lx * Ly / meta["N"]
    ts = []
    for step, s in frames(wd / "traj.dump.gz"):
        q_raw = af.solid_angle(*(s[tri[:, i]] for i in range(3))).sum() / (4 * np.pi)
        m = smooth(s, e)
        q = af.solid_angle(*(m[tri[:, i]] for i in range(3))).sum() / (4 * np.pi)
        nrev = int((m[:, 2] < 0).sum())
        nrev2 = int((smooth(m, e)[:, 2] < 0).sum())
        c = af.centre(pos, m, Lx, Ly) if nrev else (np.nan, np.nan)
        asp = np.nan
        if nrev > 10:
            dd = af.min_image(pos[m[:, 2] < 0] - c, Lx, Ly)
            lam = np.linalg.eigvalsh(np.cov(dd.T))
            asp = float(np.sqrt(lam[1] / max(lam[0], 1e-12)))
        ts.append(dict(step=step, t_ns=step * dt / 1000, Q=q, Q_raw=q_raw, n_rev=nrev, n_rev_smooth2=nrev2,
                       R_eff_nm=np.sqrt(nrev * site / np.pi) / 10, aspect=asp, xc_A=c[0], yc_A=c[1], Mz_film=float(s[:, 2].mean())))
    Q = np.abs([r["Q"] for r in ts]); t = np.array([r["t_ns"] for r in ts])
    a = np.nan_to_num(np.array([r["aspect"] for r in ts]), nan=1.0)
    med = np.array([np.median(a[max(0, i - 2): i + 3]) for i in range(len(a))])
    A = np.array([r["n_rev_smooth2"] for r in ts], float)
    grow = np.array([np.median(A[max(0, i - 5): i + 6]) for i in range(len(A))]) / max(np.median(A[:5]), 1)
    lost = Q < 0.5
    k = len(lost) - np.argmax(~lost[::-1]) if lost[-1] else None      # first index of the final |Q|<0.5 run
    event, t_life = "survived", np.nan
    if (Q >= 1.5).any():
        event, t_life = "nucleation", t[np.argmax(Q >= 1.5)]
    elif grow[-1] > AREA_GROW:
        hi = grow > AREA_GROW
        event, t_life = "strip-out", t[len(hi) - np.argmax(~hi[::-1]) if not hi.all() else 0]
    elif k is not None:
        event, t_life = "collapsed", t[k]
    th = thermo(wd / "log.relax")
    tail = th[len(th) // 2:]
    xy = np.array([[r["xc_A"], r["yc_A"]] for r in ts if r["n_rev"]])
    d = xy - xy[0]; d -= np.round(d / [Lx, Ly]) * [Lx, Ly]
    summ = dict(tag=wd.name, B_ref_T=pt["B_ref"], K_ref_eV=pt["K_ref"], T_K=pt["T_K"], seed=pt["seed"],
                event=event, t_life_ns=t_life, t_run_ns=t[-1], Q_mean_first_half=float(np.mean(Q[: len(Q) // 2])),
                area_growth_final=float(grow[-1]), aspect_final_median=float(np.median(med[-max(1, len(med) // 10):])),
                R_eff_initial_nm=ts[0]["R_eff_nm"], R_eff_mean_alive_nm=float(np.mean([r["R_eff_nm"] for r, l in zip(ts, lost) if not l] or [np.nan])),
                max_centre_drift_nm=float(np.hypot(*d.T).max() / 10) if len(d) else np.nan,
                pe_mean_second_half=float(tail[:, 1].mean()), pe_std_second_half=float(tail[:, 1].std()),
                Mz_mean_second_half=float(tail[:, 5].mean()))
    return summ, ts


def final_grid(d, res):
    """Twice-smoothed m_z of the last frame of every run: rows = K, columns = T."""
    meta = json.loads((d.parents[1] / "model.json").read_text())
    pos, Lx, Ly, tri, e = lattice(meta)
    Ks = sorted({r["K_ref_eV"] for r, _ in res}); Ts = sorted({r["T_K"] for r, _ in res})
    fig, ax = plt.subplots(len(Ks), len(Ts), figsize=(3 * len(Ts), 3 * len(Ks)), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for r, _ in res:
        last = None
        for _, s in frames(d / r["tag"] / "traj.dump.gz"):
            last = s
        m = smooth(smooth(last, e), e)
        a = ax[Ks.index(r["K_ref_eV"]), Ts.index(r["T_K"])]
        a.scatter(pos[:, 0] / 10, pos[:, 1] / 10, c=m[:, 2], s=0.05, cmap="RdBu", vmin=-1, vmax=1, rasterized=True)
        a.set_aspect("equal"); a.axis("on"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"K = {r['K_ref_eV']:g} eV, T = {r['T_K']:g} K: {r['event']}", fontsize=8)
    fig.suptitle(f"final frames ({res[0][0]['t_run_ns']:.1f} ns, α = 1), smoothed $m_z$ (red: reversed core)", fontsize=9)
    fig.tight_layout(); fig.savefig(d / "final_frames_grid.png", dpi=110); plt.close(fig)


def main():
    name, out = sys.argv[1:3]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    d = HERE / "runs" / name / "temperature" / out
    wds = sorted(p.parent for p in d.glob("*/traj.dump.gz"))
    with Pool(min(workers, len(wds))) as pool:
        res = pool.map(one, wds)
    rows = [r for r, _ in res]
    with open(d / "lifetime_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(d / "lifetime_timeseries.csv", "w", newline="") as f:
        keys = ["tag"] + list(res[0][1][0])
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r, ts in res:
            for x in ts:
                w.writerow({"tag": r["tag"]} | x)
    for r, ts in res:
        fig, ax = plt.subplots(1, 3, figsize=(11, 3))
        t = [x["t_ns"] for x in ts]
        ax[0].plot(t, [x["Q"] for x in ts], lw=1.5, color="#333"); ax[0].plot(t, [x["Q_raw"] for x in ts], lw=0.8, color="#999")
        ax[0].set_ylabel("Q (dark: smoothed, grey: raw)")
        ax[1].plot(t, [x["aspect"] for x in ts], lw=1.5, color="#333"); ax[1].set_ylabel("aspect ratio of reversed region")
        ax[2].plot(t, [x["Mz_film"] for x in ts], lw=1.5, color="#333"); ax[2].set_ylabel(r"$M_z$")
        for a in ax:
            a.set_xlabel("t (ns, α = 1)"); a.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{r['tag']}: {r['event']}" + ("" if np.isnan(r["t_life_ns"]) else f" at {r['t_life_ns']:.2f} ns"), fontsize=9)
        fig.tight_layout(); fig.savefig(d / f"lifetime_{r['tag']}.png", dpi=150); plt.close(fig)
    final_grid(d, res)
    for r in rows:
        print(f"{r['tag']:28s} {r['event']:10s} t_life={r['t_life_ns']:.3g} ns  R_eff0={r['R_eff_initial_nm']:.2f}  "
              f"area x{r['area_growth_final']:.1f}  aspect_end={r['aspect_final_median']:.2f}  drift={r['max_centre_drift_nm']:.1f} nm  Mz={r['Mz_mean_second_half']:.4f}")
    print("written to", d)


if __name__ == "__main__":
    main()
