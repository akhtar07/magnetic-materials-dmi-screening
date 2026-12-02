"""Is each skyrmion stable over the long run? Time series of every point of a long scan (run_scan.py with a
trajectory dump): R(t), Delta(t), centre drift and reversed-core size from traj.dump.gz, energy and M_z from
the thermo rows of log.relax.

A point is called stable when, over the last quarter of the run, the core stays reversed, R and Delta change by
less than 1 % and the energy changes by less than 1 % of |E_sky - E_FM|. It is "collapsed" when the reversed core
vanishes at any frame, "strip-out" when the final full film is no longer an isolated round skyrmion (the analyze_film
gate fails: elongated, labyrinth/stripe domains, edge not saturated), and "drifting" otherwise (still relaxing).
t_lost_ns is the first frame at which the radial tanh fit of the disc drops below R^2 = 0.99.

Usage: python -I stability.py <material> [scan_dir=scan_400k] [workers=8]
Writes runs/<material>/stability<sfx>/stability_summary.csv, timeseries_all.csv and per-B plots vs time.
"""
import csv
import json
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
from make_video import read_frames, wcentre, BIG  # noqa: E402

TAIL = 0.25          # judge the last quarter of the run
TOL = 0.01


def thermo(log):
    rows, take = [], False
    for l in open(log):
        t = l.split()
        if t[:2] == ["Step", "PotEng"]:
            take = True; continue
        if take:
            try: rows.append([float(x) for x in t[:6]])
            except (ValueError, IndexError): take = False
    return np.array(rows)          # step pe eEX eDMI f1 Mz


def one(args):
    wd, dr, dt = args
    pt = json.loads((wd / "point.json").read_text())
    ts = []
    for step, pos, s in read_frames(wd / "traj.dump.gz"):
        nrev = int((s[:, 2] < 0).sum())
        c = wcentre(pos, s) if nrev else np.array([np.nan, np.nan])
        R = D = r2 = np.nan
        if nrev:
            try:
                rw = af.radius_and_wall(pos, s, BIG, BIG, dr, c=c)
                R, D, r2 = rw["R_A"] / 10, abs(rw["Delta_A"]) / 10, rw["fit_R2"]
            except Exception:
                pass
        ts.append(dict(step=step, t_ns=step * dt / 1000, n_reversed=nrev, R_nm=R, Delta_nm=D, fit_R2=r2,
                       xc_A=c[0], yc_A=c[1]))
    th = thermo(wd / "log.relax")
    meta = json.loads((wd.parents[1] / "model.json").read_text())
    Lx, Ly = meta["Lx"], meta["Ly"]
    nx = int(round(Lx / meta["a"]))
    _, pos, s = af.read_dump(wd / "final.dump")
    q = af.solid_angle(*(s[af.triangles_triangular(nx, meta["N"] // nx)[:, i]] for i in range(3))).sum() / (4 * np.pi)
    fin = dict(Q_final=q, frac_reversed_film=float((s[:, 2] < 0).mean()), Mz_film=float(s[:, 2].mean()))
    try:
        rw = af.radius_and_wall(pos, s, Lx, Ly, dr)
        asp, nrev = af.shape(pos, s, Lx, Ly, np.array(rw["centre"]))
        ok, chk = af.gate(rw, asp, nrev, q, rw["mz_edge"])
        fin.update(final_gate_ok=ok, final_gate_failed=";".join(k for k, v in chk.items() if not v), aspect_final=asp)
    except Exception as e:
        fin.update(final_gate_ok=False, final_gate_failed=f"fit: {e}")
    return pt, ts, th, fin


def main():
    name = sys.argv[1]
    scan_dir = sys.argv[2] if len(sys.argv) > 2 else "scan_400k"
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    sfx = "" if scan_dir == "scan" else "_" + scan_dir.removeprefix("scan_")
    root = HERE / "runs" / name
    meta = json.loads((root / "model.json").read_text())
    dr = 0.5 * meta["l_A"] / meta["ref_l_A"]
    out = root / f"stability{sfx}"; out.mkdir(exist_ok=True)
    wds = [w for w in sorted((root / scan_dir).iterdir()) if (w / "final.dump").exists() and (w / "traj.dump.gz").exists()]
    dt = float((wds[0] / "in.relax").read_text().split("timestep")[1].split()[0])
    fm = {w.name: af.energies_from_log(w / "log.fm")["pe"] for w in wds}
    with Pool(workers) as p:
        res = p.map(one, [(w, dr, dt) for w in wds])

    summ, allts = [], []
    for w, (pt, ts, th, fin) in zip(wds, res):
        tag = dict(B_ref_T=pt["B_ref"], K_ref_eV=pt["K_ref"], B_T=pt["B"], K_eV=pt["K"])
        for r in ts:
            allts.append(tag | r)
        st = np.array([r["step"] for r in ts]); n = st.max()
        tail = st >= (1 - TAIL) * n
        R = np.array([r["R_nm"] for r in ts]); D = np.array([r["Delta_nm"] for r in ts])
        nrev = np.array([r["n_reversed"] for r in ts])
        dE = th[-1, 1] - fm[w.name]
        thtail = th[th[:, 0] >= (1 - TAIL) * n]
        dpe = thtail[-1, 1] - thtail[0, 1]
        dR = (R[tail][-1] - R[tail][0]) / R[tail][-1] if nrev[-1] else np.nan
        dD = (D[tail][-1] - D[tail][0]) / D[tail][-1] if nrev[-1] else np.nan
        c = np.array([[r["xc_A"], r["yc_A"]] for r in ts])
        drift = np.hypot(*(c[tail][-1] - c[tail][0])) / 10 if nrev[-1] else np.nan
        r2 = np.array([r["fit_R2"] for r in ts])
        lost = np.flatnonzero(~(r2 >= 0.99))
        if (nrev == 0).any():
            verdict = "collapsed"
        elif not fin["final_gate_ok"]:
            verdict = "strip-out"
        elif abs(dR) < TOL and abs(dD) < TOL and abs(dpe) < TOL * abs(dE):
            verdict = "stable"
        else:
            verdict = "drifting"
        summ.append(tag | dict(steps=int(n), t_ns=n * dt / 1000, verdict=verdict, R_final_nm=R[-1], Delta_final_nm=D[-1],
                               rel_change_R_last25pct=dR, rel_change_Delta_last25pct=dD,
                               dE_sky_minus_FM_eV=dE, pe_change_last25pct_eV=dpe,
                               pe_change_over_dE=dpe / abs(dE), centre_drift_last25pct_nm=drift,
                               min_reversed_sites=int(nrev.min()), final_reversed_sites=int(nrev[-1]),
                               R_at_10pct_nm=R[np.argmin(np.abs(st - 0.1 * n))],
                               t_lost_ns=st[lost[0]] * dt / 1000 if len(lost) else np.nan) | fin)

    def wcsv(p, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
    summ.sort(key=lambda r: (r["B_ref_T"], r["K_ref_eV"]))
    wcsv(out / "stability_summary.csv", summ)
    wcsv(out / "timeseries_all.csv", allts)
    from collections import Counter
    print(Counter(r["verdict"] for r in summ))
    for r in summ:
        if r["verdict"] != "stable":
            print(r["B_ref_T"], r["K_ref_eV"], r["verdict"], f"dR={r['rel_change_R_last25pct']:.4f}",
                  f"dD={r['rel_change_Delta_last25pct']:.4f}", f"dpe/dE={r['pe_change_over_dE']:.4f}")

    # plots vs time, one figure per B per quantity
    Bs = sorted({r["B_ref_T"] for r in summ})
    for B in Bs:
        sel = [(w, r) for w, r in zip(wds, res) if r[0]["B_ref"] == B]
        sel.sort(key=lambda x: x[1][0]["K"])
        cols = plt.cm.viridis(np.linspace(0, 0.95, len(sel)))
        fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
        for (w, (pt, ts, th, _)), col in zip(sel, cols):
            kl = f"K = {pt['K']*1e6:+.2f} μeV"
            t = np.array([r["t_ns"] for r in ts])
            axs[0, 0].plot(t, [r["R_nm"] for r in ts], color=col, lw=1, label=kl)
            axs[0, 1].plot(t, [r["Delta_nm"] for r in ts], color=col, lw=1)
            axs[1, 0].plot(th[:, 0] * dt / 1000, 1e3 * (th[:, 1] - fm[w.name]), color=col, lw=1)
            axs[1, 1].plot(th[:, 0] * dt / 1000, th[:, 5], color=col, lw=1)
        for ax, yl in zip(axs.flat, ["R (nm)", r"$\Delta$ (nm)", r"$E_{sky}-E_{FM}$ (meV)", r"$\langle m_z \rangle$"]):
            ax.set_ylabel(yl); ax.axvspan((1 - TAIL) * ax.get_xlim()[1], ax.get_xlim()[1], color="0.92", zorder=0)
        for ax in axs[1]: ax.set_xlabel("t (ns)")
        axs[0, 0].legend(fontsize=6, ncol=2)
        Bm = sel[0][1][0]["B"] * 1e3
        fig.suptitle(f"{name}: B = {Bm:.2f} mT (ref {B} T); shaded = last {int(TAIL*100)} % used for the verdict",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"timeseries_B{B}.png", dpi=180); plt.close(fig)
    print("written to", out)


if __name__ == "__main__":
    main()
