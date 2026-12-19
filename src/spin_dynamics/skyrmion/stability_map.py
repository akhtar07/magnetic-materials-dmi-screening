"""B-K stability diagram of a long scan from stability.py output.

Stable points: filled circles. Strip-out points: squares shaded by the time the isolated skyrmion was lost
(t_lost, single-hue sequential scale). Borderline points (given on the command line) get an extra ring.
Dashed line: E_sky - E_FM = 0, linearly interpolated in K along each field from the stable points only.

Usage: python -I stability_map.py <material> [scan_dir=scan_400k] [B:K ...borderline] [override=<scan_dir>]
override=<scan_dir>: verdicts of points continued in that scan (continue_scan.py) replace the base ones;
continued points are ringed and the figure is written as stability_map_B_K_with_<scan_dir>.png
Writes runs/<material>/stability<sfx>/stability_map_B_K.png
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    name = sys.argv[1]
    scan_dir = sys.argv[2] if len(sys.argv) > 2 else "scan_400k"
    extra = sys.argv[3:]
    over = [a.split("=", 1)[1] for a in extra if a.startswith("override=")]
    border = {tuple(map(float, a.split(":"))) for a in extra if not a.startswith("override=")}
    sfx = "" if scan_dir == "scan" else "_" + scan_dir.removeprefix("scan_")
    d = HERE / "runs" / name / f"stability{sfx}"
    rows = [r | {k: float(r[k]) for k in ("B_ref_T", "K_ref_eV", "t_lost_ns", "dE_sky_minus_FM_eV", "t_ns")}
            for r in csv.DictReader(open(d / "stability_summary.csv"))]
    T0, n0 = rows[0]["t_ns"], int(float(rows[0]["steps"]))
    for o in over:
        od = HERE / "runs" / name / ("stability_" + o.removeprefix("scan_"))
        new = {(float(r["B_ref_T"]), float(r["K_ref_eV"])): r for r in csv.DictReader(open(od / "stability_summary.csv"))}
        for i, r in enumerate(rows):
            n = new.get((r["B_ref_T"], r["K_ref_eV"]))
            if n:
                rows[i] = n | {k: float(n[k]) for k in ("B_ref_T", "K_ref_eV", "t_lost_ns", "dE_sky_minus_FM_eV", "t_ns")}
                border.add((r["B_ref_T"], r["K_ref_eV"]))
    st = [r for r in rows if r["verdict"] == "stable"]
    so = [r for r in rows if r["verdict"] != "stable"]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ink = "#333333"
    ax.scatter([r["K_ref_eV"] * 1e4 for r in st], [r["B_ref_T"] for r in st], s=70, color=ink,
               edgecolor="white", linewidth=1.5, zorder=3, label="stable (isolated, round)")
    sc = ax.scatter([r["K_ref_eV"] * 1e4 for r in so], [r["B_ref_T"] for r in so], s=70, marker="s",
                    c=[r["t_lost_ns"] for r in so], cmap="Oranges", vmin=0, vmax=max(r["t_ns"] for r in rows),
                    edgecolor="#7a3d00", linewidth=0.8, zorder=3, label="strip-out (stripes / labyrinth)")
    bb = [r for r in rows if (r["B_ref_T"], round(r["K_ref_eV"], 6)) in {(b, round(k, 6)) for b, k in border}]
    if bb:
        ax.scatter([r["K_ref_eV"] * 1e4 for r in bb], [r["B_ref_T"] for r in bb], s=230, facecolor="none",
                   edgecolor=ink, linewidth=1.2, linestyle="--", zorder=2, label=("continued to %.1f ns" % max(r["t_ns"] for r in rows)) if over else "borderline")
    # E_sky - E_FM = 0 from stable points
    zb, zk = [], []
    for B in sorted({r["B_ref_T"] for r in st}):
        s = sorted((r for r in st if r["B_ref_T"] == B), key=lambda r: r["K_ref_eV"])
        k = np.array([r["K_ref_eV"] for r in s]); e = np.array([r["dE_sky_minus_FM_eV"] for r in s])
        i = np.flatnonzero(np.diff(np.sign(e)) > 0)
        if len(i):
            j = i[0]; zk.append(1e4 * (k[j] - e[j] * (k[j + 1] - k[j]) / (e[j + 1] - e[j]))); zb.append(B)
    if zk:
        ax.plot(zk, zb, "--", color="#555555", lw=1.5, zorder=1, label=r"$E_{sky}-E_{FM}=0$")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$t_{lost}$ (ns)", color=ink)
    ax.set_xlabel(r"reference $K$ ($10^{-4}$ eV)"); ax.set_ylabel(r"reference $B$ (T)")
    ax.set_yticks(sorted({r["B_ref_T"] for r in rows}))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, frameon=False)
    ax.set_title(f"{name}: skyrmion stability after {T0:.1f} ns ({n0} steps, α = 1)"
                 + (" ; ringed points continued further" if over else ""),
                 fontsize=9, color=ink)
    fig.tight_layout()
    fn = d / ("stability_map_B_K" + "".join(f"_with_{o}" for o in over) + ".png")
    fig.savefig(fn, dpi=220)
    print(fn)


if __name__ == "__main__":
    main()
