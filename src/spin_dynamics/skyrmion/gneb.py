"""Skyrmion collapse barrier with geodesic NEB (LAMMPS neb/spin) on a smaller periodic film.

The collapse saddle is local, so the film is rebuilt with box_l (in units of l) much smaller than the 40 l
scan film, in its own folder (never the scan's model.json / seed.data / fm.data). Box convergence: compare the
relaxed endpoints (and barriers) at two or more box sizes.

  setup <material> <box_l> <B_ref> <K_ref> [ranks=8]
      build runs/<material>/gneb/box<box_l>l/, relax the skyrmion (from the Neel seed) and FM endpoints with
      spin/lbfgs (exact for K > 0) and print E_sky - E_FM, R and Delta.
  run <material> <box_l> <B_ref> <K_ref> <images> <ranks_per_image> <N1> <N2> [nevery=100] [tag=path]
      write the initial images (Neel profiles of the relaxed R0, Delta shrinking through the core to the FM
      state; replica 1 = relaxed skyrmion, last = relaxed FM) and run neb/spin with -partition images x ranks.
  restart <material> <box_l> <B_ref> <K_ref> <src_tag> <new_tag> <ranks_per_image> <N2> [discrete_factor=50]
      climbing-image restart from the final replicas of <src_tag> with a smaller adaptive step.
  analyse <material> <box_l> <B_ref> <K_ref> [tag=path]
      energy profile along the reaction coordinate from log.lammps; barrier = E_max - E_sky.

Usage: python -I gneb.py <subcommand> ...
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import skyrmion_film as sf  # noqa: E402
import analyze_film as af  # noqa: E402
from continue_scan import to_data, last_pe  # noqa: E402
from run_scan import MPIEXEC  # noqa: E402


def point(meta, B_ref, K_ref):
    for p in meta["points"]:
        if abs(p["B_ref"] - B_ref) < 1e-9 and abs(p["K_ref"] - K_ref) < 1e-12:
            return p
    raise KeyError((B_ref, K_ref))


def pdir(name, box_l, B_ref, K_ref):
    root = HERE / "runs" / name / "gneb" / f"box{box_l:g}l"
    return root, root / f"B{B_ref}_K{K_ref:+.5f}"


def lmp(wd, args, ranks):
    cmd = f"ulimit -s unlimited; {MPIEXEC} -n {ranks} {sf.LMP} {args}"
    return subprocess.run(["bash", "-c", cmd], cwd=wd).returncode


def setup(name, box_l, B_ref, K_ref, ranks=8):
    root, wd = pdir(name, box_l, B_ref, K_ref)
    meta = sf.build(name, box_l=box_l, root=root)
    pt = point(meta, B_ref, K_ref)
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "point.json").write_text(json.dumps(pt, indent=1))
    for lab, data in (("sky", "../seed.data"), ("fm", "../fm.data")):
        (wd / f"in.{lab}").write_text(sf.relax_input(meta, pt, data, f"{lab}.dump", mode="min"))
        rc = lmp(wd, f"-in in.{lab} -log log.{lab} -screen none", ranks)
        assert rc == 0, (lab, rc)
    e_sky, e_fm = last_pe(wd / "log.sky")[1], last_pe(wd / "log.fm")[1]
    _, pos, s = af.read_dump(wd / "sky.dump")
    rw = af.radius_and_wall(pos, s, meta["Lx"], meta["Ly"], 0.5 * meta["a"])
    q = af.solid_angle(*(s[af.triangles_triangular(int(round(meta["Lx"] / meta["a"])),
                                                    meta["N"] // int(round(meta["Lx"] / meta["a"])))[:, i]]
                         for i in range(3))).sum() / (4 * np.pi)
    res = dict(box_l=box_l, N=meta["N"], E_sky_eV=e_sky, E_fm_eV=e_fm, dE_meV=1e3 * (e_sky - e_fm),
               R_nm=rw["R_A"] / 10, Delta_nm=abs(rw["Delta_A"]) / 10, fit_R2=rw["fit_R2"], Q=q,
               mz_edge=rw["mz_edge"], centre_A=rw["centre"])
    (wd / "endpoints.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


GNEB = """# {name}: GNEB collapse of the skyrmion at B_ref = {B_ref} T, K_ref = {K_ref} eV, box {box_l} l
units metal
atom_style spin
boundary p p f
atom_modify map array
read_data start.data
{pair}fix f1 all precession/spin zeeman {B:.10g} 0.0 0.0 1.0 anisotropy {K:.10g} 0.0 0.0 1.0
fix_modify f1 energy yes
fix f2 all langevin/spin 0.0 0.0 21
fix f3 all neb/spin 1.0
timestep 0.0001
compute outsp all property/atom spx spy spz sp
variable u uloop {nimg}
thermo {nevery}
thermo_style custom step pe
thermo_modify format float %.12f
min_style spin
min_modify alpha_damp 1.0 discrete_factor {dfac}
neb/spin 0.0 {ttol} {N1} {N2} {nevery} each image.$u
write_dump all custom replica.$u.dump id type x y z c_outsp[1] c_outsp[2] c_outsp[3] c_outsp[4] modify format float %.10f
"""


def images(wd, meta, n):
    """image.2 .. image.n: Neel profiles with the relaxed Delta and helicity, R running from R0 to -3 Delta
    (the core shrinks through the lattice), image.n = relaxed FM."""
    _, pos, s = af.read_dump(wd / "sky.dump")
    Lx, Ly = meta["Lx"], meta["Ly"]
    ep = json.loads((wd / "endpoints.json").read_text())
    c = np.array(ep["centre_A"]); R0, D = 10 * ep["R_nm"], 10 * ep["Delta_nm"]
    d = af.min_image(pos - c, Lx, Ly); r = np.hypot(*d.T)
    wall = np.abs(r - R0) < D
    hel = 0.0 if np.mean((s[wall, 0] * d[wall, 0] + s[wall, 1] * d[wall, 1]) / r[wall]) > 0 else np.pi
    ids, posf, sfm = af.read_dump(wd / "fm.dump")
    for k in range(2, n + 1):
        if k == n:
            sp = sfm
        else:
            Rk = R0 - (k - 1) / (n - 1) * (R0 + 3 * D)
            sp = sf.neel_skyrmion(c + d, c, Rk, D / 2, hel)    # neel_skyrmion uses 2 arctan(exp((R-r)/w))
        with open(wd / f"image.{k}", "w") as f:
            f.write(f"{len(pos)}\n")
            for i, (p, v) in enumerate(zip(pos, sp)):
                f.write(f"{i + 1} {meta['sp']} {p[0]:.6f} {p[1]:.6f} 10.0 {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n")
    return hel


def run(name, box_l, B_ref, K_ref, nimg, rpi, N1, N2, nevery=100, tag="path"):
    root, wd = pdir(name, box_l, B_ref, K_ref)
    meta = json.loads((root / "model.json").read_text())
    pt = json.loads((wd / "point.json").read_text())
    out = wd / tag
    out.mkdir(exist_ok=True)
    to_data(wd / "sky.dump", out / "start.data", "relaxed skyrmion (GNEB replica 1)")
    for f in ("sky.dump", "fm.dump", "endpoints.json"):
        (out / f).write_bytes((wd / f).read_bytes())
    hel = images(out, meta, nimg)
    pair = sf.pair_block(meta["alpha"], meta["gamma"], meta["delta"], meta["rc_exchange"], meta["D_eV"], meta["rc_dmi"])
    (out / "in.gneb").write_text(GNEB.format(name=name, box_l=box_l, pair=pair, nimg=nimg, nevery=nevery,
                                             ttol=1e-6, N1=N1, N2=N2, dfac=10.0, **pt))
    print(f"{out}: {nimg} images x {rpi} ranks, helicity {hel:.2f}", flush=True)
    rc = lmp(out, f"-partition {nimg}x{rpi} -in in.gneb -log log.lammps -screen none", nimg * rpi)
    print(f"gneb rc={rc}", flush=True)


HEAD9 = ["Step", "MaxReplicaTorque", "MaxAtomTorque", "GradV0", "GradV1", "GradVc", "EBF", "EBR", "RDT"]


def restart(name, box_l, B_ref, K_ref, src, tag, rpi, N2, dfac=50.0, nevery=500):
    """Stage-2 restart from the final replicas of <src>: replica.1 -> start.data, replica.k -> image.k;
    a smaller adaptive step (discrete_factor) for a sharp saddle. Stage 1 is a single nevery block."""
    root, wd = pdir(name, box_l, B_ref, K_ref)
    meta = json.loads((root / "model.json").read_text())
    pt = json.loads((wd / "point.json").read_text())
    s_, out = wd / src, wd / tag
    out.mkdir(exist_ok=True)
    nimg = len(list(s_.glob("replica.*.dump")))
    to_data(s_ / "replica.1.dump", out / "start.data", f"GNEB replica 1 of {src}")
    for k in range(2, nimg + 1):
        _, pos, sp = af.read_dump(s_ / f"replica.{k}.dump")
        with open(out / f"image.{k}", "w") as f:
            f.write(f"{len(pos)}\n")
            for i, (p, v) in enumerate(zip(pos, sp)):
                f.write(f"{i + 1} {meta['sp']} {p[0]:.6f} {p[1]:.6f} 10.0 {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n")
    pair = sf.pair_block(meta["alpha"], meta["gamma"], meta["delta"], meta["rc_exchange"], meta["D_eV"], meta["rc_dmi"])
    (out / "in.gneb").write_text(GNEB.format(name=name, box_l=box_l, pair=pair, nimg=nimg, nevery=nevery,
                                             ttol=1e-6, N1=nevery, N2=N2, dfac=dfac, **pt))
    print(f"{out}: restart of {src}, {nimg} images x {rpi} ranks, discrete_factor {dfac}", flush=True)
    rc = lmp(out, f"-partition {nimg}x{rpi} -in in.gneb -log log.lammps -screen none", nimg * rpi)
    print(f"gneb rc={rc}", flush=True)


def neb_rows(log, nimg):
    """neb/spin progress table: 9 named columns, then RD1 PE1 ... RDN PEN (the header line itself is
    abbreviated with a literal '...'). Returns rows (n x (9 + 2 nimg)) and the step at which climbing started
    with its replica."""
    rows, on, climb = [], False, None
    for l in open(log):
        t = l.split()
        if t and t[0] == "Step" and "RDT" in t:
            on = True; continue
        m = re.match(r"Climbing replica = (\d+)", l)
        if m:
            climb = (int(rows[-1][0]) if rows else 0, int(m.group(1)))
        if on and len(t) == 9 + 2 * nimg and t[0].isdigit():
            rows.append([float(x) for x in t])
    return np.array(rows), climb


def replica_states(out, meta, nimg):
    nx = int(round(meta["Lx"] / meta["a"])); tri = af.triangles_triangular(nx, meta["N"] // nx)
    q, nrev = [], []
    for u in range(1, nimg + 1):
        _, _, s = af.read_dump(out / f"replica.{u}.dump")
        q.append(float(af.solid_angle(*(s[tri[:, i]] for i in range(3))).sum() / (4 * np.pi)))
        nrev.append(int((s[:, 2] < 0).sum()))
    return q, nrev


def analyse(name, box_l, B_ref, K_ref, tag="path"):
    root, wd = pdir(name, box_l, B_ref, K_ref)
    meta = json.loads((root / "model.json").read_text())
    out = wd / tag
    nimg = len(list(out.glob("replica.*.dump")))
    rows, climb = neb_rows(out / "log.lammps", nimg)
    last = rows[-1]
    rd, pe = last[9::2], last[10::2]
    ep = json.loads((wd / "endpoints.json").read_text())
    e = 1e3 * (pe - pe[0])
    k = int(np.argmax(e))
    q, nrev = replica_states(out, meta, nimg)
    ebf = 1e3 * rows[:, 6]
    tail = rows[rows[:, 0] >= rows[-1, 0] - 5000]
    res = dict(box_l=box_l, N=meta["N"], images=nimg, steps=int(last[0]), barrier_meV=float(e[k]),
               barrier_K=float(e[k] / 1e3 / 8.617333e-5), saddle_image=k + 1,
               climbing_replica=climb[1] if climb else None, climbing_from_step=climb[0] if climb else None,
               EBF_last_meV=float(ebf[-1]), EBF_range_last5000_meV=float(np.ptp(1e3 * tail[:, 6])),
               EBR_minus_EBF_meV=float(1e3 * (last[7] - last[6])), dE_sky_fm_meV=ep["dE_meV"],
               E_first_minus_sky_meV=1e3 * (pe[0] - ep["E_sky_eV"]), E_last_minus_fm_meV=1e3 * (pe[-1] - ep["E_fm_eV"]),
               max_replica_torque_last=float(last[1]), max_atom_torque_last=float(last[2]),
               max_atom_torque_at_climb_start=float(rows[rows[:, 0] == climb[0]][0, 2]) if climb else None,
               Q=q, n_reversed=nrev, profile_meV=[float(x) for x in e], rd=[float(x) for x in rd])
    (out / "barrier.json").write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(rd, e, "-o", color="#333", ms=4)
    ax[0].plot(rd[k], e[k], "o", color="#c0392b", ms=7)
    for x, y, qq in zip(rd, e, q):
        ax[0].annotate(f"{qq:.0f}", (x, y), textcoords="offset points", xytext=(0, 5), fontsize=6, ha="center", color="#666")
    ax[0].axhline(0, color="#bbb", lw=0.8)
    ax[0].set_xlabel("reaction coordinate (normalised); labels: Q"); ax[0].set_ylabel(r"$E - E_{sky}$ (meV)")
    ax[1].plot(rows[:, 0], ebf, color="#333", lw=1.2)
    if climb:
        ax[1].axvline(climb[0], color="#bbb", lw=0.8, ls="--")
    ax[1].set_xlabel("GNEB iteration (dashed: climbing on)"); ax[1].set_ylabel("forward barrier (meV)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{name} B_ref {B_ref} T, K_ref {K_ref:g} eV, box {box_l:g} l ({meta['N']} spins): "
                 f"barrier {e[k]:.2f} meV ({res['barrier_K']:.0f} K)", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "gneb_profile.png", dpi=180); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k not in ("profile_meV", "rd")}))


if __name__ == "__main__":
    cmd, name, box_l, B_ref, K_ref, *rest = sys.argv[1:]
    box_l, B_ref, K_ref = float(box_l), float(B_ref), float(K_ref)
    if cmd == "setup":
        setup(name, box_l, B_ref, K_ref, *map(int, rest))
    elif cmd == "run":
        nimg, rpi, N1, N2, *opt = rest
        run(name, box_l, B_ref, K_ref, int(nimg), int(rpi), int(N1), int(N2),
            *([int(opt[0])] if opt else []), *(opt[1:2]))
    elif cmd == "restart":
        src, tag, rpi, N2, *opt = rest
        restart(name, box_l, B_ref, K_ref, src, tag, int(rpi), int(N2), *map(float, opt[:1]))
    elif cmd == "analyse":
        analyse(name, box_l, B_ref, K_ref, *rest)
