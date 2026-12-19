"""Continue finished scan points from their final state for more steps, into a new scan folder.

The final.dump of each point becomes a spin data file; the relaxation input is reused with that data file,
reset_timestep to the old step count (so traj frames, thermo and t_lost read as total time) and a fresh
Langevin seed. A run 0 checks that the restarted energy equals the last thermo energy of the old run.
point.json and log.fm are copied so stability.py / analyze_scan.py work on the new folder unchanged.

Usage: python -I continue_scan.py <material> <src_scan> <dst_scan> <nsteps> <ranks> <tag> [<tag> ...]
"""
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import skyrmion_film as sf  # noqa: E402
from run_scan import MPIEXEC  # noqa: E402


def last_pe(log):
    pe, take = None, False
    for l in open(log):
        t = l.split()
        if t[:2] == ["Step", "PotEng"]:
            take = True; continue
        if take:
            try: pe = (int(t[0]), float(t[1]))
            except (ValueError, IndexError): take = False
    return pe


def to_data(dump, out, title):
    with open(dump) as f:
        lines = f.read().splitlines()
    step = int(lines[1]); n = int(lines[3])
    box = [l.split()[:2] for l in lines[5:8]]
    atoms = sorted((l.split() for l in lines[9:9 + n]), key=lambda t: int(t[0]))
    with open(out, "w") as f:
        f.write(f"{title}\n\n{n} atoms\n1 atom types\n\n")
        for (lo, hi), ax in zip(box, "xyz"):
            f.write(f"{float(lo)} {float(hi)} {ax}lo {ax}hi\n")
        f.write("\nMasses\n\n1 55.845\n\nAtoms # spin\n\n")
        for t in atoms:
            f.write(" ".join(t) + "\n")
    return step


def lmp(wd, inp, log, ranks):
    cmd = f"ulimit -s unlimited; {MPIEXEC} -n {ranks} {sf.LMP} -in {inp} -log {log} -screen none"
    return subprocess.run(["bash", "-c", cmd], cwd=wd).returncode


def one(src, dst, nsteps, ranks):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("point.json", "log.fm", "in.fm"):
        shutil.copy(src / f, dst / f)
    step0 = to_data(src / "final.dump", dst / "start.data", f"continued from {src}")
    old = (src / "in.relax").read_text()
    txt = old.replace("read_data ../../seed.data", f"read_data start.data\nreset_timestep {step0}")
    txt = txt.replace("langevin/spin 0.00001 1.0 123456", "langevin/spin 0.00001 1.0 654321")
    txt = re.sub(r"^run \d+$", f"run {nsteps}", txt, flags=re.M)
    assert "start.data" in txt and "654321" in txt and f"run {nsteps}" in txt
    # energy check: run 0 from the converted state must reproduce the last pe of the old run
    head = txt.split("region core")[0]
    (dst / "in.check").write_text(head + "run 0\n")
    lmp(dst, "in.check", "log.check", 4)
    s_old, pe_old = last_pe(src / "log.relax")
    s_new, pe_new = last_pe(dst / "log.check")
    msg = f"{dst.name}: step {s_old}->{s_new}, pe {pe_old:.9f} vs {pe_new:.9f} (diff {pe_new - pe_old:.2e})"
    print(msg, flush=True)
    if s_new != s_old or abs(pe_new - pe_old) > 1e-6:
        return msg + " ENERGY MISMATCH, not run"
    (dst / "in.relax").write_text(txt)
    rc = lmp(dst, "in.relax", "log.relax", ranks)
    print(f"{dst.name} rc={rc}", flush=True)
    return f"{dst.name} rc={rc}"


def main():
    name, src, dst, nsteps, ranks, *tags = sys.argv[1:]
    root = HERE / "runs" / name
    with ThreadPoolExecutor(len(tags)) as ex:
        res = list(ex.map(lambda t: one(root / src / t, root / dst / t, int(nsteps), int(ranks)), tags))
    print("\n".join(res), "\ncontinuation done", flush=True)


if __name__ == "__main__":
    main()
