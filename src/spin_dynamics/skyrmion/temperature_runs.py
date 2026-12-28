"""Finite-temperature runs of relaxed skyrmions: start from the T=0 final state of a scan point and run alpha=1
Langevin dynamics at temperature T (kelvin; the film carries the real material couplings, so T is physical).
The whole film is dumped (spins only, positions follow from the lattice) so a diffusing skyrmion is never lost
from the field of view; lifetime.py reads the result.

Usage: python -I temperature_runs.py <material> <src_scan> <out_dir> <nsteps> <ranks> <max_parallel> <tag>:<T>[:<seed>] ...
Each run goes to runs/<material>/temperature/<out_dir>/<tag>_T<T>K[_s<seed>]/.
"""
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from continue_scan import to_data, lmp  # noqa: E402

DUMP_EVERY = 2000


def one(src, dst, T, seed, nsteps, ranks):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "point.json", dst / "point.json")
    to_data(src / "final.dump", dst / "start.data", f"T=0 state of {src}")
    txt = (src / "in.relax").read_text()
    txt = txt.replace("read_data ../../seed.data", "read_data start.data")
    txt = re.sub(r"^fix f2 all langevin/spin \S+ 1.0 \d+$", f"fix f2 all langevin/spin {T} 1.0 {seed}", txt, flags=re.M)
    txt = re.sub(r"^dump d1 core custom .*$",
                 f"dump d1 all custom {DUMP_EVERY} traj.dump.gz id c_outsp[1] c_outsp[2] c_outsp[3]", txt, flags=re.M)
    txt = txt.replace("dump_modify d1 sort id format float %.4f", "dump_modify d1 sort id format float %.3f")
    txt = re.sub(r"^run \d+$", f"run {nsteps}", txt, flags=re.M)
    for need in ("read_data start.data", f"langevin/spin {T} 1.0 {seed}", "dump d1 all custom", f"run {nsteps}"):
        assert need in txt, need
    (dst / "in.relax").write_text(txt)
    (dst / "temperature.json").write_text(json.dumps(dict(T_K=T, seed=seed, source=str(src), nsteps=nsteps), indent=1))
    rc = lmp(dst, "in.relax", "log.relax", ranks)
    print(f"{dst.name} rc={rc}", flush=True)
    return f"{dst.name} rc={rc}"


def main():
    name, src, out, nsteps, ranks, npar, *jobs = sys.argv[1:]
    root = HERE / "runs" / name
    todo = []
    for k, j in enumerate(jobs):
        p = j.split(":")
        tag, T = p[0], float(p[1])
        seed = int(p[2]) if len(p) > 2 else 20000 + k
        lab = f"{tag}_T{T:g}K" + (f"_s{p[2]}" if len(p) > 2 else "")
        todo.append((root / src / tag, root / "temperature" / out / lab, T, seed))
    with ThreadPoolExecutor(int(npar)) as ex:
        res = list(ex.map(lambda a: one(*a, int(nsteps), int(ranks)), todo))
    print("\n".join(res), "\ntemperature runs done", flush=True)


if __name__ == "__main__":
    main()
