"""qsim-cluster: plan GPU clusters for statevector quantum simulation."""
import argparse, json, sys
from dataclasses import replace
from .model import GPUS, Job, plan, max_qubits


def _h(b):
    for u in ("B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"):
        if b < 1024 or u == "EiB":
            return f"{b:.1f} {u}"
        b /= 1024


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qsim-cluster", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--qubits", type=int, default=40)
    p.add_argument("--gates", type=int, default=10000)
    p.add_argument("--precision", choices=["c64", "c128"], default="c64")
    p.add_argument("--gpu", default="h100-sxm", choices=list(GPUS))
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--intra", type=float, default=450.0, help="GB/s per GPU within a node")
    p.add_argument("--inter", type=float, default=50.0, help="GB/s per GPU across nodes")
    p.add_argument("--fusion", type=float, default=4.0)
    p.add_argument("--global-frac", type=float, default=-1)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--price", type=float, default=0.0, help="your price per GPU hour")
    p.add_argument("--json", action="store_true")
    s = sub.add_parser("sweep", help="qubits 30..N on one GPU type")
    s.add_argument("--to", type=int, default=46)
    s.add_argument("--gpu", default="h100-sxm", choices=list(GPUS))
    s.add_argument("--gates", type=int, default=10000)
    s.add_argument("--price", type=float, default=0.0)
    m = sub.add_parser("max", help="largest statevector that fits")
    m.add_argument("--gpu", default="h100-sxm", choices=list(GPUS))
    m.add_argument("--gpus", type=int, default=8)
    m.add_argument("--precision", choices=["c64", "c128"], default="c64")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "max":
            print(f"{a.gpus} x {a.gpu} ({a.precision}): up to {max_qubits(a.gpu, a.gpus, a.precision)} qubits"); return 0
        if a.cmd == "sweep":
            print(f"{'qubits':>6}{'GPUs':>8}{'nodes':>7}{'state':>11}{'s/run':>10}{'comm':>7}{'GPU-h':>10}" + ("   cost" if a.price else ""))
            for q in range(30, a.to + 1):
                r = plan(Job(qubits=q, gpu=a.gpu, gates=a.gates, price_gpu_hour=a.price))
                print(f"{q:>6}{r['gpus']:>8}{r['nodes']:>7}{_h(r['state_bytes']):>11}{r['seconds_per_run']:>10.3g}"
                      f"{r['comm_share']:>7.0%}{r['gpu_hours']:>10.3g}" + (f" {r['cost']:>9,.2f}" if a.price else ""))
            return 0
        j = Job(qubits=a.qubits, gates=a.gates, precision=a.precision, gpu=a.gpu, gpus_per_node=a.gpus_per_node,
                intra_gbs=a.intra, inter_gbs=a.inter, fusion=a.fusion, global_frac=a.global_frac,
                shots_runs=a.runs, price_gpu_hour=a.price)
        r = plan(j)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    if a.json:
        print(json.dumps(r, indent=2)); return 0
    print(f"{a.qubits} qubits, {a.precision}: state {_h(r['state_bytes'])}")
    print(f"needs {r['gpus']} x {a.gpu} on {r['nodes']} node(s); {r['global_qubits']} global qubits, {r['interconnect']} traffic")
    print(f"runtime ≈ {r['seconds_per_run']:.3g} s per run ({r['comm_share']:.0%} communication), {r['gpu_hours']:.3g} GPU hours total")
    if r["cost"] is not None:
        print(f"cost ≈ {r['cost']:,.2f} at {a.price}/GPU hour")
    return 0


if __name__ == "__main__":
    sys.exit(main())
