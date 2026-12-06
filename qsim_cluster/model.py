"""Roofline-style planner for distributed statevector simulation.

The state of n qubits is 2^n amplitudes (8 bytes each in complex64, 16 in
complex128), split evenly over 2^k GPUs. A gate on one of the n-k local qubits
streams the local slice through HBM once (read + write), so it is memory
bandwidth bound. A gate on one of the k global qubits needs GPUs to swap half
of their slice with a partner over NVLink or the network, so it is
interconnect bound. This is the standard model behind multi-GPU simulators
such as cuStateVec's distributed index bit swap; real codes fuse gates and
reorder qubits to cut both costs, captured here by `fusion` and `global_frac`.
"""
from dataclasses import dataclass
import math

# name: (HBM GB, HBM bandwidth GB/s) from vendor datasheets
GPUS = {
    "a100-40": (40, 1555), "a100-80": (80, 2039), "h100-sxm": (80, 3350), "h100-pcie": (80, 2000),
    "h200": (141, 4800), "b200": (180, 8000), "l40s": (48, 864), "mi300x": (192, 5300),
}


@dataclass
class Job:
    qubits: int = 40
    gates: int = 10_000              # total gates in the circuit
    precision: str = "c64"           # c64 (complex64) or c128
    gpu: str = "h100-sxm"
    gpus_per_node: int = 8
    usable_mem: float = 0.9          # fraction of HBM available for the state
    intra_gbs: float = 450.0         # per GPU, within node (NVLink, one direction)
    inter_gbs: float = 50.0          # per GPU, across nodes (e.g. 400 Gb/s NIC)
    efficiency: float = 0.7          # achieved fraction of peak bandwidth
    fusion: float = 4.0              # average gates fused per state sweep
    global_frac: float = -1.0        # share of gates on global qubits; -1 = k / n
    shots_runs: int = 1              # independent circuit executions
    price_gpu_hour: float = 0.0      # your price; 0 = do not cost


def bytes_per_amp(p):
    if p not in ("c64", "c128"):
        raise ValueError("precision must be c64 or c128")
    return 8 if p == "c64" else 16


def plan(j: Job):
    if j.gpu not in GPUS:
        raise ValueError(f"unknown gpu {j.gpu}; known: {', '.join(GPUS)}")
    mem_gb, bw = GPUS[j.gpu]
    state = (2 ** j.qubits) * bytes_per_amp(j.precision)
    per_gpu = mem_gb * 1e9 * j.usable_mem
    k = max(0, math.ceil(math.log2(state / per_gpu))) if state > per_gpu else 0
    g = 2 ** k
    local = state / g
    nodes = math.ceil(g / j.gpus_per_node)
    gf = (k / j.qubits) if j.global_frac < 0 else j.global_frac
    sweeps = j.gates / j.fusion
    t_local = 2 * local / (bw * 1e9 * j.efficiency)                     # read + write the slice
    link = j.intra_gbs if g <= j.gpus_per_node else j.inter_gbs
    t_global = (local / 2) / (link * 1e9 * j.efficiency) + t_local if k else 0.0
    t = sweeps * ((1 - gf) * t_local + gf * t_global)
    total = t * j.shots_runs
    gpu_hours = total * g / 3600
    return {"state_bytes": state, "gpus": g, "nodes": nodes, "global_qubits": k, "local_bytes": local,
            "interconnect": "none" if k == 0 else ("intra-node" if g <= j.gpus_per_node else "inter-node"),
            "seconds_per_run": t, "seconds_total": total, "gpu_hours": gpu_hours,
            "cost": gpu_hours * j.price_gpu_hour if j.price_gpu_hour else None,
            "comm_share": (sweeps * gf * (t_global - t_local) / t) if (k and t) else 0.0}


def max_qubits(gpu, gpus, precision="c64", usable=0.9):
    mem_gb, _ = GPUS[gpu]
    return int(math.floor(math.log2(mem_gb * 1e9 * usable * gpus / bytes_per_amp(precision))))
