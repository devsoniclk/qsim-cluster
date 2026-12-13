# qsim-cluster

Plan GPU clusters for quantum circuit simulation.

Simulating n qubits exactly takes 2^n amplitudes: 8 bytes each in complex64. Every extra qubit doubles memory, and once the state no longer fits on one node every gate on a "global" qubit becomes network traffic. qsim-cluster tells you how many GPUs and nodes a statevector run needs, how long it takes, how much of that is communication, and what it costs at your price per GPU hour.

```
qsim-cluster plan --qubits 40 --gates 20000 --gpu h100-sxm --price 2.5
qsim-cluster sweep --to 44 --gpu h200          # find where the cost cliff is
qsim-cluster max --gpu b200 --gpus 72          # largest state that fits
```

## Install

```bash
pip install "git+https://github.com/devsoniclk/qsim-cluster.git"
```

## Model

Roofline model: a gate on a local qubit streams the local slice through HBM (bandwidth bound); a gate on a global qubit swaps half the slice with a partner over NVLink or the network (interconnect bound). Gate fusion, the share of global gates, interconnect speeds and achieved efficiency are inputs. GPU memory and bandwidth come from vendor datasheets.

## Limits

This is a planning model. Real simulators (for example cuStateVec, Qiskit Aer, qsim) fuse gates and remap qubits to cut communication, so calibrate `--fusion`, `--global-frac` and efficiency against one real run. For circuits with low entanglement, a tensor network or stabilizer simulator may be far cheaper: see qsim-check.

## Related work

NVIDIA's cuQuantum and its papers report multi-node scaling, and small snippets estimate qubits per GPU. We found no tool that combines GPU count, node layout, runtime and cost in one estimate.

MIT licensed. No dependencies.
