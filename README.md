# DualLane-PQ Artifact

Reproduction scripts and benchmark harnesses for *Decoupling Consensus Finality from Proof Aggregation in Post-Quantum Byzantine Fault Tolerant Blockchains*.

## Contents

- `duallane_pq_suite.py` — Closed-loop transport and Amdahl model, packet-level DES consistency check (`seed=20261221`), and protocol invariant tests. Writes CSV/JSON outputs to `duallane_outputs/`.
- `kernel_wan_bft_emulator.py` — 3-hop, fanout-8 fragmented UDP (1,160 B payload) dissemination harness over Linux `tc netem`.
- `proto_bft_netem.py` — Single-hop socket view-cycle harness measuring leader vote ingress and `NewView` byte footprints under `tc netem`.
- `run_native_crypto.sh` — Builds and benchmarks `blst`, `liboqs` 0.17.0 (ML-DSA-44 and Falcon-padded-512 with Tier-1 pre-filters), and `lazer-crypto/labrador` (Orthus, when AVX-512 VBMI/VNNI/VAES flags are available).
- `bench_aerie_stats.py` — Multi-run statistical benchmark runner for `a16z/aerie` across batches 8–1024 (1T/2T, per-record and common-salt).
- `.github/workflows/reproduce_all.yml` — GitHub Actions workflow to run all four suites on `ubuntu-latest`.

## Quick Start (Local Linux)

```bash
python3 -m pip install -r requirements.txt
python3 duallane_pq_suite.py
