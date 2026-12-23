#!/usr/bin/env python3
"""
Header-Name-Safe Multi-Run Statistical Benchmark Driver for `a16z/aerie`.

- Captures exact git revision, akita rev, rustc version, SIMD/Keccak backends.
- Parses TSV columns by header name (immune to upstream column reorderings).
- Covers batches 8, 64, 128, 256, 512, 1024 (1T & 2T) + 1024 common-salt (1T & 2T).
- Exports raw per-iteration rows AND summary statistics (mean, SD, p50, p95, p99).
"""
import argparse
import csv
import os
import subprocess
import numpy as np


def run_aerie_case(repo_dir, batch, threads, mode, runs, raw_rows):
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["RUSTFLAGS"] = "-C target-cpu=native"
    cmd = [
        "cargo", "bench", "--locked", "-p", "aerie-bench",
        "--features", "falcon-bench", "--bench", "falcon", "--", str(batch),
    ]
    if mode == "common-salt":
        cmd.append("--common-salt")

    proves, pcs_proves, ver1s, verps, heaps = [], [], [], [], []
    meta = {}
    env_bytes = salts_b = piop_b = pcs_b = 0

    for run_idx in range(runs):
        out = subprocess.check_output(cmd, cwd=repo_dir, env=env, text=True, stderr=subprocess.STDOUT)
        header = None
        for line in out.splitlines():
            if line.startswith("# ") and "\t" in line:
                parts = line[2:].split("\t", 1)
                meta[parts[0]] = parts[1].strip()
            elif line.startswith("# byte_breakdown"):
                for tok in line.split():
                    if tok.startswith("salts_bytes="):
                        salts_b = int(tok.split("=")[1])
                    elif tok.startswith("header_piop_bytes="):
                        piop_b = int(tok.split("=")[1])
                    elif tok.startswith("pcs_bytes="):
                        pcs_b = int(tok.split("=")[1])
            elif line.startswith("records\t"):
                header = line.split("\t")
            elif header and line.split("\t")[0] == str(batch):
                row = dict(zip(header, line.split("\t")))
                p = float(row["prove_ms"])
                pp = float(row["pcs_prove_ms"])
                vp = float(row["verify_parallel_ms"])
                v1 = float(row["verify_single_thread_ms"])
                hp = int(row["verify_peak_heap_bytes"])
                env_bytes = int(row["envelope_bytes"])
                proves.append(p)
                pcs_proves.append(pp)
                verps.append(vp)
                ver1s.append(v1)
                heaps.append(hp)
                raw_rows.append({
                    "batch": batch, "threads": threads, "salt_mode": mode,
                    "run": run_idx + 1, "prove_ms": p, "pcs_prove_ms": pp,
                    "verify_parallel_ms": vp, "verify_single_thread_ms": v1,
                    "verify_peak_heap_bytes": hp, "envelope_bytes": env_bytes,
                    "salts_bytes": salts_b, "header_piop_bytes": piop_b, "pcs_bytes": pcs_b,
                    "git_revision": meta.get("git_revision", ""),
                    "akita_rev": meta.get("akita_rev", ""),
                    "simd_backend": meta.get("simd_backend", ""),
                    "keccak_backend": meta.get("keccak_backend", ""),
                })

    if not proves:
        raise RuntimeError(f"No data row parsed for batch={batch}, threads={threads}, mode={mode}")

    upper = 63283 if mode == "common-salt" else (63283 + 40 * batch)
    return {
        "batch": batch, "threads": threads, "salt_mode": mode, "runs": len(proves),
        "envelope_bytes": env_bytes,
        "salts_bytes": salts_b, "header_piop_bytes": piop_b, "pcs_bytes": pcs_b,
        "residual_kib": round((env_bytes - upper) / 1024.0, 2),
        "prove_mean_ms": round(float(np.mean(proves)), 1),
        "prove_sd_ms": round(float(np.std(proves, ddof=1)) if len(proves) > 1 else 0.0, 1),
        "prove_p50_ms": round(float(np.percentile(proves, 50)), 1),
        "prove_p95_ms": round(float(np.percentile(proves, 95)), 1),
        "prove_p99_ms": round(float(np.percentile(proves, 99)), 1),
        "pcs_share_pct": round(float(np.mean(pcs_proves) / np.mean(proves) * 100.0), 1),
        "ver1t_mean_ms": round(float(np.mean(ver1s)), 2),
        "verp_mean_ms": round(float(np.mean(verps)), 2),
        "ver_heap_mib": round(float(np.mean(heaps)) / (1024.0**2), 2),
        "simd_backend": meta.get("simd_backend", ""),
        "keccak_backend": meta.get("keccak_backend", ""),
        "git_revision": meta.get("git_revision", ""),
        "akita_rev": meta.get("akita_rev", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="aerie")
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--out-dir", default="bench_results")
    args, _ = ap.parse_known_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cases = [
        (8, 1, "per-record"), (8, 2, "per-record"),
        (64, 1, "per-record"), (64, 2, "per-record"),
        (128, 1, "per-record"), (128, 2, "per-record"),
        (256, 1, "per-record"), (256, 2, "per-record"),
        (512, 1, "per-record"), (512, 2, "per-record"),
        (1024, 1, "per-record"), (1024, 2, "per-record"),
        (1024, 1, "common-salt"), (1024, 2, "common-salt"),
    ]
    raw_rows, summary_rows = [], []
    for batch, threads, mode in cases:
        s = run_aerie_case(args.repo, batch, threads, mode, args.runs, raw_rows)
        summary_rows.append(s)
        print(s, flush=True)

    raw_path = os.path.join(args.out_dir, "aerie_raw_runs.csv")
    with open(raw_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
        w.writeheader()
        w.writerows(raw_rows)

    sum_path = os.path.join(args.out_dir, "aerie_summary_stats.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved {raw_path} and {sum_path}")


if __name__ == "__main__":
    main()
