#!/usr/bin/env python3
"""
DualLane-PQ Unified Analytical Model, Packet-Level DES Consistency Suite,
and Formal Protocol-Invariant Verifier.

Exports CSVs and JSON under ./duallane_outputs/:
  - table4_phase_map.csv          (stacked 250M / 1G / 10G + leader-ingress ablation)
  - table5_multicore_scaling.csv  (base-normalized Amdahl + regime-decomposed kappa_eff)
  - table6_ops_and_bridge.csv     (AWCV Tier-1/Tier-2/PoS caps + exact Lane 2 lag bounds)
  - table7_ablations.csv          (header size, packet loss, kappa_net, rho_bg sweeps)
  - table8_des_validation.csv     (11 nominal regimes + 0.50% Bernoulli + GE L_b=4)
  - table9_aerie_residuals.csv    (wire-envelope residual audit vs. 63,283 + 40*N_rec B)
  - fig3_timeout_curves.csv       (exact P_timeout coordinates for delta_to in [0.3, 3.0] s)
  - protocol_invariants.json      (Theorem 5 counterexample check, Bracha, view skew, NewView, blackout)
"""
import csv
import json
import math
import os
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OUT_DIR = "duallane_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# 1. SYSTEM PARAMETERS & UNIFIED NATIVE XEON 2.00 GHz AVX-512 MEASUREMENTS
# ==============================================================================
D = 8
MTU_QUIC = 1160
S_HDR_BASE = 8192
MU_HOP = 40.0
TAU_RTT_HOP = 80.0
T_VOTE_BASE = 60.0
TAU_RELAY = 160.0
DELTA_SLOT = 500.0
RHO_BG_BASE = 0.25
W_QUIC = 32
P_LOSS_BASE = 0.0005
KAPPA_NET = 0.22
KAPPA_COMP = 0.05
Z_95 = norm.ppf(0.95)

# Unified Intel Xeon 2.00 GHz Skylake-SP AVX-512 native measurements (ms)
T_BLS_AGG_67 = 0.216
T_BLS_VER_1 = 1.508
T_ML_1 = 0.027327
T_FAL_1 = 0.052740
T_FILT_FAL = 0.00265e-3
T_FILT_ML = 1.54031e-3

# Native Xeon 2.00 GHz AVX-512 a16z/aerie batch-512 measurements (ms)
T_AERIE_XEON_1T_PRV = 973.6
T_AERIE_XEON_1T_VER = 16.0
T_AERIE_XEON_2T_PRV = 1162.7
T_AERIE_XEON_2T_VER = 25.0

# Verified primary-source AVX-512 Orthus 8,192-sig baseline (Centelles et al., 2026)
T_ORTHUS_8K_PRV_1T = 2660.0
T_ORTHUS_8K_VER_1T = 772.0

# Empirical Amdahl parallel fractions from primary Apple M4 Max Aerie timings
A_PRV_AERIE = (1.0 - 0.65 / 4.3) * 16.0 / 15.0        # 0.9054
A_VER_PCS_1K = (1.0 - 4.60 / 5.50) * 16.0 / 15.0      # 0.1745
A_VER_PCS_32K = (1.0 - 11.6 / 54.0) * 16.0 / 15.0     # 0.8375
A_SIG = 0.95

# Native Table 9 byte measurements (a16z/aerie commit 49b6c212, Falcon-512)
AERIE_MEASURED_BYTES = [
    (8, "per-record", 60548, 320, 2960, 57268),
    (64, "per-record", 63337, 2560, 3480, 57297),
    (128, "per-record", 66239, 5120, 3653, 57466),
    (256, "per-record", 73095, 10240, 3831, 59024),
    (512, "per-record", 83653, 20480, 4001, 59172),
    (1024, "per-record", 104253, 40960, 4179, 59114),
    (1024, "common-salt", 63334, 40, 4178, 59116),
]


def amdahl(t_base, c_base, c, alpha):
    return t_base * ((1.0 - alpha) + alpha / c) / ((1.0 - alpha) + alpha / c_base)


def h_hops(n):
    return math.ceil(math.log(n, D))


def q_n_fn(n):
    return (2 * n) // 3 + 1


def phi_q(rho):
    return 1.0 + rho / (2.0 * (1.0 - rho))


def t_loss_quic(f_pkts, h, p_loss=P_LOSS_BASE):
    if f_pkts <= 0:
        return 0.0
    k_full = f_pkts // W_QUIC
    rem = f_pkts % W_QUIC
    term = k_full * (1.0 - (1.0 - p_loss) ** W_QUIC)
    if rem > 0:
        term += 1.0 - (1.0 - p_loss) ** rem
    return h * TAU_RTT_HOP * term


def psi_max_geom(m, p_loss):
    total = 0.0
    pk = p_loss
    for _ in range(30):
        term = 1.0 - (1.0 - pk) ** m
        total += term
        if term < 1e-12:
            break
        pk *= p_loss
    return total


def kappa_eff(mu_total, mu_comp, k_net=KAPPA_NET, k_comp=KAPPA_COMP):
    """Regime-decomposed CV separating WAN jitter from low-variance local compute."""
    mu_net = max(0.0, mu_total - mu_comp)
    return math.sqrt((k_net * mu_net) ** 2 + (k_comp * mu_comp) ** 2) / mu_total


def sla_thresholds(k_eff):
    sig = math.sqrt(math.log(1.0 + k_eff**2))
    theta_ok = math.exp(-sig * Z_95 + 0.5 * sig**2)
    return theta_ok, 1.0 / theta_ok


def p_timeout(mu_ms, delta_to_s, k_eff):
    sig = math.sqrt(math.log(1.0 + k_eff**2))
    mu_ln = math.log(mu_ms / 1000.0) - 0.5 * sig**2
    return (1.0 - norm.cdf((math.log(delta_to_s) - mu_ln) / sig)) * 100.0


def solve_leader(n, b_net, s_qc, t_comp, t_ver, s_hdr=S_HDR_BASE,
                 p_loss=P_LOSS_BASE, rho_bg=RHO_BG_BASE, delta_slot=DELTA_SLOT,
                 include_vote_ingress=False, vote_sig_bytes=0):
    h = h_hops(n)
    q = q_n_fn(n)
    s_msg = s_hdr + s_qc
    f_pkts = math.ceil(s_msg / MTU_QUIC)
    t_ser_hop = (8e3 * D * s_msg) / b_net
    t_loss = t_loss_quic(f_pkts, h, p_loss)
    t_vote = T_VOTE_BASE + ((8e3 * q * vote_sig_bytes) / b_net if include_vote_ingress else 0.0)

    def f_root(mu):
        rho = rho_bg + t_ser_hop / max(delta_slot, mu)
        if rho >= 0.999999:
            return 1e9
        return t_vote + t_comp + t_ver + h * MU_HOP + h * t_ser_hop * phi_q(rho) + t_loss - mu

    min_mu = t_ser_hop / (1.0 - rho_bg) + 1e-3 if t_ser_hop / delta_slot + rho_bg >= 1.0 else 1.0
    mu = brentq(f_root, max(1.0, min_mu), 50000.0)
    rho_cl = rho_bg + t_ser_hop / max(delta_slot, mu)
    rho_open = rho_bg + t_ser_hop / delta_slot
    return mu, f_pkts, h, rho_cl, rho_open


def solve_dqs(n, b_net, c=16, s_hdr=S_HDR_BASE, p_loss=P_LOSS_BASE,
              rho_bg=RHO_BG_BASE, delta_slot=DELTA_SLOT):
    q = q_n_fn(n)
    h = h_hops(n)
    f_hdr = math.ceil(s_hdr / MTU_QUIC) if s_hdr > 0 else 0
    t_ser_hdr = (8e3 * D * s_hdr) / b_net
    t_ser_dqs = (8e3 * D * q * 704) / b_net
    t_loss_hdr = t_loss_quic(f_hdr, h, p_loss)
    t_ver = amdahl(q * T_FAL_1, 1, c, A_SIG)
    t_loss_wave = TAU_RTT_HOP * psi_max_geom(q, p_loss)

    def eval_waves(mu_s):
        rho = rho_bg + (t_ser_hdr + 2.0 * t_ser_dqs) / max(delta_slot, mu_s)
        if rho >= 0.999999:
            return 1e9, 1e9, rho
        pq = phi_q(rho)
        tau_hdr = h * MU_HOP + h * t_ser_hdr * pq + t_loss_hdr
        mu_w = tau_hdr + h * MU_HOP + t_ser_dqs * pq + t_loss_wave + t_ver
        mu_s_rhs = mu_w + h * MU_HOP + t_ser_dqs * pq + t_loss_wave + t_ver
        return mu_w, mu_s_rhs, rho

    min_mu = (
        (t_ser_hdr + 2.0 * t_ser_dqs) / (1.0 - rho_bg) + 1e-3
        if (t_ser_hdr + 2.0 * t_ser_dqs) / delta_slot + rho_bg >= 1.0
        else 1.0
    )
    mu_s = brentq(lambda m: eval_waves(m)[1] - m, max(1.0, min_mu), 50000.0)
    mu_w, _, rho = eval_waves(mu_s)
    return mu_w, mu_s, rho


# ==============================================================================
# 2. PACKET-LEVEL DISCRETE-EVENT SIMULATOR (BERNOULLI & GILBERT-ELLIOTT)
# ==============================================================================
def sim_quic_flights(rng, f_pkts, h, p_loss, gilbert_elliott=False, mean_burst=4.0):
    if f_pkts <= 0:
        return 0.0
    total = 0.0
    flights = [W_QUIC] * (f_pkts // W_QUIC) + ([f_pkts % W_QUIC] if f_pkts % W_QUIC else [])
    if not gilbert_elliott:
        for _ in range(h):
            for fl in flights:
                rem = fl
                while rem > 0:
                    drops = rng.binomial(rem, p_loss)
                    if drops > 0:
                        total += TAU_RTT_HOP * rng.lognormal(-0.5 * 0.12**2, 0.12)
                        rem = drops
                    else:
                        break
    else:
        p_bg = 1.0 / mean_burst
        p_gb = (p_loss * p_bg) / (1.0 - p_loss)
        for _ in range(h):
            bad = rng.random() < p_loss
            for fl in flights:
                drops = 0
                for _ in range(fl):
                    if bad:
                        drops += 1
                        if rng.random() < p_bg:
                            bad = False
                    elif rng.random() < p_gb:
                        bad = True
                if drops > 0:
                    total += TAU_RTT_HOP * rng.lognormal(-0.5 * 0.12**2, 0.12)
                    if rng.random() < p_loss * drops:
                        total += TAU_RTT_HOP * rng.lognormal(-0.5 * 0.12**2, 0.12)
    return total


def run_des_leader(rng, n, b_net, s_qc, t_comp, t_ver, n_views=600, s_hdr=S_HDR_BASE,
                   p_loss=P_LOSS_BASE, rho_bg=RHO_BG_BASE, delta_slot=DELTA_SLOT,
                   gilbert_elliott=False):
    h = h_hops(n)
    s_msg = s_hdr + s_qc
    f_pkts = math.ceil(s_msg / MTU_QUIC)
    t_ser_hop = (8e3 * D * s_msg) / b_net
    ewma = delta_slot
    lats = []
    for v in range(n_views + 30):
        arr = 1.0 / max(delta_slot, ewma)
        rho_tot = min(0.985, rho_bg + t_ser_hop * arr)
        mean_w = t_ser_hop * (rho_tot / (2.0 * (1.0 - rho_tot)))
        t_v = T_VOTE_BASE * rng.lognormal(-0.5 * 0.18**2, 0.18)
        t_c = t_comp * rng.lognormal(-0.5 * 0.05**2, 0.05) if t_comp > 0 else 0.0
        t_vr = t_ver * rng.lognormal(-0.5 * 0.05**2, 0.05) if t_ver > 0 else 0.0
        t_prop = sum(MU_HOP * rng.lognormal(-0.5 * 0.22**2, 0.22) for _ in range(h))
        t_ser_q = sum(t_ser_hop + (rng.gamma(2.0, mean_w / 2.0) if mean_w > 0 else 0.0) for _ in range(h))
        t_loss = sim_quic_flights(rng, f_pkts, h, p_loss, gilbert_elliott=gilbert_elliott)
        lat = t_v + t_c + t_vr + t_prop + t_ser_q + t_loss
        ewma = 0.85 * ewma + 0.15 * max(delta_slot, lat)
        if v >= 30:
            lats.append(lat)
    return np.array(lats)


def run_des_dqs(rng, n, b_net, c=16, n_views=600, s_hdr=S_HDR_BASE,
                p_loss=P_LOSS_BASE, rho_bg=RHO_BG_BASE, delta_slot=DELTA_SLOT):
    q = q_n_fn(n)
    h = h_hops(n)
    f_hdr = math.ceil(s_hdr / MTU_QUIC) if s_hdr > 0 else 0
    t_ser_hdr = (8e3 * D * s_hdr) / b_net
    t_ser_dqs = (8e3 * D * q * 704) / b_net
    t_ver = amdahl(q * T_FAL_1, 1, c, A_SIG)
    ewma = delta_slot
    lats = []
    for v in range(n_views + 30):
        arr = 1.0 / max(delta_slot, ewma)
        rho = min(0.985, rho_bg + (t_ser_hdr + 2.0 * t_ser_dqs) * arr)
        th = sum(MU_HOP * rng.lognormal(-0.5 * 0.22**2, 0.22) for _ in range(h))
        th += sum(
            t_ser_hdr + rng.gamma(2.0, max(1e-6, (t_ser_hdr * rho / (2.0 * (1.0 - rho))) / 2.0))
            for _ in range(h)
        )
        th += sim_quic_flights(rng, f_hdr, h, p_loss)
        lat = th
        for _ in range(2):
            tp = sum(MU_HOP * rng.lognormal(-0.5 * 0.22**2, 0.22) for _ in range(h))
            ts = t_ser_dqs + rng.gamma(2.0, max(1e-6, (t_ser_dqs * rho / (2.0 * (1.0 - rho))) / 2.0))
            rounds, rem = 0, q
            while rem > 0:
                dr = rng.binomial(rem, p_loss)
                if dr > 0:
                    rounds += 1
                    rem = dr
                else:
                    break
            tl = sum(TAU_RTT_HOP * rng.lognormal(-0.5 * 0.12**2, 0.12) for _ in range(rounds))
            tv = t_ver * rng.lognormal(-0.5 * 0.05**2, 0.05)
            lat += tp + ts + tl + tv
        ewma = 0.85 * ewma + 0.15 * max(delta_slot, lat)
        if v >= 30:
            lats.append(lat)
    return np.array(lats)


# ==============================================================================
# 3. THEOREM 5 FIXED-POINT-SAFE ADAPTIVE INTERIOR QUANTILE & TRIMMED MEDIAN
# ==============================================================================
def stake_weighted_trimmed_median(values, stakes, f_byz):
    order = np.argsort(values)
    v_s = np.asarray(values, dtype=float)[order]
    s_s = np.asarray(stakes, dtype=float)[order]
    total_s = s_s.sum()
    if total_s <= 2.0 * f_byz:
        raise ValueError("Telemetry quorum stake(R_e) <= 2f")
    cum = np.cumsum(s_s)
    cutoff = total_s / 2.0
    idx = int(np.searchsorted(cum, cutoff, side="right"))
    return float(v_s[min(idx, len(v_s) - 1)])


def adaptive_interior_quantile(values, stakes, f_byz, alpha_q=0.25):
    """
    Provably convex-hull-safe low quantile for Theorem 5:
      q_low(R_e) = f + alpha_q * (stake(R_e) - 2*f),  alpha_q in (0, 0.5].
    Strictly lies inside (f, stake(R_e) - f) whenever stake(R_e) > 2*f.
    """
    if not (0.0 < alpha_q <= 0.5):
        raise ValueError("alpha_q must lie in (0, 0.5]")
    order = np.argsort(values)
    v_s = np.asarray(values, dtype=float)[order]
    s_s = np.asarray(stakes, dtype=float)[order]
    total_s = s_s.sum()
    if total_s <= 2.0 * f_byz:
        raise ValueError("Telemetry quorum stake(R_e) <= 2f")
    q_low = f_byz + alpha_q * (total_s - 2.0 * f_byz)
    cum = np.cumsum(s_s)
    idx = int(np.searchsorted(cum, q_low, side="left"))
    # Strict interior safety for exact ties at boundary
    if idx < len(cum) - 1 and math.isclose(cum[idx], q_low, rel_tol=0.0, abs_tol=1e-12):
        idx += 1
    return float(v_s[min(idx, len(v_s) - 1)]), float(q_low)


def write_csv(filename, rows):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


# ==============================================================================
# 4. EXPORT ALL TABLES, FIGURE COORDINATES, DES & PROTOCOL INVARIANTS
# ==============================================================================
def main():
    # --- Table 4: Closed-loop phase map (stacked uplink tiers + vote ingress delta) ---
    t4_rows = []
    for rate_mbps in (250, 1000, 10000):
        b = rate_mbps * 1e6
        for n in (10, 50, 100, 250, 500, 750, 1000):
            q = q_n_fn(n)
            bls = solve_leader(n, b, 96 + math.ceil(n / 8), T_BLS_AGG_67 * (q / 67.0), T_BLS_VER_1)[0]
            s_ml = 2420 * q + math.ceil(n / 8)
            tv_ml = amdahl(q * T_ML_1, 1, 16, A_SIG)
            ml, f_ml, h, rho_cl, rho_open = solve_leader(n, b, s_ml, tv_ml, tv_ml)
            ml_ing = solve_leader(n, b, s_ml, tv_ml, tv_ml, include_vote_ingress=True, vote_sig_bytes=2420)[0]
            dqs_w, dqs_s, rho_dqs = solve_dqs(n, b, c=16)
            s_ae = 63283 + 40 * q + math.ceil(n / 8)
            ae = solve_leader(n, b, s_ae, 130.0, 4.60)[0]
            opt = min(("ML", ml), ("DQS-S", dqs_s), ("Aerie", ae), key=lambda x: x[1])[0]
            t4_rows.append({
                "rate_mbps": rate_mbps, "N": n, "q_N": q, "H": h, "F_ML": f_ml,
                "BLS_ms": round(bls, 1),
                "ML_ms": round(ml, 1), "ML_with_vote_ingress_ms": round(ml_ing, 1),
                "DQSW_ms": round(dqs_w, 1), "DQSS_ms": round(dqs_s, 1),
                "Aerie16T_ms": round(ae, 1),
                "rho_ML_cl": round(rho_cl, 2), "rho_ML_open": round(rho_open, 2),
                "rho_DQS_cl": round(rho_dqs, 2), "opt_final": opt,
            })
    write_csv("table4_phase_map.csv", t4_rows)

    # --- Table 5: Normalized multi-core scaling with regime-decomposed kappa_eff ---
    t5_rows = []
    for c in (2, 16, 32, 64):
        # Orthus 8K Ref. (1T ver vs hypothetical parallel ver)
        tp_o = amdahl(T_ORTHUS_8K_PRV_1T, 1, c, A_PRV_AERIE)
        tv_o_par = amdahl(T_ORTHUS_8K_VER_1T, 1, c, A_VER_PCS_32K)
        mu_o_1t = solve_leader(500, 1e9, int(109.9 * 1024), tp_o, T_ORTHUS_8K_VER_1T)[0]
        k_o_1t = kappa_eff(mu_o_1t, tp_o + T_ORTHUS_8K_VER_1T)
        mu_o_par = solve_leader(500, 1e9, int(109.9 * 1024), tp_o, tv_o_par)[0]
        k_o_par = kappa_eff(mu_o_par, tp_o + tv_o_par)
        # Aerie M4 Base
        s_ae_500 = 63283 + 40 * q_n_fn(500) + math.ceil(500 / 8)
        tp_a = amdahl(130.0, 16, c, A_PRV_AERIE)
        tv_a = amdahl(5.50, 1, c, A_VER_PCS_1K)
        mu_a = solve_leader(500, 1e9, s_ae_500, tp_a, tv_a)[0]
        k_a = kappa_eff(mu_a, tp_a + tv_a)
        # DQS-S and ML-DSA
        _, mu_ds, _ = solve_dqs(500, 1e9, c=c)
        tv_ml500 = amdahl(q_n_fn(500) * T_ML_1, 1, c, A_SIG)
        mu_ml250 = solve_leader(500, 250e6, 2420 * q_n_fn(500) + math.ceil(500 / 8), tv_ml500, tv_ml500)[0]
        tv_ml1000 = amdahl(q_n_fn(1000) * T_ML_1, 1, c, A_SIG)
        mu_ml1000 = solve_leader(1000, 1e9, 2420 * q_n_fn(1000) + math.ceil(1000 / 8), tv_ml1000, tv_ml1000)[0]
        t5_rows.append({
            "C": c,
            "orthus_1tver_prv_ms": round(tp_o, 1), "orthus_1tver_mu_ms": round(mu_o_1t, 1),
            "orthus_1tver_pto_1s": round(p_timeout(mu_o_1t, 1.0, k_o_1t), 2),
            "orthus_par_ver_ms": round(tv_o_par, 1), "orthus_par_mu_ms": round(mu_o_par, 1),
            "orthus_par_pto_05s": round(p_timeout(mu_o_par, 0.5, k_o_par), 2),
            "orthus_par_pto_1s": round(p_timeout(mu_o_par, 1.0, k_o_par), 2),
            "aerie_m4_prv_ms": round(tp_a, 1), "aerie_m4_ver_ms": round(tv_a, 2),
            "aerie_m4_mu_ms": round(mu_a, 1), "aerie_m4_kappa_eff": round(k_a, 3),
            "aerie_m4_pto_05s": round(p_timeout(mu_a, 0.5, k_a), 2),
            "dqss_mu_ms": round(mu_ds, 1), "dqss_pto_05s": round(p_timeout(mu_ds, 0.5, KAPPA_NET), 2),
            "ml500_250m_mu_ms": round(mu_ml250, 1), "ml500_250m_pto_1s": round(p_timeout(mu_ml250, 1.0, KAPPA_NET), 2),
            "ml1000_1g_mu_ms": round(mu_ml1000, 1), "ml1000_1g_pto_1s": round(p_timeout(mu_ml1000, 1.0, KAPPA_NET), 2),
        })
    # Native Xeon 2.00 GHz AVX-512 Aerie rows (batch 512)
    mu_x1 = solve_leader(500, 1e9, 83653 + math.ceil(500 / 8), T_AERIE_XEON_1T_PRV, T_AERIE_XEON_1T_VER)[0]
    k_x1 = kappa_eff(mu_x1, T_AERIE_XEON_1T_PRV + T_AERIE_XEON_1T_VER)
    mu_x2 = solve_leader(500, 1e9, 83653 + math.ceil(500 / 8), T_AERIE_XEON_2T_PRV, T_AERIE_XEON_2T_VER)[0]
    k_x2 = kappa_eff(mu_x2, T_AERIE_XEON_2T_PRV + T_AERIE_XEON_2T_VER)
    t5_rows.append({
        "C": "Xeon1T/2T",
        "orthus_1tver_prv_ms": "", "orthus_1tver_mu_ms": "", "orthus_1tver_pto_1s": "",
        "orthus_par_ver_ms": "", "orthus_par_mu_ms": "", "orthus_par_pto_05s": "", "orthus_par_pto_1s": "",
        "aerie_m4_prv_ms": f"{T_AERIE_XEON_1T_PRV}/{T_AERIE_XEON_2T_PRV}",
        "aerie_m4_ver_ms": f"{T_AERIE_XEON_1T_VER}/{T_AERIE_XEON_2T_VER}",
        "aerie_m4_mu_ms": f"{mu_x1:.1f}/{mu_x2:.1f}",
        "aerie_m4_kappa_eff": f"{k_x1:.3f}/{k_x2:.3f}",
        "aerie_m4_pto_05s": f"1.25s: {p_timeout(mu_x1, 1.25, k_x1):.2f}%/{p_timeout(mu_x2, 1.25, k_x2):.2f}%",
        "dqss_mu_ms": "", "dqss_pto_05s": "", "ml500_250m_mu_ms": "", "ml500_250m_pto_1s": "",
        "ml1000_1g_mu_ms": "", "ml1000_1g_pto_1s": "",
    })
    write_csv("table5_multicore_scaling.csv", t5_rows)

    # --- Table 6: AWCV CPU bounds & Exact Lane 2 bridge lag ---
    t6_rows = []
    for n in (100, 500, 1000):
        m_adv = D * q_n_fn(n)
        f_cnt = int((1.0 / 3.0) * n)
        t6_rows.append({
            "panel": "A_AWCV", "label": f"N={n}", "M_adv": m_adv,
            "unfilt_fal_ms": round(m_adv * T_FAL_1, 2), "unfilt_ml_ms": round(m_adv * T_ML_1, 2),
            "tier1_fal_ms": round(m_adv * T_FILT_FAL, 3), "tier1_ml_ms": round(m_adv * T_FILT_ML, 3),
            "tier2_mesh_fal_ms": round(D * T_FAL_1, 3), "tier2_mesh_ml_ms": round(D * T_ML_1, 3),
            "tier2_epoch_eqwt_fal_ms": round(f_cnt * T_FAL_1, 2),
            "tier2_epoch_eqwt_ml_ms": round(f_cnt * T_ML_1, 2),
            "t_prover_ms": "", "delta_eff_ms": "", "stride_m": "",
            "single_kmax": "", "single_lag_s": "", "pipe_kmax": "", "pipe_lag_s": "",
        })
    bridge_cfgs = [
        ("Aerie-16T_M4_paced", 130.0, 500.0),
        ("Aerie-2T_M4_paced", amdahl(130.0, 16, 2, A_PRV_AERIE), 500.0),
        ("Aerie-2T_M4_unpaced", amdahl(130.0, 16, 2, A_PRV_AERIE), 236.7),
        ("Aerie-Xeon1T_512_paced", T_AERIE_XEON_1T_PRV, 500.0),
        ("Orthus-1T_8K_paced", T_ORTHUS_8K_PRV_1T, 500.0),
        ("leanVM-M2_250_paced", 976.0, 500.0),
    ]
    for lbl, tp, d_eff in bridge_cfgs:
        m_t = max(1, math.ceil(tp / d_eff))
        t_single = ((m_t - 1) * d_eff + tp + TAU_RELAY) / 1000.0
        k_single = (m_t - 1) + math.ceil((tp + TAU_RELAY) / d_eff)
        t_pipe = (tp + TAU_RELAY) / 1000.0
        k_pipe = math.ceil((tp + TAU_RELAY) / d_eff)
        t6_rows.append({
            "panel": "B_BRIDGE_LAG", "label": lbl, "M_adv": "",
            "unfilt_fal_ms": "", "unfilt_ml_ms": "", "tier1_fal_ms": "", "tier1_ml_ms": "",
            "tier2_mesh_fal_ms": "", "tier2_mesh_ml_ms": "",
            "tier2_epoch_eqwt_fal_ms": "", "tier2_epoch_eqwt_ml_ms": "",
            "t_prover_ms": round(tp, 1), "delta_eff_ms": d_eff, "stride_m": m_t,
            "single_kmax": k_single, "single_lag_s": round(t_single, 2),
            "pipe_kmax": k_pipe, "pipe_lag_s": round(t_pipe, 2),
        })
    write_csv("table6_ops_and_bridge.csv", t6_rows)

    # --- Table 7: Header, Loss, kappa_net, and rho_bg sensitivity ---
    t7_rows = []
    q500 = q_n_fn(500)
    tv_ml500 = amdahl(q500 * T_ML_1, 1, 16, A_SIG)
    s_ml500 = 2420 * q500 + math.ceil(500 / 8)
    s_ae500 = 63283 + 40 * q500 + math.ceil(500 / 8)
    for shdr_k, pl in ((0, 0.0005), (8, 0.0005), (8, 0.005), (64, 0.005)):
        shdr = shdr_k * 1024
        mu_ml = solve_leader(500, 1e9, s_ml500, tv_ml500, tv_ml500, s_hdr=shdr, p_loss=pl)[0]
        mu_ae = solve_leader(500, 1e9, s_ae500, 130.0, 4.60, s_hdr=shdr, p_loss=pl)[0]
        dw, ds, _ = solve_dqs(500, 1e9, c=16, s_hdr=shdr, p_loss=pl)
        t7_rows.append({
            "sweep": f"hdr={shdr_k}KiB_loss={pl*100:.2f}%",
            "ML_1G": f"{mu_ml:.1f} ms (Pto1s={p_timeout(mu_ml, 1.0, KAPPA_NET):.1f}%)",
            "Aerie16_1G": f"{mu_ae:.1f} ms",
            "DQS_W_S_1G": f"{dw:.1f} / {ds:.1f} ms",
        })
    for k_n in (0.15, 0.22, 0.30):
        mu_ae = solve_leader(500, 1e9, s_ae500, 130.0, 4.60)[0]
        k_ae = kappa_eff(mu_ae, 134.6, k_net=k_n)
        _, ds, _ = solve_dqs(500, 1e9, c=16)
        ml1 = solve_leader(500, 1e9, s_ml500, tv_ml500, tv_ml500)[0]
        ml250 = solve_leader(500, 250e6, s_ml500, tv_ml500, tv_ml500)[0]
        t7_rows.append({
            "sweep": f"kappa_net={k_n:.2f}_Pto(0.5s)",
            "ML_1G": f"{p_timeout(ml1, 0.5, k_n):.2f}% / 250M:{p_timeout(ml250, 0.5, k_n):.1f}%",
            "Aerie16_1G": f"{p_timeout(mu_ae, 0.5, k_ae):.2f}% (k_eff={k_ae:.3f})",
            "DQS_W_S_1G": f"{p_timeout(ds, 0.5, k_n):.2f}%",
        })
    for rbg in (0.10, 0.25, 0.40):
        mu_ae = solve_leader(500, 1e9, s_ae500, 130.0, 4.60, rho_bg=rbg)[0]
        _, ds, _ = solve_dqs(500, 1e9, c=16, rho_bg=rbg)
        ml1 = solve_leader(500, 1e9, s_ml500, tv_ml500, tv_ml500, rho_bg=rbg)[0]
        ml250 = solve_leader(500, 250e6, s_ml500, tv_ml500, tv_ml500, rho_bg=rbg)[0]
        t7_rows.append({
            "sweep": f"rho_bg={rbg:.2f}_mean_mu",
            "ML_1G": f"{ml1:.1f} / 250M:{ml250:.1f} ms",
            "Aerie16_1G": f"{mu_ae:.1f} ms",
            "DQS_W_S_1G": f"{ds:.1f} ms",
        })
    write_csv("table7_ablations.csv", t7_rows)

    # --- Table 9: Exact wire-envelope residuals ---
    t9_rows = []
    for nrec, mode, env_b, salts_b, piop_b, pcs_b in AERIE_MEASURED_BYTES:
        upper = 63283 + 40 * (nrec if mode == "per-record" else 0)
        if mode == "common-salt":
            upper = 63283
        resid_kib = (env_b - upper) / 1024.0
        t9_rows.append({
            "batch": nrec, "salt_mode": mode, "envelope_bytes": env_b,
            "salts_bytes": salts_b, "header_piop_bytes": piop_b, "pcs_bytes": pcs_b,
            "sum_check_diff": (salts_b + piop_b + pcs_b) - env_b,
            "upper_bound_bytes": upper, "residual_kib": round(resid_kib, 2),
        })
    write_csv("table9_aerie_residuals.csv", t9_rows)

    # --- Fig. 3 exact timeout curves ---
    grid = [0.30, 0.40, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]
    curves = {
        "BLS_N100_1G": (solve_leader(100, 1e9, 96 + math.ceil(100 / 8), T_BLS_AGG_67, T_BLS_VER_1)[0], KAPPA_NET),
        "DQSW_N100_1G": (solve_dqs(100, 1e9, c=16)[0], KAPPA_NET),
        "Aerie16_M4_N500_1G": (solve_leader(500, 1e9, s_ae500, 130.0, 4.60)[0], kappa_eff(solve_leader(500, 1e9, s_ae500, 130.0, 4.60)[0], 134.6)),
        "DQSS_N500_1G": (solve_dqs(500, 1e9, c=16)[1], KAPPA_NET),
        "Aerie2T_M4_N500_1G": (solve_leader(500, 1e9, s_ae500, amdahl(130.0, 16, 2, A_PRV_AERIE), amdahl(5.5, 1, 2, A_VER_PCS_1K))[0],
                               kappa_eff(solve_leader(500, 1e9, s_ae500, amdahl(130.0, 16, 2, A_PRV_AERIE), amdahl(5.5, 1, 2, A_VER_PCS_1K))[0],
                                         amdahl(130.0, 16, 2, A_PRV_AERIE) + amdahl(5.5, 1, 2, A_VER_PCS_1K))),
        "ML_N1000_1G": (solve_leader(1000, 1e9, 2420 * q_n_fn(1000) + math.ceil(1000 / 8), amdahl(q_n_fn(1000) * T_ML_1, 1, 16, A_SIG), amdahl(q_n_fn(1000) * T_ML_1, 1, 16, A_SIG))[0], KAPPA_NET),
        "ML_N500_250M": (solve_leader(500, 250e6, s_ml500, tv_ml500, tv_ml500)[0], KAPPA_NET),
        "Aerie_Xeon1T_N500_1G": (mu_x1, k_x1),
    }
    f3_rows = []
    for dt in grid:
        r = {"delta_to_s": dt}
        for name, (mu_v, ke) in curves.items():
            r[name] = round(p_timeout(mu_v, dt, ke), 2)
        f3_rows.append(r)
    write_csv("fig3_timeout_curves.csv", f3_rows)

    # --- Table 8: DES consistency verification (11 nominal + stress + GE L_b=4) ---
    rng = np.random.default_rng(20261221)
    des_rows = []
    leader_cfgs = [
        ("BLS12-381", 100, 1e9, 96 + math.ceil(100 / 8), T_BLS_AGG_67, T_BLS_VER_1),
        ("ML-DSA-44", 100, 1e9, 2420 * 67 + math.ceil(100 / 8), amdahl(67 * T_ML_1, 1, 16, A_SIG), amdahl(67 * T_ML_1, 1, 16, A_SIG)),
        ("ML-DSA-44", 250, 250e6, 2420 * 167 + math.ceil(250 / 8), amdahl(167 * T_ML_1, 1, 16, A_SIG), amdahl(167 * T_ML_1, 1, 16, A_SIG)),
        ("ML-DSA-44", 500, 250e6, 2420 * 334 + math.ceil(500 / 8), amdahl(334 * T_ML_1, 1, 16, A_SIG), amdahl(334 * T_ML_1, 1, 16, A_SIG)),
        ("ML-DSA-44", 500, 1e9, 2420 * 334 + math.ceil(500 / 8), amdahl(334 * T_ML_1, 1, 16, A_SIG), amdahl(334 * T_ML_1, 1, 16, A_SIG)),
        ("Aerie-16T", 500, 1e9, s_ae500, 130.0, 4.60),
        ("Aerie-16T", 500, 250e6, s_ae500, 130.0, 4.60),
        ("Aerie-Xeon1T_batch512", 500, 1e9, 83653 + math.ceil(500 / 8), T_AERIE_XEON_1T_PRV, T_AERIE_XEON_1T_VER),
    ]
    apes = []
    for name, n, b, sqc, tc, tv in leader_cfgs:
        ana = solve_leader(n, b, sqc, tc, tv)[0]
        arr = run_des_leader(rng, n, b, sqc, tc, tv, n_views=600)
        ape = abs(arr.mean() - ana) / ana * 100.0
        apes.append(ape)
        ke = kappa_eff(ana, tc + tv)
        _, th_r = sla_thresholds(ke)
        des_rows.append({
            "regime": f"{name}_N{n}_{int(b/1e6)}M_Bern0.05",
            "ana_ms": round(ana, 1), "ana_p95_ms": round(ana * th_r, 1),
            "des_mean_ms": round(float(arr.mean()), 1),
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
            "p99_ms": round(float(np.percentile(arr, 99)), 1),
            "ape_pct": round(ape, 2),
        })
    for n, b in ((100, 1e9), (500, 1e9), (500, 250e6)):
        _, ana_s, _ = solve_dqs(n, b, c=16)
        arr = run_des_dqs(rng, n, b, c=16, n_views=600)
        ape = abs(arr.mean() - ana_s) / ana_s * 100.0
        apes.append(ape)
        des_rows.append({
            "regime": f"DQS-S_N{n}_{int(b/1e6)}M_Bern0.05",
            "ana_ms": round(ana_s, 1), "ana_p95_ms": round(ana_s * sla_thresholds(KAPPA_NET)[1], 1),
            "des_mean_ms": round(float(arr.mean()), 1),
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
            "p99_ms": round(float(np.percentile(arr, 99)), 1),
            "ape_pct": round(ape, 2),
        })
    # Stress loss (0.50% Bernoulli & Gilbert-Elliott L_b=4)
    for name, sqc, tc, tv in (("ML-DSA-44", s_ml500, tv_ml500, tv_ml500), ("Aerie-16T", s_ae500, 130.0, 4.60)):
        ana = solve_leader(500, 1e9, sqc, tc, tv, p_loss=0.005)[0]
        arr_b = run_des_leader(rng, 500, 1e9, sqc, tc, tv, n_views=600, p_loss=0.005, gilbert_elliott=False)
        arr_ge = run_des_leader(rng, 500, 1e9, sqc, tc, tv, n_views=600, p_loss=0.005, gilbert_elliott=True)
        for lbl, a in (("Bern0.50", arr_b), ("GE_Lb4_0.50", arr_ge)):
            des_rows.append({
                "regime": f"{name}_N500_1000M_{lbl}",
                "ana_ms": round(ana, 1), "ana_p95_ms": "",
                "des_mean_ms": round(float(a.mean()), 1),
                "p50_ms": round(float(np.percentile(a, 50)), 1),
                "p95_ms": round(float(np.percentile(a, 95)), 1),
                "p99_ms": round(float(np.percentile(a, 99)), 1),
                "ape_pct": round(abs(a.mean() - ana) / ana * 100.0, 2) if lbl == "Bern0.50" else "",
            })
    _, ana_ds05, _ = solve_dqs(500, 1e9, c=16, p_loss=0.005)
    arr_ds05 = run_des_dqs(rng, 500, 1e9, c=16, n_views=600, p_loss=0.005)
    des_rows.append({
        "regime": "DQS-S_N500_1000M_Bern0.50",
        "ana_ms": round(ana_ds05, 1), "ana_p95_ms": "",
        "des_mean_ms": round(float(arr_ds05.mean()), 1),
        "p50_ms": round(float(np.percentile(arr_ds05, 50)), 1),
        "p95_ms": round(float(np.percentile(arr_ds05, 95)), 1),
        "p99_ms": round(float(np.percentile(arr_ds05, 99)), 1),
        "ape_pct": round(abs(arr_ds05.mean() - ana_ds05) / ana_ds05 * 100.0, 2),
    })
    write_csv("table8_des_validation.csv", des_rows)

    # --- Protocol Invariant Checks (Theorem 5 counterexamples, NewView incast, AWCV, blackout) ---
    # 1. Exact SCIE-review counterexample: f=0.30, c=0.04 (3f+2c=0.98<1), S=0.61 (0.31 honest, 0.30 Byz)
    c_high_val, q_high = adaptive_interior_quantile([2, 64], [0.31, 0.30], f_byz=0.30, alpha_q=0.25)
    c_low_val, q_low = adaptive_interior_quantile([1, 32], [0.30, 0.31], f_byz=0.30, alpha_q=0.25)
    med_high = stake_weighted_trimmed_median([2, 64], [0.31, 0.30], f_byz=0.30)
    med_low = stake_weighted_trimmed_median([1, 32], [0.30, 0.31], f_byz=0.30)

    # 2. Heterogeneous fleet check (60% 32-core, 40% 2-core, f=0.20)
    het_val, het_q = adaptive_interior_quantile([2, 32], [0.40, 0.60], f_byz=0.20, alpha_q=0.25)

    # 3. DQS NewView incast reduction (digest-only 64 B vs full 667*704 B approval set at N=1000)
    full_newview_mib = (1000 * q_n_fn(1000) * 704) / (1024.0**2)
    digest_newview_kib = (1000 * 64) / 1024.0

    # 4. Theorem 4(b) PoS epoch cap under uniform s_min=1/N vs skewed s_min=1/(10N)
    s_min_skew = 1.0 / (10 * 1000)
    epoch_cap_skew_ms = math.floor(0.30 / s_min_skew) * T_FAL_1

    invariants = {
        "des_11_regime_mape_pct": round(float(np.mean(apes)), 3),
        "des_11_regime_max_ape_pct": round(float(np.max(apes)), 3),
        "theorem5_counterexample_poisoned_high": {
            "f": 0.30, "c": 0.04, "stake_R_e": 0.61, "q_low": round(q_high, 4),
            "returned_cores": c_high_val, "honest_hull": [2, 2], "inside_hull": c_high_val == 2,
            "trimmed_median": med_high,
        },
        "theorem5_counterexample_poisoned_low": {
            "f": 0.30, "c": 0.04, "stake_R_e": 0.61, "q_low": round(q_low, 4),
            "returned_cores": c_low_val, "honest_hull": [32, 32], "inside_hull": c_low_val == 32,
            "trimmed_median": med_low,
        },
        "heterogeneous_fleet_guard": {
            "distribution": "40% 2-core, 60% 32-core, f=0.20, S=1.0",
            "q_low": round(het_q, 4), "returned_cores": het_val,
            "inline_aerie_blocked": het_val < 16,
        },
        "newview_incast_N1000": {
            "full_approval_set_MiB": round(full_newview_mib, 2),
            "digest_only_64B_KiB": round(digest_newview_kib, 2),
            "reduction_factor": round((full_newview_mib * 1024.0) / digest_newview_kib, 1),
        },
        "awcv_tier2_epoch_cap_N1000": {
            "equal_weight_fal_ms": round(math.floor(0.333 * 1000) * T_FAL_1, 2),
            "equal_weight_ml_ms": round(math.floor(0.333 * 1000) * T_ML_1, 2),
            "skewed_smin_1_over_10N_f030_fal_ms": round(epoch_cap_skew_ms, 2),
        },
    }
    with open(os.path.join(OUT_DIR, "protocol_invariants.json"), "w") as f:
        json.dump(invariants, f, indent=2)
    print(f"Wrote {OUT_DIR}/protocol_invariants.json")
    print(f"SUMMARY | 11-regime DES MAPE={np.mean(apes):.2f}% (max {np.max(apes):.2f}%) | "
          f"Thm5 high={c_high_val} (pass={c_high_val==2}) low={c_low_val} (pass={c_low_val==32}) | "
          f"NewView={full_newview_mib:.1f} MiB -> {digest_newview_kib:.1f} KiB")


if __name__ == "__main__":
    main()
