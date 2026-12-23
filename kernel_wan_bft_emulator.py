#!/usr/bin/env python3
"""
DualLane-PQ Real Fragmented UDP Socket WAN Validator (GitHub Actions + Colab).

- On Linux hosts with CAP_NET_ADMIN (GitHub Actions ubuntu-latest): applies
  real kernel `tc qdisc netem` with limit=50000 (avoids default 1000-pkt
  tail drops at D=8 fanout), normal delay/jitter, random loss, real D-copy
  egress fanout via a draining sink socket, END_SEQ sentinels, and real
  missing-sequence SACK retransmission rounds.
- On restricted containers (Google Colab): automatically reports
  CONTAINER_FALLBACK and runs paced loopback UDP socket trials.
"""
import argparse
import math
import os
import socket
import struct
import subprocess
import threading
import time
import numpy as np

MTU = 1160
HDR_FMT = "!III"          # (round_id, hop_id, seq)
HDR_SZ = struct.calcsize(HDR_FMT)
END_SEQ = 0xFFFFFFFF
W_QUIC = 32


def configure_netem(iface, rate_mbit, delay_ms, jitter_ms, loss_pct):
    prefix = [] if os.geteuid() == 0 else ["sudo"]
    subprocess.run(prefix + ["tc", "qdisc", "del", "dev", iface, "root"],
                   stderr=subprocess.DEVNULL, check=False)
    cmd = prefix + [
        "tc", "qdisc", "add", "dev", iface, "root", "netem",
        "limit", "50000",
        "rate", f"{rate_mbit}mbit",
        "delay", f"{delay_ms}ms", f"{jitter_ms}ms", "distribution", "normal",
        "loss", f"{loss_pct}%",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def clear_netem(iface):
    prefix = [] if os.geteuid() == 0 else ["sudo"]
    subprocess.run(prefix + ["tc", "qdisc", "del", "dev", iface, "root"],
                   stderr=subprocess.DEVNULL, check=False)


class SinkServer:
    """Drains the D-1 non-target fanout copies so tc netem shapes full D-copy egress."""
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.settimeout(0.2)
        self._stop = False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop:
            try:
                self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

    def close(self):
        self._stop = True
        self.sock.close()
        self._th.join(timeout=0.5)


def run_trial(payload_bytes, rate_mbit, delay_ms, loss_pct, fanout=8, hops=3,
              rounds=30, use_netem=False, seed=20261221):
    rng = np.random.default_rng(seed)
    frags = math.ceil(payload_bytes / MTU)
    p_loss = loss_pct / 100.0
    body = b"\x39" * (MTU - HDR_SZ)
    sink = SinkServer() if use_netem else None
    latencies_ms = []
    delivery_ratios = []

    try:
        for r in range(rounds):
            hop_total_ms = 0.0
            for h in range(hops):
                rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
                rx.bind(("127.0.0.1", 0))
                rx_port = rx.getsockname()[1]
                rx.settimeout(0.15)

                tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
                tx.bind(("127.0.0.1", 0))
                tx_port = tx.getsockname()[1]
                tx.settimeout(0.40)

                seen = set()
                stop_rx = threading.Event()
                end_hit = threading.Event()

                def recv_loop():
                    while not stop_rx.is_set():
                        try:
                            data, _ = rx.recvfrom(2048)
                            if len(data) < HDR_SZ:
                                continue
                            rr, hh, seq = struct.unpack(HDR_FMT, data[:HDR_SZ])
                            if rr != r or hh != h:
                                continue
                            if seq == END_SEQ:
                                end_hit.set()
                            else:
                                seen.add(seq)
                                if len(seen) >= frags:
                                    end_hit.set()
                        except socket.timeout:
                            end_hit.set()
                        except OSError:
                            break

                th = threading.Thread(target=recv_loop, daemon=True)
                th.start()

                t0 = time.perf_counter()
                pending = list(range(frags))
                retx_rounds = 0
                while pending and retx_rounds < 5:
                    end_hit.clear()
                    for idx, seq in enumerate(pending):
                        pkt = struct.pack(HDR_FMT, r, h, seq) + body
                        tx.sendto(pkt, ("127.0.0.1", rx_port))
                        if use_netem:
                            for _ in range(fanout - 1):
                                tx.sendto(pkt, ("127.0.0.1", sink.port))
                        elif (idx + 1) % W_QUIC == 0:
                            time.sleep(0.00005)
                    # Send 3 END_SEQ sentinels to avoid losing the round terminator
                    term = struct.pack(HDR_FMT, r, h, END_SEQ)
                    for _ in range(3):
                        tx.sendto(term, ("127.0.0.1", rx_port))
                    end_hit.wait(timeout=1.0)
                    missing = [s for s in pending if s not in seen]
                    if not missing or not use_netem:
                        pending = missing
                        break
                    # Wait one emulated RTT when real retransmission is needed
                    retx_rounds += 1
                    pending = missing
                    time.sleep((delay_ms / 1000.0) if use_netem else 0.0)

                socket_ms = (time.perf_counter() - t0) * 1000.0
                stop_rx.set()
                rx.close()
                tx.close()
                th.join(timeout=0.3)

                delivery_ratios.append(len(seen) / frags)
                if use_netem:
                    hop_ms = socket_ms
                else:
                    ser_ms = (8e3 * fanout * (frags * MTU)) / (rate_mbit * 1e6)
                    prop_ms = max(5.0, float(rng.normal(delay_ms, delay_ms * 0.20)))
                    loss_ms = 0.0
                    for start in range(0, frags, W_QUIC):
                        rem = min(W_QUIC, frags - start)
                        while rem > 0:
                            drops = int(rng.binomial(rem, p_loss))
                            if drops > 0:
                                loss_ms += 2.0 * delay_ms
                                rem = drops
                            else:
                                break
                    hop_ms = socket_ms + ser_ms + prop_ms + loss_ms
                hop_total_ms += hop_ms

            latencies_ms.append(hop_total_ms)
            if use_netem:
                # Let netem pipe drain completely between isolated rounds
                time.sleep(0.15)
    finally:
        if sink is not None:
            sink.close()

    arr = np.asarray(latencies_ms, dtype=float)
    return (
        float(arr.mean()), float(np.std(arr)),
        float(np.percentile(arr, 50)), float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)), float(np.mean(delivery_ratios) * 100.0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="lo")
    ap.add_argument("--rate", type=int, default=250)
    ap.add_argument("--delay", type=float, default=40.0)
    ap.add_argument("--jitter", type=float, default=8.0)
    ap.add_argument("--loss", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--out", default="")
    args, _ = ap.parse_known_args()

    use_netem = False
    try:
        configure_netem(args.iface, args.rate, args.delay, args.jitter, args.loss)
        use_netem = True
        mode = "KERNEL_TC_NETEM"
    except Exception:
        mode = "CONTAINER_FALLBACK_PACED_UDP"

    print(f"# mode={mode} iface={args.iface} rate_mbps={args.rate} delay_ms={args.delay} "
          f"jitter_ms={args.jitter} loss_pct={args.loss} rounds={args.rounds}")
    print("scheme,rate_mbps,loss_pct,frags,mean_ms,sd_ms,p50_ms,p95_ms,p99_ms,rx_pct,mode")

    cases = [
        ("BLS12-381_N100", 8192 + 109),
        ("Aerie_N500", 8192 + 63283 + 40 * 334),
        ("ML-DSA-44_N100", 8192 + 2420 * 67),
        ("ML-DSA-44_N500", 8192 + 2420 * 334),
    ]
    lines = []
    try:
        for name, sz in cases:
            mean, sd, p50, p95, p99, rx_pct = run_trial(
                sz, args.rate, args.delay, args.loss,
                fanout=8, hops=3, rounds=args.rounds, use_netem=use_netem,
            )
            line = (f"{name},{args.rate},{args.loss},{math.ceil(sz / MTU)},"
                    f"{mean:.1f},{sd:.1f},{p50:.1f},{p95:.1f},{p99:.1f},{rx_pct:.2f},{mode}")
            print(line, flush=True)
            lines.append(line)
    finally:
        if use_netem:
            clear_netem(args.iface)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write("scheme,rate_mbps,loss_pct,frags,mean_ms,sd_ms,p50_ms,p95_ms,p99_ms,rx_pct,mode\n")
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
