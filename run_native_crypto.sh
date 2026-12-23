#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="$(pwd)/bench_results"
WORK_DIR="$(pwd)/bench_work"
mkdir -p "$OUT_DIR" "$WORK_DIR"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

echo "=== 1. HARDWARE, OS & COMPILER PROVENANCE ==="
{
  lscpu || true
  echo "---"
  uname -a
  free -h
  gcc --version | head -n 1
} > "$OUT_DIR/hardware_info.txt"
head -n 22 "$OUT_DIR/hardware_info.txt"

$SUDO apt-get update -qq >/dev/null
$SUDO apt-get install -y -qq build-essential clang cmake ninja-build git pkg-config libssl-dev >/dev/null

cd "$WORK_DIR"

echo "=== 2. blst BLS12-381 BENCHMARK (500 runs, q=67 & q=334) ==="
if [ ! -d blst ]; then
  git clone --depth 1 https://github.com/supranational/blst.git
fi
echo "blst_rev=$(git -C blst rev-parse HEAD)" >> "$OUT_DIR/hardware_info.txt"
(cd blst && ./build.sh >/dev/null)

cat << 'EOF' > bench_blst.c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "blst/bindings/blst.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}
static void run_q(int q, int runs) {
    const uint8_t dst[] = "BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";
    const uint8_t msg[32] = {0x42};
    blst_p1 *pks = malloc(sizeof(blst_p1) * q);
    blst_p2 *sigs = malloc(sizeof(blst_p2) * q);
    for (int i = 0; i < q; i++) {
        uint8_t ikm[32];
        memset(ikm, (uint8_t)(i + 1), 32);
        ikm[0] = (uint8_t)(i & 0xff); ikm[1] = (uint8_t)(i >> 8);
        blst_scalar sk;
        blst_keygen(&sk, ikm, 32, NULL, 0);
        blst_sk_to_pk_in_g1(&pks[i], &sk);
        blst_p2 h;
        blst_hash_to_g2(&h, msg, 32, dst, sizeof(dst) - 1, NULL, 0);
        blst_sign_pk_in_g1(&sigs[i], &h, &sk);
    }
    double *t_agg = malloc(sizeof(double) * runs);
    double *t_ver = malloc(sizeof(double) * runs);
    blst_p1_affine agg_pk_aff;
    blst_p2_affine agg_sig_aff;
    for (int r = 0; r < runs; r++) {
        double t0 = now_ms();
        blst_p1 agg_pk = pks[0];
        blst_p2 agg_sig = sigs[0];
        for (int i = 1; i < q; i++) {
            blst_p1_add_or_double(&agg_pk, &agg_pk, &pks[i]);
            blst_p2_add_or_double(&agg_sig, &agg_sig, &sigs[i]);
        }
        blst_p1_to_affine(&agg_pk_aff, &agg_pk);
        blst_p2_to_affine(&agg_sig_aff, &agg_sig);
        t_agg[r] = now_ms() - t0;

        double v0 = now_ms();
        if (blst_core_verify_pk_in_g1(&agg_pk_aff, &agg_sig_aff, 1, msg, 32, dst, sizeof(dst) - 1, NULL, 0) != BLST_SUCCESS) abort();
        t_ver[r] = now_ms() - v0;
    }
    qsort(t_agg, runs, sizeof(double), cmp_d);
    qsort(t_ver, runs, sizeof(double), cmp_d);
    double sa = 0, sv = 0, sva = 0;
    for (int i = 0; i < runs; i++) { sa += t_agg[i]; sv += t_ver[i]; }
    double vm = sv / runs;
    for (int i = 0; i < runs; i++) sva += (t_ver[i] - vm) * (t_ver[i] - vm);
    printf("blst_min_pk,q=%d,runs=%d,agg_mean_ms=%.3f,agg_p50_ms=%.3f,ver_mean_ms=%.3f,ver_sd_ms=%.3f,ver_p50_ms=%.3f,ver_p99_ms=%.3f\n",
           q, runs, sa/runs, t_agg[runs/2], vm, sqrt(sva/runs), t_ver[runs/2], t_ver[(int)(runs*0.99)]);
    free(pks); free(sigs); free(t_agg); free(t_ver);
}
int main(void) {
    run_q(67, 500);
    run_q(334, 500);
    return 0;
}
EOF
gcc -O3 -march=native bench_blst.c blst/libblst.a -lm -o bench_blst
./bench_blst | tee "$OUT_DIR/blst_verify.csv"

echo "=== 3. liboqs 0.17.0 + TIER-1 AWCV FILTERS (LOGS AVX2 CMAKE FLAGS) ==="
if [ ! -d liboqs ]; then
  git clone --depth 1 --branch 0.17.0 https://github.com/open-quantum-safe/liboqs.git
fi
echo "liboqs_rev=$(git -C liboqs rev-parse HEAD)" >> "$OUT_DIR/hardware_info.txt"
cmake -S liboqs -B liboqs/build -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOQS_BUILD_ONLY_LIB=ON \
  -DOQS_USE_OPENSSL=OFF > "$OUT_DIR/liboqs_cmake_config.log" 2>&1
grep -E "OQS_ENABLE_SIG_falcon|OQS_ENABLE_SIG_ml_dsa|AVX2|OQS_OPT_TARGET" \
  liboqs/build/CMakeCache.txt > "$OUT_DIR/liboqs_cmake_flags.txt" || true
cmake --build liboqs/build -j"$(nproc)" >/dev/null

cat << 'EOF' > bench_oqs_awcv.c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <oqs/oqs.h>

static int cmp_d(const void *a, const void *b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
static int tier1_falcon_check(const uint8_t *sig, size_t len) {
    if (len != 666 || sig[0] != 0x39) return 0;
    uint8_t acc = 0;
    for (int i = 1; i <= 40; i++) acc |= sig[i];
    return acc != 0;
}
static int tier1_mldsa44_check(const uint8_t *sig, size_t len) {
    if (len != 2420) return 0;
    const int32_t bound = (1 << 17) - 78;
    const uint8_t *z = sig + 32;
    for (int i = 0; i < 1024; i += 4) {
        const uint8_t *p = z + (i / 4) * 9;
        uint32_t c0 = ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | (((uint32_t)p[2] & 0x03) << 16);
        uint32_t c1 = ((uint32_t)p[2] >> 2) | ((uint32_t)p[3] << 6) | (((uint32_t)p[4] & 0x0F) << 14);
        uint32_t c2 = ((uint32_t)p[4] >> 4) | ((uint32_t)p[5] << 4) | (((uint32_t)p[6] & 0x3F) << 12);
        uint32_t c3 = ((uint32_t)p[6] >> 6) | ((uint32_t)p[7] << 2) | ((uint32_t)p[8] << 10);
        int32_t v[4] = {(1<<17)-(int32_t)c0, (1<<17)-(int32_t)c1, (1<<17)-(int32_t)c2, (1<<17)-(int32_t)c3};
        for (int j = 0; j < 4; j++) if (v[j] >= bound || v[j] <= -bound) return 0;
    }
    const uint8_t *h = sig + 32 + 2304;
    int prev = 0;
    for (int k = 0; k < 4; k++) {
        int cur = h[80 + k];
        if (cur < prev || cur > 80) return 0;
        for (int j = prev + 1; j < cur; j++) if (h[j] <= h[j - 1]) return 0;
        prev = cur;
    }
    for (int j = prev; j < 80; j++) if (h[j] != 0) return 0;
    return 1;
}
static void bench_sig(const char *alg, int runs) {
    OQS_SIG *sig = OQS_SIG_new(alg);
    uint8_t *pk = malloc(sig->length_public_key);
    uint8_t *sk = malloc(sig->length_secret_key);
    uint8_t *sm = malloc(sig->length_signature);
    uint8_t msg[32] = {0x42};
    size_t smlen = 0;
    OQS_SIG_keypair(sig, pk, sk);
    OQS_SIG_sign(sig, sm, &smlen, msg, 32, sk);
    double *t = malloc(sizeof(double) * runs);
    for (int i = 0; i < 50; i++) OQS_SIG_verify(sig, msg, 32, sm, smlen, pk);
    for (int i = 0; i < runs; i++) {
        double t0 = now_us();
        if (OQS_SIG_verify(sig, msg, 32, sm, smlen, pk) != OQS_SUCCESS) abort();
        t[i] = now_us() - t0;
    }
    double sum = 0, sq = 0;
    for (int i = 0; i < runs; i++) sum += t[i];
    double mean = sum / runs;
    for (int i = 0; i < runs; i++) sq += (t[i] - mean) * (t[i] - mean);
    qsort(t, runs, sizeof(double), cmp_d);
    printf("%s,runs=%d,bytes=%zu,mean_us=%.3f,sd_us=%.3f,p50_us=%.3f,p95_us=%.3f,p99_us=%.3f\n",
           alg, runs, smlen, mean, sqrt(sq/runs), t[runs/2], t[(int)(runs*0.95)], t[(int)(runs*0.99)]);

    volatile int sink = 0;
    int iters = 100000;
    double f0 = now_us();
    for (int i = 0; i < iters; i++) {
        sink += (smlen == 666) ? tier1_falcon_check(sm, smlen) : tier1_mldsa44_check(sm, smlen);
    }
    double f_us = (now_us() - f0) / iters;
    printf("%s_tier1_filter,iters=%d,mean_us=%.5f,speedup_vs_verify=%.1fx,sink=%d\n",
           alg, iters, f_us, mean / f_us, sink);
    free(t); free(pk); free(sk); free(sm); OQS_SIG_free(sig);
}
int main(void) {
    OQS_init();
    bench_sig(OQS_SIG_alg_ml_dsa_44, 1000);
    bench_sig(OQS_SIG_alg_falcon_padded_512, 1000);
    OQS_destroy();
    return 0;
}
EOF
gcc -O3 -march=native bench_oqs_awcv.c -Iliboqs/build/include liboqs/build/lib/liboqs.a -lm -o bench_oqs_awcv
./bench_oqs_awcv | tee "$OUT_DIR/liboqs_avx_awcv.csv"

echo "=== 4. ICE LAKE+ / ZEN 4 AVX-512 ORTHUS (lazer-crypto/labrador) ==="
ORTHUS_LOG="$OUT_DIR/orthus_avx512_sweep.log"
: > "$ORTHUS_LOG"

if grep -q "avx512vbmi" /proc/cpuinfo && grep -qE "avx512_?vnni" /proc/cpuinfo && grep -q "vaes" /proc/cpuinfo; then
  echo "AVX-512 VBMI + VNNI + VAES detected! Building lazer-crypto/labrador..." | tee -a "$ORTHUS_LOG"
  if [ ! -d labrador ]; then
    git clone --depth 1 https://github.com/lazer-crypto/labrador.git
  fi
  echo "labrador_rev=$(git -C labrador rev-parse HEAD)" >> "$OUT_DIR/hardware_info.txt"

  pushd labrador >/dev/null
  echo "--- REPO STRUCTURE ---" | tee -a "$ORTHUS_LOG"
  ls -la | tee -a "$ORTHUS_LOG"
  grep -nE "SIGS|aggsig|orthus" Makefile aggsig.c 2>/dev/null | head -n 30 | tee -a "$ORTHUS_LOG" || true

  if [ -d Falcon-impl-20211101 ]; then
    (cd Falcon-impl-20211101 && make clean >/dev/null 2>&1 || true && make falcon_static.a 2>&1) | tail -n 15 | tee -a "$ORTHUS_LOG" || true
  fi

  echo ">>> ORTHUS DEFAULT aggsig BUILD & RUN <<<" | tee -a "$ORTHUS_LOG"
  (make clean >/dev/null 2>&1 || true; make aggsig TIMING=1 2>&1) | tail -n 20 | tee -a "$ORTHUS_LOG" || true
  if [ -x ./aggsig ]; then
    /usr/bin/time -v ./aggsig 2>&1 | tee -a "$ORTHUS_LOG" || true
  fi

  if [ -f aggsig.c ] && grep -qE "(#define[[:space:]]+SIGS[[:space:]]+|SIGS[[:space:]]*=[[:space:]]*)[0-9]+" aggsig.c; then
    cp aggsig.c aggsig.c.bak
    for S in 64 128 256 512 1024; do
      echo ">>> ORTHUS AVX-512 SIGS=$S <<<" | tee -a "$ORTHUS_LOG"
      cp aggsig.c.bak aggsig.c
      sed -i -E "s/(#define[[:space:]]+SIGS[[:space:]]+|SIGS[[:space:]]*=[[:space:]]*)[0-9]+/\1$S/" aggsig.c
      make clean >/dev/null 2>&1 || true
      if make aggsig TIMING=1 >> "$ORTHUS_LOG" 2>&1; then
        for RUN in 1 2 3; do
          echo "--- SIGS=$S RUN=$RUN ---" | tee -a "$ORTHUS_LOG"
          ./aggsig 2>&1 | tee -a "$ORTHUS_LOG" || true
        done
      else
        echo "Build failed for SIGS=$S" | tee -a "$ORTHUS_LOG"
      fi
    done
    mv aggsig.c.bak aggsig.c
  fi
  popd >/dev/null
else
  echo "Host lacks avx512vbmi + avx512_vnni + vaes; Orthus C build skipped cleanly." | tee -a "$ORTHUS_LOG"
fi
