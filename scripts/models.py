"""Performance models for the CPU figures: work, DRAM traffic, intensity, roofline, TTGT phase times.

All sizes are element counts of row-major double tensors (8 B per element); bytes in B, FLOP/s and B/s in any
consistent unit (the figures use GFlop/s and GB/s). Extents follow the code: ni, nj, nk, nl, for
    ilj:  A_ikj = sum_l B_ilj C_lk        ijl:  A_ijk = sum_l B_ijl C_lk
Sources: docs/math-ttgt-cpu.md (sections 4.1, 4.2), docs/math-batched-cpu.md, docs/math-direct-cpu.md (parent repo).

Traffic models ("WA" = write-allocate: a store to a line that is not in cache first reads it):
    Q_min   = 8 (S_B + S_C + S_A)          WA: 8 (S_B + S_C + 2 S_A)      every single-pass kernel; a lower bound
    Q_TTGT  = 8 (3 S_B + S_C + 3 S_A)      WA: 8 (4 S_B + S_C + 5 S_A)    ilj only; for ijl TTGT is one GEMM: Q_min
The no-WA model pairs with a bandwidth that counts 16 B per copied element (likwid copy_avx512, STREAM copy).
"""

import math

# compute-p2 (2x Xeon Gold 6448Y), from lscpu and lscpu -C in our job logs (e.g. results/tn-e8-1654468.out):
# L2 2 MiB per core, L3 60 MiB per socket, 32 cores per socket, 4 NUMA domains of 16 cores.
L2_PER_CORE = 2 * 2**20
L3_PER_SOCKET = 60 * 2**20
CORES_PER_SOCKET = 32
CORES_PER_DOMAIN = 16
BYTES = 8  # double

# Lecturer's single-core values on compute-p2 (slide 6): a sanity check, not our measurement.
SLIDE6_RMAX_GFLOPS = 23.9
SLIDE6_BS_GBS = 26.8


def parse_dims(dims):
    """'15625x2000x8x8' -> (ni, nj, nk, nl)."""
    ni, nj, nk, nl = (int(x) for x in str(dims).split("x"))
    return ni, nj, nk, nl


def sizes(ni, nj, nk, nl):
    """Element counts (S_A, S_B, S_C); the same for both specs."""
    return ni * nk * nj, ni * nl * nj, nl * nk


def flops(ni, nj, nk, nl):
    """2 ni nj nk nl: multiply and add counted separately, as in the CSV (overstates the minimum by 2nl/(2nl-1))."""
    return 2 * ni * nj * nk * nl


def q_min(ni, nj, nk, nl, wa=False):
    """Compulsory DRAM traffic in bytes: read B and C, write A once (plus one read of A with write-allocate)."""
    s_a, s_b, s_c = sizes(ni, nj, nk, nl)
    return BYTES * (s_b + s_c + s_a + (s_a if wa else 0))


def q_ttgt_phases(ni, nj, nk, nl, spec="ilj", wa=False):
    """Bytes per TTGT phase, assuming nothing survives in cache from one phase to the next (math-ttgt-cpu 4.1).

    transpose_B reads B and writes B' (16 S_B, WA 24 S_B); the GEMM reads B', C and writes A' (= Q_min);
    transpose_A reads A' and writes A (16 S_A, WA 24 S_A). For ijl only the GEMM runs.
    """
    s_a, s_b, _ = sizes(ni, nj, nk, nl)
    per_element = 24 if wa else 16
    gemm = q_min(ni, nj, nk, nl, wa)
    if spec == "ijl":
        return {"transpose_B": 0, "gemm": gemm, "transpose_A": 0}
    return {"transpose_B": per_element * s_b, "gemm": gemm, "transpose_A": per_element * s_a}


def q_model(backend, ni, nj, nk, nl, spec="ilj", wa=False):
    """Model traffic of a backend: Q_TTGT for ttgt-* (sum of the phases), Q_min for every other backend."""
    if backend.startswith("ttgt"):
        return sum(q_ttgt_phases(ni, nj, nk, nl, spec, wa).values())
    return q_min(ni, nj, nk, nl, wa)


def intensity(backend, ni, nj, nk, nl, spec="ilj", wa=False):
    """Operational intensity F / Q in FLOP/B (rank sweep: about r/8 for Q_min, r/24 for TTGT; WA r/12, r/36)."""
    return flops(ni, nj, nk, nl) / q_model(backend, ni, nj, nk, nl, spec, wa)


def time_single_pass(ni, nj, nk, nl, peak, bandwidth, wa=False):
    """Roofline time of a single-pass kernel (Direct, batched): max(F / P, Q_min / b).

    With measured (median) P and b this is a model, not a strict bound: a kernel can beat a median ceiling by a few
    per cent (e1 batched-cpu at r = 12 does, by about 5%).
    """
    return max(flops(ni, nj, nk, nl) / peak, q_min(ni, nj, nk, nl, wa) / bandwidth)


def time_ttgt_phases(ni, nj, nk, nl, peak, bandwidth, spec="ilj", wa=False):
    """Per-phase time model of TTGT (math-ttgt-cpu 4.2): transposes at bandwidth, GEMM at max(F/P, Q_G/b).

    The phases are separated by the end of a parallel region, so the times add; this is tighter than one
    roofline with the aggregate intensity. Returns a dict with the three phase times.
    """
    q = q_ttgt_phases(ni, nj, nk, nl, spec, wa)
    return {
        "transpose_B": q["transpose_B"] / bandwidth,
        "gemm": max(flops(ni, nj, nk, nl) / peak, q["gemm"] / bandwidth),
        "transpose_A": q["transpose_A"] / bandwidth,
    }


def time_model(backend, ni, nj, nk, nl, peak, bandwidth, spec="ilj", wa=False):
    """Model time of a backend: sum of the TTGT phases, or the single-pass bound."""
    if backend.startswith("ttgt"):
        return sum(time_ttgt_phases(ni, nj, nk, nl, peak, bandwidth, spec, wa).values())
    return time_single_pass(ni, nj, nk, nl, peak, bandwidth, wa)


def transpose_gemm_ratio(beta, nk, nl, wa=False):
    """(T_TB + T_TA) / (F / P) when the GEMM is compute-bound: 8 beta (1/nk + 1/nl), WA 12 beta (...).

    beta = P / b in FLOP/B. For the rank sweep (nk = nl = r) this is 16 beta / r (WA 24 beta / r).
    """
    return (12 if wa else 8) * beta * (1 / nk + 1 / nl)


def sockets_used(p):
    """Sockets touched by p threads with OMP_PROC_BIND=close (cores are numbered socket by socket)."""
    return max(1, math.ceil(p / CORES_PER_SOCKET))


def reachable_cache(p):
    """Bytes of L2 + L3 that p threads (close binding) can use: their own L2s and the L3 of every socket touched.

    One thread is credited with its whole socket's L3 (60 MiB), the larger of the two readings of sub-NUMA
    clustering, so the DRAM-resident test below is the stricter one.
    """
    return p * L2_PER_CORE + sockets_used(p) * L3_PER_SOCKET


def working_set(ni, nj, nk, nl):
    """Bytes of A, B and C (TTGT's copies B' and A' not counted)."""
    return BYTES * sum(sizes(ni, nj, nk, nl))


def dram_resident(ni, nj, nk, nl, p, factor=8):
    """Benchmark plan rule 6: the working set is at least `factor` times the caches the threads can reach."""
    return working_set(ni, nj, nk, nl) >= factor * reachable_cache(p)


def cubic_crossing(cache_bytes):
    """Cubic N at which A + B (16 N^3 B) equals a cache size."""
    return (cache_bytes / 16) ** (1 / 3)
