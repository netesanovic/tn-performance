#!/usr/bin/env python3
"""Core loader, Roofline model, and CLI summary for GPU benchmarks (G0, G1, G2, clocks)."""

import argparse
import glob
import os
import numpy as np
import pandas as pd


def find_csv(results_dir: str, prefix: str, job_id: str | None = None) -> str:
    pattern = os.path.join(
        results_dir,
        f"{prefix}-*-{job_id}.csv" if job_id else f"{prefix}-*.csv",
    )
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not matches:
        raise FileNotFoundError(f"No CSV matching {pattern}")
    return matches[-1]


def parse_dims(df: pd.DataFrame) -> pd.DataFrame:
    dims = df["dims"].str.split("x", expand=True).astype(int)
    dims.columns = ["ni", "nj", "nk", "nl"]
    out = pd.concat([df, dims], axis=1)
    if "case" in out.columns and "spec" not in out.columns:
        out["spec"] = out["case"]
    return out


def load_bench_csv(path: str) -> pd.DataFrame:
    """Load a tn_bench GPU CSV and aggregate repetitions into median/min/max metrics."""
    df = parse_dims(pd.read_csv(path))
    group_cols = ["backend", "spec", "dims", "ni", "nj", "nk", "nl", "flops"]
    agg = df.groupby(group_cols, as_index=False).agg(
        t_med=("total_s", "median"),
        t_min=("total_s", "min"),
        t_max=("total_s", "max"),
        upload_med=("upload_s", "median"),
        download_med=("download_s", "median"),
        t_trans_B=("transpose_B_s", "median"),
        t_gemm=("gemm_s", "median"),
        t_trans_A=("transpose_A_s", "median"),
        reps=("total_s", "count"),
    )
    agg["gflops"] = agg["flops"] / agg["t_med"] / 1e9
    agg["gflops_lo"] = agg["flops"] / agg["t_max"] / 1e9
    agg["gflops_hi"] = agg["flops"] / agg["t_min"] / 1e9
    return agg


def gpu_traffic_bytes(backend: str, ni, nj, nk, nl, spec: str = "ilj") -> np.ndarray:
    """Modeled HBM traffic in bytes (streaming stores, no write-allocate)."""
    b_bytes = 8.0 * ni * nj * nl
    c_bytes = 8.0 * nl * nk
    a_bytes = 8.0 * ni * nj * nk
    if backend == "ttgt-gpu" and spec == "ilj":
        return 3.0 * b_bytes + c_bytes + 3.0 * a_bytes
    return b_bytes + c_bytes + a_bytes


def gpu_intensity(backend: str, ni, nj, nk, nl, spec: str = "ilj") -> np.ndarray:
    """Analytical operational intensity W / Q in FLOP/byte."""
    flops = 2.0 * ni * nj * nk * nl
    return flops / gpu_traffic_bytes(backend, ni, nj, nk, nl, spec)


def roofline_bound(intensity, b_hbm_gbs: float, p_peak_gflops: float) -> np.ndarray:
    return np.minimum(p_peak_gflops, b_hbm_gbs * np.asarray(intensity, dtype=float))


def load_gpu_ceilings(results_dir: str, job_id: str | None = None) -> dict:
    """Extract empirical HBM bandwidth, FP64 FMA peak, and FP64 Tensor Core DGEMM peak."""
    ceil_path = find_csv(results_dir, "ceil-gpu", job_id)
    g0_path = find_csv(results_dir, "g0", job_id)

    cdf = pd.read_csv(ceil_path)
    max_mb = cdf.loc[cdf["kernel"] != "fma", "size_mb"].max()
    hbm = cdf[(cdf["kernel"] != "fma") & (cdf["size_mb"] == max_mb)]
    bw_by_kernel = hbm.groupby("kernel")["gb_s"].median().to_dict()

    b_hbm = float(bw_by_kernel.get("triad", max(bw_by_kernel.values())))
    p_fma = float(cdf.loc[cdf["kernel"] == "fma", "gflops"].median())

    g0 = load_bench_csv(g0_path)
    p_dgemm = float(g0["gflops"].max())

    return {
        "ceil_path": ceil_path,
        "g0_path": g0_path,
        "max_mb": int(max_mb),
        "b_hbm_gbs": b_hbm,
        "bw_by_kernel": bw_by_kernel,
        "p_fma_gflops": p_fma,
        "p_dgemm_gflops": p_dgemm,
        "ridge_fma": p_fma / b_hbm,
        "ridge_dgemm": p_dgemm / b_hbm,
    }


def load_clocks_csv(path: str) -> pd.DataFrame:
    """Load nvidia-smi clock/power/temperature log and strip units."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"].str.strip(), format="%Y/%m/%d %H:%M:%S.%f")
    df["elapsed_s"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    df["sm_mhz"] = df["clocks.current.sm [MHz]"].astype(str).str.replace(" MHz", "", regex=False).astype(float)
    df["mem_mhz"] = df["clocks.current.memory [MHz]"].astype(str).str.replace(" MHz", "", regex=False).astype(float)
    df["power_w"] = df["power.draw [W]"].astype(str).str.replace(" W", "", regex=False).astype(float)
    df["temp_c"] = df["temperature.gpu"].astype(float)
    df["util_pct"] = df["utilization.gpu [%]"].astype(str).str.replace(" %", "", regex=False).astype(float)
    return df


def print_summary(results_dir: str, job_id: str | None = None) -> None:
    c = load_gpu_ceilings(results_dir, job_id)
    print("=== Empirical GPU Ceilings (G0) ===")
    for k, v in sorted(c["bw_by_kernel"].items()):
        print(f"  HBM {k:<6s} ({c['max_mb']} MB) : {v:8.2f} GB/s")
    print(f"  P_FMA (CUDA)        : {c['p_fma_gflops']/1e3:8.2f} TFLOP/s  (ridge I* = {c['ridge_fma']:.2f} FLOP/B)")
    print(f"  P_DGEMM (TC)        : {c['p_dgemm_gflops']/1e3:8.2f} TFLOP/s  (ridge I* = {c['ridge_dgemm']:.2f} FLOP/B)")

    for label, prefix, dim_col in [("G1 Rank Sweep", "g1", "nk"), ("G2 Cubic Sweep", "g2", "ni")]:
        df = load_bench_csv(find_csv(results_dir, prefix, job_id))
        df["intensity"] = [
            gpu_intensity(r.backend, r.ni, r.nj, r.nk, r.nl, r.spec) for r in df.itertuples()
        ]
        peak_ref = np.where(df["backend"] == "direct-gpu", c["p_fma_gflops"], c["p_dgemm_gflops"])
        df["pct_roof"] = 100.0 * df["gflops"] / roofline_bound(df["intensity"], c["b_hbm_gbs"], peak_ref)
        idx = df.groupby(["spec", "backend"])["gflops"].idxmax()
        print(f"\n=== {label} Peak by Backend & Layout ===")
        cols = ["spec", "backend", dim_col, "gflops", "intensity", "pct_roof"]
        print(df.loc[idx, cols].sort_values(["spec", "gflops"], ascending=[True, False]).to_string(index=False))

    clk = load_clocks_csv(find_csv(results_dir, "clocks", job_id))
    print("\n=== GPU Clocks & Thermals ===")
    print(f"  Duration : {clk['elapsed_s'].max():.1f} s ({len(clk)} samples)")
    print(f"  SM clock : min={clk['sm_mhz'].min():.0f}, median={clk['sm_mhz'].median():.0f}, max={clk['sm_mhz'].max():.0f} MHz")
    print(f"  Mem clock: min={clk['mem_mhz'].min():.0f}, median={clk['mem_mhz'].median():.0f}, max={clk['mem_mhz'].max():.0f} MHz")
    print(f"  Power    : min={clk['power_w'].min():.1f}, median={clk['power_w'].median():.1f}, max={clk['power_w'].max():.1f} W")
    print(f"  Temp     : min={clk['temp_c'].min():.1f}, median={clk['temp_c'].median():.1f}, max={clk['temp_c'].max():.1f} C")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--job-id", default=None)
    args = ap.parse_args()
    print_summary(args.results_dir, args.job_id)