"""F12 (CPU part): measured ceilings of e0 against the lecturer's slide-6 values; prints a LaTeX table.

Writes figures/table_ceilings_cpu.tex and prints it. Medians over the repetitions. likwid-bench reports MByte/s
(1e6 B/s) as it counts bytes (copy: 16 B per element, no write-allocate read); copy / copy_mem compares ordinary with
non-temporal stores (benchmark plan, E0 write-allocate test).
"""

import tnplot
import models


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    c = tnplot.Ceilings(args.jobs)
    lk = c.likwid

    def med(kernel, wg, unit="MByte/s"):
        d = lk[(lk["kernel"] == kernel) & (lk["unit"] == unit) & (lk["workgroups"].str.strip() == wg)]
        if d.empty:
            raise SystemExit(f"no likwid result for {kernel} {wg} ({unit})")
        return d["value"].median() / 1e3

    ps = [1, 16, 32, 64]
    rows = []
    for kernel, label in (("load_avx512", "read (load)"), ("copy_avx512", "copy, 16 B/element"),
                          ("copy_mem_avx512", "copy, non-temporal stores"), ("stream_avx512", "triad")):
        rows.append((f"{label} [GB/s]", [f"{c.bandwidth(p, kernel):.1f}" for p in ps]))
    rows.append(("copy / copy non-temporal", [f"{c.bandwidth(p) / c.bandwidth(p, 'copy_mem_avx512'):.2f}"
                                              for p in ps]))
    rows.append(("FMA peak (peakflops) [GFlop/s]", [f"{c.fma_peak(p):.0f}" for p in ps]))
    rows.append(("dgemm $N=4000$ [GFlop/s]", [f"{c.dgemm(p):.0f}" for p in ps]))
    rows.append(("dgemm $N=6000$ [GFlop/s]", [f"{c.dgemm(1, 6000):.0f}", "", "", f"{c.dgemm(64, 6000):.0f}"]))
    # 1 MB per thread: one workgroup of 1024 kB on 1 thread; 16 threads x 1024 kB per NUMA domain on 64.
    l2_64 = "-w M0:16384kB:16 -w M1:16384kB:16 -w M2:16384kB:16 -w M3:16384kB:16"
    rows.append(("L2 copy, 1 MB/thread [GB/s]",
                 [f"{med('copy_avx512', '-w M0:1024kB:1'):.0f}", "", "", f"{med('copy_avx512', l2_64):.0f}"]))
    rows.append(("L3 copy, 16 / 30 MB, 1 thread [GB/s]",
                 [f"{med('copy_avx512', '-w M0:16MB:1'):.0f} / {med('copy_avx512', '-w M0:30MB:1'):.0f}", "", "", ""]))

    daxpy_l1 = med("daxpy_avx_fma", "-w S0:10kiB:1", "MFlops/s")
    daxpy_mem = med("daxpy_avx_fma", "-w S0:2GiB:1")
    lines = [r"\begin{tabular}{lrrrr}", r"\hline", r"Ceiling & $p=1$ & $p=16$ & $p=32$ & $p=64$ \\", r"\hline"]
    lines += [f"{name} & " + " & ".join(vals) + r" \\" for name, vals in rows]
    lines += [r"\hline",
              f"daxpy in L1, 10 KiB [GFlop/s] & {daxpy_l1:.1f} & \\multicolumn{{3}}{{l}}{{slide 6: "
              f"{models.SLIDE6_RMAX_GFLOPS}}} \\\\",
              f"daxpy in memory, 2 GiB [GB/s] & {daxpy_mem:.1f} & \\multicolumn{{3}}{{l}}{{slide 6: "
              f"{models.SLIDE6_BS_GBS}}} \\\\",
              r"\hline", r"\end{tabular}"]
    tex = "\n".join(lines)
    print(tex)
    tnplot.FIGURES.mkdir(exist_ok=True)
    (tnplot.FIGURES / "table_ceilings_cpu.tex").write_text(f"% {'; '.join(c.source)}\n{tex}\n")
    print(f"table_ceilings: figures/table_ceilings_cpu.tex  <- {'; '.join(c.source)}")


if __name__ == "__main__":
    main()
