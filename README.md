# MS-DBO

Code and experiment data for *A multi-strategy enhanced dung beetle optimizer for joint task offloading and resource allocation in cloud–edge collaborative systems*.

MS-DBO changes the dung beetle optimizer in three places: chaotic opposition-based initialization, a decaying weight on the worst-solution attraction term, and an annealing Lévy perturbation with elite opposition-based learning. The code was used on 52 benchmark functions (23 classical, 29 from CEC2017) and on task offloading over five Pegasus workflow families.

## Layout

```
src/
  benchmarks.py    23 classical functions + CEC2017 (F1, F3-F30) via opfunu
  optimizers.py    PSO, GWO, WOA, SMA, DBO, MS-DBO, three ablation variants
  scheduling.py    cloud-edge decoding, simulation and composite fitness
  dax.py           Pegasus DAX 2.1 parser
  stats.py         Wilcoxon signed-rank and Friedman tests (no scipy)
  run_all.py       bench / sched / report entry point
  sensitivity.py   one-factor-at-a-time sensitivity study
  make_latex.py    CSV -> LaTeX tables
  make_figures.py  figures
data/dax/          20 released DAX workflow instances
results/           per-run CSVs, report.md, sensitivity.md, figs/, latex/
```

## Requirements

Python 3.10+, with `numpy`, `matplotlib`, `python-docx`, `opfunu` 1.0.1 and `requests`. CPU only. `python-docx` and `requests` are used by the table/figure scripts; the core optimizer needs only numpy.

## Reproducing

```bash
cd src

# 23 classical functions: 9 configurations x 30 runs (pop 30, 500 iterations)
python run_all.py bench --suite classic --runs 30 --pop 30 --iters 500 --tag classic --workers 5

# CEC2017 F1 and F3-F30: 9 configurations x 10 runs (pop 30, 200 iterations)
python run_all.py bench --suite cec --runs 10 --pop 30 --iters 200 --tag cec --workers 5

# Offloading on real DAX workflows: 5 families x 4 sizes x 6 algorithms x 20 runs
python run_all.py sched --sizes 25,50,100,1000 --runs 20 --pop 30 --iters 150 --workers 5

# Sensitivity study: 9 configurations x 10 runs
python sensitivity.py --runs 10 --pop 30 --iters 300 --workers 4

# Summary tables and figures
python run_all.py report
python make_latex.py
python make_figures.py
```

`--algos` selects the algorithms (default: six main algorithms plus three ablations). `--tag` suffixes the benchmark CSV names; `report` merges every `bench_runs*.csv`.

## Data notes

* Every number in the tables is computed from the per-run CSVs in `results/`.
* `opfunu` 1.0.1 numbers its CEC2017 classes F1, F2, ... while the official suite skips F2. Class index i >= 2 is official function i+1; `benchmarks.py::cec2017_all` returns F1, F3, ..., F30 with optima 100, 300, ..., 2900.
* Workflow sizes are the released instances: Montage 25/50/100/1000, CyberShake 30/50/100/1000, Epigenomics 24/47/100/997, Inspiral 30/50/100/1000, Sipht 29/58/97/968. Task counts differ slightly from the requested size because the nearest released instance is used.
* `Epigenomics_997.xml` has 61 jobs with negative runtimes in the original file. They are replaced by the median positive runtime of jobs with the same name.

## License

MIT. See `LICENSE`.
