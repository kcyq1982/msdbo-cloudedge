# MS-DBO: Multi-Strategy Enhanced Dung Beetle Optimizer for Cloud–Edge Task Offloading

Code, workflow data, experiment results and manuscript files for the paper
*A multi-strategy enhanced dung beetle optimizer for joint task offloading and resource allocation in cloud–edge collaborative systems*.

The proposed scheduler (MS-DBO) adds three components to the dung beetle optimizer: chaotic opposition-based initialization, a nonlinear adaptive weight on the worst-solution attraction term, and an annealing Lévy perturbation with elite opposition-based learning. It is evaluated on 52 benchmark functions (23 classical functions and 29 functions of the CEC2017 suite) and on joint task offloading and resource allocation over five real Pegasus workflow families.

## Repository layout

```
msdbo_cloudedge/
├─ src/
│  ├─ benchmarks.py     # 23 classical functions; CEC2017 functions F1, F3-F30 via opfunu
│  ├─ optimizers.py     # PSO, GWO, WOA, SMA, DBO, MS-DBO and the three ablation variants
│  ├─ scheduling.py     # cloud-edge decoding/simulation and composite fitness
│  ├─ dax.py            # Pegasus DAX 2.1 parser (Montage, CyberShake, Epigenomics, Inspiral, Sipht)
│  ├─ stats.py          # Wilcoxon signed-rank and Friedman tests (pure Python)
│  ├─ run_all.py        # entry point: bench / sched / report
│  ├─ sensitivity.py    # one-factor-at-a-time hyper-parameter sensitivity
│  ├─ make_latex.py     # CSV -> LaTeX tables (results/latex)
│  └─ make_figures.py   # paper figures (results/figs)
├─ data/dax/            # 20 official DAX workflow descriptions
├─ results/
│  ├─ bench_runs_classic.csv, bench_runs_cec.csv   # per-run benchmark results
│  ├─ sched_runs.csv                               # per-run scheduling results
│  ├─ report.md, sensitivity.md, sensitivity_runs.csv
│  ├─ figs/                                        # paper figures
│  └─ latex/                                       # generated LaTeX tables
└─ paper/
   ├─ PAPER_FULL.md                                  # manuscript source (Markdown)
   ├─ PAPER_FULL.docx / PAPER_FULL.pdf               # Word version
   ├─ PAPER_FULL.tex / PAPER_FULL_latex.pdf          # LaTeX version
   ├─ SUPPLEMENTARY.md / .docx / .pdf                # Tables S1-S3
   └─ make_docx.py, make_tex.py, make_supp.py        # build scripts
```

## Requirements

Python 3.10+ with `numpy`, `matplotlib`, `python-docx`, `opfunu` (1.0.1) and `requests`. No GPU is required; all experiments run on a 6-core CPU. Building the PDF versions additionally needs a LaTeX engine (e.g. Tectonic) and a DOCX-to-PDF converter (e.g. LibreOffice or WPS); the `.tex` and `.docx` files can also be compiled/exported manually.

## Reproducing the experiments

```bash
cd src

# 23 classical functions: 9 configurations x 30 runs (pop 30, 500 iterations)
python run_all.py bench --suite classic --runs 30 --pop 30 --iters 500 --tag classic --workers 5

# CEC2017 F1, F3-F30: 9 configurations x 10 runs (pop 30, 200 iterations)
python run_all.py bench --suite cec --runs 10 --pop 30 --iters 200 --tag cec --workers 5

# Cloud-edge scheduling on real DAX workflows: 5 families x 4 sizes x 6 algorithms x 20 runs (pop 30, 150 iterations)
python run_all.py sched --sizes 25,50,100,1000 --runs 20 --pop 30 --iters 150 --workers 5

# Hyper-parameter sensitivity: 9 configurations x 10 runs
python sensitivity.py --runs 10 --pop 30 --iters 300 --workers 4

# Statistics, LaTeX tables and figures
python run_all.py report
python make_latex.py
python make_figures.py

# Manuscript (from paper/)
cd ../paper
python make_docx.py     # PAPER_FULL.docx
python make_tex.py      # PAPER_FULL.tex
python make_supp.py     # SUPPLEMENTARY.docx
```

`--algos` selects the algorithms; the default is the six main algorithms plus the three ablation variants. `--tag` appends a suffix to the benchmark result files, and `report` merges all `bench_runs*.csv` files.

## Notes on the data

* All results in the tables are computed from the per-run CSV files in `results/`; no value is hand-entered.
* CEC2017 numbering: `opfunu 1.0.1` exposes 29 classes (`F12017` … `F292017`); class index *i* ≥ 2 corresponds to official function *i* + 1 (its `F22017` is the shifted and rotated Zakharov function, i.e. official F3). `benchmarks.py::cec2017_all` therefore returns `CEC17_F1, CEC17_F3, …, CEC17_F30` with optima 100, 300, …, 2900.
* The workflow sizes are the released DAX instances (Montage 25/50/100/1000, CyberShake 30/50/100/1000, Epigenomics 24/47/100/997, Inspiral 30/50/100/1000, Sipht 29/58/97/968). Task counts differ slightly from the requested sizes because the nearest released instance is used.
* In `Epigenomics_997.xml` 61 jobs carry a negative runtime in the original file; these are replaced by the median positive runtime of same-named jobs.

## License

MIT License. See `LICENSE`.
