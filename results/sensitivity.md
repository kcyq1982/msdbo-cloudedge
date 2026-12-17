# MS-DBO hyper-parameter sensitivity (23 classical functions, dim=30)

runs=10, pop=30, iters=300, seed=20260003; one factor changed at a time; default: s2_gain=0.75, s2_exp=1.5, s3_scale=0.08, levy_beta=1.5

| Config | Avg rank | Best-or-tied funcs | #p<0.05 vs default (Wilcoxon) |
|---|---|---|---|
| MSDBO (default) | 4.652 | 7/23 | 0/23 |
| s2_gain=0.50 | 5.783 | 6/23 | 1/23 |
| s2_gain=1.00 | 4.500 | 10/23 | 1/23 |
| s2_exp=1.0 | 5.413 | 6/23 | 0/23 |
| s2_exp=2.0 | 5.174 | 7/23 | 0/23 |
| s3_scale=0.04 | 5.283 | 10/23 | 1/23 |
| s3_scale=0.16 | 4.848 | 9/23 | 0/23 |
| levy_beta=1.0 | 4.587 | 10/23 | 1/23 |
| levy_beta=2.0 | 4.761 | 9/23 | 0/23 |

Friedman chi2 = 4.646, p = 7.946e-01 (23 functions, 9 configurations)
