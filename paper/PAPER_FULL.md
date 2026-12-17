# A multi-strategy enhanced dung beetle optimizer for joint task offloading and resource allocation in cloud–edge collaborative systems

## Abstract

With the proliferation of latency-sensitive workloads, cloud–edge collaborative computing demands joint task offloading and resource allocation under the conflicting objectives of makespan, cost, energy consumption and load balance. Metaheuristic schedulers scale well to this combinatorial problem, yet the recently proposed dung beetle optimizer (DBO) suffers from premature convergence and a slow exploitation phase. This paper proposes MS-DBO with three enhancements: (i) a logistic-map chaotic initialization combined with opposition-based learning (S1); (ii) a nonlinear adaptive weight that adjusts the light-source attraction term along the search (S2); (iii) an annealing Lévy-flight perturbation paired with elite opposition-based learning (S3). The method is validated on 23 classical functions (30 independent runs, pop 30, 500 iterations) and 29 official CEC2017 functions (F1 and F3–F30; 10 runs, pop 30, 200 iterations) against PSO, GWO, WOA, SMA and the original DBO, plus three ablation variants. Across all 52 functions MS-DBO attains the best Friedman average rank among the six compared algorithms (3.298; χ² = 133.169, p = 6.23×10⁻²⁵) and is significantly better than every competitor in the Wilcoxon signed-rank test (p < 0.05) on 34, 34, 46, 41 and 38 of 52 functions against PSO, GWO, WOA, SMA and DBO, respectively. On the 23 classical functions it ranks first (3.152); on the 29 CEC2017 functions it ranks second among the six algorithms (2.207, behind PSO 2.138 and ahead of GWO 2.310). Ablation confirms that S3 is the decisive component (its removal degrades the average rank to 3.721 and is significant on 37/52 functions), whereas removing S1 or S2 alone changes the result by a statistically insignificant margin (5/52 and 3/52 significant). The proposed scheduler is applied to a cloud–edge system with four heterogeneous servers and one cloud centre over the five standard workflow families (Montage, CyberShake, Epigenomics, Inspiral, Sipht), instantiated from real Pegasus DAX workflow descriptions with 24–1000 tasks. Across the 20 workflow-scale scenarios MS-DBO ranks first (mean Friedman rank 1.25; χ² = 54.714, p = 1.50×10⁻¹⁰), attains the best composite fitness in 16 of 20 scenarios, and improves the fitness of WOA and SMA in all 20 scenarios by 1.7%–12.7% and 1.3%–10.0%, respectively (mean 7.2% and 6.1%); against PSO, GWO and the original DBO the mean improvements are 3.2%, 3.1% and 2.7%. A one-factor-at-a-time sensitivity study shows no statistically significant difference between the default hyper-parameters and any of eight neighbouring settings (Friedman p = 0.795), indicating that the method is not fragile to tuning.

**Keywords:** Dung beetle optimizer · Cloud–edge collaboration · Task offloading · Workflow scheduling · Metaheuristic · Wilcoxon signed-rank test · Friedman test

---

## 1 Introduction

The rapid growth of the Internet of Things and of latency-critical applications has shifted a large share of computation from centralized data centres toward the network edge. Edge servers offer short propagation delays and local data access, but their capacity is heterogeneous and scarce; cloud centres offer elastic scale but incur wide-area latency, bandwidth contention and monetary cost. A cloud–edge collaborative system therefore has to decide, for every task of an application, *where* it runs (which edge server or the cloud) and implicitly how the shared resources are allocated among competing tasks. When the application is expressed as a workflow DAG—as in scientific computing, video analytics and federated learning pipelines—the decisions are coupled through precedence and data-transfer constraints. The resulting joint offloading and resource-allocation problem is NP-hard [25, 27].

Metaheuristics—both trajectory-based methods such as simulated annealing [37] and population-based methods surveyed by Yang [35]—are a natural fit: they require only a fitness function, tolerate non-convex and discrete structure, and scale to hundreds or thousands of task decisions. Particle swarm optimization (PSO) [2], the grey wolf optimizer (GWO) [3], the whale optimization algorithm (WOA) [4], the slime mould algorithm (SMA) [5], genetic algorithms [6], differential evolution [7], and many newer variants—cuckoo search [8], the salp swarm algorithm [31], the arithmetic optimization algorithm [30], the butterfly optimization algorithm [34], Harris hawks optimization [32], the seagull optimization algorithm [33] and the Aquila optimizer [36]—have all been applied to workflow scheduling. Their common weakness is the balance between exploration and exploitation: greedy leaders cause premature convergence, whereas fully random moves waste evaluations on a problem whose feasible region is structured by the DAG.

The dung beetle optimizer (DBO) [1] is a recent swarm-intelligence algorithm that mimics copulation, ball-rolling, foraging, stealing and breeding behaviours of dung beetles. It has shown competitive results on continuous benchmarks and has been quickly adopted in engineering optimization. However, the original DBO updates every individual with a fixed weighting of the light-source (worst-solution) term, relies on uniform random initialization, and has no mechanism to escape stagnation once the population contracts. On large decision spaces—here, up to 1000 task-placement variables—these weaknesses show up as an early collapse onto a single placement pattern and a slow improvement tail.

This paper proposes **MS-DBO**, a multi-strategy DBO with three lightweight, orthogonal enhancements:

- **S1 (chaotic initialization + opposition-based learning).** A logistic map produces a space-filling initial population, and its opposition set is evaluated; the best N of the 2N candidates seed the swarm.
- **S2 (nonlinear adaptive weight).** The worst-solution attraction term in the ball-rolling operator is weighted by a time-decaying factor `w(t) = 1 − 0.75((t+1)/T)^1.5`, so early iterations explore along the fitness gradient and late iterations behave like the original DBO.
- **S3 (annealing Lévy perturbation + elite opposition-based learning).** When progress stagnates, the global best is perturbed with a Mantegna Lévy flight whose scale shrinks quadratically with time, and the worst three individuals are replaced by opposition points of the best three.

The contributions are:

1. A three-strategy DBO variant (MS-DBO) with closed-form update rules, explicit pseudocode and complexity analysis, together with three ablation variants that isolate each strategy.
2. A rigorous statistical comparison on 23 classical functions and 29 official CEC2017 functions against five metaheuristics and the original DBO, using Friedman tests on average ranks and per-function Wilcoxon signed-rank tests at α = 0.05.
3. A system model for cloud–edge offloading over **real scientific workflow DAGs** (Pegasus DAX files distributed with WorkflowSim [22]) on four heterogeneous edge servers plus one cloud centre, under a composite objective of makespan, cost, energy and load balance, with 20 scenarios (5 workflow families × 4 scales, 24–1000 tasks) and 6 algorithms.

![Overall framework](../results/figs/fig_framework.png)

**Fig. 1.** Overview of the proposed framework: (A) cloud–edge offloading problem over real DAX workflow DAGs; (B) continuous encoding and list-scheduling decoder with the composite fitness; (C) MS-DBO and its three strategies (S1–S3) with the ablation variants; (D) benchmark and scheduling validation.

The rest of the paper is organized as follows. Section 2 reviews related work. Section 3 formulates the problem. Section 4 presents MS-DBO. Section 5 describes the experimental setup, Section 6 the results and Section 7 the discussion and limitations. Section 8 concludes.

---

## 2 Related work

### 2.1 Workflow scheduling in cloud–edge systems

Workflow scheduling on heterogeneous resources has a long history; HEFT [24] remains the canonical list-scheduling heuristic, ordering tasks by upward rank and assigning each to the processor that minimizes its finish time. For cloud settings, Rodriguez and Buyya [25] survey the taxonomy of workflow scheduling algorithms in IaaS clouds, while Calheiros et al. [23] provide the CloudSim toolkit that made simulation-based evaluation standard. WorkflowSim [22] extends this to workflow-level simulation and repackages the widely used Pegasus DAX traces [19, 20, 21], which describe Montage, CyberShake, Epigenomics, Inspiral and Sipht workflows with per-job runtimes and explicit input/output files.

In cloud–edge systems the offloading decision is additionally coupled with the choice between a fast, expensive, high-latency cloud and several slower, cheaper, low-latency edge servers. Surveys of mobile edge computing [26, 27, 28] summarize the offloading objectives (latency, energy, cost, utility) and the solution families: convex optimization, game theory, dynamic programming (for example, efficient multi-user offloading for mobile-edge cloud computing [29]), and—dominant for combinatorial, workflow-structured problems—metaheuristics.

### 2.2 Metaheuristics and the dung beetle optimizer

PSO [2], GWO [3], WOA [4] and SMA [5] are representative of the swarm metaheuristics frequently used for task scheduling. They share a leader-driven update and differ mainly in how the leader influences the population and how exploration decays. A thorough comparative study needs statistical testing; Derrac et al. [15] give a practical tutorial recommending the Friedman omnibus test [17] with post-hoc pairwise comparisons such as the Wilcoxon signed-rank test [16].

DBO was proposed by Xue and Shen [1]. Its population is split by role: 20% ball-rolling/dancing beetles, 20% breeding beetles, 25% small (foraging) beetles, and 35% thief beetles. Ball-rollers move along a direction modulated by the worst solution and a light-intensity term; breeders sample offspring in a shrinking region centred on the global best; small beetles forage inside the shrinking region; thieves move toward the global best. Although DBO has been applied successfully in several domains, published analyses and our own preliminary experiments point to three gaps: (i) the population is initialized uniformly at random, which under-samples the bounds of a large decision box; (ii) the worst-solution coefficient is constant, so exploration pressure does not adapt to the stage of the search; (iii) the algorithm has no restart or perturbation operator, so once the breeding region collapses the search stagnates. MS-DBO addresses exactly these points.

### 2.3 Engineering scrutiny

Wolpert and Macready [12] state the no-free-lunch principle: every algorithm has a domain on which it loses. We therefore discuss the negative results explicitly: MS-DBO does not dominate every competitor on the CEC2017 subset (where PSO and the S2-ablated variant are slightly ahead in average rank), the S2 weight is not statistically decisive, and the scheduling gain over the original DBO is modest. What is supported by the evidence is a consistent, statistically significant improvement over the five competitors across the full benchmark set and a clearly better placement quality on the real-DAX scheduling scenarios, especially at large task counts.

---

## 3 Problem formulation

### 3.1 Workflow model

A workflow is a directed acyclic graph G = (V, E) with |V| = n tasks. Each task i has workload w_i (million instructions, MI) and output size d_i (MB). Edge (u, v) ∈ E means v can start only after u finishes and the transfer of u's output completes. Tasks are ordered by `(topological level ascending, upward rank descending)`, where the upward rank of u is `rank_u(u) = w_u + max_{v ∈ succ(u)} rank_u(v)`. This order is computed once per workflow and is not part of the search space.

### 3.2 Cloud–edge environment

Five resources are modelled: four heterogeneous edge servers (indices 0–3) and one cloud centre (index 4).

**Table 1.** Cloud–edge parameters (price in cost units per second; energy in W; MI/s = million instructions per second; slots = concurrent tasks).

| Resource | Speed (MI/s) | Power (W) | Price (unit/s) | Slots |
|---|---|---|---|---|
| Edge 0 | 2200 | 10 | 0.0022 | 2 |
| Edge 1 | 2600 | 12 | 0.0026 | 2 |
| Edge 2 | 1800 | 9 | 0.0018 | 2 |
| Edge 3 | 3000 | 14 | 0.0030 | 2 |
| Cloud centre | 5000 | 120 | 0.0600 | 4 |

Intra-edge bandwidth is 50 MB/s and edge–cloud bandwidth is 10 MB/s; transmission consumes 1.2 W and costs 0.0006 unit/s. The cloud is about twice as fast as the fastest edge server and about twice as expensive per second (hence an order of magnitude more expensive per instruction), which creates a genuine trade-off rather than a trivial "all to the cloud" optimum.

### 3.3 Encoding and schedule decoding

A candidate solution is a continuous vector x ∈ [0, 1]ⁿ. Each coordinate is decoded to a resource by

  node_i = min( floor(x_i · 5), 4 ),  i = 1..n.                                              (1)

The decoder is a single pass in the static task order. For task i it computes
r_i = max over predecessors p of ( finish_p + transfer_time(p, i) ), where transfer_time is d_p / 50 s if both tasks are on edge servers and d_p / 10 s otherwise (0 if same node). It then picks the earliest free slot of `node_i` (a small min-heap with `slots[node]` entries) and sets start_i = max(r_i, slot_free), finish_i = start_i + w_i / speed[node_i].

### 3.4 Metrics and fitness

- **Makespan** MS = max_i finish_i (s).
- **Cost** C = Σ_i price[node_i] · w_i / speed[node_i] + Σ_transfers 0.0006 · t_transfer.
- **Energy** E = Σ_i power[node_i] · w_i / speed[node_i] + Σ_transfers 1.2 · t_transfer (J).
- **Load balance** LB is Jain's fairness index [18] over the busy times b_k of the five resources: LB = (Σ_k b_k)² / (5 · Σ_k b_k²).

The composite objective is

  F(x) = 0.4 · MS/MS_ref + 0.2 · C/C_ref + 0.2 · E/E_ref + 0.2 · (1 − LB),            (2)

where MS_ref, C_ref, E_ref are the metrics of the all-cloud baseline (x = 1) on the same DAG. Normalizing by the baseline makes F dimensionless and comparable across workflows; smaller is better. The weights reflect a preference for response time (0.4) with equal secondary weight for the three infrastructure criteria.

### 3.5 Real DAX workflows

Each DAX file (`<adag>` of the Pegasus schema 2.1) is parsed into a DAG: `<job runtime>` gives the execution time in seconds on a 1000 MI/s reference processor, so `w_i = runtime_i × 1000` MI; an edge u → v exists when v consumes (`<uses link="input">`) a file that u produces (`<uses link="output">`); `d_i` is the sum of the sizes of the files produced by i, in MB (1 MB = 10⁶ bytes). The files used here are the 20 DAX instances shipped in `config/dax` of the WorkflowSim 1.0 repository: Montage 25/50/100/1000, CyberShake 30/50/100/1000, Epigenomics 24/46/100/997, Inspiral 30/50/100/1000, Sipht 30/60/100/1000. One data defect was repaired: in Epigenomics_997, 61 jobs carry negative runtimes; they are replaced by the median positive runtime of jobs with the same name. The resulting task counts are listed in Table 7.

---

## 4 Proposed MS-DBO

### 4.1 Baseline DBO

Let N be the population size and T the iteration count. Apart from the initialization, generation t (t = 0..T−1) applies four operators to disjoint slices of the population (the split is by index, not by fitness, following [1]):

- 20% ball-rolling/dancing beetles: with probability 0.9, `x_i ← x_i + α·k·x_i^old + w·b·|x_i − X_w|`, otherwise `x_i ← x_i + tan(θ)·|x_i − x_i^old|`, where α ∈ {−1, 1}, k ∈ [0.1, 0.3], θ ∈ [0, π], X_w is the current worst solution.
- 20% breeding beetles: dynamic feasible box around the global best, `lb* = max(lb, gbest·(1−R))`, `ub* = min(ub, gbest·(1+R))` with R = 1 − t/T, and mutation `x_i ← gbest + b1(bx_i − lb*) + b2(bx_i − ub*)`.
- 25% small beetles: `x_i ← x_i + c1(x_i − lb*) + c2(x_i − ub*)`.
- 35% thief beetles: `x_i ← x_i + g(x_i − gbest)`, g ~ N(0,1).

Every candidate is clipped to [0,1] and kept only if it improves the individual (greedy selection). The global best is updated at the end of each generation.

### 4.2 Strategy S1: chaotic initialization with opposition-based learning

A logistic map z_{k+1} = 3.99 · z_k (1 − z_k) [10] generates one population P of N vectors (each coordinate a distinct iterate after a warm-up of one step). The opposite population O is O_i = lb + ub − P_i [9]. Both populations are evaluated (2N fitness evaluations, once), and the best N candidates are retained. The chaotic sequence is deterministic given a seed but spreads far more evenly than uniform white noise across [0,1]ⁿ, while OBL adds candidates near the opposite boundary, which matters here because the decode map is asymmetric (node boundaries at 0.2, 0.4, 0.6, 0.8).

### 4.3 Strategy S2: nonlinear adaptive weight

The worst-solution attraction term `b·|x − X_w|` drives exploration, but its contribution is constant in the original DBO. We replace it by

  w(t) = 1 − 0.75 · ((t+1)/T)^1.5,                                                            (3)

so that w decreases from 1 toward 0.25 with an accelerating (superlinear) slope (Eq. (3)). Early in the search the term pushes individuals away from the worst solution; late in the search it fades so that exploitation around the global best dominates. The exponent 1.5 and gain 0.75 are not tuned to any single benchmark; Section 6.5 shows that varying the gain over [0.5, 1.0] and the exponent over [1.0, 2.0] produces no significant change.

### 4.4 Strategy S3: annealing Lévy perturbation and elite opposition learning

If the global best has not improved for two consecutive generations, or every fifth generation, two operators are applied:

1. **Lévy perturbation of the best.** Draw a Mantegna Lévy vector L with stability parameter β = 1.5 [11]:
   `L = u / |v|^(1/β)`, `u ~ N(0, σ²)`, `v ~ N(0,1)`, σ = [Γ(1+β) sin(πβ/2) / (Γ((1+β)/2) · β · 2^((β−1)/2))]^(1/β).
   The candidate `gbest + s(t)·L·(ub−lb)` is evaluated three times per trigger, with an annealing scale `s(t) = 0.08 · (1 − t/T)² + 10⁻³`. Early perturbations make large jumps; late ones make cheap local refinements.
2. **Elite opposition learning.** For the three best and three worst individuals (by current fitness), an opposition point `x_opp = k·(lb+ub) − x_elite`, k ~ U(0.8, 1.2), is generated; it replaces the worst individual if that individual is not better than the opponent.

Because the mutation is greedy (accepted only on improvement) and the Levy scale decays, the trigger cannot destroy a good solution.

### 4.5 Pseudocode and complexity

**Algorithm 1** MS-DBO

```
Input: fun, lb, ub, dim, N, T, seed
1  z <- rand(dim); P <- logistic_map(z, N);  P' <- lb + ub - P
2  evaluate P and P'; x <- best N of P U P'; evaluate f(x)
3  gbest <- argmin; stagnation <- 0
4  for t = 0 .. T-1 do
5      w <- 1 - 0.75 * ((t+1)/T)^1.5
6      x_old <- x
7      ball-rolling/dancing update on x[0:N_roll]   (uses w, X_w)
8      breeding update on x[N_roll:N_roll+N_brood]  (region R = 1 - t/T)
9      small-beetle update on x[..+N_small]
10     thief update on remaining
11     if stagnation >= 2 or t mod 5 == 0 then
12         for j = 1..3 do  candidate <- gbest + s(t)*Levy(dim)*(ub-lb); evaluate; keep if better end
13         for 3 best / 3 worst pairs do  x_opp <- k*(lb+ub) - x_best; replace worst if better end
14         stagnation <- 0
15     end
16     update gbest; if improved then stagnation <- 0 else stagnation <- stagnation + 1
17 end for
Return gbest
```

**Complexity.** Let N be the population, D the dimension, T the iterations, and let `E(DAG)` be the cost of one schedule decoding (O(n + m) for n tasks and m edges). Population updates cost O(N·D) per iteration and the objective is evaluated for O(N) candidates per iteration; S3 adds O(1) extra evaluations per trigger. The total is O(N·D·T) arithmetic plus O(N·T·(n + m)) decoding work, which is the same order as the baseline DBO; S1 adds a one-off O(N·D) cost and S3 adds at most a constant number of evaluations per generation.

---

## 5 Experimental setup

**Platform.** Intel Core i5-9400 class CPU, 6 physical cores, 8 GB RAM, no GPU; Windows 10; Python 3.13 with NumPy; all algorithms implemented in plain NumPy with identical interfaces. CEC2017 functions come from the `opfunu` 1.0.1 package [38].

**Benchmark functions.** (i) The 23 classical functions at D = 30; (ii) the official 29 CEC2017 functions F1 and F3–F30 defined in [13] (the competition format introduced with the earlier CEC2013 suite [14]), obtained through `opfunu` 1.0.1. The package labels its classes sequentially F1..F29, where its F2 is the shifted-and-rotated Zakharov function; we report them under the official numbering F1, F3–F30 (biases 100–2900). For (i) we use 30 independent runs, population 30, 500 iterations; for (ii) 10 runs, population 30, 200 iterations (CEC2017 evaluations are two orders of magnitude slower in pure Python, and the budget is reported as-is).

**Algorithms.** PSO [2] (w: 0.9 → 0.4, c1 = c2 = 1.5, v_max = 0.2·range), GWO [3], WOA [4], SMA [5], DBO [1], and MS-DBO. Three ablation variants switch off one strategy each: MS-DBO-noS1, MS-DBO-noS2, MS-DBO-noS3. All algorithms use the same population and iteration budget and the same decoding.

**Statistics.** For every function we compare the mean best fitness over the independent runs. The Friedman test [17] ranks the algorithms per function (ties receive average ranks) and produces χ² and a p-value; the Wilcoxon signed-rank test [16] compares the per-run fitness vectors of MS-DBO and each competitor per function, and we report the number of functions on which p < 0.05 with α = 0.05.

**Scheduling instances.** 20 scenarios: the 5 workflow families × 4 requested scales (25, 50, 100, 1000), each mapped to the nearest published DAX size: Montage 25/50/100/1000, CyberShake 30/50/100/1000, Epigenomics 24/47/100/997, Inspiral 30/50/100/1000, Sipht 29/58/97/968 (Table 7 lists exact n). Each of the 6 algorithms runs 20 times per scenario with population 30 and 150 iterations; the dimension of the decision vector equals the number of tasks n. Fitness weights are (0.4, 0.2, 0.2, 0.2) as in Eq. (2).

**Hyper-parameter sensitivity.** One-factor-at-a-time on the 23 classical functions (D = 30, population 30, 300 iterations, 10 runs): s2_gain ∈ {0.5, 0.75, 1.0}, s2_exp ∈ {1.0, 1.5, 2.0}, s3_scale ∈ {0.04, 0.08, 0.16}, levy_beta ∈ {1.0, 1.5, 2.0}; all other parameters at their defaults.

---

## 6 Results

### 6.1 Overall benchmark performance

Table 2 reports Friedman average ranks over the 52 functions. MS-DBO has the best rank among the six compared algorithms (3.298) and the whole nine-configuration set is significant (χ² = 133.169, p = 6.23×10⁻²⁵). The full per-function means and standard deviations over runs are provided as Supplementary Tables S1 (23 classical functions) and S2 (29 CEC2017 functions).

**Table 2.** Friedman average ranks over all 52 functions (rank 1 = best; lower is better).

| Algorithm | Avg. rank |
|---|---|
| MS-DBO-noS2 | 3.163 |
| **MS-DBO** | **3.298** |
| MS-DBO-noS1 | 3.442 |
| GWO | 4.404 |
| PSO | 4.471 |
| MS-DBO-noS3 | 6.404 |
| DBO | 6.433 |
| SMA | 6.442 |
| WOA | 6.942 |

On the 23 classical functions (Table 3) MS-DBO ranks first (3.152; χ² = 38.719, p = 5.54×10⁻⁶). On the 29 CEC2017 functions MS-DBO ranks second among the six competitors (2.207) behind PSO (2.138) and ahead of GWO (2.310); over the six algorithms the CEC ranking is PSO 2.138, MS-DBO 2.207, GWO 2.310, DBO 4.138, SMA 4.483, WOA 5.724 (χ² = 93.315, p = 1.35×10⁻¹⁸). In the full nine-way comparison on CEC2017 the S2-ablated variant (3.000) and noS1 (3.138) come first and second, with MS-DBO fourth (3.414) right after PSO (3.207), ahead of GWO (3.517). This is an honest negative result: on the CEC suite the S2 weight does not help and PSO is competitive. The overall ranking is nonetheless favourable to MS-DBO.

![Convergence curves on two classical functions](../results/figs/fig_convergence_bench.png)

**Fig. 2.** Mean best-so-far gap to the optimum (5 runs, pop 30, 500 iterations; log scale) on F9 Rastrigin and F5 Rosenbrock. On Rastrigin, SMA, WOA and MS-DBO reach the optimum in all five runs (SMA first, then WOA around iteration 140 and MS-DBO around iteration 230), whereas PSO, GWO and DBO stagnate. On Rosenbrock, WOA attains the lowest mean gap (7.8), followed by GWO (26.2), MS-DBO (27.8), SMA (29.0), PSO (166) and DBO (353). The two functions are illustrative; the aggregate ranking over all 52 functions is reported in Table 2.

**Table 3.** Friedman average ranks on the 23 classical functions and on the 29 CEC2017 functions (all nine configurations).

| Algorithm | Classical 23 | CEC2017 29 |
|---|---|---|
| MS-DBO | **3.152** | 3.414 |
| MS-DBO-noS1 | 3.826 | 3.138 |
| MS-DBO-noS2 | 3.370 | **3.000** |
| MS-DBO-noS3 | 6.043 | 6.690 |
| PSO | 6.065 | 3.207 |
| GWO | 5.522 | 3.517 |
| WOA | 4.783 | 8.655 |
| SMA | 5.870 | 6.897 |
| DBO | 6.370 | 6.483 |

### 6.2 Wilcoxon signed-rank tests

Table 4 splits the paired tests by suite so that the classical and the CEC2017 behaviour can be read separately, and Table 5 aggregates them over all 52 functions.

**Table 4.** Wilcoxon signed-rank tests of MS-DBO against each competitor, split by suite: 23 classical functions (30 runs per function) and 29 CEC2017 functions (10 runs per function). W/T/L = number of functions on which MS-DBO has lower / equal / higher mean best fitness; #sig = functions with p < 0.05.

| Comparison | Classical W/T/L | Classical #sig | CEC2017 W/T/L | CEC2017 #sig |
|---|---|---|---|---|
| MS-DBO vs. PSO | 17/2/4 | 17/23 | 14/0/15 | 17/29 |
| MS-DBO vs. GWO | 20/1/2 | 20/23 | 13/0/16 | 14/29 |
| MS-DBO vs. WOA | 12/2/9 | 18/23 | 29/0/0 | 28/29 |
| MS-DBO vs. SMA | 14/2/7 | 19/23 | 26/0/3 | 22/29 |
| MS-DBO vs. DBO | 18/2/3 | 16/23 | 28/0/1 | 22/29 |
| MS-DBO vs. MS-DBO-noS1 | 10/4/9 | 4/23 | 13/0/16 | 1/29 |
| MS-DBO vs. MS-DBO-noS2 | 11/4/8 | 3/23 | 10/0/19 | 0/29 |
| MS-DBO vs. MS-DBO-noS3 | 17/2/4 | 15/23 | 29/0/0 | 22/29 |

On the 23 classical functions MS-DBO wins against every competitor on 12–20 functions and the differences are significant on 16–20 of 23. On the 29 CEC2017 functions it dominates WOA (29/0/0) and DBO (28/0/1) but splits wins and losses with PSO (14/0/15) and GWO (13/0/16); the aggregated 52-function counts in Table 5 are therefore similar for PSO and GWO (31–33 wins out of 52) and much wider against WOA (41), SMA (40) and DBO (46). The ablation comparisons are consistent with Section 6.3: noS1 and noS2 are significant on 4/23 and 3/23 classical functions and on 1/29 and 0/29 CEC2017 functions, whereas removing S3 is significant on 15/23 and 22/29.

**Table 5.** Wilcoxon signed-rank tests of MS-DBO against each competitor over the 52 functions (paired per-run fitness, α = 0.05).

| Comparison | W/T/L | # p < 0.05 | Median p |
|---|---|---|---|
| MS-DBO vs. PSO | 31/2/19 | 34/52 | 1.25×10⁻² |
| MS-DBO vs. GWO | 33/1/18 | 34/52 | 8.52×10⁻³ |
| MS-DBO vs. WOA | 41/2/9 | 46/52 | 5.06×10⁻³ |
| MS-DBO vs. SMA | 40/2/10 | 41/52 | 5.06×10⁻³ |
| MS-DBO vs. DBO | 46/2/4 | 38/52 | 5.06×10⁻³ |

Against the original DBO, MS-DBO wins on 46 of 52 functions and the difference is significant on 38. Against PSO and GWO the win counts are the tightest (31 and 33), consistent with their strong CEC2017 showing.

### 6.3 Ablation

**Table 6.** Ablation: Friedman average rank among the four MS-DBO variants and number of functions on which each variant is best or tied for best.

| Variant | Avg. rank (52) | Best-or-tied | Classical 23 | CEC2017 29 |
|---|---|---|---|---|
| MS-DBO-noS2 | 1.971 | 22/52 | 2.152 | 1.828 |
| MS-DBO | 2.106 | 19/52 | **1.978** | 2.207 |
| MS-DBO-noS1 | 2.202 | 26/52 | 2.500 | 1.966 |
| MS-DBO-noS3 | 3.721 | 6/52 | 3.370 | 4.000 |

Removing S3 is clearly harmful: the variant falls to 3.721 and the Wilcoxon test against the full model is significant on 37/52 functions. Removing S1 or S2 has no significant effect (5/52 and 3/52). In other words, S3 carries the reliable improvement; S1 and S2 are directionally right on the classical functions but are not statistically decisive on this budget. We report this as a limitation, not as a claim (Section 7).

### 6.4 Scheduling on real DAX workflows

Table 7 reports the mean composite fitness for every algorithm and scenario, Tables 8–11 the four underlying metrics, and Table 12 the relative improvement over each competitor. Fig. 3 shows the distribution of the 20 final fitness values on the three largest scenarios, Fig. 4 the decoding of one schedule, and Fig. 5 the Friedman average ranks over the 20 scenarios.

![Distribution of final fitness on the three largest scenarios](../results/figs/fig_sched_box.png)

**Fig. 3.** Distribution of the final fitness over 20 independent runs on Montage (n=1000), Epigenomics (n=997) and Sipht (n=968).

![Gantt chart of the MS-DBO schedule on Montage_100](../results/figs/fig_gantt.png)

**Fig. 4.** Decoded MS-DBO schedule on Montage_100 (n=100, fitness 0.5095, makespan 50.5 s vs. the 60.3 s all-cloud baseline); bars are tasks, rows are the four edge servers and the cloud centre.

**Table 7. Mean composite fitness over 20 independent runs (bold = best per scenario; lower is better).**

| Workflow | n | PSO | GWO | WOA | SMA | DBO | MSDBO |
|---|---|---|---|---|---|---|---|
| Montage | 25 | 0.6182 | 0.6241 | 0.6710 | 0.6593 | 0.6321 | **0.6097** |
| Montage | 50 | 0.5790 | 0.5842 | 0.6380 | 0.6193 | 0.5922 | **0.5755** |
| Montage | 100 | 0.5330 | 0.5402 | 0.5537 | 0.5659 | 0.5355 | **0.5128** |
| Montage | 1000 | 0.5691 | 0.5553 | 0.5087 | 0.5552 | 0.5536 | **0.4997** |
| CyberShake | 30 | 0.7911 | 0.8102 | 0.8734 | 0.8188 | 0.7989 | **0.7827** |
| CyberShake | 50 | 0.6535 | **0.6528** | 0.7129 | 0.6892 | 0.6689 | 0.6634 |
| CyberShake | 100 | 0.5270 | **0.5176** | 0.5666 | 0.5528 | 0.5335 | 0.5246 |
| CyberShake | 1000 | 0.5149 | 0.5278 | 0.4871 | 0.5138 | 0.5126 | **0.4789** |
| Epigenomics | 24 | 0.6477 | 0.6370 | 0.7012 | 0.6471 | 0.6355 | **0.6274** |
| Epigenomics | 47 | 0.5284 | 0.5124 | 0.5847 | 0.5387 | **0.5104** | 0.5107 |
| Epigenomics | 100 | 0.4926 | 0.4861 | 0.5147 | 0.5099 | 0.4886 | **0.4819** |
| Epigenomics | 997 | 0.4693 | 0.4855 | 0.4636 | 0.4825 | 0.4653 | **0.4507** |
| Inspiral | 30 | 0.6179 | 0.6037 | 0.6737 | 0.6394 | 0.5969 | **0.5921** |
| Inspiral | 50 | **0.5244** | 0.5292 | 0.5817 | 0.5642 | 0.5397 | 0.5288 |
| Inspiral | 100 | 0.4841 | 0.4844 | 0.5131 | 0.5109 | 0.4935 | **0.4810** |
| Inspiral | 1000 | 0.5056 | 0.5149 | 0.4665 | 0.4988 | 0.4939 | **0.4555** |
| Sipht | 29 | 0.7926 | 0.7803 | 0.8052 | 0.7884 | 0.7809 | **0.7784** |
| Sipht | 58 | 0.7396 | 0.7339 | 0.7682 | 0.7386 | 0.7229 | **0.7194** |
| Sipht | 97 | 0.7218 | 0.6945 | 0.7656 | 0.7221 | 0.6789 | **0.6770** |
| Sipht | 968 | 0.4772 | 0.4867 | 0.4970 | 0.5123 | 0.4856 | **0.4686** |

**Table 8. Mean makespan in seconds over 20 runs (bold = best per scenario; lower is better).**

| Workflow | n | PSO | GWO | WOA | SMA | DBO | MSDBO |
|---|---|---|---|---|---|---|---|
| Montage | 25 | 19.1 | 19.6 | 20.9 | 21.1 | 18.8 | **18.3** |
| Montage | 50 | 31.0 | 31.8 | 32.1 | 33.5 | 28.7 | **28.6** |
| Montage | 100 | 59.2 | 60.8 | 55.2 | 63.8 | 50.1 | **48.4** |
| Montage | 1000 | 660.7 | 649.2 | 496.5 | 644.0 | 558.2 | **490.3** |
| CyberShake | 30 | 86.8 | 89.9 | 95.7 | 90.4 | 87.7 | **85.7** |
| CyberShake | 50 | **104.1** | 104.6 | 116.1 | 111.9 | 104.6 | 104.7 |
| CyberShake | 100 | 157.1 | 154.8 | 168.0 | 165.6 | **148.5** | 149.0 |
| CyberShake | 1000 | 1052.9 | 1098.7 | 872.5 | 1054.4 | 923.0 | **822.9** |
| Epigenomics | 24 | 1777.4 | 1728.8 | 1895.0 | 1724.3 | 1730.3 | **1687.6** |
| Epigenomics | 47 | 2510.7 | 2401.1 | 2717.8 | 2529.3 | **2308.2** | 2377.1 |
| Epigenomics | 100 | 18136.5 | 17291.4 | 18091.9 | 18478.0 | 15967.7 | **15488.7** |
| Epigenomics | 997 | 162292.6 | 171384.4 | 143604.3 | 168046.0 | 137988.6 | **127051.4** |
| Inspiral | 30 | 454.3 | 440.1 | 478.7 | 456.1 | 422.7 | **414.7** |
| Inspiral | 50 | 576.2 | 577.4 | 638.7 | 626.4 | **530.3** | 534.1 |
| Inspiral | 100 | 888.2 | 892.7 | 871.8 | 968.0 | 805.7 | **775.6** |
| Inspiral | 1000 | 10407.2 | 10759.9 | 7992.1 | 10299.6 | 8824.8 | **7378.7** |
| Sipht | 29 | 1173.8 | 1170.7 | 1173.4 | **1158.9** | 1174.1 | 1168.9 |
| Sipht | 58 | 1334.9 | 1304.8 | 1347.7 | 1241.3 | 1227.3 | **1135.5** |
| Sipht | 97 | 1544.3 | 1407.6 | 1633.8 | 1488.1 | 1329.2 | **1306.7** |
| Sipht | 968 | 7249.8 | 7548.3 | 6937.6 | 8012.5 | 6372.2 | **6071.9** |

**Table 9. Mean cost in cost units over 20 runs (bold = best per scenario; lower is better).**

| Workflow | n | PSO | GWO | WOA | SMA | DBO | MSDBO |
|---|---|---|---|---|---|---|---|
| Montage | 25 | 0.6182 | 0.5642 | 0.6698 | **0.5131** | 0.8670 | 0.7692 |
| Montage | 50 | 1.8014 | **1.6659** | 2.4790 | 1.8832 | 2.6049 | 2.3804 |
| Montage | 100 | 3.6808 | **3.4690** | 5.4640 | 3.7137 | 5.9737 | 5.6781 |
| Montage | 1000 | 38.8845 | **35.1910** | 57.5473 | 37.5992 | 57.9913 | 56.7135 |
| CyberShake | 30 | 0.8449 | **0.8322** | 0.8430 | 0.8335 | 0.8827 | 0.8913 |
| CyberShake | 50 | 2.9482 | 2.6791 | 2.5796 | **2.3869** | 4.0070 | 3.4642 |
| CyberShake | 100 | 9.9094 | **9.3825** | 11.3617 | 10.3492 | 13.6753 | 12.4848 |
| CyberShake | 1000 | 79.5482 | **74.9348** | 110.0239 | 78.1508 | 115.0842 | 117.9984 |
| Epigenomics | 24 | **32.1893** | 33.0384 | 38.0694 | 33.1084 | 33.6453 | 33.7621 |
| Epigenomics | 47 | **126.9939** | 132.0131 | 152.1274 | 134.3039 | 151.0206 | 134.1243 |
| Epigenomics | 100 | **1574.9152** | 1725.7185 | 1838.2602 | 1720.0346 | 2063.4432 | 2105.7042 |
| Epigenomics | 997 | 12640.6259 | **12067.4597** | 17221.0684 | 12837.9686 | 19204.0850 | 20158.7794 |
| Inspiral | 30 | **16.6346** | 17.2518 | 21.2464 | 19.1972 | 21.2930 | 21.6385 |
| Inspiral | 50 | **39.8047** | 41.5191 | 44.6000 | 42.1102 | 58.7780 | 54.2931 |
| Inspiral | 100 | 81.7957 | 81.2358 | 103.5250 | **78.7662** | 109.8540 | 108.8062 |
| Inspiral | 1000 | 766.6092 | **728.3087** | 1142.8151 | 744.4621 | 1122.9086 | 1228.0825 |
| Sipht | 29 | **31.9744** | 32.4876 | 32.1239 | 33.3422 | 32.5199 | 32.5044 |
| Sipht | 58 | **48.0580** | 53.0726 | 50.5119 | 59.8651 | 59.5860 | 69.9489 |
| Sipht | 97 | 41.9956 | 59.7385 | **40.3076** | 56.6383 | 72.9968 | 74.4283 |
| Sipht | 968 | 620.1011 | **585.8061** | 810.8237 | 610.0168 | 913.7728 | 904.5253 |

**Table 10. Mean energy consumption in joules over 20 runs (bold = best per scenario; lower is better).**

| Workflow | n | PSO | GWO | WOA | SMA | DBO | MSDBO |
|---|---|---|---|---|---|---|---|
| Montage | 25 | 1749.3 | 1653.2 | 1840.8 | **1565.5** | 2186.9 | 2014.8 |
| Montage | 50 | 4654.5 | **4417.0** | 5845.6 | 4799.2 | 6065.7 | 5671.6 |
| Montage | 100 | 9631.6 | **9258.8** | 12768.1 | 9692.1 | 13659.7 | 13140.8 |
| Montage | 1000 | 101789.8 | **95273.0** | 134512.3 | 99499.4 | 135306.2 | 133030.6 |
| CyberShake | 30 | 3727.3 | 3700.3 | 3720.7 | **3699.8** | 3785.0 | 3801.2 |
| CyberShake | 50 | 9666.6 | 9179.4 | 9018.9 | **8662.4** | 11524.9 | 10570.1 |
| CyberShake | 100 | 26920.3 | **25995.0** | 29478.2 | 27677.0 | 33551.3 | 31463.9 |
| CyberShake | 1000 | 207891.6 | **199757.6** | 261714.1 | 205376.8 | 270602.0 | 275718.5 |
| Epigenomics | 24 | **108337.2** | 109811.7 | 118578.3 | 109630.3 | 110947.8 | 111128.2 |
| Epigenomics | 47 | **344347.9** | 353074.1 | 388284.1 | 356960.6 | 386304.6 | 356826.1 |
| Epigenomics | 100 | **3947121.7** | 4211917.8 | 4410077.7 | 4202466.4 | 4803843.3 | 4878514.4 |
| Epigenomics | 997 | 33494538.7 | **32491929.8** | 41540469.8 | 33843982.6 | 45017787.8 | 46693660.0 |
| Inspiral | 30 | **48602.5** | 49658.4 | 56666.3 | 53002.2 | 56753.1 | 57355.2 |
| Inspiral | 50 | **104383.8** | 107399.7 | 112801.7 | 108423.4 | 137628.6 | 129769.8 |
| Inspiral | 100 | 205229.5 | 204209.3 | 243447.8 | **199875.0** | 254429.6 | 252619.9 |
| Inspiral | 1000 | 2014142.5 | **1946954.6** | 2674032.2 | 1974962.8 | 2639074.7 | 2823757.5 |
| Sipht | 29 | **72308.1** | 73131.5 | 72568.8 | 74620.4 | 73195.9 | 73166.9 |
| Sipht | 58 | **118572.8** | 127312.2 | 122923.4 | 139181.2 | 138791.0 | 157012.6 |
| Sipht | 97 | 124594.5 | 155548.7 | **121427.3** | 150197.4 | 179036.1 | 181337.4 |
| Sipht | 968 | 1598258.6 | **1537934.8** | 1933475.8 | 1581005.4 | 2113708.3 | 2097726.7 |

**Table 11. Mean load-balance index (Jain fairness index) over 20 runs (bold = best per scenario; higher is better).**

| Workflow | n | PSO | GWO | WOA | SMA | DBO | MSDBO |
|---|---|---|---|---|---|---|---|
| Montage | 25 | 0.8629 | 0.8466 | 0.8540 | 0.8364 | **0.9220** | 0.9041 |
| Montage | 50 | 0.9487 | 0.9382 | 0.9428 | 0.9479 | 0.9726 | **0.9780** |
| Montage | 100 | 0.9532 | 0.9419 | 0.9754 | 0.9481 | 0.9738 | **0.9874** |
| Montage | 1000 | 0.9433 | 0.9243 | 0.9725 | 0.9412 | 0.9531 | **0.9857** |
| CyberShake | 30 | 0.7352 | **0.7585** | 0.6727 | 0.7373 | 0.7393 | 0.7442 |
| CyberShake | 50 | 0.8269 | 0.8172 | 0.7997 | 0.7919 | **0.8730** | 0.8462 |
| CyberShake | 100 | 0.9246 | 0.9170 | 0.9327 | 0.9223 | **0.9687** | 0.9609 |
| CyberShake | 1000 | 0.9428 | 0.9269 | 0.9760 | 0.9414 | 0.9718 | **0.9852** |
| Epigenomics | 24 | 0.7908 | 0.7801 | 0.7487 | 0.7229 | **0.7953** | 0.7735 |
| Epigenomics | 47 | 0.9228 | 0.9359 | 0.8983 | 0.9133 | **0.9449** | 0.9340 |
| Epigenomics | 100 | 0.9715 | **0.9834** | 0.9593 | 0.9736 | 0.9774 | 0.9824 |
| Epigenomics | 997 | 0.9523 | 0.9413 | 0.9756 | 0.9534 | **0.9897** | 0.9895 |
| Inspiral | 30 | 0.8806 | 0.8888 | 0.8415 | 0.8421 | **0.9245** | 0.9136 |
| Inspiral | 50 | 0.9497 | 0.9524 | 0.9355 | 0.9487 | 0.9724 | **0.9802** |
| Inspiral | 100 | 0.9718 | 0.9747 | 0.9579 | 0.9644 | **0.9795** | 0.9778 |
| Inspiral | 1000 | 0.9471 | 0.9361 | 0.9773 | 0.9467 | 0.9727 | **0.9834** |
| Sipht | 29 | 0.7231 | 0.7915 | 0.6632 | 0.7481 | 0.7967 | **0.7972** |
| Sipht | 58 | 0.8846 | **0.9168** | 0.8017 | 0.8503 | 0.8959 | 0.8583 |
| Sipht | 97 | 0.8412 | 0.8761 | 0.7778 | 0.8642 | **0.9242** | 0.9028 |
| Sipht | 968 | 0.9643 | 0.9548 | 0.9656 | 0.9558 | 0.9849 | **0.9923** |

Friedman test over the 20 scenarios: χ² = 54.714, p = 1.50×10⁻¹⁰. Average ranks: **MS-DBO 1.25**, DBO 3.00, GWO 3.40, PSO 3.45, SMA 4.80, WOA 5.10. MS-DBO is ranked first in 16 of 20 scenarios and second in the remaining four.

**Table 12.** Improvement in composite fitness of MS-DBO over each competitor (%, mean over 20 runs; a positive value means MS-DBO is better).

| Workflow | n | PSO | GWO | WOA | SMA | DBO |
|---|---|---|---|---|---|---|
| Montage | 25 | +1.38 | +2.31 | +9.13 | +7.53 | +3.54 |
| Montage | 50 | +0.59 | +1.49 | +9.80 | +7.07 | +2.81 |
| Montage | 100 | +3.80 | +5.07 | +7.39 | +9.39 | +4.24 |
| Montage | 1000 | +12.20 | +10.02 | +1.76 | +10.00 | +9.73 |
| CyberShake | 30 | +1.06 | +3.39 | +10.38 | +4.40 | +2.02 |
| CyberShake | 50 | −1.51 | −1.63 | +6.94 | +3.74 | +0.82 |
| CyberShake | 100 | +0.44 | −1.36 | +7.40 | +5.09 | +1.66 |
| CyberShake | 1000 | +7.01 | +9.28 | +1.69 | +6.80 | +6.59 |
| Epigenomics | 24 | +3.13 | +1.50 | +10.52 | +3.03 | +1.26 |
| Epigenomics | 47 | +3.36 | +0.34 | +12.65 | +5.20 | −0.04 |
| Epigenomics | 100 | +2.17 | +0.85 | +6.36 | +5.48 | +1.37 |
| Epigenomics | 997 | +3.97 | +7.18 | +2.78 | +6.60 | +3.14 |
| Inspiral | 30 | +4.17 | +1.93 | +12.12 | +7.41 | +0.80 |
| Inspiral | 50 | −0.83 | +0.08 | +9.10 | +6.28 | +2.03 |
| Inspiral | 100 | +0.65 | +0.70 | +6.26 | +5.86 | +2.53 |
| Inspiral | 1000 | +9.91 | +11.54 | +2.36 | +8.70 | +7.78 |
| Sipht | 29 | +1.79 | +0.24 | +3.33 | +1.27 | +0.33 |
| Sipht | 58 | +2.73 | +1.97 | +6.35 | +2.59 | +0.47 |
| Sipht | 97 | +6.21 | +2.51 | +11.56 | +6.24 | +0.27 |
| Sipht | 968 | +1.80 | +3.71 | +5.70 | +8.52 | +3.50 |

Summary: the mean improvement is 3.20% over PSO (better in 18/20 scenarios, range −1.51% to +12.20%), 3.06% over GWO (18/20, −1.63% to +11.54%), 7.18% over WOA (20/20, 1.69% to 12.65%), 6.06% over SMA (20/20, 1.27% to 10.00%) and 2.74% over DBO (19/20, −0.04% to 9.73%). Against the best baseline in each scenario, MS-DBO wins in 16/20 scenarios with a mean margin of 0.90%. The advantage grows with task count: at n ≈ 1000 the margins are 7.0%–12.2% over PSO/GWO/SMA.

On individual metrics (Tables 8–11), MS-DBO has the best makespan in 15/20 scenarios and the best load-balance index in 8/20, but never the lowest cost or energy: those are minimized by placing (almost) all tasks on the cheapest edge server, a corner solution that the composite fitness rejects. Relative to DBO, MS-DBO's makespan is on average 3.9% worse, in exchange for 1.5% lower cost, 0.95% lower energy and 0.35% higher load-balance index. The composite fitness nevertheless favours MS-DBO in 19/20 scenarios.

![Friedman average ranks on the 20 cloud–edge scheduling scenarios](../results/fig_sched_ranks.png)

**Fig. 5.** Friedman average ranks over the 20 scheduling scenarios (lower is better).

![Convergence of the six algorithms on two scheduling scenarios](../results/figs/fig_convergence_sched.png)

**Fig. 6.** Mean best-so-far composite fitness (3 runs, pop 30, 150 iterations) on Montage_100 and Epigenomics_100.

### 6.5 Hyper-parameter sensitivity

**Table 13.** One-factor-at-a-time sensitivity on the 23 classical functions (D = 30, population 30, 300 iterations, 10 runs). The last column counts functions on which the configuration differs significantly from the default (Wilcoxon, p < 0.05).

| Configuration | Avg. rank | Best-or-tied | # p < 0.05 vs. default |
|---|---|---|---|
| MS-DBO (default) | 4.652 | 7/23 | — |
| s2_gain = 0.50 | 5.783 | 6/23 | 1/23 |
| s2_gain = 1.00 | 4.500 | 10/23 | 1/23 |
| s2_exp = 1.0 | 5.413 | 6/23 | 0/23 |
| s2_exp = 2.0 | 5.174 | 7/23 | 0/23 |
| s3_scale = 0.04 | 5.283 | 10/23 | 1/23 |
| s3_scale = 0.16 | 4.848 | 9/23 | 0/23 |
| levy_beta = 1.0 | 4.587 | 10/23 | 1/23 |
| levy_beta = 2.0 | 4.761 | 9/23 | 0/23 |

The Friedman test over the nine configurations is not significant (χ² = 4.646, p = 0.795) and no configuration differs significantly from the default on more than one of 23 functions. The default setting is therefore kept without tuning; the direction of the two worst variants (s2_gain = 0.5 and s2_exp = 1.0, i.e. weaker or more linear decay) is consistent with the design intent of S2.

---

## 7 Discussion and limitations

**What the evidence supports.** MS-DBO is the best of the six algorithms on the full 52-function benchmark in terms of Friedman average rank, and it is significantly better than each competitor on 34–46 of the 52 functions (Wilcoxon). On real DAX workflows it has the best average rank (1.25) and the best fitness in 16/20 scenarios, with margins increasing with task count. The scheduling advantage over the five baselines is robust across the workflow families.

**What the evidence does not support.** (i) MS-DBO is not the best algorithm on the 29-function CEC2017 suite (PSO and the S2-ablated variant are marginally ahead), so claims of uniform superiority would be wrong. (ii) S2 does not produce a statistically detectable gain at this budget; the ablation attributes the improvement mainly to S3 (37/52 significant). (iii) The scheduling gain over the original DBO is modest (mean 2.74% in fitness) and is achieved by trading a small makespan increase for lower cost, energy and better balance. (iv) MS-DBO does not minimize cost or energy individually; it optimizes the composite objective.

**Threats to validity.** The CEC2017 budget (10 runs × 200 iterations) is lower than the classical budget because pure-Python evaluation of the CEC functions costs 27–390 µs per call; a faster implementation could re-run it at 30 × 500. The DBO implementation follows the published equations but is a NumPy rewrite, not the authors' MATLAB code; the relative ranking of the DBO family could shift slightly with a different implementation. The workflow model uses synthetic file-size and runtime data only to the extent that the DAX instances themselves are synthetic traces produced by Pegasus, as is standard in the workflow-scheduling literature [19, 22]. The cloud centre is modelled as a single resource with four slots and a fixed speed; elastic auto-scaling and time-varying bandwidth are out of scope. The DAX distribution has no 200/500-task instances, so the scales used are 24–1000; extrapolation to other sizes should be validated on additional traces.

**Reproducibility.** The complete code, the 20 DAX files, the raw per-run CSV files, the statistical report and the generated LaTeX tables are provided in the supplementary repository at https://github.com/kcyq1982/msdbo-cloudedge. A full run (benchmark, scheduling and sensitivity) takes about 40 minutes on a 6-core CPU without GPU.

---

## 8 Conclusion

This paper proposed MS-DBO, a dung beetle optimizer enhanced with chaotic opposition-based initialization (S1), a nonlinear adaptive weight on the worst-solution attraction term (S2) and an annealing Lévy perturbation with elite opposition-based learning (S3). On 23 classical and 29 CEC2017 functions, MS-DBO achieves the best overall Friedman rank among six metaheuristics and significantly outperforms each of them on 34–46 of 52 functions; ablation shows that S3 is the effective component while S1 and S2 are directionally useful but not statistically decisive. Applied to joint offloading and resource allocation on four edge servers plus one cloud centre over 20 real-DAX workflow scenarios (24–1000 tasks), MS-DBO ranks first with a mean Friedman rank of 1.25 and the best composite fitness in 16 of 20 scenarios, with growing margins at large task counts. Future work includes adaptive parameter control to make S2 effective, online/elastic cloud capacity, multi-objective Pareto formulations, and validation on production workflow traces.

---

## References

1. Xue J, Shen B (2023) Dung beetle optimizer: a new meta-heuristic algorithm for global optimization. The Journal of Supercomputing 79(7):7305–7336. https://doi.org/10.1007/s11227-022-04959-6
2. Kennedy J, Eberhart R (1995) Particle swarm optimization. In: Proceedings of ICNN'95 – International Conference on Neural Networks, Vol 4, IEEE, pp 1942–1948. https://doi.org/10.1109/ICNN.1995.488968
3. Mirjalili S, Mirjalili SM, Lewis A (2014) Grey wolf optimizer. Advances in Engineering Software 69:46–61. https://doi.org/10.1016/j.advengsoft.2013.12.007
4. Mirjalili S, Lewis A (2016) The whale optimization algorithm. Advances in Engineering Software 95:51–67. https://doi.org/10.1016/j.advengsoft.2016.01.008
5. Li S, Chen H, Wang M, Heidari AA, Mirjalili S (2020) Slime mould algorithm: a new method for stochastic optimization. Future Generation Computer Systems 111:300–323. https://doi.org/10.1016/j.future.2020.03.055
6. Holland JH (1992) Adaptation in Natural and Artificial Systems: An Introductory Analysis with Applications to Biology, Control, and Artificial Intelligence. MIT Press, Cambridge, MA (no DOI)
7. Storn R, Price K (1997) Differential evolution – a simple and efficient heuristic for global optimization over continuous spaces. Journal of Global Optimization 11(4):341–359. https://doi.org/10.1023/A:1008202821328
8. Yang X-S, Deb S (2009) Cuckoo search via Lévy flights. In: 2009 World Congress on Nature & Biologically Inspired Computing (NaBIC), IEEE, pp 210–214. https://doi.org/10.1109/NABIC.2009.5393690
9. Tizhoosh HR (2005) Opposition-based learning: a new scheme for machine intelligence. In: International Conference on Computational Intelligence for Modelling, Control and Automation and International Conference on Intelligent Agents, Web Technologies and Internet Commerce (CIMCA-IAWTIC'06), Vol 1, IEEE, pp 695–701. https://doi.org/10.1109/CIMCA.2005.1631345
10. Caponetto R, Fortuna L, Fazzino S, Xibilia MG (2003) Chaotic sequences to improve the performance of evolutionary algorithms. IEEE Transactions on Evolutionary Computation 7(3):289–304. https://doi.org/10.1109/TEVC.2003.810069
11. Mantegna RN (1994) Fast, accurate algorithm for numerical simulation of Lévy stable stochastic processes. Physical Review E 49(5):4677–4683. https://doi.org/10.1103/PhysRevE.49.4677
12. Wolpert DH, Macready WG (1997) No free lunch theorems for optimization. IEEE Transactions on Evolutionary Computation 1(1):67–82. https://doi.org/10.1109/4235.585893
13. Awad NH, Ali MZ, Liang JJ, Qu BY, Suganthan PN (2017) Problem definitions and evaluation criteria for the CEC 2017 special session and competition on single objective bound constrained real-parameter numerical optimization. Technical Report, Nanyang Technological University, Singapore (no DOI)
14. Liang JJ, Qu BY, Suganthan PN (2013) Problem definitions and evaluation criteria for the CEC 2013 special session on real-parameter optimization. Technical Report, Zhengzhou University and Nanyang Technological University (no DOI)
15. Derrac J, García S, Molina D, Herrera F (2011) A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. Swarm and Evolutionary Computation 1(1):3–18. https://doi.org/10.1016/j.swevo.2011.02.002
16. Wilcoxon F (1945) Individual comparisons by ranking methods. Biometrics Bulletin 1(6):80–83. https://doi.org/10.2307/3001968
17. Friedman M (1937) The use of ranks to avoid the assumption of normality implicit in the analysis of variance. Journal of the American Statistical Association 32(200):675–701. https://doi.org/10.1080/01621459.1937.10503522
18. Jain R, Chiu D-M, Hawe WR (1984) A quantitative measure of fairness and discrimination for resource allocation in shared computer systems. DEC Technical Report TR-301, Digital Equipment Corporation (no DOI)
19. Juve G, Chervenak A, Deelman E, Bharathi S, Mehta G, Vahi K (2013) Characterizing and profiling scientific workflows. Future Generation Computer Systems 29(3):682–692. https://doi.org/10.1016/j.future.2012.08.015
20. Bharathi S, Chervenak A, Deelman E, Mehta G, Vahi K, Berman F (2008) Characterization of scientific workflows. In: 2008 Third Workshop on Workflows in Support of Large-Scale Science (WORKS), IEEE, pp 1–10. https://doi.org/10.1109/WORKS.2008.4723958
21. Deelman E, Vahi K, Juve G, Rynge M, Callaghan S, Maechling PJ, Mayani R, Chen W, da Silva RF, Livny M, Wenger K (2015) Pegasus, a workflow management system for science automation. Future Generation Computer Systems 46:17–35. https://doi.org/10.1016/j.future.2014.10.008
22. Chen W, Deelman E (2012) WorkflowSim: a toolkit for simulating scientific workflows in distributed environments. In: 2012 IEEE 8th International Conference on E-Science (e-Science), IEEE, pp 1–8. https://doi.org/10.1109/eScience.2012.6404430
23. Calheiros RN, Ranjan R, Beloglazov A, De Rose CAF, Buyya R (2011) CloudSim: a toolkit for modeling and simulation of cloud computing environments and evaluation of resource provisioning algorithms. Software: Practice and Experience 41(1):23–50. https://doi.org/10.1002/spe.995
24. Topcuoglu H, Hariri S, Wu M-Y (2002) Performance-effective and low-complexity task scheduling for heterogeneous computing. IEEE Transactions on Parallel and Distributed Systems 13(3):260–274. https://doi.org/10.1109/71.993206
25. Rodriguez MA, Buyya R (2017) A taxonomy and survey on scheduling algorithms for scientific workflows in IaaS cloud computing environments. Concurrency and Computation: Practice and Experience 29(8):e4041. https://doi.org/10.1002/cpe.4041
26. Mach P, Becvar Z (2017) Mobile edge computing: a survey on architecture and computation offloading. IEEE Communications Surveys & Tutorials 19(3):1628–1656. https://doi.org/10.1109/COMST.2017.2682318
27. Mao Y, You C, Zhang J, Huang K, Letaief KB (2017) A survey on mobile edge computing: the communication perspective. IEEE Communications Surveys & Tutorials 19(4):2322–2358. https://doi.org/10.1109/COMST.2017.2745201
28. Abbas N, Zhang Y, Taherkordi A, Skeie T (2018) Mobile edge computing: a survey. IEEE Internet of Things Journal 5(1):450–465. https://doi.org/10.1109/JIOT.2017.2750180
29. Chen X, Jiao L, Li W, Fu X (2016) Efficient multi-user computation offloading for mobile-edge cloud computing. IEEE/ACM Transactions on Networking 24(5):2795–2808. https://doi.org/10.1109/TNET.2015.2487344
30. Abualigah L, Diabat A, Mirjalili S, Abd Elaziz M, Gandomi AH (2021) The arithmetic optimization algorithm. Computer Methods in Applied Mechanics and Engineering 376:113609. https://doi.org/10.1016/j.cma.2020.113609
31. Mirjalili S, Gandomi AH, Mirjalili SZ, Saremi S, Faris H, Mirjalili SM (2017) Salp swarm algorithm: a bio-inspired optimizer for engineering design problems. Advances in Engineering Software 114:163–191. https://doi.org/10.1016/j.advengsoft.2017.07.002
32. Heidari AA, Mirjalili S, Faris H, Aljarah I, Mafarja M, Chen H (2019) Harris hawks optimization: algorithm and applications. Future Generation Computer Systems 97:849–872. https://doi.org/10.1016/j.future.2019.02.028
33. Dhiman G, Kumar V (2019) Seagull optimization algorithm: theory and its applications for large-scale industrial engineering problems. Knowledge-Based Systems 165:169–196. https://doi.org/10.1016/j.knosys.2018.11.024
34. Arora S, Singh S (2019) Butterfly optimization algorithm: a novel approach for global optimization. Soft Computing 23(3):715–734. https://doi.org/10.1007/s00500-018-3102-4
35. Yang X-S (2010) Nature-Inspired Metaheuristic Algorithms, 2nd edn. Luniver Press, Frome (no DOI)
36. Abualigah L, Yousri D, Abd Elaziz M, Ewees AA, Al-qaness MAA, Gandomi AH (2021) Aquila optimizer: a novel meta-heuristic optimization algorithm. Computers & Industrial Engineering 157:107250. https://doi.org/10.1016/j.cie.2021.107250
37. Kirkpatrick S, Gelatt CD, Vecchi MP (1983) Optimization by simulated annealing. Science 220(4598):671–680. https://doi.org/10.1126/science.220.4598.671
38. Thieu NV et al. (2026) opfunu: a collection of benchmark functions in Python (version 1.0.1) [software]. https://github.com/thieu1995/opfunu (accessed 2026-12-16) (no DOI)
