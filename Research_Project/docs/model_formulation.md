# Model formulation (final)

Pharmaceutical many-objective inventory routing problem, reformulated after
the editorial desk-reject (IJITS Research) and an independent audit. This
document is the single technical reference. The CPLEX model (`models/`), the
metaheuristic decoder/evaluator (`solvers/nsga3/decoder.py`,
`solvers/nsga3/evaluator.py`), the local-search repair
(`solvers/qinsga3/repair.py`) and the independent checker
(`tests/solution_checker.py`) all implement exactly what is written here.
The same model in French, for the paper: `docs/modele_IRP_corrige.docx`.

## 1. Editor's remarks and how they are answered

| # | Remark | Answer |
|---|---|---|
| E1 | Replenishment in Sec. 3.2 (= quantity shipped) contradicts (c7) (= demand due) | The replenishment is now a **decision**: supplier order `r_p,t` with order indicator and fixed ordering cost (C6, C8). |
| E2 | Eq. (7) multiplied distance × load × a cost per km; empty return legs were free | Transport cost in three terms with their own units: €/route, €/vehicle-km (every arc, empty return included), €/(unit·km). Vehicles return empty (C4). |
| E3 | f4 varied only through the scaled depot inventory already in the holding cost | f4 = **peak net working capital** per period (stock value + receivables − payables), cyclic accounting and closed stock cycle (C7). A peak is not a scaled sum of stock. Payoff table in §8. |
| E4 | One synthetic instance per size | `data/replicates/` (independent instances per size). |
| E5 | ≈ 10.6 % more evaluations for the proposed method | The proposed method is now pymoo's NSGA-III with one more crossover operator (`solvers/qinsga3/`): same evaluation loop, no extra evaluation. All algorithms run on the same budget **in evaluations** and report the exact count. |
| E6 | Different parallelisation; runtimes inconclusive | All algorithms evaluate serially by default, use the same final-front rule (feasible non-dominated set of the last population) and the same final repair. |
| E7 | Component analysis does not isolate the mechanisms | The method has two components: the block crossover and the Q-bit register that chooses the parent of each block. `scripts/run_ablation.py` varies the block share (0 = NSGA-III, 0.25, 0.5, 0.75, 1) and adds the share 0.5 with P fixed at 1/2 (Q-bits never rotate, isolating the Q-bit learning), same budget and seeds, paired Wilcoxon tests against share 0.5; the Q-bit register is also compared with the same crossover at P = 1/2 on the benchmarks in `solvers/qinsga3/README.md` (Design choices). |
| E8 | No representative plans, no independent formulation check | `scripts/export_plan.py` (knee solution: orders, stock, WC, routes); `tests/` (independent checker + CPLEX cross-check). |

## 2. Sets

| Symbol | Meaning |
|---|---|
| `N = {0} ∪ C` | nodes; 0 = depot, C = clients |
| `A` | arcs (i, j), i ≠ j |
| `T = {1..n_T}` | periods (repeating cycle for the financial accounting) |
| `K = K^c ∪ K^a` | refrigerated / standard vehicles |
| `P = {c, a}` | product classes; `p(l,t')` = class of client l's demand due in t'. GDP ranges (2–8 °C, 15–25 °C) are disjoint: a truck carries one class |

## 3. Parameters (every key required in the instance JSON)

| Symbol | Key | Unit | Value in the instances |
|---|---|---|---|
| `q_l,t'`, `p(l,t')` | `q_lt`, `cold` | units, bool | data |
| `Q_k`, `v_k`, `K^c` | `Q`, `v`, `frigo_trucks` | units, km/h | data |
| coordinates → `d_ij` | `sets.coordinates` | km | data |
| `s` | `service_time` | h (client service = depot loading) | 0.25 |
| `τ^max` | `tau_max` | h | 10 |
| `ET_l`, `LT_l` | `ET`, `LT` (per client) | h (morning, afternoon or full-day reception window) | [0.25, 4.5], [3.5, 8] or [0.25, 8]; clients 1–15 full day (exact-validation instances) |
| `c^E`, `c^L` | `c_early`, `c_late` | €/h early (arrival before the reception opens) / late (after it closes) | 20 / 40 |
| `F^V` | `F_veh` | €/route | 20 |
| `c^D` | `c_km` | €/vehicle-km | 0.8 |
| `c^R` | `c_refrig` | €/h refrigeration unit (→ c^R/v_k €/km) | 3 |
| `c^Q` | `c_load` | €/(unit·km) | 0.002 |
| `I^0`, `I^min`, `I^max` | `I_O_init_*`, `I_O_min_*`, `I_O_max_*` | units | data |
| `h_c`, `h_a` | `h_cold`, `h_ambient` | €/(unit·period) | 0.12 / 0.05 (ambient: 25 %/yr × P^pur × 15/365; cold ≈ 2.4 × ambient, refrigerated GDP warehousing costs 2–3 times more) |
| `F^O` | `F_order` | €/order | 50 |
| `h^C_c`, `h^C_a` | `h_client_cold`, `h_client_ambient` | €/(unit·period) at a client | 0.18 / 0.075 (1.5 × depot: pharmacy storage space costs more per unit than a central warehouse) |
| `U_l,p` | `U_client_cold`, `U_client_ambient` (per client) | units, end-of-period client stock of class p | largest one-period demand of class p of the client (0 without demand of that class) |
| `π^S_l`, `π^P_p` | `P_sale`, `P_purchase` | €/unit | data / 5 (same value for both classes in the current instances) |
| `L^S`, `L^P` | `L_S`, `L_P` | periods (1 period = 15 days) | 3 (45 days) / 2 (30 days) |
| CMEM: `g, C_r, C_d, A_f, ρ, a, w, μ, e^CO2, κ` | `g, Cr, Cd, A_f, rho, a, w, unit_mass, e_co2, fuel_energy` | see §5 (μ = mass of one unit, κ = fuel energy in J/L; φ = engine and drivetrain efficiency, φ = 1 in the current code and instances: a constant factor on Z2, it changes no solution and no normalised HV) | 9.81, 0.01, 0.7, 3.912, 1.2041, 0, 6350, 10, 2.67, 36e6 (vehicle values of the PRP: Bektaş & Laporte 2011; Demir, Bektaş & Laporte 2012) |

Derived constants: time big-M `τ^max + s + d_ij/v_k` (≥ side) and `τ^max` (≤ side), and
`M^R_p = I^max_p − I^min_p + Σ_{k of class p} Q_k` (largest useful order, C8).

## 4. Decision variables

| Variable | Domain | Meaning |
|---|---|---|
| `x_ijtk` | {0,1} | vehicle k travels (i,j) in t |
| `f_ijtk` | ℤ≥0 | load on the arc (whole units) |
| `y_l,t,t'` | ℤ≥0, t ≤ t' | delivered to l in t for the demand due in t' |
| `r_p,t`, `z_p,t` | ℤ≥0, {0,1} | supplier order of class p received in t; order placed |
| `I_p,t` | ≥ 0 | depot stock at the end of t |
| `a^k_i,t`, `e^k_t` | [0, τ^max] | arrival time at i, return time to the depot |
| `ε^k_l,t`, `η^k_l,t` | ≥ 0 | earliness, lateness (h) |
| `C^max_t` | [0, τ^max] | return time of the longest route of period t |
| `WC^max` | free | peak net working capital |

Derived: `Y_l,t = Σ_{t'≥t} y_l,t,t'`; `u^k_l,t = Σ_i x^k_i,l,t`;
`S_l,p,t = Σ_{t''≤t} Σ_{t'>t, p(l,t')=p} y_l,t'',t'` (class-p stock at client l at the end of t: delivered up to t for demand due after t; initial client stock 0, never negative because no demand is late);
`Ω_L(t)` = periods t, t−1, …, t−L+1 taken cyclically.

Code names: the objectives Z1–Z4 are `f1`–`f4` in the code; the variables are `x, f, q_prime (y), r, z, I_O_frigo / I_O_nonfrigo (I), a, e, w1 / w2 (ε / η), E (C^max), W (WC^max)`.

## 5. Objectives (all minimised)

```
Z1 = Σ_tk F^V Σ_j x_0jtk + Σ_ijtk c_k d_ij x_ijtk + Σ_ijtk c^Q d_ij f_ijtk
   + Σ_p,t h_p I_p,t + Σ_l,p,t h^C_p S_l,p,t + Σ_l,t,k (c^E ε^k_l,t + c^L η^k_l,t) + F^O Σ_p,t z_p,t   [€]
     with c_k = c^D + c^R/v_k for k ∈ K^c, c_k = c^D otherwise

Z2 = e^CO2 / (φ κ) · Σ_ijtk d^m_ij [ (a + g C_r)(w x_ijtk + μ f_ijtk) + ½ C_d A_f ρ v_k² x_ijtk ]    [kg]
     (linearised CMEM, Bektas & Laporte 2011; v_k in m/s, d^m in m)

Z3 = Σ_t C^max_t,   C^max_t ≥ e^k_t   ∀k                                                         (C19)   [h]

Z4 = WC^max,   WC^max ≥ INV_t + AR_t − AP_t   ∀t                                                 (C18)   [€]
     INV_t = Σ_p π^P_p I_p,t ;  AR_t = Σ_l π^S_l Σ_{t'∈Ω_{L^S}(t)} Y_l,t' ;  AP_t = Σ_p π^P_p Σ_{t'∈Ω_{L^P}(t)} r_p,t'
```

## 6. Constraints

### 6.1 Vehicle routes

| # | Constraint |
|---|---|
| C1 | `Σ_j x_0jtk ≤ 1` and `Σ_j x_0jtk = Σ_i x_i0tk` (return to the depot, implied by C2; stated for readability) |
| C2 | flow conservation at every client, per vehicle and period (implies the return to the depot); at most one visit per client, vehicle and period (redundant: implied by C11 and C13; stated for readability) |
| C3 | `f_ijtk ≤ Q_k x_ijtk`, j ≠ 0 |
| C4 | `f_i0tk = 0` (return empty) |
| C11 | `Σ_{i∈N} f_iltk − Σ_{j∈N} f_ljtk ≥ u^k_l,t`  ∀l,t,k (no empty visit; with C3 and integer f, no subtour) and `Σ_{k∈K^p} u^k_l,t ≤ 1`  ∀l,t,p (one truck per class, client and period) |

### 6.2 Depot stock and supplier orders

| # | Constraint |
|---|---|
| C5 | `I^min_p ≤ I_p,t ≤ I^max_p` |
| C6 | `I_p,t = I_p,t−1 + r_p,t − Σ_l Σ_{t'≥t, p(l,t')=p} y_l,t,t'`, `I_p,0 = I^0_p` |
| C7 | `I_p,n_T = I^0_p` (closed cycle) |
| C8 | `r_p,t ≤ M^R_p z_p,t` |

### 6.3 Deliveries and client stock

| # | Constraint |
|---|---|
| C9 | `Σ_{t≤t'} y_l,t,t' = q_l,t'` (on time or early, never late) |
| C10 | `Σ_{k∈K^p} (Σ_{i∈N} f_iltk − Σ_{j∈N} f_ljtk) = Σ_{t'≥t, p(l,t')=p} y_l,t,t'`   ∀l∈C, t∈T, p∈P |
| C20 | `S_l,p,t ≤ U_l,p`  ∀l∈C, p∈P, t∈T (client storage capacity, end of period) |

### 6.4 Time and schedules

| # | Constraint |
|---|---|
| C12 | `a^k_0,t = 0` |
| C13 | `a^k_j,t = a^k_i,t + s + d_ij/v_k` if `x_ijtk = 1`, j ≠ 0 (big-M `τ^max + s + d_ij/v_k` on the ≥ side, `τ^max` on the ≤ side; for i = 0, s is the loading time) |
| C14 | `e^k_t = a^k_i,t + s + d_i0/v_k` if `x_i0tk = 1` |
| C15 | `e^k_t ≤ τ^max Σ_j x_0jtk` (shift length; e = 0 for an unused vehicle) |
| C16 | `ε^k_l,t ≥ ET_l − a^k_l,t − ET_l(1 − u^k_l,t)`, `η^k_l,t ≥ a^k_l,t − LT_l − max(0, τ^max − LT_l)·(1 − u^k_l,t)` (soft windows: penalised in Z1, never infeasible) |

### 6.5 Objective definitions

| # | Constraint |
|---|---|
| C18 | peak working capital (§5) |
| C19 | longest route of each period (§5) |

### 6.6 Formulation strengthening (not rules of the problem)

| # | Constraint |
|---|---|
| C17 | symmetry breaking, not a rule of the problem: identical vehicles (class, Q, v), each period: `Σ_j x_0jtk ≥ Σ_j x_0jtk'` for k < k' (removes only relabelled copies of a solution; the checker does not test it) |
| VI1 | `e^k_t ≥ Σ_{(i,j)∈A} (s_i + d_ij/v_k) x_ijtk`  ∀t∈T, k∈K |

Proof of validity of VI1 (valid inequality: it removes no feasible solution): on a used arc, C13 (and C14 for the return) holds with equality, `a^k_j,t = a^k_i,t + s_i + d_ij/v_k` (no waiting: windows are soft); with `a^k_0,t = 0` (C12), summing along the route gives `e^k_t = Σ (s_i + d_ij/v_k) x_ijtk`, and both sides are 0 for an unused vehicle (C15). Every feasible solution satisfies VI1, so it removes none and changes no optimum (checked by `test_valid_inequality_keeps_every_optimum`). Its use is the LP relaxation: with fractional x, the big-M of C13/C14 leave e almost free, and the bound of f3 stayed near 2.4 h for an optimum of 6.5 h; VI1 has no big-M and gives a realistic route duration at once. On the 10- and 15-client instances, f3 went from a 53 % and 85 % gap after 600 s to optimality in 4 s and 8 s.

## 7. Metaheuristic encoding

Chromosome = `[q(l,t)] + [priority(l)] + [order(p,t) ∈ [0,1]]`, D = nC·nT + nC + 2·nT genes.

For each period, the decoder:
1. Requests deliveries from the quantity genes (mandatory floor = demand of this class still uncovered; anticipation capped so that the client's end-of-period stock stays ≤ U_l,p).
2. Builds routes truck after truck by nearest neighbour biased by the priority genes, opening the next truck before exceeding τ^max (on the last truck of a class a mandatory delivery may still exceed it; G then reports the violation). Time windows are soft (penalised in Z1 through c^E, c^L): the priority genes let evolution order the clients, e.g. morning windows before afternoon ones.
3. Sets the order: `r = r_min + g·(r_max − r_min)` with `r_min` keeping I ≥ I^min, `r_max` keeping I ≤ I^max and I ≤ I^init + remaining demand; in the last period the order closes the cycle exactly.

Search-space restrictions of the decoder (subsets of the MILP's feasible set):
- anticipation only in periods whose demand has the same class;
- optional deliveries below 5 units are dropped;
- nearest-neighbour route construction.

Constraint vector G (fixed length `nT + 4nC·nT + 4nT + 2`): shift length (C15), demand never late per class, i.e. never delivered after its due period (C9, C10), client capacity per class (C20), depot bounds (C5), closed cycle (C7). Time-window lateness (η) is not in G: it is a soft cost in f1, exactly as in the MILP.

## 8. Verification and figures

`python -m pytest tests -q` (53 tests):
- independent checker vs decoder/evaluator on 6 instances, with and without the delivery-shift repair;
- CPLEX cross-check: decoded and repaired solutions fixed in the MILP are feasible there, with identical objectives;
- reverse cross-check: CPLEX optima (each objective minimised alone, instances 3 and 5) read back as routes and orders pass the independent checker with identical objectives, so the MILP admits nothing that breaks a rule of the formulation;
- the checker also rejects non-integer quantities and orders, malformed routes and unknown trucks;
- VI1 changes no optimum (every objective, instances 3 and 5);
- regression tests for every audit finding.

Payoff table: instance with 15 clients (n_T = 4, 1 + 1 trucks), CPLEX, every row optimal (gap ≤ 10⁻⁴). Each row: minimise the objective alone (its ideal), then keep it at that ideal and minimise the sum of the three other objectives, each divided by its own ideal (every row is Pareto-optimal; computed by `solvers/objective_calibration`):

| minimised | f1 (€) | f2 (kg) | f3 (h) | f4 (€) |
|---|---|---|---|---|
| f1 | **826.42** | 46.57 | 10.28 | 3,479 |
| f2 | 852.95 | **46.49** | **10.25** | 2,969 |
| f3 | 852.83 | 46.50 | **10.25** | 2,969 |
| f4 | 1,054.26 | 59.67 | 13.17 | **2,644** |

The financial objective f4 conflicts with the three operational ones: minimising f1 raises f4 by 32 %, and minimising f4 raises f1, f2 and f3 by 28 %. On this instance f2 and f3 almost coincide: with one truck per class, the longest route is essentially the longer of the two tours, so the shortest tours give both. Their conflict appears only with several trucks per class (from 30 clients), where balancing the routes (f3) costs kilometres (f2). (The 5-client instance gives the same picture: f1 → f4 +45 %, f4 → f1 +49 %.)

Size limits of the exact model (`scripts/cplex_limits.py --all --until-fail --timelimit 0 --out validation.csv`, results in `benchmarks/cplex/validation.csv`): each objective minimised alone, CPLEX 22.2, **no time limit**, 6 cores, 4 GB working memory, search tree up to 15 GB (compressed node files on disk). Sizes are solved in increasing order; an objective that is not proven optimal at one size is not run on larger ones. Values are the exact objective values of the best solution; "opt" = proven optimal (relative gap ≤ 0.01 %).

| clients | n_T | trucks | variables | f1 (€) | f2 (kg) | f3 (h) | f4 (€) |
|---|---|---|---|---|---|---|---|
| 3 | 4 | 1+1 | 339 | 329.92 opt 0.4 s | 9.99 opt 0.2 s | 3.38 opt < 0.1 s | 614 opt < 0.1 s |
| 5 | 4 | 1+1 | 695 | 410.67 opt 0.2 s | 16.27 opt 0.2 s | 4.54 opt 0.1 s | 871 opt < 0.1 s |
| 8 | 4 | 1+1 | 1,469 | 588.19 opt 2 s | 29.79 opt 0.9 s | 6.31 opt 0.9 s | 1,444 opt 0.1 s |
| 10 | 4 | 1+1 | 2,145 | 669.24 opt 4 s | 36.15 opt 3 s | 7.56 opt 2 s | 1,746 opt 0.2 s |
| 15 | 4 | 1+1 | 4,395 | 826.42 opt 18 s | 46.49 opt 10 s | 10.25 opt 4 s | 2,644 opt 0.4 s |
| 20 | 5 | 1+1 | 9,356 | 1,304.41, **not proven**: memory limit after 5.5 h, bound 1,227.69, gap 5.88 % | 72.31 opt 13 min | 15.83 opt 3 min | 3,290 opt 0.8 s |
| 25 | 5 | 1+1 | 14,181 | not run | 82.11 opt 20 min | 18.99 opt 5 min | 4,111 opt 2 s |

CPLEX proves all four objectives optimal up to 15 clients. From 20 clients on, f1 is no longer proven: the search tree exhausts the memory with a 5.9 % gap (on the same instance before the time-window correction, a 13 h run also ended on the memory limit with a 4.8 % gap: the gap closes very slowly). f2, f3 and f4 remain provable at 25 clients; f2 at 30 clients (6 periods, 2 + 2 trucks) still had a 9.2 % gap after 3.5 h when the exploration was stopped. The exact model therefore validates the metaheuristics up to 15 clients on all objectives (and up to 25 clients on f2, f3, f4); beyond, only the metaheuristics give solutions.

Two facts made the small instances provable: the valid inequality VI1 (f3 at 10 and 15 clients: from a 53 % and 85 % gap after 600 s to optimal in a few seconds) and full-day windows for clients 1–15 (with morning/afternoon windows, f1 at 10 clients kept a 12 % gap after 34 min; with full-day windows it is optimal in 5 s). Valid inequalities on the arrival times (a ≥ (s + d_0j/v)·u and a ≤ e − (s + d_j0/v)·u) were tested on f1 at 20 clients and did not move the bound (+0.04 %): they are not used.

Metaheuristic results (fronts, hypervolume, Wilcoxon tests, gap to CPLEX) come from `scripts/run_campaign.py` (`results/campaign/summary.csv`) and the DTLZ/MaF benchmarks from `scripts/run_benchmarks.py`; summary in `solvers/qinsga3/README.md` (Results). DTLZ/MaF: QI-NSGA-III vs NSGA-III 11 wins, 0 losses, 14 ties; vs MOEA/D 18 wins, 5 losses, 2 ties (IGD, 30 seeds, Mann–Whitney 5 %). IRP: campaign with 30 seeds per instance (20 from 400 clients on) being recomputed (quantum block crossover, seeded tournament); the run times in `summary.csv` were measured under different machine loads and do not compare the algorithms (under the same load both take the same time). All figures obtained before the current model, instances and QI-NSGA-III (quantum block crossover, December 2026) are obsolete and were removed from this document; they remain in the git history.

## 9. Experimental protocol

- Budget in evaluations `pop × n_gen` for all algorithms (pop 200; on the DTLZ/MaF benchmarks MOEA/D has 165 subproblems and runs more generations); exact count in `meta["n_evals"]`.
- Serial evaluation; same final-front rule; same final repair; same SBX/PM operators (p_c 0.9, η 20, p_m 1/D).
- Campaign `scripts/run_campaign.py`: NSGA-III and QI-NSGA-III on every instance of the series, 30 seeds per instance (20 from 400 clients on), paired Wilcoxon tests on the hypervolume (objectives normalised on the union of all fronts of the instance, reference point 1.1, HV divided by 1.1⁴); duplicate objective vectors removed from each front; gap of the best value of each objective to CPLEX up to 25 clients.
- QI-NSGA-III = pymoo NSGA-III in which each child is, with probability 0.5, made by a quantum block crossover instead of SBX (then the same PM): each block of genes is copied whole from one of two random parents, the parent being chosen by measuring the block's Q-bit (P = sin²θ, θ starting at π/4); after each survival a rotation gate moves θ toward the share of surviving children that took the block from the second parent (step 0.01π, P kept in [0.1, 0.9]). IRP blocks: one per client (its quantity genes and priority gene), one per product class (its order genes); DTLZ/MaF: one per variable. Same uniform initial population, survival and budget as NSGA-III; with a block share of 0 it is NSGA-III bit for bit (`tests/test_qinsga3.py`). Both use a CV tournament whose ties are broken with the run's seeded generator (`solvers/nsga3/selection.py`; pymoo's own draws them from an unseeded one), so every run is reproducible from its seed.

## 10. Points to keep in mind for the paper

- The cost values of §3 (F_veh, c_km, c_load, F_ord, h^C, U, L_S, L_P) need a source or a justification.
- One period = 15 days with one delivery day (routes ≤ τ^max = 10 h); the payment terms L_S = 3 and L_P = 2 periods are 45 and 30 days.
- The horizon must satisfy n_T > max(L_S, L_P) (≥ 4 periods); otherwise the receivable window covers the whole horizon and receivables are constant. Every instance of the series has n_T ≥ 4.
- Depot capacity is checked at the end of the period (cross-docking: the day's deliveries are prepared from the stock plus the day's arrival).
- Client inventory: a delivery made before its due period is held at the client until then, at the cost h^C_p (Z1) and within the capacity U_l,p (C20), both checked at the end of the period like the depot. Initial client stock is 0; since every demand of the horizon is delivered within the horizon, the client stock is back to 0 at the end (closed cycle, consistent with the cyclic accounting). Anticipation therefore has a cost in Z1 (h^C > h at the depot) and in Z4 (earlier invoice); the client values h^C and U need a source like the other costs.
- Service time s applies at each client (unloading) and at the depot on departure (loading), not on return: the vehicle returns empty (C4).
- The refrigeration cost c^R (€/h) is charged per driving hour (c^R/v_k per km), not during loading and unloading: a slight under-estimate, kept for linearity.
- Time windows are per client (morning / afternoon / full day) and soft. Morning and full-day windows open at s (end of the loading at the depot), so no client can be reached before its window opens unless the route order makes it (an afternoon client visited early); with ET = 0.5 h every client within 15 km of the depot paid an unavoidable earliness penalty, corrected in the instances. With no idle waiting, an early arrival is not shifted but penalised: c^E is the cost of an early, unplanned arrival for the client (of the order of a driver's hourly cost), c^L = 2·c^E.
- Receivables in f4 are billed on delivery (D_lt = quantity delivered, not demand due): delivering early also brings the invoice forward.
- Subtours are excluded twice: by C11 (a visit delivers ≥ 1 unit, so flow decreases along the route, with C3) and by C13 (arrival times strictly increase along a route, s > 0).
- The two product classes have disjoint fleets but are solved jointly: they share the delivery day (f3 = longest route over all trucks) and the depot cash (f4). A client may receive two visits per period, one per class.
- The f3 trade-off between trucks exists only with several trucks of a class: spreading clients shortens the longest route but adds fixed costs and kilometres. From 3 to 25 clients the fleet is 1 refrigerated + 1 standard truck (to keep CPLEX exact), so there f3 moves only through the route order and the choice of the delivery period; the fleet trade-off appears from 30 clients (2 + 2 trucks) on.
- Repair bias: every repair move must strictly improve f1 (the economic driver) without worsening f2, f3, f4, so repair only moves solutions towards f1 inside their dominance cone. Report it; `scripts/run_ablation.py` compares the algorithms without repair.
- Decoder bias: nearest-neighbour routes and one global priority gene per client restrict the search space (§7); the gap to CPLEX on small instances with n_T ≥ 4 measures this restriction.
- MOEA/D (DTLZ/MaF benchmarks only) uses the same evaluation budget but more generations (smaller population of subproblems); say so in the protocol.
- Reported objective values are recomputed from the solution (`exact_objective_values`): time-window penalties from the arrival times, ordering cost from the orders actually placed (r > 0). When an objective other than f1 is minimised, z and ε/η are only lower-bounded and may carry slack. For an f1 run stopped before optimality, CPLEX's gap is measured on the model's f1 (with that slack), so the reported gap can slightly overstate the gap of the reported value; proven optima are not affected.
- All results produced before this reformulation are obsolete. The old deliverables were removed; they remain in the git history.
