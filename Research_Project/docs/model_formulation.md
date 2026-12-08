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
| E5 | ≈ 10.6 % more evaluations for the proposed method | Root cause removed (full re-evaluation after each migration and after the last generation). All algorithms run on the same budget **in evaluations** and report the exact count. |
| E6 | Different parallelisation; runtimes inconclusive | All algorithms evaluate serially by default, use the same final-front rule (feasible non-dominated set of the last population) and the same final repair. |
| E7 | Component analysis does not isolate the mechanisms | `scripts/run_ablation.py`: one mechanism off at a time, same budget and seeds, NSGA-III reference, paired Wilcoxon tests. |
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
| `ET_l`, `LT_l` | `ET`, `LT` (per client) | h (morning, afternoon or full-day reception window) | [0.5, 4.5], [3.5, 8] or [0.5, 8] |
| `c^E`, `c^L` | `c_early`, `c_late` | €/h early (arrival before the reception opens) / late (after it closes) | 20 / 40 |
| `F^V` | `F_veh` | €/route | 20 |
| `c^D` | `c_km` | €/vehicle-km | 0.8 |
| `c^R` | `c_refrig` | €/h refrigeration unit (→ c^R/v_k €/km) | 3 |
| `c^Q` | `c_load` | €/(unit·km) | 0.002 |
| `I^0`, `I^min`, `I^max` | `I_O_init_*`, `I_O_min_*`, `I_O_max_*` | units | data |
| `h_c`, `h_a` | `h_cold`, `h_ambient` | €/(unit·period) | 0.12 / 0.05 (ambient: 25 %/yr × P^pur × 15/365; cold ≈ 2.4 × ambient, refrigerated GDP warehousing costs 2–3 times more) |
| `F^O` | `F_order` | €/order | 50 |
| `π^S_l`, `π^P` | `P_sale`, `P_purchase` | €/unit | data / 5 |
| `L^S`, `L^P` | `L_S`, `L_P` | periods (1 period = 15 days) | 3 (45 days) / 2 (30 days) |
| CMEM: `g, C_r, C_d, A_f, ρ, a, w, μ, e^CO2, κ` | `g, Cr, Cd, A_f, rho, a, w, unit_mass, e_co2, fuel_energy` | see §5 (μ = mass of one unit, κ = fuel energy in J/L) | 9.81, 0.01, 0.7, 3.912, 1.2041, 0, 6350, 10, 2.67, 36e6 (vehicle values of the PRP: Bektaş & Laporte 2011; Demir, Bektaş & Laporte 2012) |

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
`Ω_L(t)` = periods t, t−1, …, t−L+1 taken cyclically.

Code names: the objectives Z1–Z4 are `f1`–`f4` in the code; the variables are `x, f, q_prime (y), r, z, I_O_frigo / I_O_nonfrigo (I), a, e, w1 / w2 (ε / η), E (C^max), W (WC^max)`.

## 5. Objectives (all minimised)

```
Z1 = Σ_tk F^V Σ_j x_0jtk + Σ_ijtk c_k d_ij x_ijtk + Σ_ijtk c^Q d_ij f_ijtk
   + Σ_p,t h_p I_p,t + Σ_l,t,k (c^E ε^k_l,t + c^L η^k_l,t) + F^O Σ_p,t z_p,t                     [€]
     with c_k = c^D + c^R/v_k for k ∈ K^c, c_k = c^D otherwise

Z2 = e^CO2 / κ · Σ_ijtk d^m_ij [ (a + g C_r)(w x_ijtk + μ f_ijtk) + ½ C_d A_f ρ v_k² x_ijtk ]    [kg]
     (linearised CMEM, Bektas & Laporte 2011; v_k in m/s, d^m in m)

Z3 = Σ_t C^max_t,   C^max_t ≥ e^k_t   ∀k                                                         (C19)   [h]

Z4 = WC^max,   WC^max ≥ INV_t + AR_t − AP_t   ∀t                                                 (C18)   [€]
     INV_t = π^P Σ_p I_p,t ;  AR_t = Σ_l π^S_l Σ_{t'∈Ω_{L^S}(t)} Y_l,t' ;  AP_t = π^P Σ_p Σ_{t'∈Ω_{L^P}(t)} r_p,t'
```

## 6. Constraints

| # | Constraint |
|---|---|
| C1 | `Σ_j x_0jtk ≤ 1` |
| C2 | flow conservation at every client, per vehicle and period (implies the return to the depot); at most one visit per client, vehicle and period (implied by C13, stated explicitly) |
| C3 | `f_ijtk ≤ Q_k x_ijtk`, j ≠ 0 |
| C4 | `f_i0tk = 0` (return empty) |
| C5 | `I^min_p ≤ I_p,t ≤ I^max_p` |
| C6 | `I_p,t = I_p,t−1 + r_p,t − Σ_l Σ_{t'≥t, p(l,t')=p} y_l,t,t'`, `I_p,0 = I^0_p` |
| C7 | `I_p,n_T = I^0_p` (closed cycle) |
| C8 | `r_p,t ≤ M^R_p z_p,t` |
| C9 | `Σ_{t≤t'} y_l,t,t' = q_l,t'` (on time or early, never late) |
| C10 | `Σ_{k∈K^p} (Σ_{i∈N} f_iltk − Σ_{j∈N} f_ljtk) = Σ_{t'≥t, p(l,t')=p} y_l,t,t'`   ∀l∈C, t∈T, p∈P |
| C11 | `Σ_{i∈N} f_iltk − Σ_{j∈N} f_ljtk ≥ u^k_l,t`  ∀l,t,k (no empty visit; with C3 and integer f, no subtour) and `Σ_{k∈K^p} u^k_l,t ≤ 1`  ∀l,t,p (one truck per class, client and period) |
| C12 | `a^k_0,t = 0` |
| C13 | `a^k_j,t = a^k_i,t + s + d_ij/v_k` if `x_ijtk = 1`, j ≠ 0 (big-M `τ^max + s + d_ij/v_k` on the ≥ side, `τ^max` on the ≤ side; for i = 0, s is the loading time) |
| C14 | `e^k_t = a^k_i,t + s + d_i0/v_k` if `x_i0tk = 1` |
| C15 | `e^k_t ≤ τ^max Σ_j x_0jtk` (shift length; e = 0 for an unused vehicle) |
| C16 | `ε^k_l,t ≥ ET_l − a^k_l,t − ET_l(1 − u^k_l,t)`, `η^k_l,t ≥ a^k_l,t − LT_l − max(0, τ^max − LT_l)·(1 − u^k_l,t)` (soft windows: penalised in Z1, never infeasible) |
| C17 | identical vehicles (class, Q, v), each period: `Σ_j x_0jtk ≥ Σ_j x_0jtk'` for k < k' |
| C18 | peak working capital (§5) |
| C19 | longest route of each period (§5) |

## 7. Metaheuristic encoding

Chromosome = `[q(l,t)] + [priority(l)] + [order(p,t) ∈ [0,1]]`, D = nC·nT + nC + 2·nT genes.

For each period, the decoder:
1. Requests deliveries from the quantity genes (mandatory floor = demand of this class still uncovered).
2. Builds routes truck after truck by nearest neighbour biased by the priority genes, opening the next truck before exceeding τ^max. Time windows are soft (penalised in Z1 through c^E, c^L): the priority genes let evolution order the clients, e.g. morning windows before afternoon ones.
3. Sets the order: `r = r_min + g·(r_max − r_min)` with `r_min` keeping I ≥ I^min, `r_max` keeping I ≤ I^max and I ≤ I^init + remaining demand; in the last period the order closes the cycle exactly.

Search-space restrictions of the decoder (subsets of the MILP's feasible set):
- anticipation only in periods whose demand has the same class;
- optional deliveries below 5 units are dropped;
- nearest-neighbour route construction.

Constraint vector G (fixed length `nT + 2nC·nT + 4nT + 2`): shift length (C15), demand never late per class, i.e. never delivered after its due period (C9, C10), depot bounds (C5), closed cycle (C7). Time-window lateness (η) is not in G: it is a soft cost in f1, exactly as in the MILP.

## 8. Verification and figures

`python -m pytest tests -q` (41 tests):
- independent checker vs decoder/evaluator on 6 instances, with and without repair, every repair move alone;
- CPLEX cross-check: decoded and repaired solutions fixed in the MILP are feasible there, with identical objectives;
- reverse cross-check: CPLEX optima (each objective minimised alone, instances 3 and 5) read back as routes and orders pass the independent checker with identical objectives, so the MILP admits nothing that breaks a rule of the formulation;
- regression tests for every audit finding.

Payoff table, instance with 5 clients and n_T = 4 periods (> max(L_S, L_P), so f4 is meaningful), CPLEX, all rows optimal (gap < 10⁻⁴). Each row: minimise the objective alone (its ideal), then keep it at that ideal and minimise the sum of the three other objectives, each divided by its own ideal (every row is Pareto-optimal):

| minimised | f1 (€) | f2 (kg) | f3 (h) | f4 (€) |
|---|---|---|---|---|
| f1 | **668.10** | 38.53 | 4.58 | 4,765.00 |
| f2 | 699.52 | **38.39** | 4.58 | 3,915.00 |
| f3 | 783.52 | 44.80 | **4.33** | 3,915.00 |
| f4 | 1,034.62 | 56.53 | 9.92 | **2,972.50** |

Each ideal is reached only by its own row, and the spread is large: minimising f4 costs +55 % in f1, +47 % in f2 and more than doubles f3, while minimising f1 raises f4 by 60 %. With 15 clients and n_T = 6, CPLEX does not prove optimality within 300 s (f1: gap 57 %), which motivates the metaheuristics.

Objective structure on the fronts (3 instances: 100 clients n_T = 5, 100 clients r1 n_T = 9, 200 clients r4 n_T = 5; union of the feasible final fronts of NSGA-III and QI-NSGA-III variants, 2–3 seeds, 100 generations; 353 / 483 / 511 non-dominated solutions).

Pearson correlations (instance 100 / 100 r1 / 200 r4):

| | f2 | f3 | f4 |
|---|---|---|---|
| f1 | +0.80 / +0.54 / +0.73 | +0.77 / +0.39 / +0.62 | −0.55 / −0.42 / −0.80 |
| f2 | | +0.77 / +0.41 / +0.53 | −0.74 / −0.88 / −0.88 |
| f3 | | | −0.52 / −0.63 / −0.67 |

Objective reduction (δ-error, Brockhoff & Zitzler 2009; objectives normalised to [0, 1] on the front; δ = largest error on a removed objective among pairs whose dominance relation changes when only the kept subset is used; δ = 0 would mean the removed objectives are redundant):

| kept subset | δ (100 / 100 r1 / 200 r4) | share of the front still non-dominated |
|---|---|---|
| best 3-objective subset | 0.43 / 0.50 / 0.41 | 49 % / 57 % / 43 % |
| {f1, f2, f3} (drop f4) | 1.00 / 1.00 / 1.00 | 17 % / 23 % / 5 % |
| best 2-objective subset | 0.74 / 0.76 / 0.66 | — |

No subset of objectives preserves the dominance structure: removing any single objective already causes an error of at least 41 % of that objective's range on the front, and any 2-objective reduction at least 66 %. The problem is therefore not a bi-objective problem in disguise, although the front shows an operational side (f1, f2, f3, positively correlated) facing the financial objective f4.

Algorithm comparison on the same runs (hypervolume of each run's front, objectives normalised on the union, reference point 1.1; mean over seeds):

| instance | NSGA-III | QI-NSGA-III | QI-NSGA-III + repair | QI-NSGA-III, uniform initial θ |
|---|---|---|---|---|
| 100 clients | 0.902 | 0.498 | 0.500 | **0.956** |
| 100 clients r1 | 0.594 | 0.317 | 0.339 | **0.651** |
| 200 clients r4 | 0.525 | 0.395 | 0.405 | **0.606** |

With the classical initial θ = π/4 ± 0.05 every gene starts near the middle of its range (x ∈ [0.45, 0.55]), and QI-NSGA-III is clearly worse than NSGA-III; with a uniform initial population (θ = arccos(√U), now adopted in `solvers/qinsga3/chromosome.py`) it is better than NSGA-III on all three instances. The final repair changes the hypervolume by less than 0.03.

Gap to CPLEX on small instances (n_T = 4, best value over 5 seeds vs the CPLEX payoff value of the same objective; CPLEX 1200 s per solve):

| instance | CPLEX status | NSGA-III f1 / f4 | QI-NSGA-III f1 / f4 |
|---|---|---|---|
| 5 clients | optimal | +1.0 % / +0.7 % | +32.6 % / +1.7 % |
| 8 clients | time limit (gap 17–25 %) | +32.5 % / +5.5 % | +63.7 % / +7.4 % |
| 10 clients | time limit (gap 6–18 %) | +20.7 % / +4.8 % | +41.7 % / +11.5 % |

On f3 the decoder stays 19 % (5 clients) to 52 % (10 clients) above CPLEX: it fills a truck before opening the next one, so it cannot balance route lengths. CPLEX already fails to prove optimality at 8 clients.

## 9. Experimental protocol

- Budget in evaluations `pop × n_gen` for all algorithms (pop 200; MOEA/D has 165 subproblems and runs more generations); exact count in `meta["n_evals"]`.
- Serial evaluation; same final-front rule; same final repair; same SBX/PM operators (p_c 0.9, η 20, p_m 1/D).
- 20 seeds, several instances per size, paired Wilcoxon tests.
- QI-NSGA-III starts from a uniform population (θ = arccos(√U)), the same start as NSGA-III and MOEA/D.

## 10. Points to keep in mind for the paper

- The cost values of §3 (F_veh, c_km, c_load, F_ord, L_S, L_P) need a source or a justification.
- One period = 15 days with one delivery day (routes ≤ τ^max = 10 h); the payment terms L_S = 3 and L_P = 2 periods are 45 and 30 days.
- The horizon must satisfy n_T > max(L_S, L_P) (≥ 4 periods); otherwise the receivable window covers the whole horizon and receivables are constant. Instances with 3, 25 and 30 clients (n_T = 2–3) are for model validation with CPLEX only.
- Depot capacity is checked at the end of the period (cross-docking: the day's deliveries are prepared from the stock plus the day's arrival).
- Service time s applies at each client (unloading) and at the depot on departure (loading), not on return: the vehicle returns empty (C4).
- Time windows are per client (morning / afternoon / full day) and soft. With no idle waiting, an early arrival is not shifted but penalised: c^E is the cost of an early, unplanned arrival for the client (of the order of a driver's hourly cost), c^L = 2·c^E.
- Receivables in f4 are billed on delivery (D_lt = quantity delivered, not demand due): delivering early also brings the invoice forward.
- Subtours are excluded twice: by C11 (a visit delivers ≥ 1 unit, so flow decreases along the route, with C3) and by C13 (arrival times strictly increase along a route, s > 0).
- The two product classes have disjoint fleets but are solved jointly: they share the delivery day (f3 = longest route over all trucks) and the depot cash (f4). A client may receive two visits per period, one per class.
- The f3 trade-off exists only with several trucks: spreading clients shortens the longest route but adds fixed costs and kilometres.
- Repair bias: every repair move must strictly improve f1 (the economic driver) without worsening f2, f3, f4, so repair only moves solutions towards f1 inside their dominance cone. Report it, and the ablation without repair (`scripts/run_ablation.py`).
- Decoder bias: nearest-neighbour routes and one global priority gene per client restrict the search space (§7); the gap to CPLEX on small instances with n_T ≥ 4 measures this restriction.
- MOEA/D uses the same evaluation budget but more generations (smaller population of subproblems); say so in the protocol.
- Reported objective values are recomputed from the solution (`exact_objective_values`): time-window penalties from the arrival times, ordering cost from the orders actually placed (r > 0). When an objective other than f1 is minimised, z and ε/η are only lower-bounded and may carry slack.
- All results produced before this reformulation are obsolete. The old deliverables were removed; they remain in the git history.
