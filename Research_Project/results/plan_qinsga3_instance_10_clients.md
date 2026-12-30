# Representative plan — QINSGA3 — instance_10_clients.json

Knee solution of the Pareto front (closest to the ideal point after normalisation).

| f1 cost (€) | f2 CO₂ (kg) | f3 longest routes (h) | f4 peak working capital (€) |
|---|---|---|---|
| 778.4219 | 39.7152 | 8.7172 | 1887.0 |

f1 breakdown: transport 579.8219, depot_holding 31.05, client_holding 17.55, time_windows 0.0, ordering 150.0

## Supplier orders, depot stock, working capital

| period | order cold | order ambient | stock cold | stock ambient | shipped | WC (€) |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 10 | 10 | 120 | 1860.0 |
| 2 | 71 | 140 | 56 | 118 | 57 | 1643.0 |
| 3 | 0 | 0 | 9 | 75 | 90 | 1879.0 |
| 4 | 70 | 0 | 70 | 70 | 14 | 1887.0 |

## Routes

### Period 1

| vehicle | class | stops (client: units @ arrival h) | load | return (h) |
|---|---|---|---|---|
| 1 | cold | 1: 15 @ 0.38, 9: 15 @ 0.80, 7: 12 @ 1.42, 5: 9 @ 2.01, 3: 9 @ 2.55 | 60 | 3.00 |
| 2 | ambient | 2: 12 @ 0.42, 10: 12 @ 0.82, 8: 12 @ 1.46, 6: 8 @ 2.06, 4: 16 @ 2.63 | 60 | 3.10 |

### Period 2

| vehicle | class | stops (client: units @ arrival h) | load | return (h) |
|---|---|---|---|---|
| 1 | cold | 1: 7 @ 0.38, 3: 18 @ 0.86 | 25 | 1.31 |
| 2 | ambient | 6: 18 @ 0.50, 8: 14 @ 1.11 | 32 | 1.63 |

### Period 3

| vehicle | class | stops (client: units @ arrival h) | load | return (h) |
|---|---|---|---|---|
| 1 | cold | 1: 11 @ 0.38, 9: 13 @ 0.80, 7: 13 @ 1.42, 5: 10 @ 2.01 | 47 | 2.50 |
| 2 | ambient | 2: 6 @ 0.42, 10: 9 @ 0.82, 8: 9 @ 1.46, 6: 6 @ 2.06, 4: 13 @ 2.63 | 43 | 3.10 |

### Period 4

| vehicle | class | stops (client: units @ arrival h) | load | return (h) |
|---|---|---|---|---|
| 1 | cold | 3: 9 @ 0.45 | 9 | 0.89 |
| 2 | ambient | 2: 5 @ 0.42 | 5 | 0.84 |
