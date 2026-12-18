"""Local-search repair for decoded IRP solutions (Baldwinian).

Used on the final front of every algorithm (repair_final_front=True). The
chromosome is never modified; only the routes/fitness reported are.

Move: delivery shift -- move part of a client's delivery between two
adjacent periods in which a truck of the same class already serves it.
Acceptance rule: f1 strictly improves AND no other objective (f2, f3, f4)
gets worse, AND every constraint stays satisfied. A repaired solution
therefore always weakly dominates the decoded one.
"""

from solvers.nsga3.evaluator import (
    route_co2, route_transport_cost, working_capital_series, cyclic_window,
)


def _suffix_loads(path, qty):
    """Arc loads of a route: loads[i] = units still on board on arc path[i]→path[i+1]."""
    loads, on_board = [], sum(qty.get(n, 0) for n in path[1:-1])
    for i in range(len(path) - 1):
        loads.append(on_board)
        on_board -= qty.get(path[i + 1], 0)
    return loads


def _route_co2(path, qty, k, params_):
    """CO2 of one route; 0 for an empty route."""
    if len(path) <= 2:
        return 0.0
    return route_co2(path, _suffix_loads(path, qty), k, params_)


def _not_worse(old_routes, new_routes, params_):
    """old/new_routes: [(path, qty, k)]. True if f2 (CO2) does not increase.
    (f3 cannot change: a delivery shift keeps every path.)"""
    o = sum(_route_co2(pth, q, k, params_) for pth, q, k in old_routes)
    n = sum(_route_co2(pth, q, k, params_) for pth, q, k in new_routes)
    return n <= o + 1e-9


def _replace_route_arcs(arc_dict: dict, old_path: list, t, k, new_entries: dict) -> dict:
    """Remove old_path's (i, j, t, k) arc keys from arc_dict, then merge in
    new_entries -- used to update route_result["x"]/["f"] for one repaired
    route without disturbing other routes' entries in the same shared dict.
    """
    result = dict(arc_dict)
    for idx in range(len(old_path) - 1):
        i, j = old_path[idx], old_path[idx + 1]
        result.pop((i, j, t, k), None)
    result.update(new_entries)
    return result


def _repair_route_result(route_result: dict, sets_: dict, params_: dict) -> dict:
    """Baldwinian local-search repair of one decoded solution: the delivery
    shift (_repair_delivery_shift). Returns a NEW route_result; the chromosome
    is never touched. Every accepted move strictly improves f1, worsens no
    other objective and keeps the solution feasible, so the result weakly
    dominates the input."""
    return _repair_delivery_shift(route_result, sets_, params_)


def _truck_of_class(routes_at_period: dict, client, is_cold: bool, frigo_trucks) -> object | None:
    """Truck of the given class serving `client` in this period, or None."""
    for k, info in routes_at_period.items():
        if (k in frigo_trucks) == is_cold and str(client) in info["qty"]:
            return k
    return None


_DELIVERY_SHIFT_MAX_ITER = 20


def _delivery_shift_candidates(route_result: dict, sets_: dict, params_: dict):
    """Partial shifts of a client's delivery between two ADJACENT periods t1 < t2
    in which a truck of the SAME class already serves it (no stop is added or
    removed). With supplier orders fixed, depot stock moves at t1 only.

      "delay"   (sign +1): t1 → t2, depot stock at t1 rises
      "advance" (sign -1): t2 → t1, depot stock at t1 falls

    max delta = min(receiving truck headroom, donor quantity above what keeps
    the client on time for this class, donor stop keeps >= 1 unit, I_max at
    t1 for a delay, I_min at t1 and the client's capacity at t1 for an advance).
    Client stock at t1 moves by -sign·delta.
    Yields (l, t_donor, t_receiver, k_donor, k_receiver, t1, sign, max_delta).
    """
    T, clients = sets_["T"], sets_["clients"]
    cold, q, Q = params_["requires_cold"], params_["q_lt"], params_["Q"]
    frigo = params_["frigo_trucks"]
    routes, stock = route_result["routes_data"], route_result["depot_stock"]

    for idx in range(len(T) - 1):
        t1, t2 = T[idx], T[idx + 1]
        for l in clients:
            for is_cold in (True, False):
                p = "frigo" if is_cold else "nonfrigo"
                k1 = _truck_of_class(routes.get(t1, {}), l, is_cold, frigo)
                k2 = _truck_of_class(routes.get(t2, {}), l, is_cold, frigo)
                if k1 is None or k2 is None:
                    continue
                q1 = routes[t1][k1]["qty"][str(l)]
                q2 = routes[t2][k2]["qty"][str(l)]
                load1 = sum(routes[t1][k1]["qty"].values())
                load2 = sum(routes[t2][k2]["qty"].values())
                # units of this class delivered up to t1 beyond what is due by t1
                cum_del = sum(r[k]["qty"].get(str(l), 0) for tt in T[:idx + 1]
                              for r in [routes.get(tt, {})] for k in r if (k in frigo) == is_cold)
                cum_due = sum(q[l, tt] for tt in T[:idx + 1] if cold[l, tt] == is_cold)
                I1 = stock[t1][p]

                # delay raises the depot stock at t1 (C5: I_t1 <= I_max)
                max_delay = min(Q[k2] - load2, cum_del - cum_due, q1 - 1,
                                params_[f"I_O_max_{p}"] - I1)
                if max_delay >= 1:
                    yield (l, t1, t2, k1, k2, t1, +1, int(max_delay))

                max_advance = min(Q[k1] - load1, q2 - 1, I1 - params_[f"I_O_min_{p}"],
                                  params_["U_client"][l, p] - (cum_del - cum_due))
                if max_advance >= 1:
                    yield (l, t2, t1, k2, k1, t1, -1, int(max_advance))


def _repair_delivery_shift(route_result: dict, sets_: dict, params_: dict) -> dict:
    """Best-improvement partial delivery shift between adjacent periods.

    Exact deltas of a candidate (paths are unchanged, so arrival times and
    driving time are unchanged):
      f1: transport of the two routes (load term) + depot holding (h_p · sign·δ at t1)
          + client holding (-h^C_p · sign·δ at t1);
      f2: CO2 of the two routes (load term);
      f4: recomputed from the working-capital series with the shifted
          stock and invoices (cyclic accounting).
    Accepted only if f1 strictly decreases and f2, f4 do not increase.
    Updates x, f, actual_qty (±δ), depot_stock (t1) and routes_data.
    """
    working = dict(route_result)
    working["x"] = dict(route_result["x"])
    working["f"] = dict(route_result["f"])
    working["actual_qty"] = dict(route_result["actual_qty"])
    working["depot_stock"] = {t: dict(v) for t, v in route_result["depot_stock"].items()}
    working["routes_data"] = {t: dict(r) for t, r in route_result["routes_data"].items()}
    frigo = params_["frigo_trucks"]
    T = sets_["T"]
    P_pur, P_sale = params_["P_purchase"], params_["P_sale"]

    for _ in range(_DELIVERY_SHIFT_MAX_ITER):
        series = working_capital_series(working, sets_, params_)
        peak_before = max(a + b - c for a, b, c in series.values())
        best = None
        for l, t_d, t_r, k_d, k_r, t1, sign, delta in _delivery_shift_candidates(working, sets_, params_):
            info_d, info_r = working["routes_data"][t_d][k_d], working["routes_data"][t_r][k_r]
            qty_d = {int(x): v for x, v in info_d["qty"].items()}
            qty_r = {int(x): v for x, v in info_r["qty"].items()}
            new_d, new_r = dict(qty_d), dict(qty_r)
            new_d[l] -= delta
            new_r[l] += delta

            old_tr = (route_transport_cost(info_d["path"], _suffix_loads(info_d["path"], qty_d), k_d, params_)
                      + route_transport_cost(info_r["path"], _suffix_loads(info_r["path"], qty_r), k_r, params_))
            new_tr = (route_transport_cost(info_d["path"], _suffix_loads(info_d["path"], new_d), k_d, params_)
                      + route_transport_cost(info_r["path"], _suffix_loads(info_r["path"], new_r), k_r, params_))
            p_d = "frigo" if k_d in frigo else "nonfrigo"
            h_p = params_["h_frigo"] if p_d == "frigo" else params_["h_nonfrigo"]
            d_f1 = (new_tr - old_tr) + (h_p - params_["h_client"][p_d]) * sign * delta
            if d_f1 >= -1e-9 or (best is not None and d_f1 >= best[0]):
                continue
            if not _not_worse([(info_d["path"], qty_d, k_d), (info_r["path"], qty_r, k_r)],
                              [(info_d["path"], new_d, k_d), (info_r["path"], new_r, k_r)], params_):
                continue
            # f4 after the shift: stock at t1 and the invoices of t_d / t_r move
            shifted = dict(series)
            inv_move = P_sale[l] * delta
            for t in T:
                s_val, r_val, p_val = series[t]
                if t == t1:
                    s_val += P_pur * sign * delta
                win = cyclic_window(t, params_["L_S"], T)
                r_val += inv_move * (win.count(t_r) - win.count(t_d))
                shifted[t] = (s_val, r_val, p_val)
            if max(a + b - c for a, b, c in shifted.values()) > peak_before + 1e-9:
                continue
            best = (d_f1, l, t_d, t_r, k_d, k_r, t1, sign, delta, new_d, new_r)

        if best is None:
            break
        _, l, t_d, t_r, k_d, k_r, t1, sign, delta, new_d, new_r = best
        for t, k, new_q in ((t_d, k_d, new_d), (t_r, k_r, new_r)):
            path = working["routes_data"][t][k]["path"]
            loads = _suffix_loads(path, new_q)
            entries = {(path[i], path[i + 1], t, k): 1 for i in range(len(path) - 1)}
            working["x"] = _replace_route_arcs(working["x"], path, t, k, entries)
            working["f"] = _replace_route_arcs(
                working["f"], path, t, k, {(path[i], path[i + 1], t, k): loads[i] for i in range(len(path) - 1)})
            working["routes_data"][t][k] = {"path": path, "qty": {str(x): v for x, v in new_q.items()}}
        working["actual_qty"][l, t_d] = working["actual_qty"].get((l, t_d), 0) - delta
        working["actual_qty"][l, t_r] = working["actual_qty"].get((l, t_r), 0) + delta
        p = "frigo" if k_d in frigo else "nonfrigo"
        working["depot_stock"][t1][p] = round(working["depot_stock"][t1][p] + sign * delta, 4)

    return working
