"""Core functions for UC-077 disaster-management teaching prototype."""
import itertools
import time
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linprog, minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

HAZARDS = {
    "Flood / flash flood": ("River rise in 24 h (m)", [0.5, 1, 2], True),
    "Cyclone / severe storm": ("Wind speed (km/h)", [62, 89, 118], True),
    "Storm surge": ("Surge height (m)", [0.5, 1.5, 3], True),
    "Drought": ("Rainfall deficit (%)", [20, 40, 60], True),
    "Earthquake": ("Magnitude", [4, 5, 6], True),
    "Landslide": ("Slope (degrees)", [15, 25, 35], True),
    "Tsunami": ("Forecast wave height (m)", [0.2, 0.5, 2], True),
    "Heatwave": ("Max temperature (°C)", [40, 45, 47], True),
    "Cold wave": ("Min temperature (°C)", [10, 6, 4], False),
    "Lightning / thunderstorm": ("Strikes per hour", [10, 50, 100], True),
    "Forest fire": ("Active fire points", [1, 5, 20], True),
    "Cloudburst": ("Rain in 1 h (mm)", [30, 60, 100], True),
    "Severe rainfall": ("Rain in 24 h (mm)", [64.5, 115.6, 204.5], True),
    "Urban fire": ("Buildings involved", [1, 3, 10], True),
    "Industrial accident": ("People at risk", [10, 100, 1000], True),
    "Chemical / hazmat": ("Exposure radius (km)", [0.1, 0.5, 2], True),
    "Dam failure": ("Storage (% of capacity)", [80, 90, 100], True),
    "Infrastructure failure": ("People cut off", [100, 1000, 10000], True),
    "Epidemic": ("New cases per week", [20, 100, 500], True),
}
LEVELS = ["Low", "Moderate", "High", "Severe"]

def classify(hazard, value):
    _, thresholds, higher_is_worse = HAZARDS[hazard]
    count = sum(value >= t if higher_is_worse else value <= t for t in thresholds)
    return LEVELS[count]

def profile(df):
    numeric = df.select_dtypes("number")
    if numeric.empty:
        outliers = pd.Series(dtype="int64")
    else:
        q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
        outliers = ((numeric < q1 - 3*(q3-q1)) | (numeric > q3 + 3*(q3-q1))).sum()
    return pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "outliers": outliers.reindex(df.columns).fillna(0).astype(int)
    })

def clean_series(df, place, station, when, value, kind):
    d = pd.DataFrame({
        "district": df[place].astype(str),
        "station": df[station].astype(str),
        "time": pd.to_datetime(df[when], errors="coerce", dayfirst=False),
        "value": pd.to_numeric(df[value], errors="coerce")
    })
    d["flag"] = ""
    d.loc[d.duplicated(["station", "time"], keep="first"), "flag"] = "duplicate"
    if kind == "rain":
        d.loc[d.value < 0, "flag"] = "negative"
        d.loc[d.value > 150, "flag"] = "suspect (>150 mm/h)"
    d.loc[d.time.isna() | d.value.isna(), "flag"] = "missing/invalid"
    return d[d.flag == ""].drop(columns="flag"), d[d.flag != ""]

def rain_risk(d):
    x = d.copy()
    x["date"] = x["time"].dt.date
    daily = x.groupby(["district", "station", "date"])["value"].sum()
    result = daily.groupby("district").max().reset_index(name="max_daily_mm")
    result["risk"] = result.max_daily_mm.apply(lambda v: classify("Severe rainfall", v))
    return result

def river_risk(d):
    rows = []
    for (district, station), group in d.groupby(["district", "station"]):
        g = group.sort_values("time").set_index("time")["value"]
        rolling = g.rolling("24h", min_periods=1)
        # Maximum upward change within a rolling 24-hour window.
        rise = (rolling.max() - rolling.min()).max()
        rows.append({"district": district, "station": station, "max_24h_range_m": float(rise)})
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.groupby("district", as_index=False).max(numeric_only=True)
        result["risk"] = result.max_24h_range_m.apply(lambda v: classify("Flood / flash flood", v))
    return result

def transport_lp(supply, demand, cost, priority, must_serve=False):
    supply = np.asarray(supply, dtype=float)
    demand = np.asarray(demand, dtype=float)
    cost = np.asarray(cost, dtype=float)
    m, n = cost.shape
    penalty_base = max(float(np.max(cost)), 1.0)
    penalty = 10 * penalty_base * np.asarray(priority, float)
    c = np.r_[cost.ravel(), penalty]
    A_ub = np.zeros((m, m*n+n))
    A_eq = np.zeros((n, m*n+n))
    for i in range(m):
        A_ub[i, i*n:(i+1)*n] = 1
    for j in range(n):
        A_eq[j, j:m*n:n] = 1
        A_eq[j, m*n+j] = 1
    res = linprog(c, A_ub=A_ub, b_ub=supply, A_eq=A_eq, b_eq=demand,
                  bounds=(0, None), method="highs")
    if not res.success:
        raise ValueError(res.message)
    x = res.x[:m*n].reshape(m, n)
    return x.round(1), res.x[m*n:].round(1), float((x*cost).sum())

def one_hot_qubo(cost, P):
    m, k = cost.shape
    Q = np.diag(cost.ravel().astype(float))
    for i in range(m):
        for a in range(k):
            Q[i*k+a, i*k+a] -= P
            for b in range(a+1, k):
                Q[i*k+a, i*k+b] += 2*P
    return Q, m*P

def shelter_qubo(dist, pop, cap, P):
    Q, const = one_hot_qubo(dist, P)
    m, k = dist.shape
    for a in range(k):
        for i, j in itertools.combinations(range(m), 2):
            if pop[i] + pop[j] > cap[a]:
                Q[i*k+a, j*k+a] += P
    return Q, const

def warehouse_qubo(cost, pick, P):
    n = len(cost)
    Q = np.diag(np.asarray(cost, float) + P*(1 - 2*pick))
    Q[np.triu_indices(n, 1)] = 2*P
    return Q, P*pick**2

def energies(Q, const):
    n = len(Q)
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return bits, np.einsum("bi,ij,bj->b", bits, Q, bits) + const

def circuit(Q, params):
    n, p = len(Q), len(params)//2
    scale = max(float(np.abs(Q).max()), 1.0)
    S = Q / scale
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(params[:p], params[p:]):
        linear = -gamma*np.diag(S)
        for i, j in itertools.combinations(range(n), 2):
            if S[i, j]:
                qc.rzz(gamma*S[i, j]/2, i, j)
                linear[i] -= gamma*S[i, j]/2
                linear[j] -= gamma*S[i, j]/2
        for i in range(n):
            qc.rz(linear[i], i)
        qc.rx(2*beta, range(n))
    return qc


def qaoa(Q, const, p=2, shots=2048, iters=100, seed=7, restarts=3):
    """
    Multi-start QAOA optimization using Qiskit Statevector.
    Runs locally on a classical computer.
    """

    Q = np.asarray(Q, dtype=float)

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")

    if not np.isfinite(Q).all() or not np.isfinite(const):
        raise ValueError("Q and const must contain finite values.")

    n = len(Q)

    if n == 0 or n > 14:
        raise ValueError("QAOA supports instances from 1 to 14 qubits.")

    if p < 1 or shots < 1 or iters < 1 or restarts < 1:
        raise ValueError("p, shots, iters and restarts must be positive.")

    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    bits, objective = energies(Q, const)

    best_result = None
    best_probs = None
    best_expected_energy = float("inf")

    def probabilities(params):
        state = Statevector(circuit(Q, params))
        probs = np.asarray(state.probabilities(), dtype=float)
        return probs / probs.sum()

    # Try multiple initial parameter combinations
    for restart in range(restarts):

        initial_params = rng.uniform(
            -np.pi, np.pi, 2 * p
        )

        result = minimize(
            lambda params: float(
                probabilities(params) @ objective
            ),
            initial_params,
            method="COBYLA",
            options={"maxiter": iters}
        )

        probs = probabilities(result.x)
        expected_energy = float(probs @ objective)

        if expected_energy < best_expected_energy:
            best_expected_energy = expected_energy
            best_result = result
            best_probs = probs

    # Sample solutions from the best QAOA circuit
    samples = rng.choice(
        len(objective),
        size=shots,
        p=best_probs
    )

    best_sample = samples[np.argmin(objective[samples])]

    optimal_energy = float(objective.min())

    return {
        "x": bits[best_sample],
        "energy": float(objective[best_sample]),
        "expected_energy": best_expected_energy,
        "optimal_energy": optimal_energy,
        "time": time.perf_counter() - start,
        "params": best_result.x,
        "optimizer_success": bool(best_result.success),
        "p_optimal": float(
            best_probs[
                np.isclose(objective, optimal_energy)
            ].sum()
        ),
        "circuit": circuit(Q, best_result.x)
    }


def exact(Q, const):
    start = time.perf_counter()
    bits, objective = energies(Q, const)
    best = int(np.argmin(objective))
    return {"x": bits[best], "energy": float(objective[best]),
            "time": time.perf_counter()-start}

def routes(roads, src, dst, k=3):
    graph = nx.Graph()
    for row in roads[roads.blocked == 0].to_dict("records"):
        graph.add_edge(row["from"], row["to"], w=float(row["minutes"]))
    if src not in graph or dst not in graph or not nx.has_path(graph, src, dst):
        return []
    paths = itertools.islice(nx.shortest_simple_paths(graph, src, dst, weight="w"), k)
    return [(path, nx.path_weight(graph, path, "w")) for path in paths]

def route_qubo(options, P, congestion):
    cost = np.array([[minutes for _, minutes in option] for option in options], float)
    Q, const = one_hot_qubo(cost, P)
    edges = [{frozenset(edge) for edge in zip(path, path[1:])}
             for option in options for path, _ in option]
    for i, j in itertools.combinations(range(len(edges)), 2):
        if i//2 != j//2:
            Q[min(i, j), max(i, j)] += congestion*len(edges[i] & edges[j])
    return Q, const
