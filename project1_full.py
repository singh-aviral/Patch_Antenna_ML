import os, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from scipy.stats import qmc
from scipy.optimize import differential_evolution
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import ansys.aedt.core as pyaedt

OUT = "C:/pyaedt_lessons/p1_data"; os.makedirs(OUT, exist_ok=True)
CSV, PROJ = f"{OUT}/dataset.csv", f"{OUT}/p1.aedt"
TARGET, N = 2.55, 60
BOUNDS = {"L": (24, 32), "W": (30, 44), "y0": (2, 10)}   # mm
S, h, Wf = 80.0, 1.6, 3.0
EXPR = "dB(S(P1,P1))"

# ---------- 1. Build the model (only if it doesn't exist) ----------
new = not os.path.exists(PROJ)
hfss = pyaedt.Hfss(project=PROJ, design="patch", solution_type="Modal",
                   version="2025.2", student_version=True, new_desktop=True)
if new:
    m = hfss.modeler; m.model_units = "mm"
    hfss["L"], hfss["W"], hfss["y0"], hfss["g"] = "29mm", "37mm", "6mm", "1mm"
    hfss["h"], hfss["Wf"], hfss["S"] = f"{h}mm", f"{Wf}mm", f"{S}mm"
    m.create_box(["-S/2", "-S/2", 0], ["S", "S", "h"], name="sub", material="FR4_epoxy")
    gnd = m.create_rectangle("XY", ["-S/2", "-S/2", 0], ["S", "S"], name="gnd")
    patch = m.create_rectangle("XY", ["-W/2", "-L/2", "h"], ["W", "L"], name="patch")
    n1 = m.create_rectangle("XY", ["Wf/2", "-L/2", "h"], ["g", "y0"], name="n1")
    n2 = m.create_rectangle("XY", ["-Wf/2-g", "-L/2", "h"], ["g", "y0"], name="n2")
    m.subtract(patch, [n1, n2], keep_originals=False)
    feed = m.create_rectangle("XY", ["-Wf/2", "-S/2", "h"], ["Wf", "S/2-L/2+y0"], name="feed")
    m.unite([patch, feed])
    hfss.assign_perfecte_to_sheets([gnd, patch], name="PEC")
    port = m.create_rectangle("XZ", ["-Wf/2", "-S/2", 0], ["h", "Wf"], name="port_sheet")
    hfss.lumped_port(port, integration_line=[[0, -S/2, 0], [0, -S/2, h]],
                     impedance=50, name="P1")
    air = m.create_box(["-S/2-30mm", "-S/2-30mm", "-30mm"],
                       ["S+60mm", "S+60mm", "h+60mm"], name="air", material="air")
    hfss.assign_radiation_boundary_to_objects(air, name="Rad")
    setup = hfss.create_setup("Setup1")
    setup.props["Frequency"] = "2.45GHz"; setup.props["MaximumPasses"] = 8
    setup.props["MaximumDeltaS"] = 0.02; setup.update()
    setup.create_frequency_sweep(unit="GHz", start_frequency=1.5, stop_frequency=3.5,
                                 name="Wide", sweep_type="Interpolating")
    hfss.save_project()

def simulate(L, W, y0):
    hfss["L"], hfss["W"], hfss["y0"] = f"{L}mm", f"{W}mm", f"{y0}mm"
    hfss.analyze_setup("Setup1")
    d = hfss.post.get_solution_data(EXPR, setup_sweep_name="Setup1 : Wide")
    fr, s = d.get_expression_data(EXPR, formula="real")
    return np.array(fr, float), np.array(s, float)

# ---------- 2. Dataset (resumes if CSV exists) ----------
pts = qmc.scale(qmc.LatinHypercube(d=3, seed=0).random(N),
                [b[0] for b in BOUNDS.values()], [b[1] for b in BOUNDS.values()])
rows = pd.read_csv(CSV).to_dict("records") if os.path.exists(CSV) else []
for k in range(len(rows), N):
    L, W, y0 = pts[k].round(2)
    fr, s = simulate(L, W, y0)
    rows.append({"L": L, "W": W, "y0": y0, **{f"f{f:.3f}": v for f, v in zip(fr, s)}})
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print(f"[{k+1}/{N}] L={L} W={W} y0={y0}  S11@2.45={np.interp(TARGET, fr, s):.1f} dB")

# ---------- 3-5. Active learning: train -> design -> verify -> add -> repeat ----------
for it in range(1, 9):
    df = pd.read_csv(CSV)
    cols = [c for c in df.columns if c.startswith("f")]
    freqs = np.array([float(c[1:]) for c in cols])
    X, Y = df[["L", "W", "y0"]].values, df[cols].values
    sx = StandardScaler().fit(X)
    model = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=8000,
                         random_state=0).fit(sx.transform(X), Y)
    pred = lambda x: model.predict(sx.transform([x]))[0]
    cost = lambda x: np.interp(TARGET, freqs, pred(x))
    r = differential_evolution(cost, list(BOUNDS.values()), seed=it, tol=1e-6)
    L, W, y0 = r.x.round(2)
    fr, s = simulate(L, W, y0)
    real = np.interp(TARGET, fr, s)
    print(f"[round {it}] L={L} W={W} y0={y0}  predicted={r.fun:.1f} dB  HFSS={real:.1f} dB")
    rows = df.to_dict("records")
    rows.append({"L": L, "W": W, "y0": y0, **{f"f{f:.3f}": v for f, v in zip(fr, s)}})
    pd.DataFrame(rows).to_csv(CSV, index=False)
    if real < -10:
        print(f"SUCCESS at {TARGET} GHz in {it} round(s)")
        break

joblib.dump((model, sx, freqs), f"{OUT}/surrogate.pkl")
plt.plot(freqs, pred([L, W, y0]), "--", label="ML prediction")
plt.plot(fr, s, label="HFSS")
plt.axvline(TARGET, c="k", ls=":"); plt.axhline(-10, c="r", ls=":")
plt.xlabel("Frequency (GHz)"); plt.ylabel("S11 (dB)"); plt.grid(); plt.legend()
plt.title(f"Target {TARGET} GHz: L={L}, W={W}, y0={y0} mm")
plt.savefig(f"{OUT}/result_{TARGET}.png", dpi=150)
hfss.save_project()
hfss.release_desktop(close_projects=False, close_desktop=False)