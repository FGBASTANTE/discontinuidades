"""
Ejemplo de uso del núcleo de cálculo sin interfaz gráfica (sin Tkinter).
Es el flujo que tendría que seguir cualquier otra interfaz, p. ej. una app Android:
leer datos -> agrupar -> filtrar -> estadísticas -> dibujar -> informe.

    python ejemplo_core.py datos.txt [nº familias]

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
Required Notice: Copyright (c) 2026 FGBASTANTE
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # sin ventana: dibuja en memoria
from matplotlib.figure import Figure

import familias_core as fc
from familias_mpl import draw_stereonet

ruta = sys.argv[1] if len(sys.argv) > 1 else "datos.txt"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

data, ignoradas = fc.read_data(ruta)                      # (n, 2): dip_dir, dip
U = fc.to_vectors(data)                                   # polos como vectores
w = np.ones(len(U))                                       # pesos (Terzaghi: fc.terzaghi_weights)

sols, validas = fc.solve(U, w, k, "k-means esférico", runs=20,
                         rng=np.random.default_rng(42))   # o fc.MIXTURE, "k-medoids"
C, lab, coste, n_ejec = sols[0][:4]                       # mejor solución
C, lab, umbral = fc.refine(U, w, C, "fisher", 0.01)       # filtrado de atípicos
res = fc.build_result(U, w, C, lab, coste, umbral)        # estadísticas por familia

for r in res["stats"]:
    print(f"{r['id']}: {r['dd']:5.1f}/{r['dip']:4.1f}  n={r['n']:3d}  "
          f"K={r['K']:6.1f}  cono95={r['cone']:.1f}°")

fig = Figure(figsize=(7, 6), dpi=100)
opts = dict(poles=True, density=True, planes=True, cones=True, labels=True,
            outliers=True)
draw_stereonet(fig, "stereonet", data, res, opts, f"{ruta} – {k} familias", w)
fig.savefig("estereograma.png", dpi=150)

info = {"method": "k-means esférico", "k": k, "runs": 20, "nvalid": validas,
        "init": "k-means++, semilla 42", "terz": "no", "sol": 1, "count": n_ejec,
        "filt": "criterio de Fisher, α = 0.01"}
print(fc.build_report(ruta, data, res, info))
