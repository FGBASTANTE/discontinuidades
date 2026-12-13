"""
Banco de pruebas de familias_discontinuidades.py: 100 casos sintéticos
=====================================================================
Cada caso genera familias con distribución de Fisher (orientación, K y tamaño
conocidos), añade ruido uniforme y, en algunos casos, sesgo de muestreo lineal
(scanline o sondeo). Después aplica el flujo del programa:

    KM: solve (k-means esférico, 20 ejecuciones) -> refine (Fisher, α = 0,01)
        -> build_result
    MF: solve (mezcla de Fisher, 20 ejecuciones) -> build_result
    KMd: solve (k-medoids propio, 20 ejecuciones) -> refine (Fisher, α = 0,01)
        -> build_result

y compara cada método con la verdad y con k-means. En la mezcla de Fisher no hay
filtrado iterativo: el ruido lo recoge su componente uniforme. Además estima k con
el índice de silueta (k-means y k-medoids) y con el BIC (mezcla), k = 2…7.

Dificultad (parámetro t = 0…1, del caso 1 al 100, con variación aleatoria):
    nº de familias 2 -> 5 | K 150 -> 10 | separación mínima 70° -> 20°
    datos por familia 150 -> 30 | desequilibrio de tamaños 1:1 -> 6:1
    ruido uniforme 0 % -> 20 % | sesgo de muestreo en 1 de cada 3 casos con t > 0,4
    geometrías especiales: familia subvertical (1 de cada 4) y subhorizontal
    (1 de cada 5)

Uso:
    python test_familias_discontinuidades.py           -> ejecuta los 100 casos y escribe
                                           informe_test.md, resultados_test.csv y
                                           casos_simulados.csv
    python test_familias_discontinuidades.py --datos   -> además escribe los datos generados en
                                           datos_simulados/caso_001_facil.txt…
    python test_familias_discontinuidades.py --solo-datos -> solo escribe los datos (sin evaluar)
    pytest test_familias_discontinuidades.py           -> comprobaciones mínimas (niveles 1 y 2)

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import csv
import itertools
import os
import sys
import time
import types

import numpy as np

# --- importación del módulo (sin necesidad de pantalla ni de Tkinter) ---------
try:
    import tkinter  # noqa: F401
except ModuleNotFoundError:  # entorno sin Tk: sustitutos mínimos
    # cualquier nombre que el programa tome de tkinter (tk.Canvas, ttk.Frame…) es
    # un sustituto vacío: solo hace falta para definir las clases de la interfaz
    def _sustituto(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return object

    tk = types.ModuleType("tkinter")
    tk.__getattr__ = _sustituto
    tk.TclError = Exception
    for name in ("filedialog", "messagebox", "ttk", "font"):
        mod = types.ModuleType("tkinter." + name)
        mod.__getattr__ = _sustituto
        setattr(tk, name, mod)
        sys.modules["tkinter." + name] = mod
    sys.modules["tkinter"] = tk
    bk = types.ModuleType("matplotlib.backends.backend_tkagg")
    bk.FigureCanvasTkAgg = None
    bk.NavigationToolbar2Tk = type("NavigationToolbar2Tk", (), {"toolitems": []})
    sys.modules["matplotlib.backends.backend_tkagg"] = bk
    import matplotlib
    matplotlib.use = lambda *a, **k: None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import familias_discontinuidades as J  # noqa: E402

N_CASOS = 100
SEMILLA = 2026
METODOS = ["k-means esférico", J.MIXTURE, "k-medoids"]
CORTO = {"k-means esférico": "KM", J.MIXTURE: "MF", "k-medoids": "KMd"}
EJECUCIONES = 20
CRITERIO, ALFA = "fisher", 0.01
K_SIL = range(2, 8)
NIVELES = ["Fácil", "Moderado", "Difícil", "Muy difícil", "Extremo"]


# ----------------------------------------------------------------------------
# Generación de datos
# ----------------------------------------------------------------------------
def dd_dip_a_vector(dd, dip):
    return J.to_vectors(np.array([[dd, dip]], float))[0]


def muestra_fisher(c, K, n, rng):
    """n vectores de una distribución de Fisher de eje c y parámetro K."""
    u = rng.random(n)
    cos_t = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * K)) / K
    sin_t = np.sqrt(np.clip(1.0 - cos_t ** 2, 0, 1))
    phi = rng.random(n) * 2.0 * np.pi
    e1, e2 = J.tangent_frame(c)
    return (cos_t[:, None] * c + sin_t[:, None] *
            (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))


def uniforme_esfera(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def centros(k, sep, subvert, subhor, rng):
    """k ejes con separación mínima sep (°); opcionalmente uno subvertical y otro
    subhorizontal. Si no se consigue, relaja la separación."""
    while True:
        for _ in range(5000):
            C = []
            for j in range(k):
                if j == 0 and subvert:
                    dd, dip = rng.uniform(0, 360), rng.uniform(82, 90)
                elif j == (1 if subvert else 0) and subhor:
                    dd, dip = rng.uniform(0, 360), rng.uniform(0, 15)
                else:
                    dd, dip = rng.uniform(0, 360), np.degrees(np.arccos(rng.random()))
                C.append(dd_dip_a_vector(dd, dip))
            C = np.array(C)
            ang = np.degrees(np.arccos(np.clip(np.abs(C @ C.T), 0, 1)))
            np.fill_diagonal(ang, 180)
            if ang.min() >= sep:
                return C
        sep -= 2.0


def generar_caso(i, rng):
    t = i / (N_CASOS - 1)
    nivel = min(int(t * 5), 4)
    k = int(np.clip(round(2 + 3 * t + rng.uniform(-0.6, 0.6)), 2, 5))
    K = float(np.exp(np.log(150) + (np.log(10) - np.log(150)) * t) * rng.uniform(0.85, 1.15))
    sep = 70.0 - 50.0 * t
    n_base = int(round(150 - 120 * t))
    ratio = 1.0 + 5.0 * t
    ruido = 0.20 * t
    sesgo = t > 0.4 and i % 3 == 0
    subvert, subhor = i % 4 == 1, i % 5 == 2

    C = centros(k, sep, subvert, subhor, rng)
    Ks = K * rng.uniform(0.7, 1.3, k)
    tam = [max(10, int(round(n_base * ratio ** (-j / max(k - 1, 1))))) for j in range(k)]
    linea = None
    if sesgo:  # alterna scanline horizontal y sondeo vertical
        linea = (float(rng.uniform(0, 360)), 0.0) if i % 2 else (0.0, 90.0)
        tr, pl = np.radians(linea[0]), np.radians(linea[1])
        s = np.array([np.cos(pl) * np.sin(tr), np.cos(pl) * np.cos(tr), -np.sin(pl)])

    V, lab = [], []
    for j in range(k):
        m = 3 * tam[j] if sesgo else tam[j]
        v = muestra_fisher(C[j], Ks[j], m, rng)
        if sesgo:  # probabilidad de intersección ∝ |cos δ|
            v = v[rng.random(m) < np.abs(v @ s)][:tam[j]]
        V.append(v)
        lab += [j] * len(v)
    n_ruido = int(round(ruido * sum(len(v) for v in V) / max(1 - ruido, 1e-9)))
    if n_ruido:
        v = uniforme_esfera(3 * n_ruido if sesgo else n_ruido, rng)
        if sesgo:
            v = v[rng.random(len(v)) < np.abs(v @ s)][:n_ruido]
        V.append(v)
        lab += [-1] * len(v)
    V = np.vstack(V)
    # separabilidad: ángulo entre ejes / suma de aperturas (81/√K) del par más próximo
    A = np.degrees(np.arccos(np.clip(np.abs(C @ C.T), 0, 1)))
    ap = 81.0 / np.sqrt(Ks)
    sepr = min(A[a, b] / (ap[a] + ap[b]) for a in range(k) for b in range(a + 1, k))
    # paso por dd/dip con 1 decimal, como en un fichero de campo
    data = np.round(np.column_stack(J.vec_to_dd_dip(V)), 1)
    data[:, 0] %= 360.0
    lab = np.array(lab)
    dd_t, dip_t = J.vec_to_dd_dip(C)
    fam = [{"dd": float(dd_t[j]), "dip": float(dip_t[j]), "K": float(Ks[j]),
            "n": int(np.sum(lab == j))} for j in range(k)]
    return {"fam": fam, "n_ruido": int(np.sum(lab < 0)),
            "id": i + 1, "t": t, "nivel": nivel, "k": k, "K": K, "Ks": Ks, "sep": sep,
            "tam": tam, "ratio": ratio, "ruido": ruido, "sesgo": sesgo, "linea": linea,
            "subvert": subvert, "subhor": subhor, "C": C, "sepr": float(sepr), "data": data,
            "U": J.to_vectors(data), "lab": lab}


# ----------------------------------------------------------------------------
# Evaluación
# ----------------------------------------------------------------------------
def emparejar(Ct, Ce):
    """Empareja familias reales y estimadas minimizando la suma de ángulos.
    Devuelve, para cada familia real, el índice estimado (o -1) y el ángulo."""
    k, ke = len(Ct), len(Ce)
    A = np.degrees(np.arccos(np.clip(np.abs(Ct @ Ce.T), 0, 1)))
    m = max(k, ke)
    M = np.full((m, m), 180.0)
    M[:k, :ke] = A
    best = min(itertools.permutations(range(m)),
               key=lambda p: sum(M[r, p[r]] for r in range(k)))
    idx = np.array([best[r] if best[r] < ke else -1 for r in range(k)])
    err = np.array([A[r, idx[r]] if idx[r] >= 0 else np.inf for r in range(k)])
    return idx, err


def agrupar(U, w, k, rng, metodo, runs=EJECUCIONES):
    """Flujo del programa: solve + (refine con k-means | nada con la mezcla)."""
    sols, nvalid = J.solve(U, w, k, metodo, runs, rng)
    if not sols:
        return None
    C, lab, cost, cnt = sols[0][:4]
    thr = None
    if metodo != J.MIXTURE:
        C, lab, thr = J.refine(U, w, C, CRITERIO, ALFA)
    return J.build_result(U, w, C, lab, cost, thr), cnt / max(nvalid, 1)


def elegir_k(U, w, rng, metodo):
    """k sugerido: silueta (k-means) o BIC (mezcla), con k = 2…7."""
    if metodo == J.MIXTURE:
        bics = []
        for kk in K_SIL:
            sols, _ = J.solve(U, w, kk, metodo, 10, rng)
            bics.append(sols[0][5]["bic"] if sols else np.inf)
        return list(K_SIL)[int(np.argmin(bics))]
    D = np.degrees(np.arccos(np.clip(np.abs(U @ U.T), 0, 1)))
    sils = []
    for kk in K_SIL:
        sols, _ = J.solve(U, w, kk, metodo, 10, rng)
        sils.append(J.silhouette(D, J.assign(U, sols[0][0]), kk) if sols else -1)
    return list(K_SIL)[int(np.argmax(sils))]


def evaluar(caso, rng, metodo):
    U, lab_t, k = caso["U"], caso["lab"], caso["k"]
    w = (J.terzaghi_weights(U, *caso["linea"]) if caso["sesgo"] else np.ones(len(U)))
    r = {"id": caso["id"], "metodo": metodo}
    out = agrupar(U, w, k, rng, metodo)
    if out is None:
        r.update(err_max=np.inf, err_med=np.inf, acierto=0.0, descartada=np.nan,
                 rec_atip=np.nan, rec_det=np.nan, prec_atip=np.nan, k_ratio=np.nan,
                 cobertura=np.nan, k_sug=-1, estab=0.0, err_sin=np.nan, n_rec=0,
                 n_vacias=k, resultado="fallo", notas=["sin solución válida"],
                 est=[None] * k, n_atip=0)
        return r
    res, estab = out
    idx, err = emparejar(caso["C"], res["C"])
    lab_e = res["labels"]
    r["est"] = [None if idx[j] < 0 else
                {"dd": res["stats"][idx[j]]["dd"], "dip": res["stats"][idx[j]]["dip"],
                 "K": res["stats"][idx[j]]["K"], "n": res["stats"][idx[j]]["n"],
                 "err": float(err[j])} for j in range(k)]
    r["n_atip"] = res["n_out"]

    senal = lab_t >= 0
    correcto = lab_e[senal] == idx[lab_t[senal]]
    acierto = float(correcto.mean())
    descartada = float(np.mean(lab_e[senal] < 0))
    ruido = ~senal
    rec = float(np.mean(lab_e[ruido] < 0)) if ruido.any() else np.nan
    marc = lab_e < 0
    # atípicos detectables: ruido fuera del umbral de Fisher (α) de todas las familias
    thr_t = np.array([J.fisher_threshold(Kj, ALFA) for Kj in caso["Ks"]])
    ang_t = np.degrees(np.arccos(np.clip(np.abs(U @ caso["C"].T), 0, 1)))
    detect = ruido & np.all(ang_t > thr_t, axis=1)
    rec_det = float(np.mean(lab_e[detect] < 0)) if detect.any() else np.nan
    prec = float(np.mean(lab_t[marc] < 0)) if marc.any() and ruido.any() else np.nan

    k_rat, cubre = [], []
    for j in range(k):
        if idx[j] < 0:
            continue
        st = res["stats"][idx[j]]
        if np.isfinite(st["K"]):
            k_rat.append(st["K"] / caso["Ks"][j])
        if np.isfinite(st["cone"]):
            cubre.append(err[j] <= st["cone"])

    err_sin = np.nan
    if caso["sesgo"]:  # misma muestra sin corrección de Terzaghi
        out0 = agrupar(U, np.ones(len(U)), k, rng, metodo)
        if out0 is not None:
            err_sin = float(np.max(emparejar(caso["C"], out0[0]["C"])[1]))

    fin = np.isfinite(err)
    r.update(err_max=float(np.max(err)),
             err_med=float(np.mean(err[fin])) if fin.any() else np.inf,
             acierto=acierto, descartada=descartada, rec_atip=rec, rec_det=rec_det,
             prec_atip=prec, k_ratio=float(np.median(k_rat)) if k_rat else np.nan,
             cobertura=float(np.mean(cubre)) if cubre else np.nan,
             k_sug=elegir_k(U, w, rng, metodo), estab=estab, err_sin=err_sin,
             n_rec=int(np.sum(err <= 15)), n_vacias=res["n_empty"])

    if r["err_max"] <= 5 and acierto >= 0.90:
        r["resultado"] = "correcto"
    elif r["err_max"] <= 10 and acierto >= 0.75:
        r["resultado"] = "aceptable"
    else:
        r["resultado"] = "fallo"
    r["notas"] = diagnostico(caso, r)
    return r


def diagnostico(caso, r):
    n = []
    if r["n_rec"] < caso["k"]:
        n.append(f"{caso['k'] - r['n_rec']} familia(s) no recuperada(s) "
                 "(fusión o división)")
    elif r["err_max"] > 5:
        n.append(f"centro desplazado {r['err_max']:.1f}°")
    if r["acierto"] < 0.90:
        n.append(f"acierto {100 * r['acierto']:.0f} %")
    if r["k_sug"] != caso["k"]:
        crit = "BIC" if r["metodo"] == J.MIXTURE else "silueta"
        n.append(f"{crit} sugiere k={r['k_sug']}")
    if np.isfinite(r["cobertura"]) and r["cobertura"] < 1:
        n.append("cono95 no contiene el centro real en "
                 f"{int(round((1 - r['cobertura']) * r['n_rec']))} familia(s)")
    if np.isfinite(r["k_ratio"]) and r["k_ratio"] > 1.3:
        n.append(f"K sobreestimado (+{100 * (r['k_ratio'] - 1):.0f} %)")
    elif np.isfinite(r["k_ratio"]) and r["k_ratio"] < 0.77:
        n.append(f"K subestimado ({100 * (r['k_ratio'] - 1):.0f} %)")
    if np.isfinite(r["rec_det"]) and r["rec_det"] < 0.8:
        n.append(f"atípicos detectables hallados {100 * r['rec_det']:.0f} %")
    if np.isfinite(r["descartada"]) and r["descartada"] > 0.10:
        n.append(f"descarta {100 * r['descartada']:.0f} % de datos válidos")
    if r["estab"] < 0.5:
        n.append(f"estabilidad {100 * r['estab']:.0f} %")
    if caso["sesgo"] and np.isfinite(r["err_sin"]):
        n.append(f"sin Terzaghi: error máx. {r['err_sin']:.1f}°")
    if r["n_vacias"]:
        n.append(f"{r['n_vacias']} familia(s) vacía(s)")
    if caso["sepr"] < 1.0:
        n.append(f"familias solapadas (separabilidad {caso['sepr']:.2f})")
    return n or ["sin incidencias"]


def ejecutar(indices=range(N_CASOS), metodos=METODOS, verbose=False):
    """Devuelve (casos, {método: resultados})."""
    rng = np.random.default_rng(SEMILLA)
    casos, res = [], {m: [] for m in metodos}
    for i in range(N_CASOS):  # se generan todos para que la serie sea reproducible
        caso = generar_caso(i, rng)
        if i not in indices:
            continue
        casos.append(caso)
        for m in metodos:
            t0 = time.perf_counter()
            r = evaluar(caso, np.random.default_rng(SEMILLA + i), m)
            r["tiempo"] = time.perf_counter() - t0
            res[m].append(r)
        if verbose:
            print(f"Caso {caso['id']:3d} [{NIVELES[caso['nivel']]:<11}] " + "  |  ".join(
                f"{CORTO[m]}: {res[m][-1]['resultado']:<9} {res[m][-1]['err_max']:5.1f}° "
                f"{100 * res[m][-1]['acierto']:5.1f} %" for m in metodos))
    return casos, res


# ----------------------------------------------------------------------------
# Informe
# ----------------------------------------------------------------------------
def geometria(c):
    g = []
    if c["subvert"]:
        g.append("subvert.")
    if c["subhor"]:
        g.append("subhor.")
    if c["sesgo"]:
        g.append("scanline" if c["linea"][1] == 0 else "sondeo")
    return ", ".join(g) or "-"


def f1(x, pct=False):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{100 * x:.0f}" if pct else f"{x:.1f}"


def compendio(sel, titulo, metodo):
    """sel = lista de (caso, resultado)."""
    n = len(sel)
    def vals(key):
        v = np.array([r[key] for _, r in sel], float)
        return v[np.isfinite(v)]
    def med(key, pct=False):
        v = vals(key)
        return f1(np.median(v), pct) if v.size else "-"
    def mean(key):
        v = vals(key)
        return f1(np.mean(v), True) if v.size else "-"
    cnt = {s: sum(r["resultado"] == s for _, r in sel) for s in
           ("correcto", "aceptable", "fallo")}
    ksug = 100 * np.mean([r["k_sug"] == c["k"] for c, r in sel])
    return (f"| {titulo} | {CORTO[metodo]} | {n} | {100 * cnt['correcto'] / n:.0f} | "
            f"{100 * cnt['aceptable'] / n:.0f} | {100 * cnt['fallo'] / n:.0f} | "
            f"{med('err_max')} | {med('acierto', True)} | {ksug:.0f} | "
            f"{mean('cobertura')} | {med('k_ratio')} | {mean('rec_atip')} | "
            f"{mean('rec_det')} | {mean('prec_atip')} | {mean('descartada')} | "
            f"{mean('estab')} |")


GRUPOS = ([(nv, (lambda lv: (lambda c: c["nivel"] == lv))(lv)) for lv, nv in enumerate(NIVELES)]
          + [("Subvertical", lambda c: c["subvert"]),
             ("Subhorizontal", lambda c: c["subhor"]),
             ("Con sesgo (Terzaghi)", lambda c: c["sesgo"]),
             ("Separab. < 1", lambda c: c["sepr"] < 1),
             ("Separab. 1–1,5", lambda c: 1 <= c["sepr"] < 1.5),
             ("Separab. 1,5–2", lambda c: 1.5 <= c["sepr"] < 2),
             ("Separab. ≥ 2", lambda c: c["sepr"] >= 2),
             ("**Total**", lambda c: True)])


def escribir_informe(casos, res, path="informe_test.md"):
    ref = METODOS[0]  # método de referencia para las comparaciones (k-means)
    desc = {
        "k-means esférico": f"({EJECUCIONES} ejecuciones, k real) → filtrado iterativo "
                            f"de Fisher (α = {ALFA}). k sugerido por silueta.",
        J.MIXTURE: f"({EJECUCIONES} ejecuciones iniciadas con k-means, k real), con "
                   "componente uniforme de ruido. k sugerido por BIC.",
        "k-medoids": f"(implementación propia ponderada, {EJECUCIONES} ejecuciones, k "
                     f"real) → filtrado iterativo de Fisher (α = {ALFA}). k sugerido "
                     "por silueta.",
    }
    L = ["# Banco de pruebas de familias_discontinuidades.py", "",
         f"{len(casos)} casos sintéticos (semilla {SEMILLA}), evaluados con "
         f"{len(METODOS)} métodos:", ""]
    L += [f"- **{CORTO[m]}**: {m} {desc[m]}" for m in METODOS]
    L += ["",
         "Criterio de resultado: **correcto** si el error máximo de centro ≤ 5° y el "
         "acierto ≥ 90 %; **aceptable** si ≤ 10° y ≥ 75 %; **fallo** en otro caso. "
         "Separabilidad = ángulo entre los dos ejes reales más próximos / suma de sus "
         "aperturas 81/√K; por debajo de 1 las familias se solapan. Atípicos "
         "detectables = ruido situado fuera del umbral de Fisher de todas las "
         "familias reales (el resto es indistinguible de los datos válidos). "
         "El acierto es la fracción de datos de familia (no ruido) asignados a su "
         "familia; un dato válido marcado como atípico cuenta como no acertado.", "",
         "## Casos simulados", "",
         "Para cada caso: familias simuladas (orientación del centro real, K de Fisher "
         "y nº de datos tras el muestreo) y ruido uniforme, junto a la familia "
         "estimada emparejada por cada método (orientación, K, nº de datos y error "
         "angular del centro). En la fila de ruido, N es el nº de polos de ruido "
         "simulados y la columna N de cada método, el nº de atípicos marcados. "
         "Orientaciones en dirección de buzamiento/buzamiento (°).", "",
         "| Caso | Familia | Real dd/dip | K real | N real | " + " | ".join(
             f"{CORTO[m]} dd/dip | {CORTO[m]} K | {CORTO[m]} N | {CORTO[m]} err. (°)"
             for m in METODOS) + " |",
         "|" + "---|" * (5 + 4 * len(METODOS))]
    def est_txt(e):
        if e is None:
            return "no recuperada | - | - | -"
        kk = f"{e['K']:.0f}" if np.isfinite(e["K"]) else "inf"
        return f"{e['dd']:03.0f}/{e['dip']:02.0f} | {kk} | {e['n']} | {e['err']:.1f}"
    for i, c in enumerate(casos):
        for j, f in enumerate(c["fam"]):
            L.append(f"| {c['id'] if j == 0 else ''} | F{j + 1} | {f['dd']:03.0f}/"
                     f"{f['dip']:02.0f} | {f['K']:.0f} | {f['n']} | " + " | ".join(
                         est_txt(res[m][i]["est"][j]) for m in METODOS) + " |")
        L.append(f"| | ruido | - | - | {c['n_ruido']} | " + " | ".join(
            f"- | - | {res[m][i]['n_atip']} | -" for m in METODOS) + " |")
    L += ["", "## Resultados por caso", "",
          "| Caso | Nivel | k | K | Sep. (°) | N | Separab. | Ruido (%) | Geometría | "
          + " | ".join(f"{CORTO[m]} err. máx (°) | {CORTO[m]} acierto (%) | {CORTO[m]} "
                       f"k sug. | {CORTO[m]} resultado" for m in METODOS) + " | "
          + " | ".join(f"Análisis {CORTO[m]}" for m in METODOS) + " |",
          "|" + "---|" * (9 + 5 * len(METODOS))]
    for i, c in enumerate(casos):
        rr = [res[m][i] for m in METODOS]
        L.append(f"| {c['id']} | {NIVELES[c['nivel']]} | {c['k']} | {c['K']:.0f} | "
                 f"{c['sep']:.0f} | {len(c['U'])} | {c['sepr']:.2f} | "
                 f"{100 * c['ruido']:.0f} | {geometria(c)} | " + " | ".join(
                     f"{f1(r['err_max'])} | {f1(r['acierto'], True)} | {r['k_sug']} | "
                     f"{r['resultado']}" for r in rr) + " | "
                 + " | ".join("; ".join(r["notas"]) for r in rr) + " |")
    L += ["", "## Compendio", "",
          "| Grupo | Método | Casos | Correcto (%) | Aceptable (%) | Fallo (%) | Err. "
          "máx. mediano (°) | Acierto mediano (%) | k sugerido = k real (%) | "
          "Cobertura cono95 (%) | K est/real mediano | Atípicos detectados (%) | "
          "Detectables hallados (%) | Precisión atípicos (%) | Datos válidos "
          "descartados (%) | Estabilidad media (%) |",
          "|" + "---|" * 16]
    for name, cond in GRUPOS:
        for m in METODOS:
            sel = [(c, r) for c, r in zip(casos, res[m]) if cond(c)]
            if sel:
                L.append(compendio(sel, name, m))

    # comparación caso a caso de cada método con el de referencia
    ok = ("correcto", "aceptable")
    for m in METODOS[1:]:
        a_, b_ = CORTO[ref], CORTO[m]
        L += ["", f"## Comparación {b_} frente a {a_}", "",
              "Mejor/peor: diferencia de error máximo de centro superior a 1°.", "",
              f"| Grupo | Casos | {b_} mejor | Igual | {b_} peor | Mejora mediana de "
              "error (°) | Casos que pasan a correcto/aceptable | Casos que dejan de "
              "serlo |",
              "|---|---|---|---|---|---|---|---|"]
        for name, cond in GRUPOS:
            sel = [(a, b) for c, a, b in zip(casos, res[ref], res[m]) if cond(c)]
            if not sel:
                continue
            d = np.array([a["err_max"] - b["err_max"] for a, b in sel], float)
            d[~np.isfinite(d)] = 0.0
            gana = sum(a["resultado"] not in ok and b["resultado"] in ok for a, b in sel)
            pierde = sum(a["resultado"] in ok and b["resultado"] not in ok for a, b in sel)
            L.append(f"| {name} | {len(sel)} | {np.sum(d > 1)} | {np.sum(np.abs(d) <= 1)} "
                     f"| {np.sum(d < -1)} | {np.median(d):.1f} | {gana} | {pierde} |")

    for m in METODOS:
        ses = [r for c, r in zip(casos, res[m])
               if c["sesgo"] and np.isfinite(r["err_sin"]) and np.isfinite(r["err_max"])]
        if ses:
            L += ["", f"Sesgo de muestreo, {CORTO[m]} ({len(ses)} casos): error máximo "
                  f"mediano de centro {np.median([r['err_max'] for r in ses]):.1f}° con "
                  f"corrección de Terzaghi y {np.median([r['err_sin'] for r in ses]):.1f}° "
                  "sin ella."]
    for m in METODOS:
        fallos = [(c, r) for c, r in zip(casos, res[m]) if r["resultado"] == "fallo"]
        if fallos:
            L += ["", f"### Casos fallidos ({CORTO[m]})", ""]
            for c, r in fallos:
                L.append(f"- Caso {c['id']} ({NIVELES[c['nivel']]}, k={c['k']}, "
                         f"K≈{c['K']:.0f}, sep. {c['sep']:.0f}°, separab. "
                         f"{c['sepr']:.2f}, ruido {100 * c['ruido']:.0f} %, "
                         f"{geometria(c)}): {'; '.join(r['notas'])}")
    L += ["", "Tiempo total: " + ", ".join(
        f"{CORTO[m]} {sum(r['tiempo'] for r in res[m]):.1f} s" for m in METODOS) + "."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def escribir_csv(casos, res, path="resultados_test.csv"):
    claves = ["err_max", "err_med", "acierto", "descartada", "rec_atip", "rec_det",
              "prec_atip", "k_ratio", "cobertura", "k_sug", "estab", "err_sin",
              "n_vacias", "tiempo"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["caso", "metodo", "nivel", "k", "K", "sep", "separabilidad", "N",
                    "ruido", "geometria"] + claves + ["resultado", "analisis"])
        for m in METODOS:
            for c, r in zip(casos, res[m]):
                w.writerow([c["id"], m, NIVELES[c["nivel"]], c["k"], f"{c['K']:.1f}",
                            f"{c['sep']:.1f}", f"{c['sepr']:.3f}", len(c["U"]),
                            f"{c['ruido']:.3f}", geometria(c)]
                           + [f"{r[x]:.4f}" if isinstance(r[x], float) else r[x]
                              for x in claves]
                           + [r["resultado"], "; ".join(r["notas"])])


# ----------------------------------------------------------------------------
# Comprobaciones para pytest
# ----------------------------------------------------------------------------
def test_nivel_facil():
    """Nivel 1: todos los casos correctos con ambos métodos."""
    _, res = ejecutar(range(0, 20))
    for m in METODOS:
        assert all(r["resultado"] == "correcto" for r in res[m]), m


def test_nivel_moderado():
    """Nivel 2: al menos el 90 % correcto y ningún fallo, con ambos métodos."""
    _, res = ejecutar(range(20, 40))
    for m in METODOS:
        assert sum(r["resultado"] == "correcto" for r in res[m]) >= 18, m
        assert not any(r["resultado"] == "fallo" for r in res[m]), m


def escribir_csv_simulados(casos, res, path="casos_simulados.csv"):
    """Una fila por familia simulada (y una por el ruido) con la verdad y la
    familia estimada emparejada por cada método."""
    def e(x, key, nd=1):
        if x is None or not np.isfinite(x[key]):
            return "" if x is None else "inf"
        return f"{x[key]:.{nd}f}"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        cab = ["caso", "nivel", "familia", "dd_real", "dip_real", "K_real", "n_real"]
        for m in METODOS:
            cab += [f"{CORTO[m]}_{x}" for x in ("dd", "dip", "K", "n", "err")]
        w.writerow(cab)
        for i, c in enumerate(casos):
            for j, fa in enumerate(c["fam"]):
                fila = [c["id"], NIVELES[c["nivel"]], f"F{j + 1}", f"{fa['dd']:.1f}",
                        f"{fa['dip']:.1f}", f"{fa['K']:.1f}", fa["n"]]
                for m in METODOS:
                    x = res[m][i]["est"][j]
                    fila += [e(x, "dd"), e(x, "dip"), e(x, "K"),
                             "" if x is None else x["n"], e(x, "err", 2)]
                w.writerow(fila)
            fila = [c["id"], NIVELES[c["nivel"]], "ruido", "", "", "", c["n_ruido"]]
            for m in METODOS:
                fila += ["", "", "", res[m][i]["n_atip"], ""]
            w.writerow(fila)


SLUG = {"Fácil": "facil", "Moderado": "moderado", "Difícil": "dificil",
        "Muy difícil": "muy_dificil", "Extremo": "extremo"}


def escribir_datos(casos, carpeta="datos_simulados"):
    """Un fichero por caso (caso_001_facil.txt…) con el formato de entrada del
    programa: cabecera de comentarios (#) con lo simulado y tres columnas
    separadas por tabulador: dip_dir, dip y familia real (F1, F2… o ruido). El
    programa solo lee las dos primeras columnas."""
    os.makedirs(carpeta, exist_ok=True)
    for c in casos:
        nivel = NIVELES[c["nivel"]]
        path = os.path.join(carpeta, f"caso_{c['id']:03d}_{SLUG[nivel]}.txt")
        L = [f"# Caso {c['id']} - {nivel} - semilla {SEMILLA}",
             f"# Familias simuladas: {c['k']} (dip_dir/dip del centro, K de Fisher, "
             "nº de datos)"]
        for j, f in enumerate(c["fam"]):
            L.append(f"#   F{j + 1}  {f['dd']:05.1f}/{f['dip']:04.1f}  K={f['K']:.1f}  "
                     f"n={f['n']}")
        L.append(f"# Ruido uniforme: n={c['n_ruido']}")
        L.append(f"# Separación mínima pedida: {c['sep']:.0f}°  |  separabilidad: "
                 f"{c['sepr']:.2f}")
        if c["sesgo"]:
            tipo = "scanline" if c["linea"][1] == 0 else "sondeo"
            L.append(f"# Sesgo de muestreo: {tipo} {c['linea'][0]:.1f}/{c['linea'][1]:.1f} "
                     "(aplicar Terzaghi con esta línea: rumbo/inmersión)")
        else:
            L.append("# Sesgo de muestreo: no")
        L.append("# dip_dir\tdip\tfamilia")
        for (dd, dip), lb in zip(c["data"], c["lab"]):
            L.append(f"{dd:.1f}\t{dip:.1f}\t{'ruido' if lb < 0 else f'F{lb + 1}'}")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
    return carpeta


def generar_todos():
    """Genera los 100 casos (sin evaluarlos)."""
    rng = np.random.default_rng(SEMILLA)
    return [generar_caso(i, rng) for i in range(N_CASOS)]


if __name__ == "__main__":
    if "--solo-datos" in sys.argv:
        print("Datos escritos en:", escribir_datos(generar_todos()))
        sys.exit(0)
    casos, res = ejecutar(verbose=True)
    if "--datos" in sys.argv:
        print("Datos escritos en:", escribir_datos(casos))
    escribir_informe(casos, res)
    escribir_csv(casos, res)
    escribir_csv_simulados(casos, res)
    print("\nInforme: informe_test.md  |  Datos: resultados_test.csv, "
          "casos_simulados.csv")
