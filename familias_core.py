"""
Familias de discontinuidades – núcleo de cálculo (sin interfaz gráfica)
=======================================================================
Lectura de datos, geometría de orientaciones, agrupación (k-means esférico axial,
mezcla de Fisher, k-medoids), filtrado de atípicos, estadística de Fisher, informe,
fichero de la libreta de campo y descripción geotécnica ISRM de las
discontinuidades (planilla, resumen por familia y cierre de estación).

Solo depende de numpy: no usa Tkinter ni ninguna librería gráfica. Lo usan el
programa de escritorio (familias_discontinuidades.py) y cualquier otra interfaz
(p. ej. una app Android). La geometría de la proyección está en
familias_geometria.py (numpy) y el dibujo con matplotlib en familias_mpl.py.

Dependencias: numpy

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import datetime
import os

import numpy as np

# tamaños de los elementos del estereograma: clave -> (texto, defecto, mín, máx, paso)
SIZES = {
    "data": ("Datos (polos de las medidas)", 3.5, 0.5, 15, 0.5),
    "pole": ("Polo medio de familia", 11.0, 2, 30, 1),
    "cone": ("Cono 95 % (grosor de línea)", 1.0, 0.5, 5, 0.5),
    "plane": ("Plano medio (grosor de línea)", 1.3, 0.5, 5, 0.5),
    "out": ("Atípicos y excluidos", 5.0, 1, 15, 0.5),
    "label": ("Etiquetas (tamaño de letra)", 9.0, 5, 20, 1),
}
DEFAULT_SIZES = {k: v[1] for k, v in SIZES.items()}

PROJECT_FORMAT = "familias_discontinuidades/proyecto"
PROJECT_VERSION = 1

PROGRAM_NAME = "Familias de discontinuidades"
VERSION = "1.3.1"
COPYRIGHT = "© 2026 FGBASTANTE"
# licencia del propio programa (texto completo en LICENSE.txt); los componentes de
# terceros tienen las suyas (LICENCIAS_TERCEROS.txt)
PROGRAM_LICENSE = ("PolyForm Noncommercial License 1.0.0 – "
                   "https://polyformproject.org/licenses/noncommercial/1.0.0")
PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd",
           "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]
PROJECTIONS = {"Schmidt (igual área)": "stereonet",
               "Wulff (igual ángulo)": "equal_angle_stereonet"}
MIXTURE = "mezcla de Fisher (EM)"
LOG4PI = np.log(4.0 * np.pi)
KAPPA_MAX = 500.0  # apertura ≈ 3.6°
MIX_MIN_NEFF = 5.0  # tamaño efectivo mínimo de una componente de la mezcla
KAPPA_MIN = 5.0  # apertura ≈ 36°: más dispersa no es una familia, es ruido
CRITERIA = {"Fisher (probabilidad α)": "fisher",
            "media + k·σ": "sigma",
            "ángulo máximo": "angle"}


# ----------------------------------------------------------------------------
# Lectura de datos y geometría
# ----------------------------------------------------------------------------
def read_data(path):
    """Lee dos columnas (dip direction, dip). Admite espacios, tab, ',' o ';'.
    Devuelve (datos, líneas ignoradas). Las líneas de comentario (#) y vacías no
    cuentan como ignoradas."""
    rows, skipped = [], []
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for num, line in enumerate(f, start=1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            if ";" in line:
                parts = [p.replace(",", ".") for p in line.split(";")]
            elif len(line.split()) == 1 and "," in line:
                parts = line.split(",")
                if len(parts) != 2:  # p. ej. '7,8,83,6': ambiguo
                    skipped.append(num)
                    continue
            else:
                parts = [p.replace(",", ".") for p in line.split()]
            try:
                rows.append((float(parts[0]), float(parts[1]), num))
            except (ValueError, IndexError):
                skipped.append(num)  # cabeceras u otras líneas no numéricas
    if not rows:
        raise ValueError("No se han encontrado datos numéricos (2 columnas).")
    arr = np.array(rows, dtype=float)
    data, lines = arr[:, :2], arr[:, 2].astype(int)
    bad = lines[(data[:, 0] < 0) | (data[:, 0] > 360)]
    if bad.size:
        raise ValueError("Dirección de buzamiento fuera de 0-360° en las líneas: "
                         + _list_lines(bad))
    bad = lines[(data[:, 1] < 0) | (data[:, 1] > 90)]
    if bad.size:
        raise ValueError("Buzamiento fuera de 0-90° en las líneas: " + _list_lines(bad))
    return data, skipped


def read_comments(path):
    """Comentarios del fichero: lista de (nº de línea, texto tras '#')."""
    out = []
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for num, line in enumerate(f, start=1):
            if "#" in line:
                out.append((num, line.split("#", 1)[1].rstrip("\r\n")))
    return out


def _list_lines(nums, nmax=10):
    nums = [str(int(n)) for n in nums]
    return ", ".join(nums[:nmax]) + (" …" if len(nums) > nmax else "")


def strike_dip(data):
    """dip direction/dip -> strike/dip (regla de la mano derecha)."""
    return (data[:, 0] - 90.0) % 360.0, data[:, 1]


def to_vectors(data):
    """Polos como vectores unitarios (x=E, y=N, z=arriba), hemisferio inferior."""
    trend = np.radians(data[:, 0] + 180.0)
    plunge = np.radians(90.0 - data[:, 1])
    return np.column_stack([np.cos(plunge) * np.sin(trend),
                            np.cos(plunge) * np.cos(trend),
                            -np.sin(plunge)])


def vec_to_dd_dip(v):
    """Vector(es) polo -> dip direction/dip (polo llevado al hemisferio inferior)."""
    v = np.atleast_2d(v)
    v = np.where(v[:, 2:3] > 0, -v, v)
    x, y, z = v.T
    plunge = np.degrees(np.arcsin(np.clip(-z, -1, 1)))
    trend = np.degrees(np.arctan2(x, y))
    return (trend - 180.0) % 360.0, 90.0 - plunge


def ang_deg(c, V):
    """Ángulo (°) entre ejes (sin signo) entre el vector c y cada fila de V."""
    return np.degrees(np.arccos(np.clip(np.abs(V @ c), 0, 1)))


def principal_axis(U, w=None):
    """Eje principal (autovector dominante de la matriz de orientación, ponderada)."""
    Uw = U if w is None else U * w[:, None]
    _, vecs = np.linalg.eigh(Uw.T @ U)
    c = vecs[:, -1]
    return -c if c[2] > 0 else c


def tangent_frame(c):
    """Base del plano tangente al polo c: (e_buz, e_rum).
    e_buz: variación del buzamiento (en el plano vertical que contiene al polo);
    e_rum: variación de la dirección de buzamiento (horizontal)."""
    e_rum = np.cross([0.0, 0.0, 1.0], c)
    nr = np.linalg.norm(e_rum)
    e_rum = e_rum / nr if nr > 1e-9 else np.array([1.0, 0.0, 0.0])  # plano horizontal
    e_buz = np.cross(c, e_rum)
    return e_buz, e_rum


# ----------------------------------------------------------------------------
# Corrección de Terzaghi (opcional)
# ----------------------------------------------------------------------------
def terzaghi_weights(U, trend, plunge, wmax=10.0):
    """Peso 1/|cos δ| de cada discontinuidad, con δ = ángulo entre su polo y la
    línea de muestreo (scanline o sondeo: trend/plunge en grados), acotado a wmax."""
    t, p = np.radians(trend), np.radians(plunge)
    s = np.array([np.cos(p) * np.sin(t), np.cos(p) * np.cos(t), -np.sin(p)])
    c = np.abs(U @ s)
    return np.minimum(1.0 / np.maximum(c, 1e-9), wmax)


# ----------------------------------------------------------------------------
# Estadística de Fisher
# ----------------------------------------------------------------------------
def fisher_fit(Ui, wi, c):
    """Ajuste de Fisher ponderado alrededor del eje c.
    Devuelve (A, n_ef, Rbar, K): A = vectores llevados al hemisferio de c,
    n_ef = (Σw)²/Σw², Rbar = longitud media resultante, K = (n_ef-1)/(n_ef(1-Rbar))."""
    A = Ui * np.where(Ui @ c < 0, -1.0, 1.0)[:, None]
    sw = float(wi.sum())
    neff = sw ** 2 / float(np.sum(wi ** 2))
    Rbar = float(np.linalg.norm((A * wi[:, None]).sum(axis=0))) / sw
    if neff > 1 and (1.0 - Rbar) > 1e-12:
        K = (neff - 1.0) / (neff * (1.0 - Rbar))
    else:
        K = float("inf")
    return A, neff, Rbar, K


def cone95(n, R):
    """Semiángulo (°) del cono de confianza del 95 % de Fisher (n puede ser n_ef)."""
    if n < 2 or R <= 0:
        return float("nan")
    cos_t = 1.0 - (n - R) / R * (20.0 ** (1.0 / (n - 1)) - 1.0)
    return float(np.degrees(np.arccos(np.clip(cos_t, -1, 1))))


def fisher_threshold(K, alpha):
    """Ángulo (°) que deja fuera una fracción α de una distribución de Fisher de
    parámetro K (aprox. P(θ > θα) ≈ exp(-K(1-cos θα)))."""
    if not np.isfinite(K):
        return 0.0
    return float(np.degrees(np.arccos(np.clip(1.0 + np.log(alpha) / K, -1, 1))))


# ----------------------------------------------------------------------------
# Algoritmos de agrupación
# ----------------------------------------------------------------------------
def assign(U, C):
    return np.abs(U @ C.T).argmax(axis=1)


def cost_of(U, w, C, labels):
    """Distancia angular media (°, ponderada) de cada punto a su centro
    (los atípicos, etiqueta -1, no cuentan)."""
    m = labels >= 0
    if not np.any(m):
        return float("nan")
    U, w, labels = U[m], w[m], labels[m]
    d = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", U, C[labels])), 0, 1)))
    return float(np.average(d, weights=w))


def n_sets(labels):
    """Nº de familias con algún punto (sin contar atípicos)."""
    return len(np.unique(labels[labels >= 0]))


def kpp_init(U, w, k, rng):
    """Inicialización k-means++ para datos axiales (ponderada)."""
    n = len(U)
    idx = [int(rng.choice(n, p=w / w.sum()))]
    for _ in range(k - 1):
        d = np.min([np.arccos(np.clip(np.abs(U @ U[j]), 0, 1)) for j in idx], axis=0)
        p = d ** 2 * w
        p = p / p.sum() if p.sum() > 0 else np.ones(n) / n
        idx.append(int(rng.choice(n, p=p)))
    return U[idx]


def _reseed_empty(U, C, labels):
    """Si una familia queda vacía, la recoloca en el punto peor representado por su
    centro actual (el más alejado). Modifica C y labels; devuelve True si recolocó."""
    k = len(C)
    empty = [i for i in range(k) if not np.any(labels == i)]
    if not empty:
        return False
    fit = np.abs(np.einsum("ij,ij->i", U, C[labels]))  # coseno al propio centro
    for i in empty:
        j = int(np.argmin(fit))
        C[i] = U[j]
        labels[j] = i
        fit[j] = 2.0  # no reutilizar el mismo punto
    return True


def axial_kmeans(U, w, k, rng, max_iter=300):
    """k-means esférico axial (k-means++). Devuelve (C, labels) o None."""
    if len(U) < k:
        return None
    return kmeans_from(U, w, kpp_init(U, w, k, rng), max_iter)


def kmeans_from(U, w, C0, max_iter=300):
    """k-means esférico axial a partir de los ejes iniciales C0.
    Devuelve (C, labels) o None."""
    C = np.array(C0, float).copy()
    k = len(C)
    if len(U) < k:
        return None
    for _ in range(max_iter):
        labels = assign(U, C)
        _reseed_empty(U, C, labels)
        newC = np.array([principal_axis(U[labels == i], w[labels == i])
                         for i in range(k)])
        done = np.all(np.abs(np.sum(newC * C, axis=1)) > np.cos(np.radians(0.01)))
        C = newC
        if done:
            break
    labels = assign(U, C)
    if len(np.unique(labels)) < k:
        return None
    return C, labels


# ----------------------------------------------------------------------------
# Mezcla de distribuciones de Fisher axiales (EM)
# ----------------------------------------------------------------------------
def log_bifisher(t_abs, kappa):
    """log-densidad de la Fisher simetrizada (axial),
    f(x) = κ cosh(κ μ·x) / (4π sinh κ), en función de |μ·x|. Forma estable."""
    kappa = max(float(kappa), 1e-3)
    return (np.log(kappa) - LOG4PI - kappa - np.log1p(-np.exp(-2.0 * kappa))
            + kappa * t_abs + np.log1p(np.exp(-2.0 * kappa * t_abs)))


def kappa_from_rbar(R):
    """Estimación de κ a partir de la longitud media resultante (aprox. de
    Banerjee et al., 2005, para p = 3), acotada a [KAPPA_MIN, KAPPA_MAX]. El
    mínimo impide que una componente muy dispersa compita con la uniforme."""
    R = min(max(float(R), 1e-6), 1.0 - 1e-9)
    return float(np.clip(R * (3.0 - R * R) / (1.0 - R * R), KAPPA_MIN, KAPPA_MAX))


def _mix_estep(U, wn, C, kap, pi, pi0, noise):
    """Paso E: responsabilidades (n × k[+1]) y log-verosimilitud ponderada."""
    T = np.abs(U @ C.T)
    L = [np.log(max(pi[j], 1e-300)) + log_bifisher(T[:, j], kap[j])
         for j in range(len(C))]
    if noise:
        L.append(np.full(len(U), np.log(max(pi0, 1e-300)) - LOG4PI))
    L = np.column_stack(L)
    m = L.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(L - m).sum(axis=1))
    return np.exp(L - lse[:, None]), float(np.sum(wn * lse))


def fisher_mixture(U, w, C0, noise=True, max_iter=500, tol=1e-7, fix_axes=False):
    """Mezcla de k distribuciones de Fisher axiales (+ componente uniforme de
    ruido si noise=True) ajustada por EM a partir de los ejes C0. Los pesos w
    (Terzaghi) se normalizan a suma n. Devuelve (C, labels, info) o None si una
    componente se degenera: tamaño efectivo (Σ w·r)²/Σ (w·r)² < MIX_MIN_NEFF.
    Evita la singularidad de la verosimilitud (una componente concentrada sobre
    unos pocos polos casi idénticos o muy ponderados, con κ → ∞).
    labels = componente más probable; -1 si es la uniforme.
    fix_axes=True mantiene los ejes C0 (solo se ajustan κ y las proporciones)."""
    n, k = len(U), len(C0)
    wn = w * n / w.sum()
    C = np.array(C0, float).copy()
    lab = assign(U, C)
    kap = np.array([kappa_from_rbar(fisher_fit(U[lab == j], w[lab == j], C[j])[2])
                    if np.sum(lab == j) >= 2 else 10.0 for j in range(k)])
    pi0 = 0.05 if noise else 0.0
    pi = np.array([wn[lab == j].sum() for j in range(k)]) / n * (1.0 - pi0)
    prev, it = -np.inf, 0
    for it in range(1, max_iter + 1):
        Rsp, ll = _mix_estep(U, wn, C, kap, pi, pi0, noise)
        Wr = Rsp * wn[:, None]
        tot = Wr.sum(axis=0)
        neff = tot[:k] ** 2 / np.maximum((Wr[:, :k] ** 2).sum(axis=0), 1e-300)
        if np.any(neff < MIX_MIN_NEFF):
            return None
        for j in range(k):
            if not fix_axes:
                C[j] = principal_axis(U, Wr[:, j])
            s = np.where(U @ C[j] < 0, -1.0, 1.0)
            Rbar = np.linalg.norm(((U * s[:, None]) * Wr[:, j:j + 1]).sum(axis=0)) / tot[j]
            kap[j] = kappa_from_rbar(Rbar)
        pi = tot[:k] / n
        if noise:
            pi0 = tot[k] / n
        if abs(ll - prev) < tol * n:
            break
        prev = ll
    Rsp, ll = _mix_estep(U, wn, C, kap, pi, pi0, noise)
    labels = Rsp.argmax(axis=1)
    if noise:
        labels[labels == k] = -1
    p = 4 * k - 1 + (1 if noise else 0)  # 2k ejes + k κ + (k [+1] - 1) proporciones
    info = {"kappa": kap.copy(), "pi": pi.copy(), "pi0": float(pi0), "loglik": ll,
            "bic": -2.0 * ll + p * np.log(n), "iter": it}
    return C, labels, info


# ----------------------------------------------------------------------------
# k-medoids ponderado (implementación propia)
# ----------------------------------------------------------------------------
def _nearest_two(D, med):
    """Para cada punto: índice (en med) del medoide más cercano, su distancia y la
    distancia al segundo más cercano (inf si solo hay un medoide)."""
    Dm = D[:, med]
    n1 = Dm.argmin(axis=1)
    d1 = Dm[np.arange(len(D)), n1]
    if len(med) > 1:
        d2 = np.partition(Dm, 1, axis=1)[:, 1]
    else:
        d2 = np.full(len(D), np.inf)
    return n1, d1, d2


def kmedoids_loss(D, w, med):
    """Coste de k-medoids: suma ponderada de distancias al medoide más cercano."""
    return float(np.sum(w * D[:, med].min(axis=1)))


def kmedoids_init(D, w, k, rng):
    """Inicialización aleatoria tipo k-means++ sobre la matriz de distancias: el
    primer medoide se elige con probabilidad ∝ w; cada siguiente, con
    probabilidad ∝ w·d², siendo d la distancia al medoide ya elegido más
    cercano."""
    n = len(D)
    med = [int(rng.choice(n, p=w / w.sum()))]
    dmin = D[:, med[0]].copy()
    for _ in range(k - 1):
        p = w * dmin ** 2
        p[med] = 0.0
        tot = p.sum()
        if tot <= 0:
            cand = np.setdiff1d(np.arange(n), med)
            j = int(rng.choice(cand))
        else:
            j = int(rng.choice(n, p=p / tot))
        med.append(j)
        dmin = np.minimum(dmin, D[:, j])
    return np.array(med)


def kmedoids_swap(D, w, med, max_pass=100):
    """Mejora por intercambios (SWAP) con aceptación inmediata: se recorren los
    no medoides x y, para cada uno, se evalúa a la vez el cambio de coste de
    sustituir cada medoide por x; si el mejor cambio reduce el coste se aplica
    en el acto. Termina cuando una pasada completa no mejora.

    Cambio de coste al sustituir el medoide j por x (todos los puntos i, con
    pesos w_i; d1, d2 = distancias al 1.º y 2.º medoide; n1 = el 1.º):
      Δ_j = R_j + A + B_j, donde
      R_j = Σ_{i: n1=j} w_i (d2_i − d1_i)            (coste de quitar j)
      A   = Σ_{i: D_ix < d1_i} w_i (D_ix − d1_i)      (puntos que pasan a x)
      B_j = Σ_{i: n1=j, D_ix < d1_i} w_i (d1_i − d2_i)
          + Σ_{i: n1=j, d1_i ≤ D_ix < d2_i} w_i (D_ix − d2_i)
    """
    med = np.array(med, int).copy()
    n, k = len(D), len(med)
    if k == 1:  # solución exacta: el punto de mínima suma ponderada de distancias
        return np.array([int(np.argmin(w @ D))])
    n1, d1, d2 = _nearest_two(D, med)
    for _ in range(max_pass):
        improved = False
        R = np.bincount(n1, weights=w * (d2 - d1), minlength=k)
        is_med = np.zeros(n, bool)
        is_med[med] = True
        for x in range(n):
            if is_med[x]:
                continue
            dx = D[:, x]
            closer = dx < d1
            second = ~closer & (dx < d2)
            A = float(np.sum(w[closer] * (dx[closer] - d1[closer])))
            B = (np.bincount(n1[closer], weights=w[closer] * (d1[closer] - d2[closer]),
                             minlength=k)
                 + np.bincount(n1[second], weights=w[second] * (dx[second] - d2[second]),
                               minlength=k))
            delta = R + A + B
            j = int(np.argmin(delta))
            if delta[j] < -1e-12 * max(1.0, float(w.sum())):
                is_med[med[j]] = False
                med[j] = x
                is_med[x] = True
                n1, d1, d2 = _nearest_two(D, med)
                R = np.bincount(n1, weights=w * (d2 - d1), minlength=k)
                improved = True
        if not improved:
            break
    return med


def run_kmedoids(U, w, D, k, rng):
    """k-medoids ponderado: inicialización aleatoria + intercambios."""
    med = kmedoids_swap(D, w, kmedoids_init(D, w, k, rng))
    return U[med], D[:, med].argmin(axis=1)


def same_solution(A, B, tol=2.0):
    return all(ang_deg(a, B).min() < tol for a in A) and \
        all(ang_deg(b, A).min() < tol for b in B)


def solve(U, w, k, method, runs, rng):
    """Varias ejecuciones. Devuelve (soluciones, nº ejecuciones válidas); cada
    solución es [C, labels, coste, nº de ejecuciones que convergen a ella,
    puntuación, info], ordenadas por puntuación (coste = distancia angular media;
    con la mezcla de Fisher, puntuación = -log-verosimilitud e info = parámetros
    del modelo)."""
    D = None
    if method == "k-medoids":
        D = np.arccos(np.clip(np.abs(U @ U.T), 0, 1))
    sols, nvalid = [], 0
    for _ in range(runs):
        info = None
        if method == "k-medoids":
            C, lab = run_kmedoids(U, w, D, k, rng)
        elif method == MIXTURE:
            # La mezcla se ajusta sin ponderar: con pesos de Terzaghi altos una
            # componente puede concentrarse en pocos polos muy ponderados. Los
            # pesos se aplican después a los centros (y a las estadísticas).
            one = np.ones(len(U))
            res = axial_kmeans(U, one, k, rng)
            if res is None:
                continue
            res = fisher_mixture(U, one, res[0])
            if res is None:
                continue
            C, lab, info = res
            if not np.allclose(w, 1.0):
                C = np.array([principal_axis(U[lab == i], w[lab == i])
                              if np.sum(lab == i) >= 2 else C[i] for i in range(k)])
        else:
            res = axial_kmeans(U, w, k, rng)
            if res is None:
                continue
            C, lab = res
        if n_sets(lab) < k:
            continue
        nvalid += 1
        for s in sols:
            if same_solution(C, s[0]):
                s[3] += 1
                break
        else:
            cost = cost_of(U, w, C, lab)
            score = -info["loglik"] if info else cost
            sols.append([C, lab, cost, 1, score, info])
    return sorted(sols, key=lambda s: s[4]), nvalid


def fixed_centers(U, w, C, method, crit=None, par=None):
    """Polos fijados por el usuario: asigna cada punto al polo más cercano y marca
    atípicos sin mover los polos. Con la mezcla de Fisher, ajusta κ y proporciones
    con los ejes fijos (los atípicos los da la componente uniforme); con los demás
    métodos, aplica el criterio de atípicos si crit no es None.
    Devuelve (labels, umbrales o None, info de la mezcla o None)."""
    C = np.array(C, float)
    if method == MIXTURE:
        res = fisher_mixture(U, np.ones(len(U)), C, fix_axes=True)
        if res is not None:
            return res[1], None, res[2]
        return assign(U, C), None, None
    if crit:
        lab, thr = flag_outliers(U, w, C, crit, par)
        return lab, thr, None
    return assign(U, C), None, None


def recalc_from(U, w, C0, method, crit=None, par=None):
    """Nuevo cálculo con el método elegido partiendo de los ejes C0 (una
    ejecución). Devuelve (C, labels, umbrales o None, info de la mezcla o None)
    o None si no hay solución válida (alguna familia vacía o degenerada)."""
    C0 = np.array(C0, float)
    k = len(C0)
    thr, info = None, None
    if method == MIXTURE:
        res = fisher_mixture(U, np.ones(len(U)), C0)
        if res is None:
            return None
        C, lab, info = res
        if not np.allclose(w, 1.0):
            C = np.array([principal_axis(U[lab == i], w[lab == i])
                          if np.sum(lab == i) >= 2 else C[i] for i in range(k)])
    elif method == "k-medoids":
        D = np.arccos(np.clip(np.abs(U @ U.T), 0, 1))
        init = np.array([int(np.argmax(np.abs(U @ c))) for c in C0])  # punto más próximo
        if len(np.unique(init)) < k:
            return None
        med = kmedoids_swap(D, w, init)
        C, lab = U[med], D[:, med].argmin(axis=1)
        if crit:
            C, lab, thr = refine(U, w, C, crit, par)
    else:
        res = kmeans_from(U, w, C0)
        if res is None:
            return None
        C, lab = res
        if crit:
            C, lab, thr = refine(U, w, C, crit, par)
    if n_sets(lab) < k:
        return None
    return C, lab, thr, info


def flag_outliers(U, w, C, crit, par):
    """Asigna cada punto al centro más cercano y marca como atípicos (-1) los que
    superan el umbral angular de su familia. El umbral se calcula con todos los
    puntos asignados a la familia (no solo los aceptados), para no estrecharlo
    progresivamente al iterar.
      crit = 'fisher': θ con probabilidad α = par de ser superado (K de Fisher)
      crit = 'sigma' : media + par·σ de las distancias angulares (ponderadas)
      crit = 'angle' : ángulo fijo par (°)
    Devuelve (labels, umbrales por familia)."""
    labels = assign(U, C)
    out = np.zeros(len(U), bool)
    thr = np.full(len(C), np.nan)
    for i in range(len(C)):
        idx = np.where(labels == i)[0]
        if len(idx) < 3:
            continue
        d = ang_deg(C[i], U[idx])
        wi = w[idx]
        if crit == "fisher":
            t = fisher_threshold(fisher_fit(U[idx], wi, C[i])[3], par)
        elif crit == "sigma":
            m = np.average(d, weights=wi)
            t = m + par * np.sqrt(np.average((d - m) ** 2, weights=wi))
        else:
            t = par
        thr[i] = t
        out[idx[d > t]] = True
    return np.where(out, -1, labels), thr


def refine(U, w, C, crit, par, max_iter=20):
    """Filtrado iterativo: marca atípicos, recalcula centros con los aceptados y
    repite hasta que la clasificación se estabiliza (los atípicos pueden
    reasignarse). Devuelve (C, labels, umbrales)."""
    prev = None
    C = C.copy()
    for _ in range(max_iter):
        lab, thr = flag_outliers(U, w, C, crit, par)
        if prev is not None and np.array_equal(lab, prev):
            break
        prev = lab
        C = np.array([principal_axis(U[lab == i], w[lab == i])
                      if np.sum(lab == i) >= 2 else C[i] for i in range(len(C))])
    else:  # sin convergencia: etiquetas coherentes con los últimos centros
        lab, thr = flag_outliers(U, w, C, crit, par)
    return C, lab, thr


def silhouette(D, labels, k):
    """Índice de silueta medio con matriz de distancias D."""
    onehot = np.eye(k)[labels]
    cnt = onehot.sum(axis=0)
    S = D @ onehot
    idx = np.arange(len(D))
    a = S[idx, labels] / np.maximum(cnt[labels] - 1, 1)
    M = S / np.maximum(cnt, 1)
    M[idx, labels] = np.inf
    b = M.min(axis=1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[cnt[labels] <= 1] = 0
    return float(s.mean())


# ----------------------------------------------------------------------------
# Estadísticas
# ----------------------------------------------------------------------------
def set_stats(Ui, wi, c, total_w):
    n = len(Ui)
    A, neff, Rbar, K = fisher_fit(Ui, wi, c)
    ang = np.degrees(np.arccos(np.clip(A @ c, -1, 1)))
    aperture = 81.0 / np.sqrt(K) if np.isfinite(K) else 0.0
    dd_c, dip_c = (float(x[0]) for x in vec_to_dd_dip(c))
    # dispersión en el plano tangente al centroide (no degenera con buzamientos
    # bajos ni con familias subverticales que cruzan el primitivo)
    e_buz, e_rum = tangent_frame(c)
    cz = A @ c
    a_buz = np.degrees(np.arctan2(A @ e_buz, cz))
    a_rum = np.degrees(np.arctan2(A @ e_rum, cz))

    def wstd(x):
        m = np.average(x, weights=wi)
        return float(np.sqrt(np.average((x - m) ** 2, weights=wi)))

    return {"n": n, "neff": neff, "pct": 100.0 * wi.sum() / total_w,
            "dd": dd_c, "dip": dip_c, "sd_buz": wstd(a_buz), "sd_rum": wstd(a_rum),
            "K": K, "aperture": aperture, "cone": cone95(neff, neff * Rbar),
            "mean_ang": float(np.average(ang, weights=wi)), "max_ang": float(ang.max())}


def build_result(U, w, C, labels, cost, thr=None, sort=True, fixed=False):
    """Ordena las familias por nº de puntos (sort=True; si no, conserva el orden),
    descarta las vacías y calcula estadísticas. Etiquetas: -1 = atípico,
    -2 = excluido del cálculo (fuera del subconjunto de trabajo).
    fixed=True: los ejes C son polos fijados por el usuario; se añade la media real
    de los puntos asignados y su distancia al polo fijado."""
    k0 = len(C)
    thr = np.full(k0, np.nan) if thr is None else np.asarray(thr)
    counts = np.array([int(np.sum(labels == i)) for i in range(k0)])
    idx = np.argsort(-counts, kind="stable") if sort else np.arange(k0)
    order = [int(i) for i in idx if counts[i] > 0]
    lut = np.full(k0, -1)
    lut[order] = np.arange(len(order))
    labels = np.where(labels >= 0, lut[np.clip(labels, 0, None)], labels)  # conserva -1 y -2
    C, thr = C[order], thr[order]
    total_w = float(w[labels >= 0].sum())
    rows = []
    for i in range(len(C)):
        m = labels == i
        r = set_stats(U[m], w[m], C[i], total_w)
        r["id"] = f"J{i + 1}"
        r["thr"] = float(thr[i])
        if fixed:
            cm = principal_axis(U[m], w[m]) if np.sum(m) >= 2 else C[i]
            dd_m, dip_m = (float(x[0]) for x in vec_to_dd_dip(cm))
            r.update(dd_mean=dd_m, dip_mean=dip_m, dev=float(ang_deg(C[i], cm[None])[0]))
        rows.append(r)
    return {"C": C, "labels": labels, "stats": rows, "cost": cost, "order": order,
            "n_out": int(np.sum(labels == -1)), "n_excl": int(np.sum(labels == -2)),
            "n_empty": k0 - len(order), "fixed": fixed}


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Informe
# ----------------------------------------------------------------------------
def fmt_k(K):
    return "inf" if not np.isfinite(K) else f"{K:.1f}"


def fmt_f(x, nd=1):
    return "-" if not np.isfinite(x) else f"{x:.{nd}f}"


def build_report(path, data, result, info, comments=None):
    wid = max([5] + [len(r["id"]) + 1 for r in result["stats"]])
    L = ["INFORME DE FAMILIAS DE DISCONTINUIDADES", "=" * 39,
         f"Fecha:      {datetime.datetime.now():%Y-%m-%d %H:%M}",
         f"Fichero:    {path}",
         f"Datos:      {len(data)} discontinuidades",
         f"Método:     {info['method']}  |  nº familias: {info['k']}  |  "
         f"ejecuciones: {info['runs']} ({info['nvalid']} válidas)",
         f"Inicializ.: {info['init']}",
         f"Terzaghi:   {info['terz']}",
         f"Solución:   {info['sol']} (distancia angular media = {result['cost']:.2f}°)",
         f"Estabilidad: obtenida en {info['count']} de {info['nvalid']} ejecuciones "
         f"válidas ({100.0 * info['count'] / max(info['nvalid'], 1):.0f} %)",
         f"Filtrado:   {info['filt']}",
         f"Atípicos:   {result['n_out']}"]
    if info.get("manual"):
        L.append(f"Edición:    {info['manual']}")
    if result.get("n_excl"):
        n_used = len(data) - result["n_excl"]
        L.append(f"Datos:      se usan {n_used} de {len(data)} (subconjunto fijado por "
                 f"el usuario; {result['n_excl']} excluidos)")
    mix = info.get("mix")
    if mix:
        kap = "; ".join(f"{r['id']} {kp:.1f}" for r, kp in zip(result["stats"],
                                                               mix["kappa"]))
        L.append(f"Mezcla:     ruido estimado {100 * mix['pi0']:.1f} %; κ (EM): {kap}; "
                 f"logL = {mix['loglik']:.1f}; BIC = {mix['bic']:.1f}; "
                 f"{mix['iter']} iteraciones")
    if result["n_empty"]:
        L.append(f"AVISO:      {result['n_empty']} familia(s) sin datos tras el "
                 f"filtrado; descartada(s)")
    L += ["",
          "Convenio: dirección de buzamiento/buzamiento en grados.",
          "σBuz / σRum = dispersión angular (°) de los polos respecto al centroide, en "
          "la dirección",
          "  de máxima pendiente (buzamiento) y en la horizontal (rumbo).",
          "N ef. = (Σw)²/Σw² (igual a N sin Terzaghi). K = parámetro de Fisher "
          "(calculado con N ef.);",
          "  apertura = 81/sqrt(K); Cono95 = semiángulo del cono de confianza del "
          "95 % (°).",
          "Umbral = distancia angular (°) a partir de la cual un polo es atípico.", "",
          f"{'Fam.':<{wid}}{'N':>5}{'N ef.':>7}{'%':>7}{'DipDir':>8}{'Dip':>6}{'σBuz':>6}"
          f"{'σRum':>6}{'K':>8}{'Apert.':>7}{'Cono95':>7}{'d.med':>7}{'d.max':>7}"
          f"{'Umbral':>8}"]
    for r in result["stats"]:
        L.append(f"{r['id']:<{wid}}{r['n']:>5}{r['neff']:>7.1f}{r['pct']:>7.1f}"
                 f"{r['dd']:>8.1f}{r['dip']:>6.1f}{r['sd_buz']:>6.1f}{r['sd_rum']:>6.1f}"
                 f"{fmt_k(r['K']):>8}{r['aperture']:>7.1f}{fmt_f(r['cone']):>7}"
                 f"{r['mean_ang']:>7.1f}{r['max_ang']:>7.1f}{fmt_f(r['thr']):>8}")
    if result.get("fixed"):
        L += ["", "Polos fijados por el usuario frente a la media real de los puntos "
              "asignados:",
              f"{'Fam.':<{wid}}{'Fijado':>12}{'Media datos':>14}{'Dif. (°)':>10}"]
        for r in result["stats"]:
            L.append(f"{r['id']:<{wid}}{r['dd']:>7.1f}/{r['dip']:<4.1f}"
                     f"{r['dd_mean']:>9.1f}/{r['dip_mean']:<4.1f}{r['dev']:>10.1f}")
        L.append("El cono del 95 % se refiere a la media real de los datos.")
    if comments:
        metas, stations = isrm_from_comments(comments, len(data))
        L += isrm_report(isrm_summary(data, result, metas, stations))
    L += ["", COPYRIGHT]
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Aplicación
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Libreta de campo: fichero y componentes
# ----------------------------------------------------------------------------
FIELD_TYPES = [("S0", "Estratificación"), ("J", "Junta / diaclasa"), ("F", "Falla"),
               ("Sf", "Esquistosidad / foliación"), ("V", "Vena / filón"),
               ("D", "Dique"), ("C", "Contacto")]
FIELD_COLORS = dict(zip([t[0] for t in FIELD_TYPES],
                        ["#8c564b", "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
                         "#ff7f0e", "#17becf"]))


def _clean(txt):
    """Texto apto para el fichero de la libreta (sin '|', '#' ni saltos)."""
    return " ".join(str(txt or "").replace("|", "/").replace("#", "nº").split())


def station_line(st):
    """Texto de la línea de una estación en la libreta (sin el '# ' inicial)."""
    campos = [_clean(st.get(k, "")) for k in
              ("nombre", "sistema", "huso", "x", "y", "comentario")]
    if st.get("geo"):
        campos.append("geo: " + _kv_write(st["geo"]))
    return "ESTACION | " + " | ".join(campos)


def record_line(r):
    """Comentario de una medida en la libreta (tipo, estación, fecha, comentario
    e ISRM), sin el '# ' inicial."""
    campos = [_clean(r.get(k, "")) for k in ("tipo", "estacion", "fecha", "comentario")]
    if r.get("isrm"):
        campos.append("isrm: " + _kv_write(r["isrm"]))
    return " | ".join(campos)


def notebook_comments(records, stations, cabecera=()):
    """Comentarios equivalentes a los de una libreta con esas medidas (para pasar
    una selección de la libreta al análisis sin perder estaciones ni datos ISRM):
    lista de (nº, texto) como la de read_comments."""
    txt = list(cabecera) + [station_line(st) for st in stations.values()] + \
        [record_line(r) for r in records]
    return list(enumerate(txt, start=1))


def write_notebook(path, records, stations):
    """Escribe la libreta (formato de datos del programa + metadatos en '#').
    Escritura segura: fichero temporal y sustitución."""
    L = [f"# LIBRETA DE CAMPO – {PROGRAM_NAME} – {COPYRIGHT}",
         f"# guardada: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
         "# ESTACION | nombre | sistema | huso | x_o_lon | y_o_lat | comentario | geo"]
    for st in stations.values():
        L.append("# " + station_line(st))
    L.append("# dip_dir\tdip\t# tipo | estacion | fecha | comentario | isrm")
    for r in records:
        L.append(f"{r['dd']:.0f}\t{r['dip']:.0f}\t# " + record_line(r))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    os.replace(tmp, path)


def read_notebook(path):
    """Lee una libreta (o cualquier fichero de datos). Devuelve (medidas,
    estaciones); las líneas sin metadatos dan medidas sin tipo ni estación."""
    data, skipped = read_data(path)
    skipped = set(skipped)
    records, stations = [], {}
    metas = []
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for num, line in enumerate(f, start=1):
            s = line.strip()
            if s.startswith("# ESTACION |"):
                st = _station_from(s.split("|")[1:])
                if st:
                    stations[st["nombre"]] = st
                continue
            body = s.split("#")[0].strip()
            # las líneas que read_data ignora (cabeceras…) no tienen medida: sin
            # este filtro, los metadatos de las siguientes se desplazarían
            if not body or num in skipped:
                continue
            meta = s.split("#", 1)[1] if "#" in s else ""
            metas.append([p.strip() for p in meta.split("|")] if meta else [])
    for (dd, dip), m in zip(data, metas):
        rec = _record_meta(m)
        rec.update(dd=float(dd), dip=float(dip))
        records.append(rec)
    return records, stations


def _kv_write(d):
    """Diccionario -> 'clave=valor; clave=valor' (sin '|', '#', ';' ni '=')."""
    out = []
    for k, v in d.items():
        if v is None or v == "":
            continue
        if isinstance(v, float):
            v = f"{v:.3f}".rstrip("0").rstrip(".")
        v = _clean(v).replace(";", ",").replace("=", "-")
        out.append(f"{k}={v}")
    return "; ".join(out)


def _kv_read(txt):
    out = {}
    for par in txt.split(";"):
        if "=" in par:
            k, v = par.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def _station_from(parts):
    """Campos de una línea '# ESTACION | ...' (sin el prefijo) -> estación o None."""
    parts = [p.strip() for p in parts]
    if not parts or not parts[0] or parts[0] == "nombre":
        return None
    keys = ("nombre", "sistema", "huso", "x", "y", "comentario")
    st = dict(zip(keys, parts[:6] + [""] * (6 - len(parts[:6]))))
    for extra in parts[6:]:
        if extra.startswith("geo:"):
            st["geo"] = _kv_read(extra[4:])
    return st


def _record_meta(m):
    """Campos del comentario de una medida -> tipo, estación, fecha, comentario e
    ISRM (diccionario, posiblemente vacío)."""
    m = list(m) + [""] * (4 - len(m))
    rec = {"tipo": m[0], "estacion": m[1], "fecha": m[2], "comentario": m[3],
           "isrm": {}}
    for extra in m[4:]:
        if extra.startswith("isrm:"):
            rec["isrm"] = _kv_read(extra[5:])
    return rec




# ----------------------------------------------------------------------------
# Descripción geotécnica de las discontinuidades (ISRM, 1978)
# ----------------------------------------------------------------------------
# Cada campo: (clave, título, [(código, etiqueta corta, descripción)]). Los
# códigos son los que se guardan en la libreta (campo «isrm:» de la medida).
_ALT = [("I", "I", "Sana"), ("II", "II", "Ligeramente meteorizada"),
        ("III", "III", "Moderadamente meteorizada"), ("IV", "IV", "Muy meteorizada"),
        ("V", "V", "Completamente meteorizada"), ("VI", "VI", "Suelo residual")]
_RES = [("R0", "R0", "Extremadamente blanda (0,25–1 MPa)"),
        ("R1", "R1", "Muy blanda (1–5 MPa)"), ("R2", "R2", "Blanda (5–25 MPa)"),
        ("R3", "R3", "Moderadamente dura (25–50 MPa)"), ("R4", "R4", "Dura (50–100 MPa)"),
        ("R5", "R5", "Muy dura (100–250 MPa)"),
        ("R6", "R6", "Extremadamente dura (> 250 MPa)")]
_AGUA = [("S", "Seca", "Seca"), ("H", "Húmeda", "Húmeda, sin agua libre"),
         ("G", "Goteo", "Goteo ocasional o continuo"), ("F", "Flujo", "Flujo continuo")]
RUG_PERFIL = [("E", "Escalonada"), ("O", "Ondulada"), ("P", "Plana")]
RUG_SUPERFICIE = [("R", "Rugosa"), ("L", "Lisa"), ("P", "Pulida")]
_RUG = [(c, c, f"{p} {q.lower()}") for c, (p, q) in zip(
    ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"),
    [(p, q) for _, p in RUG_PERFIL for _, q in RUG_SUPERFICIE])]

ISRM_FIELDS = [
    ("p", "Persistencia (m)", [("<1", "<1", "Muy baja"), ("1-3", "1–3", "Baja"),
                               ("3-10", "3–10", "Media"), ("10-20", "10–20", "Alta"),
                               (">20", ">20", "Muy alta")]),
    ("t", "Terminaciones", [(c, c, d) for c, d in (
        ("xx", "ambos extremos en roca"), ("xd", "roca y discontinuidad"),
        ("xo", "roca y oculto"), ("dd", "ambos contra discontinuidades"),
        ("do", "discontinuidad y oculto"), ("oo", "ambos ocultos"))]),
    ("ap", "Apertura (mm)", [("<0.1", "<0,1", "Muy cerrada"),
                             ("0.1-0.25", "0,1–0,25", "Cerrada"),
                             ("0.25-0.5", "0,25–0,5", "Parcialmente abierta"),
                             ("0.5-2.5", "0,5–2,5", "Abierta"),
                             ("2.5-10", "2,5–10", "Moderadamente ancha"),
                             (">10", ">10", "Ancha")]),
    ("rug", "Rugosidad (clase ISRM)", _RUG),
    ("jrc", "JRC (perfiles de Barton)", [(f"{a}-{a + 2}", f"{a}–{a + 2}",
                                          f"JRC {a}–{a + 2}") for a in range(0, 20, 2)]),
    ("rel", "Relleno", [("L", "Limpia", "Sin relleno"),
                        ("D", "Duro", "Duro no reblandecible (calcita, cuarzo, óxidos)"),
                        ("R", "Reblandec.", "Duro reblandecible (yeso, roca alterada)"),
                        ("B", "Blando", "Blando (arcilla, limo, panizo)")]),
    ("er", "Espesor del relleno (mm)", [("<1", "<1", "< 1 mm"), ("1-5", "1–5", "1–5 mm"),
                                        ("5-20", "5–20", "5–20 mm"),
                                        (">20", ">20", "> 20 mm")]),
    ("alt", "Meteorización de las paredes", _ALT),
    ("res", "Resistencia de las paredes", _RES),
    ("agua", "Agua", _AGUA),
]
ISRM_DIST = ("d", "Distancia en la línea de detalle (m)")
ISRM_LABELS = {k: (t, {c: (e, d) for c, e, d in ops}) for k, t, ops in ISRM_FIELDS}

STATION_GEO = [
    ("proy", "Proyecto / obra", None), ("oper", "Operador", None),
    ("lit", "Litología", None),
    ("met", "Meteorización del macizo", _ALT),
    ("res", "Resistencia de la roca", _RES), ("ucs", "UCS (MPa)", None),
    ("hid", "Estado hidrogeológico", _AGUA),
    ("metodo", "Método de muestreo", [
        ("linea", "Línea de detalle", "Línea de detalle (scanline)"),
        ("ventana", "Ventana", "Ventana de muestreo")]),
    ("ldir", "Línea: dirección (°)", None), ("linm", "Línea: inmersión (°)", None),
    ("llon", "Línea: longitud (m)", None),
    ("vanc", "Ventana: ancho (m)", None), ("valt", "Ventana: alto (m)", None),
]
# espaciado (mm): ISRM 1978
SPACING_CLASSES = [(20, "extremadamente junto"), (60, "muy junto"), (200, "junto"),
                   (600, "moderado"), (2000, "separado"), (6000, "muy separado"),
                   (np.inf, "extremadamente separado")]
RANDOM_FRACTION = 0.05     # atípicos a partir de los que se cuentan aleatorias (Jn)
DELTA_MAX = 70.0           # ° entre la línea y la normal: por encima, espaciado poco fiable
MIN_INTERVALOS = 3         # intervalos mínimos para dar un espaciado fiable


def rugosidad(perfil, superficie):
    """Perfil (E, O, P) y superficie (R, L, P) -> clase ISRM I–IX."""
    i = [c for c, _ in RUG_PERFIL].index(perfil)
    j = [c for c, _ in RUG_SUPERFICIE].index(superficie)
    return _RUG[3 * i + j][0]


def rugosidad_partes(clase):
    """Clase ISRM I–IX -> (perfil, superficie)."""
    k = [c for c, _, _ in _RUG].index(clase)
    return RUG_PERFIL[k // 3][0], RUG_SUPERFICIE[k % 3][0]


def isrm_valor(k, v):
    """Texto completo de un valor ISRM (para informes y resúmenes)."""
    et, desc = ISRM_LABELS[k][1].get(v, (v, ""))
    if k == "p":
        return f"{et} m ({desc.lower()})"
    if k == "ap":
        return f"{et} mm ({desc.lower()})"
    if k == "er":
        return f"{et} mm"
    if k in ("rel", "agua"):
        return desc
    if k == "jrc":
        return et
    return f"{et} – {desc[0].lower() + desc[1:]}" if desc else et


def isrm_text(isrm, sep=" · "):
    """Resumen corto de los datos ISRM de una medida (para listas)."""
    out = []
    if isrm.get("d"):
        out.append(f"{isrm['d'].replace('.', ',')} m")
    for k, _, _ in ISRM_FIELDS:
        v = isrm.get(k)
        if v:
            et = ISRM_LABELS[k][1].get(v, (v, ""))[0]
            out.append({"p": f"P {et}", "ap": f"ap {et}", "jrc": f"JRC {et}",
                        "er": f"{et} mm", "t": et}.get(k, et))
    return sep.join(out)


def _num_or_none(v):
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None


def isrm_from_comments(comments, n):
    """Datos ISRM a partir de los comentarios de un fichero (los de read_comments
    o los guardados en un proyecto). Devuelve (medidas, estaciones): medidas es una
    lista de n diccionarios {tipo, estacion, …, isrm} alineada con los datos, o None
    si el fichero no es una libreta con un comentario por medida."""
    stations, metas = {}, []
    for _, txt in comments:
        t = txt.strip()
        if t.startswith("ESTACION |"):
            st = _station_from(t.split("|")[1:])
            if st:
                stations[st["nombre"]] = st
            continue
        partes = [p.strip() for p in t.split("|")]
        if len(partes) < 4 or t.startswith("dip_dir") or \
                partes[:4] == ["tipo", "estacion", "fecha", "comentario"]:
            continue
        metas.append(_record_meta(partes))
    if len(metas) != n:
        return None, stations
    return metas, stations


def _line_vector(trend, plunge):
    t, p = np.radians(trend), np.radians(plunge)
    return np.array([np.cos(p) * np.sin(t), np.cos(p) * np.cos(t), -np.sin(p)])


def _moda(valores, orden):
    """Valor más frecuente (empates: el primero en el orden del catálogo)."""
    vals = [v for v in valores if v]
    if not vals:
        return None, 0
    cuenta = {v: vals.count(v) for v in set(vals)}
    mejor = max(cuenta.values())
    for c in orden:
        if cuenta.get(c) == mejor:
            return c, mejor
    return max(cuenta, key=cuenta.get), mejor


def spacing_class(s_mm):
    for lim, nombre in SPACING_CLASSES:
        if s_mm < lim:
            return nombre
    return SPACING_CLASSES[-1][1]


def jn_barton(n_fam, aleatorias):
    """Índice Jn del sistema Q a partir del número de familias."""
    if n_fam <= 0:
        return 1.0
    tabla = {1: (2, 3), 2: (4, 6), 3: (9, 12)}
    if n_fam >= 4:
        return 15.0
    return float(tabla[n_fam][1 if aleatorias else 0])


def rqd_priest_hudson(lam):
    """RQD (%) a partir de la frecuencia λ (discontinuidades/m), umbral 0,1 m."""
    return 100.0 * np.exp(-0.1 * lam) * (0.1 * lam + 1.0)


def isrm_summary(data, result, metas, stations):
    """Resumen ISRM: por familia (espaciado real, persistencia, terminaciones,
    apertura, rugosidad, JRC, relleno, alteración, resistencia, agua) y cierre por
    estación (N, L, λ, RQD) más el conjunto (Jn, Jv). None si no hay datos ISRM."""
    if metas is None or not any(m.get("isrm") for m in metas):
        return None
    data = np.asarray(data, float)
    labels = np.asarray(result["labels"]) if result is not None else None
    stats = result["stats"] if result is not None else []
    polos = to_vectors(np.array([[r["dd"], r["dip"]] for r in stats])) if stats else []

    # espaciados reales por familia y estación (líneas de detalle con distancias);
    # tramos[i]: (estación, δ en grados, nº de intervalos) de cada línea usada
    esp = {i: [] for i in range(len(stats))}
    tramos = {i: [] for i in range(len(stats))}
    cierre = []
    for nombre, st in stations.items():
        geo = st.get("geo", {})
        idx = [j for j, m in enumerate(metas) if m.get("estacion") == nombre]
        if not idx:
            continue
        fila = {"estacion": nombre, "metodo": geo.get("metodo", ""), "N": len(idx)}
        if geo.get("metodo") == "linea":
            L = _num_or_none(geo.get("llon"))
            con_d = [j for j in idx if _num_or_none(metas[j]["isrm"].get("d"))
                     is not None]
            n_lin = len(con_d) if con_d else len(idx)
            fila.update(L=L, N=n_lin)
            if L and L > 0:
                lam = n_lin / L
                fila.update(lam=lam, rqd=rqd_priest_hudson(lam))
            tr, pl = _num_or_none(geo.get("ldir")), _num_or_none(geo.get("linm"))
            if tr is not None and pl is not None and labels is not None:
                lv = _line_vector(tr, pl)
                for i in range(len(stats)):
                    ds = sorted(_num_or_none(metas[j]["isrm"]["d"]) for j in con_d
                                if labels[j] == i)
                    if len(ds) >= 2:
                        cosd = abs(float(polos[i] @ lv))
                        esp[i].extend(np.diff(ds) * cosd)
                        tramos[i].append((nombre, float(np.degrees(np.arccos(
                            min(cosd, 1.0)))), len(ds) - 1))
        cierre.append(fila)

    familias = []
    grupos = [("todas", list(range(len(metas))))]
    if labels is not None:
        grupos = [(r["id"], [j for j in range(len(metas)) if labels[j] == i])
                  for i, r in enumerate(stats)]
        n_out = int(np.sum(labels == -1))
        if n_out:
            grupos.append(("aleatorias", [j for j in range(len(metas)) if labels[j] == -1]))
    for g, (nombre, idx) in enumerate(grupos):
        isr = [metas[j]["isrm"] for j in idx]
        fila = {"familia": nombre, "n": len(idx),
                "n_isrm": sum(1 for d in isr if any(k != "d" for k in d))}
        for k, _, ops in ISRM_FIELDS:
            fila[k] = _moda([d.get(k) for d in isr], [c for c, _, _ in ops])
        ter = "".join(d.get("t", "") for d in isr)
        if ter:
            fila["tr"] = 100.0 * ter.count("x") / len(ter)
        if nombre not in ("todas", "aleatorias") and esp.get(g):
            s = np.asarray(esp[g])
            s = s[s > 0]
            if len(s):
                tr_ = tramos[g]
                dmax = max(t[1] for t in tr_)
                motivos = []
                if dmax > DELTA_MAX:
                    motivos.append(f"δ = {dmax:.0f}° > {DELTA_MAX:.0f}°: la línea es casi "
                                   f"paralela a la familia")
                if len(s) < MIN_INTERVALOS:
                    motivos.append(f"solo {len(s)} intervalo(s)")
                fila.update(esp_media=float(s.mean()), esp_mediana=float(np.median(s)),
                            esp_n=len(s), esp_clase=spacing_class(1000 * s.mean()),
                            esp_lineas=tr_, esp_fiable=not motivos,
                            esp_motivo="; ".join(motivos))
        familias.append(fila)

    jv = sum(1.0 / f["esp_media"] for f in familias
             if f.get("esp_media") and f.get("esp_fiable"))
    n_out = int(np.sum(labels == -1)) if labels is not None else 0
    aleat = labels is not None and n_out >= RANDOM_FRACTION * len(labels)
    conj = {"n_fam": len(stats), "aleatorias": aleat, "n_out": n_out,
            "jn": jn_barton(len(stats), aleat) if stats else None,
            "jv": jv if jv > 0 else None}
    return {"familias": familias, "estaciones": cierre, "conjunto": conj}


def aviso_distancia(records, estacion, d, editando=None):
    """Comprobación de la distancia en la línea de detalle antes de guardar una
    medida: texto del aviso o None. Una medida nueva debe estar más allá que las
    anteriores de su estación; una editada, no coincidir con otra."""
    otras = [_num_or_none((r.get("isrm") or {}).get("d"))
             for j, r in enumerate(records)
             if r.get("estacion") == estacion and j != editando]
    otras = [x for x in otras if x is not None]
    if not otras:
        return None
    if editando is None:
        ult = max(otras)
        if d <= ult:
            return (f"La distancia {_f(d)} m no es mayor que la más lejana ya anotada "
                    f"en la estación {estacion or '(sin estación)'} ({_f(ult)} m).")
    elif any(abs(d - x) < 1e-9 for x in otras):
        return (f"Ya hay otra medida a {_f(d)} m en la estación "
                f"{estacion or '(sin estación)'}.")
    return None


def lineas_detalle(comments):
    """Líneas de detalle de las estaciones de unos comentarios (libreta o selección
    de la libreta): lista de (estación, dirección, inmersión) con orientación."""
    _, stations = isrm_from_comments(comments or [], -1)
    out = []
    for nombre, st in stations.items():
        g = st.get("geo") or {}
        tr, pl = _num_or_none(g.get("ldir")), _num_or_none(g.get("linm"))
        if g.get("metodo") == "linea" and tr is not None and pl is not None:
            out.append((nombre, tr % 360.0, pl))
    return out


def _f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def isrm_report(summary):
    """Líneas de texto del resumen ISRM para el informe."""
    if not summary:
        return []
    L = ["", "DESCRIPCIÓN DE LAS DISCONTINUIDADES (ISRM)", "=" * 42,
         "Valor más frecuente de cada campo en la familia (entre paréntesis, nº de "
         "medidas con ese valor).",
         "Espaciado real = espaciado aparente en la línea de detalle × |cos δ| (δ: "
         "ángulo entre la línea", "  y la normal de la familia); poco fiable si "
         f"δ > {DELTA_MAX:.0f}° o con menos de {MIN_INTERVALOS} intervalos. Tr = índice "
         "de terminación (% de extremos en roca).", ""]
    for f in summary["familias"]:
        L.append(f"{f['familia']}  (n = {f['n']}; con datos ISRM: {f['n_isrm']})")
        if f.get("esp_media"):
            lin = ", ".join(f"{e} δ = {d:.0f}°" for e, d, _ in f["esp_lineas"])
            L.append(f"  Espaciado real: media {_f(f['esp_media'])} m, mediana "
                     f"{_f(f['esp_mediana'])} m ({f['esp_n']} intervalos; {lin}) – "
                     f"{f['esp_clase']}")
            if not f["esp_fiable"]:
                L.append(f"  AVISO: espaciado poco fiable ({f['esp_motivo']}); no se "
                         f"usa en Jv")
        for k, titulo, _ in ISRM_FIELDS:
            v, c = f[k]
            if v:
                L.append(f"  {titulo}: {isrm_valor(k, v)} ({c})")
        if f.get("tr") is not None:
            L.append(f"  Índice de terminación Tr: {f['tr']:.0f} %")
        L.append("")
    if summary["estaciones"]:
        L.append("CIERRE DE ESTACIÓN")
        for e in summary["estaciones"]:
            met = {"linea": "línea de detalle", "ventana": "ventana"}.get(
                e["metodo"], "método sin indicar")
            txt = f"  {e['estacion']} ({met}): N = {e['N']}"
            if e.get("L"):
                txt += f", L = {_f(e['L'])} m"
            if e.get("lam") is not None:
                txt += (f", λ = {_f(e['lam'])} disc./m, RQD (Priest y Hudson) = "
                        f"{e['rqd']:.0f} %")
            L.append(txt)
        L.append("")
    c = summary["conjunto"]
    if c["jn"] is not None:
        al = (f"con aleatorias ({c['n_out']} atípicos ≥ {RANDOM_FRACTION:.0%})"
              if c["aleatorias"] else
              f"sin aleatorias ({c['n_out']} atípicos < {RANDOM_FRACTION:.0%})")
        L.append(f"Jn (Q de Barton): {c['jn']:g} – {c['n_fam']} familia(s), {al}")
    if c["jv"]:
        L.append(f"Jv (ISRM) = Σ 1/S = {_f(c['jv'], 1)} disc./m³ (familias con "
                 f"espaciado fiable)")
    return L


def assigned_rows(data, result, w, comments, num):
    """Filas del CSV de datos asignados (planilla). Con libreta: estación, tipo,
    fecha, comentario y campos ISRM; num(x, nd) da formato a los números."""
    metas, _ = isrm_from_comments(comments or [], len(data))
    names = [r["id"] for r in result["stats"]]
    cab = ["dip_dir", "dip", "familia", "peso_terzaghi"]
    if metas is not None:
        cab += ["estacion", "tipo", "fecha", "comentario", "distancia_m"] + \
               [t for _, t, _ in ISRM_FIELDS]
    filas = [cab]
    for j, ((dd, dip), lb, wt) in enumerate(zip(data, result["labels"], w)):
        f = [num(dd), num(dip),
             names[lb] if lb >= 0 else ("atipico" if lb == -1 else "excluido"),
             num(wt, 2)]
        if metas is not None:
            m = metas[j]
            d = _num_or_none(m["isrm"].get("d"))
            f += [m["estacion"], m["tipo"], m["fecha"], m["comentario"],
                  "" if d is None else num(d, 2)]
            for k, _, _ in ISRM_FIELDS:
                v = m["isrm"].get(k, "")
                f.append(ISRM_LABELS[k][1].get(v, (v, ""))[0] if v else "")
        filas.append(f)
    return filas



# ----------------------------------------------------------------------------
# Fichas de consulta de la plantilla ISRM
# ----------------------------------------------------------------------------
REFERENCIAS = {
    "isrm": ("ISRM (1978). Suggested methods for the quantitative description of "
             "discontinuities in rock masses. Int. J. Rock Mech. Min. Sci. & Geomech. "
             "Abstr. 15(6), 319–368.", "https://doi.org/10.1016/0148-9062(78)91472-9"),
    "barton": ("Barton, N. y Choubey, V. (1977). The shear strength of rock joints in "
               "theory and practice. Rock Mechanics 10(1–2), 1–54 (figura de los diez "
               "perfiles tipo de JRC).", "https://doi.org/10.1007/BF01261801"),
    "tse": ("Tse, R. y Cruden, D. M. (1979). Estimating joint roughness coefficients. "
            "Int. J. Rock Mech. Min. Sci. & Geomech. Abstr. 16(5), 303–307.",
            "https://doi.org/10.1016/0148-9062(79)90241-9"),
}

ISRM_INFO = {
    "d": ("Distancia en la línea de detalle",
          ["Distancia (m) desde el origen de la cinta hasta el punto en que la "
           "discontinuidad corta la línea de detalle (scanline).",
           "Con ella se calcula el espaciado de cada familia: espaciado aparente entre "
           "medidas consecutivas de la familia × |cos δ|, con δ el ángulo entre la línea "
           "y la normal de la familia. Requiere indicar en la estación el método «línea "
           "de detalle», su orientación y su longitud.",
           "Se muestra sola cuando la estación elegida usa línea de detalle; en «Campos "
           "visibles» puede fijarse en «siempre» o «nunca»."], [], ["isrm"]),
    "p": ("Persistencia",
          ["Longitud de la traza de la discontinuidad en el afloramiento. Si algún "
           "extremo queda oculto, la persistencia real puede ser mayor (véanse las "
           "terminaciones)."],
          [("< 1 m", "Muy baja"), ("1–3 m", "Baja"), ("3–10 m", "Media"),
           ("10–20 m", "Alta"), ("> 20 m", "Muy alta")], ["isrm"]),
    "t": ("Terminaciones",
          ["Cómo acaba cada uno de los dos extremos de la traza: x, en roca intacta; "
           "d, contra otra discontinuidad; o, oculto (fuera del afloramiento o "
           "cubierto).",
           "Índice de terminación Tr = 100 · Σx / (Σx + Σd + Σo): porcentaje de "
           "extremos que terminan en roca. Un Tr alto indica más puentes de roca intacta "
           "entre discontinuidades."],
          [("xx", "Los dos extremos en roca"), ("xd", "Uno en roca y otro contra una "
                                                     "discontinuidad"),
           ("xo", "Uno en roca y otro oculto"), ("dd", "Los dos contra discontinuidades"),
           ("do", "Uno contra una discontinuidad y otro oculto"),
           ("oo", "Los dos ocultos")], ["isrm"]),
    "ap": ("Apertura",
           ["Distancia perpendicular entre las paredes de una discontinuidad abierta, "
            "con aire o agua entre ellas. Si hay relleno, su grosor se anota en "
            "«Espesor del relleno»."],
           [("< 0,1 mm", "Muy cerrada"), ("0,1–0,25 mm", "Cerrada"),
            ("0,25–0,5 mm", "Parcialmente abierta (las tres primeras: «cerradas»)"),
            ("0,5–2,5 mm", "Abierta"),
            ("2,5–10 mm", "Moderadamente ancha (estas dos: «con hueco»)"),
            ("> 10 mm", "Ancha; ISRM distingue además muy ancha (10–100 mm), "
                        "extremadamente ancha (100–1000 mm) y cavernosa (> 1 m)")],
           ["isrm"]),
    "rug": ("Rugosidad (clase ISRM)",
            ["Se describe a dos escalas: la intermedia (decímetros a metros), que da el "
             "perfil escalonado, ondulado o plano, y la pequeña (milímetros a "
             "centímetros), que da la superficie rugosa, lisa o pulida (con estrías de "
             "deslizamiento). Las nueve clases van de mayor (I) a menor (IX) rugosidad.",
             "«Pulida» solo si hay pruebas de deslizamiento previo (estrías, espejo de "
             "falla)."],
            [(c, d) for c, _, d in _RUG], ["isrm"]),
    "jrc": ("JRC (coeficiente de rugosidad de la junta)",
            ["Se estima comparando un perfil de unos 10 cm de la superficie con los "
             "perfiles tipo de Barton y Choubey (1977), también reproducidos en ISRM "
             "(1978).",
             "Los perfiles de esta ficha son ilustrativos y los genera el programa: perfil "
             "aleatorio autoafín de 100 mm cuya Z2 (raíz media cuadrática de la "
             "pendiente, con Δx = 0,5 mm) corresponde al JRC según Tse y Cruden (1979): "
             "JRC = 32,2 + 32,47 · log10 Z2. No son los perfiles de Barton y Choubey; "
             "para comparar con la referencia, consúltese su figura original.",
             "El JRC disminuye al aumentar la longitud considerada (efecto de escala)."],
            [], ["barton", "tse", "isrm"]),
    "rel": ("Relleno",
            ["Material entre las paredes. ISRM recomienda describir su mineralogía, "
             "granulometría, humedad y, si es arcilloso, su consistencia."],
            [("Limpia", "Sin relleno"),
             ("Duro", "No reblandecible: calcita, cuarzo, epidota, óxidos de hierro"),
             ("Reblandec.", "Duro reblandecible: yeso, anhidrita, roca alterada"),
             ("Blando", "Arcilla, limo, panizo de falla (gouge)")], ["isrm"]),
    "er": ("Espesor del relleno",
           ["Distancia perpendicular entre las paredes de una discontinuidad rellena. "
            "Junto con el tipo de relleno condiciona la resistencia al corte: con "
            "espesores grandes controla el relleno, no las paredes."],
           [("< 1 mm", ""), ("1–5 mm", ""), ("5–20 mm", ""), ("> 20 mm", "")], ["isrm"]),
    "alt": ("Meteorización de las paredes",
            ["Grados ISRM (1978) aplicados a la roca de las paredes de la "
             "discontinuidad."],
            [("I – Sana", "Sin signos visibles de meteorización; como mucho, ligera "
                          "decoloración en las superficies de discontinuidad mayores"),
             ("II – Ligeramente", "La decoloración indica meteorización de la roca y de "
                                  "las superficies; puede estar algo más débil que sana"),
             ("III – Moderadamente", "Menos de la mitad descompuesta o desintegrada a "
                                     "suelo; la roca sana o decolorada forma un esqueleto "
                                     "continuo o núcleos"),
             ("IV – Muy", "Más de la mitad descompuesta o desintegrada a suelo; la roca "
                          "sana o decolorada queda como esqueleto discontinuo o núcleos"),
             ("V – Completamente", "Toda descompuesta o desintegrada a suelo; se "
                                   "conserva la estructura original"),
             ("VI – Suelo residual", "Toda convertida en suelo; destruidas la estructura "
                                     "y la fábrica, sin transporte significativo")],
            ["isrm"]),
    "res": ("Resistencia de las paredes",
            ["Estimación de campo de la resistencia a compresión simple de la roca de "
             "las paredes (ISRM). El martillo Schmidt sobre la pared permite estimar "
             "JCS."],
            [("R0 (0,25–1 MPa)", "Se marca con la uña"),
             ("R1 (1–5 MPa)", "Se desmorona con golpes firmes de la punta del martillo; "
                              "se raspa con navaja"),
             ("R2 (5–25 MPa)", "Se raspa con navaja con dificultad; un golpe firme con "
                               "la punta del martillo deja marcas poco profundas"),
             ("R3 (25–50 MPa)", "No se raspa con navaja; un golpe firme del martillo la "
                                "rompe"),
             ("R4 (50–100 MPa)", "Hace falta más de un golpe de martillo para romperla"),
             ("R5 (100–250 MPa)", "Hacen falta muchos golpes de martillo"),
             ("R6 (> 250 MPa)", "El martillo solo arranca esquirlas")], ["isrm"]),
    "agua": ("Agua",
             ["Estado de la discontinuidad en el momento de la observación. Son los "
              "cuatro estados habituales en las clasificaciones; ISRM (1978) propone "
              "además seis clases para discontinuidades con y sin relleno."],
             [("Seca", "Paredes secas, sin indicios de flujo"),
              ("Húmeda", "Humedad o manchas, sin agua libre"),
              ("Goteo", "Gotas ocasionales o continuas"),
              ("Flujo", "Flujo continuo (estimar caudal en L/min y, si procede, "
                        "presión)")], ["isrm"]),
}

JRC_DX = 0.5            # mm: intervalo de muestreo de la correlación de Tse y Cruden


def z2_perfil(y, dx=JRC_DX):
    """Z2: raíz media cuadrática de la pendiente de un perfil muestreado cada dx."""
    return float(np.sqrt(np.mean((np.diff(y) / dx) ** 2)))


def jrc_de_z2(z2):
    """JRC = 32,2 + 32,47 log10 Z2 (Tse y Cruden, 1979)."""
    return 32.2 + 32.47 * np.log10(z2)


def z2_de_jrc(jrc):
    return 10.0 ** ((jrc - 32.2) / 32.47)


def perfil_jrc(jrc, rng=None, longitud=100.0, dx=JRC_DX, hurst=0.7):
    """Perfil ilustrativo (x, y en mm) con el JRC pedido: ruido autoafín (síntesis
    espectral, exponente de Hurst «hurst»), sin tendencia, escalado para que su Z2
    corresponda al JRC según Tse y Cruden (1979). No reproduce ningún perfil tipo."""
    rng = np.random.default_rng() if rng is None else rng
    n = int(round(longitud / dx)) + 1
    m = 2 * n
    f = np.fft.rfftfreq(m, d=dx)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-(hurst + 0.5))
    fase = rng.uniform(0, 2 * np.pi, len(f))
    y = np.fft.irfft(amp * np.exp(1j * fase), n=m)[:n]
    x = np.arange(n) * dx
    y = y - np.polyval(np.polyfit(x, y, 1), x)
    y *= z2_de_jrc(max(jrc, 0.0)) / z2_perfil(y, dx)
    return x, y - y.mean()


def esquemas_rugosidad(n=161):
    """Perfiles esquemáticos de las nueve clases ISRM (x de 0 a 1, y relativa):
    {clase: (x, y, pulida)}."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, n)
    escalon = 0.16 * (np.clip((x * 3) % 1 * 6 - 4.5, 0, 1) + np.floor(x * 3)) - 0.24
    formas = {"E": escalon, "O": 0.10 * np.sin(2 * np.pi * 1.5 * x), "P": 0.0 * x}
    ruido = np.convolve(rng.normal(0, 1, n + 4), np.ones(5) / 5, "valid")[:n]
    sup = {"R": 0.035, "L": 0.008, "P": 0.0}
    out = {}
    for c, _, _ in _RUG:
        p, q = rugosidad_partes(c)
        out[c] = (x, formas[p] + sup[q] * ruido / np.std(ruido), q == "P")
    return out

__all__ = [n for n in list(globals())
           if not n.startswith("__") and n not in ("datetime", "os", "np",
                                                   )]
