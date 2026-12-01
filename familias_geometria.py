"""
Familias de discontinuidades – geometría de la proyección estereográfica
========================================================================
Cálculo, solo con numpy, de todo lo que se dibuja en el estereograma, como
coordenadas (x, y) en el plano de proyección: círculo primitivo de radio 1, norte
arriba (+y) y este a la derecha (+x), hemisferio inferior.

No depende de ninguna librería gráfica: un adaptador (matplotlib en el escritorio,
el lienzo nativo en Android) solo tiene que dibujar las líneas y puntos devueltos.

Contenido:
  - proyección de igual área (Schmidt) e igual ángulo (Wulff) y su inversa;
  - polos, planos (círculos máximos), conos (círculos menores) y falsilla;
  - densidad de polos por el método de Kamb exponencial (Vollmer, 1995), en
    desviaciones típicas, y curvas de nivel por «marching squares».

Convenios de los vectores: x = este, y = norte, z = arriba; los ejes son axiales
(v y -v representan la misma orientación) y se llevan al hemisferio inferior.

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import numpy as np

EQUAL_AREA, EQUAL_ANGLE = "equal_area", "equal_angle"
# identificadores de proyección usados por el programa -> tipo de proyección
PROJ_KIND = {"stereonet": EQUAL_AREA, "equal_angle_stereonet": EQUAL_ANGLE,
             EQUAL_AREA: EQUAL_AREA, EQUAL_ANGLE: EQUAL_ANGLE}


def kind_of(proj):
    """Tipo de proyección (EQUAL_AREA / EQUAL_ANGLE) a partir de su identificador."""
    return PROJ_KIND[proj]


# ----------------------------------------------------------------------------
# Vectores y proyección
# ----------------------------------------------------------------------------
def line_vector(trend, plunge):
    """Vector(es) unitario(s) de una línea dada por dirección e inmersión (°)."""
    t, p = np.radians(np.atleast_1d(trend)), np.radians(np.atleast_1d(plunge))
    return np.column_stack([np.cos(p) * np.sin(t), np.cos(p) * np.cos(t), -np.sin(p)])


def pole_vector(dd, dip):
    """Vector(es) del polo de planos dados por dirección de buzamiento y buzamiento."""
    return line_vector(np.atleast_1d(dd) + 180.0, 90.0 - np.atleast_1d(dip))


def lower(v):
    """Lleva los vectores al hemisferio inferior (z <= 0)."""
    v = np.atleast_2d(np.asarray(v, float))
    return np.where(v[:, 2:3] > 0, -v, v)


def project(v, kind=EQUAL_AREA):
    """Vectores (n, 3) -> coordenadas (x, y) en el círculo unidad.
    Igual área: r = √2·sen(θ/2); igual ángulo: r = tan(θ/2); θ = ángulo con la
    vertical descendente."""
    v = lower(v)
    x, y, z = v.T
    d = np.sqrt(1.0 - z) if kind == EQUAL_AREA else (1.0 - z)
    return x / d, y / d


def unproject(x, y, kind=EQUAL_AREA):
    """Coordenadas (x, y) -> vectores (n, 3) del hemisferio inferior. Los puntos
    fuera del círculo primitivo se llevan al borde."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    r = np.hypot(x, y)
    s = np.where(r > 1.0, 1.0 / np.maximum(r, 1e-300), 1.0)
    x, y, r = x * s, y * s, np.minimum(r, 1.0)
    if kind == EQUAL_AREA:
        z = r * r - 1.0
    else:
        z = -np.cos(2.0 * np.arctan(r))
    h = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(r > 1e-12, h / np.where(r > 1e-12, r, 1.0), 0.0)
    return np.column_stack([x * f, y * f, z])


def vector_to_line(v):
    """Vector(es) -> (dirección, inmersión) en grados, hemisferio inferior."""
    v = lower(v)
    trend = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360.0
    plunge = np.degrees(np.arcsin(np.clip(-v[:, 2], -1, 1)))
    return trend, plunge


def vector_to_plane(v):
    """Vector(es) polo -> (dirección de buzamiento, buzamiento) del plano."""
    trend, plunge = vector_to_line(v)
    return (trend + 180.0) % 360.0, 90.0 - plunge


# ----------------------------------------------------------------------------
# Elementos del estereograma
# ----------------------------------------------------------------------------
def poles_xy(dd, dip, kind=EQUAL_AREA):
    """Polos de planos (dirección de buzamiento, buzamiento) -> (x, y)."""
    return project(pole_vector(dd, dip), kind)


def plane_xy(dd, dip, kind=EQUAL_AREA, n=181):
    """Círculo máximo de un plano: arco de borde a borde del primitivo (x, y)."""
    if dip < 1e-9:  # plano horizontal: el propio primitivo
        a = np.linspace(0, 2 * np.pi, n)
        return np.sin(a), np.cos(a)
    s, d, b = np.radians(dd - 90.0), np.radians(dip), np.radians(dd)
    va = np.array([np.sin(s), np.cos(s), 0.0])                       # rumbo
    vb = np.array([np.cos(d) * np.sin(b), np.cos(d) * np.cos(b), -np.sin(d)])  # buz.
    phi = np.linspace(0.0, np.pi, n)[:, None]
    return project(np.cos(phi) * va + np.sin(phi) * vb, kind)


def small_circle_xy(axis, half_angle, kind=EQUAL_AREA, n=181):
    """Círculo menor de semiángulo half_angle (°) alrededor del eje axis (vector).
    Es axial: la parte que cae en el hemisferio superior se dibuja en su
    antípoda. Devuelve una lista de tramos (x, y)."""
    c = np.asarray(axis, float).ravel()
    c = c / np.linalg.norm(c)
    ref = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(c, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    a = np.radians(half_angle)
    psi = np.linspace(0.0, 2 * np.pi, n)[:, None]
    v = np.cos(a) * c + np.sin(a) * (np.cos(psi) * e1 + np.sin(psi) * e2)
    up = v[:, 2] > 0
    v = np.where(up[:, None], -v, v)
    x, y = project(v, kind)
    cortes = np.where(up[1:] != up[:-1])[0] + 1
    return [(x[i:j], y[i:j]) for i, j in zip(np.r_[0, cortes], np.r_[cortes, len(x)])
            if j - i > 1]


def cone_xy(dd_axis, plunge_axis, half_angle, kind=EQUAL_AREA, n=181):
    """Cono (círculo menor) alrededor de una línea dada por dirección e inmersión."""
    return small_circle_xy(line_vector(dd_axis, plunge_axis)[0], half_angle, kind, n)


def primitive_xy(n=361):
    a = np.linspace(0.0, 2 * np.pi, n)
    return np.sin(a), np.cos(a)


def net_lines(kind=EQUAL_AREA, step=10, n=181):
    """Falsilla: círculos máximos de rumbo N-S (meridianos) y círculos menores
    alrededor del eje N-S (paralelos), cada «step» grados. Lista de (x, y)."""
    lineas = []
    for dip in np.arange(step, 90, step):
        lineas.append(plane_xy(90.0, dip, kind, n))
        lineas.append(plane_xy(270.0, dip, kind, n))
    lineas.append((np.array([0.0, 0.0]), np.array([-1.0, 1.0])))   # diámetro N-S
    lineas.append((np.array([-1.0, 1.0]), np.array([0.0, 0.0])))   # diámetro E-O
    for a in np.arange(step, 90, step):
        lineas.extend(small_circle_xy([0.0, 1.0, 0.0], a, kind, n))
    return lineas


def azimuth_labels(step=45, radius=1.1):
    """Etiquetas de acimut alrededor del primitivo: lista de (x, y, texto)."""
    return [(radius * np.sin(np.radians(a)), radius * np.cos(np.radians(a)), f"{a:.0f}°")
            for a in np.arange(0, 360, step)]


# ----------------------------------------------------------------------------
# Densidad y curvas de nivel
# ----------------------------------------------------------------------------
def density_grid(v, weights=None, kind=EQUAL_AREA, sigma=3.0, n=101, chunk=2000):
    """Densidad de polos por Kamb exponencial (Vollmer, 1995) en desviaciones
    típicas, sobre una rejilla regular n × n del plano de proyección. Los valores
    negativos se anulan y los nodos fuera del primitivo valen NaN (como
    mplstereonet: núcleo exp(f(|cos d| - 1)), f = 2(1 + N/σ²))."""
    v = lower(v)
    N = float(len(v))
    w = np.ones(len(v)) if weights is None else np.asarray(weights, float)
    w = w / w.mean()
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    Z = np.full(X.shape, np.nan)
    dentro = np.hypot(X, Y) <= 1.0
    G = unproject(X[dentro], Y[dentro], kind)
    f = 2.0 * (1.0 + N / sigma ** 2)
    unidades = np.sqrt(N * (f / 2.0 - 1.0) / f ** 2)
    tot = np.empty(len(G))
    for i in range(0, len(G), chunk):
        cosd = np.abs(G[i:i + chunk] @ v.T)
        tot[i:i + chunk] = ((np.exp(f * (cosd - 1.0)) * w).sum(axis=1) - 0.5) / unidades
    Z[dentro] = np.maximum(tot, 0.0)
    return X, Y, Z


def nice_levels(zmax, n=6):
    """Niveles «redondos» (1, 2, 2.5, 5 × 10^k) entre 0 y zmax, sin incluir 0."""
    if not np.isfinite(zmax) or zmax <= 0:
        return np.array([])
    bruto = zmax / n
    mag = 10.0 ** np.floor(np.log10(bruto))
    paso = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= bruto)
    return np.arange(paso, zmax, paso)


# tabla de «marching squares»: esquinas a(i,j) b(i,j+1) c(i+1,j+1) d(i+1,j);
# aristas 0:a-b 1:b-c 2:c-d 3:d-a. Casos ambiguos (5, 10) por el valor central.
_CASOS = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 6: [(0, 2)], 7: [(3, 2)],
          8: [(2, 3)], 9: [(0, 2)], 11: [(1, 2)], 12: [(1, 3)], 13: [(0, 1)],
          14: [(3, 0)]}


def contour_segments(X, Y, Z, level):
    """Curvas de nivel de Z = level como segmentos: array (m, 2, 2) con
    [[x0, y0], [x1, y1]]. Las celdas con algún NaN se ignoran."""
    a, b, c, d = Z[:-1, :-1], Z[:-1, 1:], Z[1:, 1:], Z[1:, :-1]
    xa, xb, xc, xd = X[:-1, :-1], X[:-1, 1:], X[1:, 1:], X[1:, :-1]
    ya, yb, yc, yd = Y[:-1, :-1], Y[:-1, 1:], Y[1:, 1:], Y[1:, :-1]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    idx = ((a > level) * 1 + (b > level) * 2 + (c > level) * 4 + (d > level) * 8)
    idx = np.where(ok, idx, 0)
    centro = (a + b + c + d) / 4.0

    def punto(zp, zq, xp, xq, yp, yq):
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.clip((level - zp) / (zq - zp), 0.0, 1.0)
        return xp + t * (xq - xp), yp + t * (yq - yp)

    aristas = [punto(a, b, xa, xb, ya, yb), punto(b, c, xb, xc, yb, yc),
               punto(c, d, xc, xd, yc, yd), punto(d, a, xd, xa, yd, ya)]
    segs = []

    def anadir(mask, e1, e2):
        if np.any(mask):
            p1 = np.column_stack([aristas[e1][0][mask], aristas[e1][1][mask]])
            p2 = np.column_stack([aristas[e2][0][mask], aristas[e2][1][mask]])
            segs.append(np.stack([p1, p2], axis=1))

    for caso, pares in _CASOS.items():
        m = idx == caso
        for e1, e2 in pares:
            anadir(m, e1, e2)
    alto = centro > level
    for caso, si_alto, si_bajo in [(5, [(0, 1), (2, 3)], [(3, 0), (1, 2)]),
                                   (10, [(3, 0), (1, 2)], [(0, 1), (2, 3)])]:
        for cond, pares in [(alto, si_alto), (~alto, si_bajo)]:
            m = (idx == caso) & cond
            for e1, e2 in pares:
                anadir(m, e1, e2)
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def density_contours(v, weights=None, kind=EQUAL_AREA, sigma=3.0, n=101, levels=None):
    """Curvas de densidad: lista de (nivel, segmentos (m, 2, 2))."""
    X, Y, Z = density_grid(v, weights, kind, sigma, n)
    if levels is None:
        levels = nice_levels(np.nanmax(Z))
    return [(lv, contour_segments(X, Y, Z, lv)) for lv in levels]


# ----------------------------------------------------------------------------
# Lectura del cursor
# ----------------------------------------------------------------------------
def cursor_text(x, y, kind=EQUAL_AREA, style="dd"):
    """Texto de la posición (x, y): style 'dd' = polo e inmersión y plano en
    dirección de buzamiento/buzamiento; 'pbsd' = formato P/B y S/D (rumbo con la
    regla de la mano derecha)."""
    if x is None or y is None or np.hypot(x, y) > 1.0 + 1e-9:
        return ""
    v = unproject(x, y, kind)
    tr, pl = vector_to_line(v)
    dd, dip = vector_to_plane(v)
    tr, pl, dd, dip = float(tr[0]), float(pl[0]), float(dd[0]), float(dip[0])
    if style == "pbsd":
        return f"P/B={pl:.0f}°/{tr:03.0f}°, S/D={(dd - 90) % 360:03.0f}°/{dip:.0f}°"
    return (f"Polo: inmersión {pl:.0f}° hacia {tr:03.0f}° | "
            f"Plano: {dd:03.0f}/{dip:02.0f} (dir. buz./buz.)")
