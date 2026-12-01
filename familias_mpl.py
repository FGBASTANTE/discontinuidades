"""
Familias de discontinuidades – dibujo del estereograma con matplotlib
=====================================================================
Adaptador fino entre la geometría (familias_geometria.py, solo numpy) y
matplotlib: crea unos ejes normales de matplotlib con la falsilla y dibuja polos,
planos, conos y contornos de densidad a partir de las coordenadas (x, y) que
calcula la geometría. No usa mplstereonet.

Lo usa el programa de escritorio. Una app Android puede usar este módulo (si
incluye matplotlib) o un adaptador propio para su lienzo nativo con las mismas
funciones de familias_geometria.py.

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import numpy as np
import matplotlib
from matplotlib.collections import LineCollection

import familias_geometria as geo
from familias_core import DEFAULT_SIZES, PALETTE

NET_COLOR, NET_WIDTH = "0.78", 0.6


def stereonet_axes(fig, proj, title="", right=0.74):
    """Borra la figura y crea unos ejes con la falsilla (meridianos y paralelos
    cada 10°), el círculo primitivo y las etiquetas de acimut. proj: "stereonet"
    (Schmidt, igual área) o "equal_angle_stereonet" (Wulff, igual ángulo).
    El eje guarda ax.proj_kind y ax.fam_artists."""
    fig.clear()
    fig.subplots_adjust(left=0.05, right=right, top=0.9, bottom=0.04)
    ax = fig.add_subplot(111)
    kind = geo.kind_of(proj)
    ax.proj_kind, ax.fam_artists = kind, {}
    ax.set_aspect("equal")
    ax.set_xlim(-1.17, 1.17)
    ax.set_ylim(-1.17, 1.17)
    ax.axis("off")
    ax.add_collection(LineCollection([np.column_stack(l) for l in geo.net_lines(kind)],
                                     colors=NET_COLOR, linewidths=NET_WIDTH, zorder=0))
    ax.plot(*geo.primitive_xy(), color="k", linewidth=1.0, zorder=1)
    for x, y, t in geo.azimuth_labels(45, 1.1):
        ax.text(x, y, t, ha="center", va="center", fontsize=9)
    ax.set_title(title, pad=4)
    ax.format_coord = lambda x, y: geo.cursor_text(x, y, kind, "dd")
    return ax


def plot_poles(ax, dd, dip, marker="o", **kw):
    """Polos de planos (dirección de buzamiento, buzamiento)."""
    x, y = geo.poles_xy(np.atleast_1d(dd), np.atleast_1d(dip), ax.proj_kind)
    return ax.plot(x, y, linestyle="none", marker=marker, **kw)[0]


def plot_plane(ax, dd, dip, **kw):
    """Círculo máximo del plano."""
    return ax.plot(*geo.plane_xy(dd, dip, ax.proj_kind), **kw)[0]


def plot_cone(ax, dd_axis, plunge_axis, half_angle, **kw):
    """Cono (solo contorno) alrededor de una línea (dirección, inmersión)."""
    segs = [np.column_stack(s) for s in geo.cone_xy(dd_axis, plunge_axis, half_angle,
                                                    ax.proj_kind)]
    return ax.add_collection(LineCollection(segs, **kw))


def plot_density(ax, dd, dip, w=None, cmap="Greys", linewidth=0.8):
    """Contornos de densidad de polos (Kamb exponencial, σ = 3), ponderados si se
    dan pesos (Terzaghi). Colores de la escala cmap según el nivel."""
    v = geo.pole_vector(dd, dip)
    curvas = [(lv, sg) for lv, sg in geo.density_contours(v, w, ax.proj_kind) if len(sg)]
    if not curvas:
        return
    niveles = np.array([lv for lv, _ in curvas])
    rango = np.ptp(niveles) or 1.0
    cm = matplotlib.colormaps[cmap]
    for lv, sg in curvas:
        col = cm(0.35 + 0.65 * (lv - niveles.min()) / rango)
        ax.add_collection(LineCollection(sg, colors=[col], linewidths=linewidth,
                                         zorder=1.5))


def draw_stereonet(fig, proj, data, result, opts, title, w=None, vis=None,
                   centers=None, sizes=None):
    """Dibuja el estereograma completo.
    vis: lista (una por familia) de dicts {'pts', 'pole', 'plane'} con la
    visibilidad de sus datos, su polo medio (con cono y etiqueta) y su plano.
    Se combina con las opciones generales de opts.
    centers: lista de (dip_dir, dip) donde dibujar los polos medios y planos
    (p. ej. posiciones editadas por el usuario); por defecto, las del resultado.
    sizes: tamaños de marcadores, líneas y etiquetas (ver SIZES).
    Devuelve el eje; ax.fam_artists[i] guarda {'pole', 'plane', 'label'} de cada
    familia para poder moverlos al arrastrar."""
    ax = stereonet_axes(fig, proj, title)
    sz = dict(DEFAULT_SIZES, **(sizes or {}))
    if data is None:
        return ax
    dd, dip = data[:, 0], data[:, 1]
    if w is None:
        w = np.ones(len(dd))

    if result is None:
        if opts["poles"]:
            plot_poles(ax, dd, dip, color="k", markersize=sz["data"],
                       label=f"Polos (n={len(dd)})")
        if opts["density"]:
            plot_density(ax, dd, dip, w)
    else:
        labels = result["labels"]
        inl = labels >= 0
        k = len(result["stats"])
        if centers is None:
            centers = [(r["dd"], r["dip"]) for r in result["stats"]]
        if vis is None:
            vis = [{"pts": True, "pole": True, "plane": True}] * k
        if opts["density"]:  # densidad de las familias con datos visibles
            dm = inl & np.isin(labels, [i for i in range(k) if vis[i]["pts"]])
            if np.any(dm):
                plot_density(ax, dd[dm], dip[dm], w[dm])
        for i, r in enumerate(result["stats"]):
            col = PALETTE[i % len(PALETTE)]
            m = labels == i
            cdd, cdip = centers[i]
            lab = f"{r['id']}: {cdd:.0f}/{cdip:.0f} (n={r['n']})"
            v = vis[i]
            art = ax.fam_artists[i] = {"pole": None, "plane": None, "label": None}
            show_pts = opts["poles"] and v["pts"]
            show_pl = opts["planes"] and v["plane"]
            if show_pts:  # la leyenda va en el primer elemento visible
                plot_poles(ax, dd[m], dip[m], color=col, markersize=sz["data"],
                           label=None if v["pole"] else lab, zorder=2)
            if show_pl:
                art["plane"] = plot_plane(ax, cdd, cdip, color=col,
                                          linewidth=sz["plane"], zorder=3,
                                          label=None if (v["pole"] or show_pts) else lab)
            if not v["pole"]:
                continue
            art["pole"] = plot_poles(ax, cdd, cdip, markersize=sz["pole"],
                                     markerfacecolor=col, markeredgecolor="k",
                                     color=col, label=lab, zorder=5)
            if opts["cones"] and np.isfinite(r["cone"]):
                # cono de confianza 95 % alrededor de la media real de los datos
                mdd, mdip = ((r["dd_mean"], r["dip_mean"]) if "dd_mean" in r
                             else (r["dd"], r["dip"]))
                plot_cone(ax, (mdd + 180.0) % 360.0, 90.0 - mdip, r["cone"],
                          colors=[col], linestyles="--", linewidths=sz["cone"],
                          zorder=4)
            if opts["labels"]:
                x, y = geo.poles_xy(cdd, cdip, ax.proj_kind)
                art["label"] = ax.annotate(
                    r["id"], (float(x[0]), float(y[0])), xytext=(8, 8),
                    textcoords="offset points", fontsize=sz["label"],
                    fontweight="bold", zorder=6)
        out = labels == -1
        if opts["outliers"] and np.any(out):
            plot_poles(ax, dd[out], dip[out], marker="x", color="0.45",
                       markersize=sz["out"], label=f"Atípicos (n={int(np.sum(out))})")
        exc = labels == -2
        if np.any(exc):
            plot_poles(ax, dd[exc], dip[exc], marker=".", color="0.8",
                       markersize=sz["out"] * 0.8,
                       label=f"Excluidos del cálculo (n={int(np.sum(exc))})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=8,
                  frameon=False)
    return ax
