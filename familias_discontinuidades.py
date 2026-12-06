"""
Familias de discontinuidades - Análisis estereográfico
======================================================
Interfaz gráfica (Tkinter + Matplotlib) para:
  - Cargar datos (dirección de buzamiento / buzamiento, en grados)
  - Agrupar en familias con k-means esférico axial (inicialización k-means++,
    semilla opcional), k-medoids ponderado (implementación propia) o mezcla de distribuciones de Fisher axiales con
    componente uniforme de ruido (algoritmo EM)
  - Ayuda para elegir el nº de familias (distancia media + índice de silueta; BIC
    con la mezcla de Fisher)
  - Corrección de Terzaghi OPCIONAL por sesgo de muestreo (scanline / sondeo)
  - Filtrado iterativo de atípicos con reasignación. Criterios: probabilidad de
    Fisher (α), media + k·sigma o ángulo máximo
  - Estadísticas por familia: centroide, dispersión angular según buzamiento y
    según rumbo, nº efectivo, K de Fisher, apertura y cono de confianza del 95 %
  - Estabilidad de la solución (nº de ejecuciones que convergen a ella)
  - Nombres de familia elegidos por el usuario y visibilidad por familia de sus
    puntos, polo medio y plano (arco)
  - Consulta de los comentarios (#) del fichero de entrada
  - Libreta de campo a pantalla completa para tableta: entrada con ruedas por
    cifras, tipo de estructura, estaciones con coordenadas, guardado automático,
    edición de medidas y paso de la selección (estaciones, tipos) al análisis
  - Descripción geotécnica ISRM (1978) de cada discontinuidad (plantilla de un
    toque: persistencia, terminaciones, apertura, rugosidad, JRC, relleno,
    meteorización y resistencia de las paredes, agua; distancia en la línea de
    detalle) y de la estación; resumen por familia (espaciado real, valores más
    frecuentes) y cierre de estación (λ, RQD, Jn, Jv) en el informe y el CSV
  - Proyectos (JSON): guardan y restauran datos, opciones, soluciones, resultados,
    familias (nombres, visibilidad, edición de polos) y vista
  - Edición de los polos medios (arrastre en el gráfico o por teclado): estadísticas
    con los polos fijados (puntos reasignados al más cercano) o nuevo cálculo
    partiendo de ellos con los puntos visibles no filtrados (subconjunto fijo hasta
    restaurar la solución calculada)
  - Guardar gráfico (PNG/PDF/SVG/JPG), estadísticas y datos (CSV), informe (TXT)
    y orientaciones de las familias (TXT, listo para pegar en otros programas)

Notas:
  - Los cálculos son autocontenidos (no dependen de rock_joint_sets.py).
  - K-medoids: implementación propia, escrita a partir de la descripción
    publicada de PAM (Kaufman y Rousseeuw, 1990) y de la búsqueda de intercambios
    de FasterPAM (Schubert y Rousseeuw, 2021); no usa ni deriva del paquete
    kmedoids. Admite pesos (Terzaghi).
  - Con pesos de Terzaghi, K y el cono del 95 % se calculan con el tamaño de
    muestra efectivo n_ef = (Σw)² / Σw².
  - Mezcla de Fisher: cada polo se asigna a la componente más probable; si es la
    uniforme, se marca como atípico (sustituye al filtrado iterativo). Se inicia
    desde una solución de k-means en cada ejecución. Se ajusta sin ponderar; con
    Terzaghi, los pesos se aplican a los centros y estadísticas.

Dependencias: numpy, matplotlib

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import csv
import datetime
import json
import os
import platform
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tkinter.font as tkfont

import numpy as np
import matplotlib
import matplotlib.patches

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from familias_core import *  # noqa: F401,F403  (núcleo de cálculo)
import familias_core as core  # noqa: F401
import familias_geometria as geo
from familias_mpl import draw_stereonet, stereonet_axes, plot_poles

ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 75, 125, 5  # lupa de los paneles (%)
WINDOW_FRACTION = 0.94  # tamaño de la ventana restaurada respecto a la pantalla
LICENSE_FILE = "LICENSE.txt"
LICENSES_FILE = "LICENCIAS_TERCEROS.txt"


def _version(mod):
    """Versión de un módulo (también dentro del ejecutable compilado)."""
    try:
        import importlib.metadata as md
        return md.version(mod)
    except Exception:
        try:
            return str(__import__(mod).__version__)
        except Exception:
            return "?"


def about_text(tk_version="?"):
    """Texto de la pestaña «Acerca de»."""
    comps = [("Python", platform.python_version(), "PSF License"),
             ("Tcl/Tk", tk_version, "licencia Tcl/Tk (estilo BSD)"),
             ("numpy", _version("numpy"), "BSD-3-Clause"),
             ("matplotlib", _version("matplotlib"), "Matplotlib License (basada en la PSF)"),
             ]
    L = [f"{PROGRAM_NAME}  –  versión {VERSION}", "",
         "Estimación de familias de discontinuidades a partir de datos de campo "
         "(dirección de buzamiento / buzamiento) y análisis en proyección "
         "estereográfica.", "",
         COPYRIGHT, f"Licencia: {PROGRAM_LICENSE}",
         f"Texto completo en la pestaña «Licencia del programa» y en {LICENSE_FILE}.",
         "", "Los resultados deben ser revisados con criterio técnico por el usuario.",
         ""
         "Componentes de terceros principales:"]
    L += [f"  • {n} {v}: {lic}" for n, v, lic in comps]
    L += ["  • Otras dependencias incluidas (contourpy, cycler, fonttools, "
          "kiwisolver, packaging, Pillow, pyparsing, python-dateutil, six…) y "
          "componentes incluidos en matplotlib: licencias permisivas.",
          "  • Ejecutable compilado con Nuitka: su biblioteca de ejecución es "
          "AGPL-3.0 con la Nuitka Runtime Library Exception, que permite distribuir "
          "el ejecutable con cualquier licencia.", "",
          "Los textos completos de todas las licencias están en la pestaña "
          f"«Licencias de terceros» y en el fichero {LICENSES_FILE} que acompaña al "
          "programa.", "",
          "k-medoids: implementación propia a partir de la descripción publicada de "
          "PAM (Kaufman y Rousseeuw) y FasterPAM (Schubert y Rousseeuw, 2021)."]
    return "\n".join(L)


def program_dir():
    """Carpeta donde está el programa: la del ejecutable (Nuitka standalone u
    onefile, o PyInstaller) o la del script."""
    comp = globals().get("__compiled__")  # definido por Nuitka
    if comp is not None and getattr(comp, "containing_dir", None):
        return comp.containing_dir
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def find_licenses_file(name=LICENSES_FILE):
    """Ruta de un fichero de licencias (LICENCIAS_TERCEROS.txt o LICENSE.txt).
    Busca primero junto al ejecutable (en Linux, la versión completa con las
    bibliotecas del sistema) y después la copia incluida dentro del ejecutable
    compilado con Nuitka (standalone u onefile) o junto a este script.
    None si no está."""
    cands = []
    comp = globals().get("__compiled__")  # definido por Nuitka
    if comp is not None and getattr(comp, "containing_dir", None):
        cands.append(os.path.join(comp.containing_dir, name))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), name))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), name))
    if getattr(sys, "_MEIPASS", None):
        cands.append(os.path.join(sys._MEIPASS, name))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


class Wheel(tk.Canvas):
    """Rueda vertical táctil: muestra todos sus valores y se elige uno tocándolo.
    Los valores deshabilitados se ven en gris y no se pueden elegir."""

    def __init__(self, master, values, labels=None, width=70, cell=46, font_size=20,
                 command=None):
        super().__init__(master, width=width, height=cell * len(values),
                         highlightthickness=0, bg="#f2f2f2")
        self.values, self.cell, self.command = list(values), cell, command
        self.labels = labels or [str(v) for v in values]
        self.enabled = [True] * len(values)
        self.sel = 0
        self.font = tkfont.Font(size=font_size, weight="bold")
        self.bind("<Button-1>", self._tap)
        self._draw()

    def _draw(self):
        self.delete("all")
        w = int(self["width"])
        for i, lab in enumerate(self.labels):
            y0 = i * self.cell
            sel = i == self.sel
            fill = "#1f5fa8" if sel else ("#ffffff" if self.enabled[i] else "#e4e4e4")
            self.create_rectangle(3, y0 + 2, w - 3, y0 + self.cell - 2, fill=fill,
                                  outline="#b5b5b5")
            col = "white" if sel else ("#202020" if self.enabled[i] else "#b0b0b0")
            self.create_text(w / 2, y0 + self.cell / 2, text=lab, font=self.font,
                             fill=col)

    def _tap(self, ev):
        i = int(ev.y // self.cell)
        if 0 <= i < len(self.values) and self.enabled[i]:
            self.sel = i
            self._draw()
            if self.command:
                self.command()

    def get(self):
        return self.values[self.sel]

    def set(self, value):
        if value in self.values:
            self.sel = self.values.index(value)
            self._draw()

    def set_enabled(self, flags):
        self.enabled = list(flags)
        if not self.enabled[self.sel]:  # si el valor elegido queda prohibido, el máximo permitido
            self.sel = max(i for i, f in enumerate(self.enabled) if f)
        self._draw()


class ISRMPanel(ttk.Frame):
    """Plantilla ISRM de la libreta de campo: descripción geotécnica de la
    discontinuidad con un toque por campo (otro toque anula la opción); la
    distancia en la línea de detalle es numérica, con incrementos rápidos, y se
    muestra según el método de la estación (o siempre / nunca). Cada campo tiene
    una ficha de consulta (botón «?»)."""

    SEL_BG, SEL_FG = "#cfe0f5", "#1f5fa8"
    MODOS_DIST = [("auto", "Según la estación (solo con línea de detalle)"),
                  ("siempre", "Siempre"), ("nunca", "Nunca")]

    def __init__(self, master, font, small, on_change=None):
        super().__init__(master, padding=6)
        self.font, self.small, self.on_change = font, small, on_change
        self.valores, self.rug = {}, [None, None]
        self.v_dist = tk.StringVar(value="")
        self.v_mant = tk.BooleanVar(value=True)
        self.modo_dist, self.metodo, self.forzar_d = "auto", "", False
        self.visibles = [k for k, _, _ in ISRM_FIELDS]
        self.botones, self.filas = {}, {}
        cab = ttk.Frame(self)
        cab.pack(fill="x", pady=(0, 6))
        tk.Checkbutton(cab, text="Mantener valores", variable=self.v_mant,
                       font=font).pack(side="left")
        ttk.Button(cab, text="Limpiar", style="Mid.TButton",
                   command=self.limpiar).pack(side="left", padx=8)
        ttk.Button(cab, text="Campos…", style="Mid.TButton",
                   command=self.dialogo_campos).pack(side="left")
        fila = self._fila("d", "Distancia en la línea de detalle (m)")
        e = ttk.Entry(fila, textvariable=self.v_dist, font=font, width=8)
        e.pack(side="left")
        self.v_dist.trace_add("write", lambda *a: self._resumen())
        for t, v in (("+0,1", 0.1), ("+0,5", 0.5), ("+1", 1.0)):
            ttk.Button(fila, text=t, style="Mid.TButton", width=5,
                       command=lambda v=v: self._sumar(v)).pack(side="left", padx=2)
        for k, titulo, ops in ISRM_FIELDS:
            if k == "rug":
                fila = self._fila(k, titulo + " – perfil y superficie")
                for i, grupo in enumerate((RUG_PERFIL, RUG_SUPERFICIE)):
                    for c, t in grupo:
                        self._boton(fila, ("rug", i, c), t,
                                    lambda i=i, c=c: self._tocar_rug(i, c))
                    ttk.Label(fila, text="  ").pack(side="left")
                self.lbl_rug = tk.Label(fila, text="", font=font, fg=self.SEL_FG)
                self.lbl_rug.pack(side="left", padx=6)
                continue
            fila = self._fila(k, titulo + (" (x: en roca · d: contra discontinuidad · "
                                           "o: oculto)" if k == "t" else ""))
            for c, et, d in ops:
                self._boton(fila, (k, c), et, lambda k=k, c=c: self._tocar(k, c))
        self.lbl_res = ttk.Label(self, text="", foreground="#555", wraplength=640,
                                 font=small)
        self._colocar()
        self._pintar()

    def _fila(self, clave, titulo):
        caja = ttk.Frame(self)
        cab = ttk.Frame(caja)
        cab.pack(anchor="w", pady=(4, 0))
        ttk.Label(cab, text=titulo, font=self.small).pack(side="left")
        tk.Button(cab, text=" ? ", font=self.font, fg=self.SEL_FG, relief="groove",
                  bd=1, padx=6, pady=1, cursor="hand2",
                  command=lambda: FichaISRM(self, clave)).pack(side="left", padx=4)
        fila = ttk.Frame(caja)
        fila.pack(fill="x", anchor="w")
        self.filas[clave] = caja
        return fila

    def d_visible(self):
        return (self.forzar_d or self.modo_dist == "siempre" or
                (self.modo_dist == "auto" and self.metodo == "linea"))

    def _colocar(self):
        """Muestra los campos visibles en su orden (y el resumen al final)."""
        for caja in self.filas.values():
            caja.pack_forget()
        self.lbl_res.pack_forget()
        if self.d_visible():
            self.filas["d"].pack(fill="x", anchor="w")
        for k, _, _ in ISRM_FIELDS:
            if k in self.visibles:
                self.filas[k].pack(fill="x", anchor="w")
        self.lbl_res.pack(fill="x", pady=(6, 0))

    def set_metodo(self, metodo):
        antes = self.d_visible()
        self.metodo = metodo or ""
        if self.d_visible() != antes:
            if not self.d_visible():
                self.v_dist.set("")
            self._colocar()

    def dialogo_campos(self):
        win = tk.Toplevel(self)
        win.title("Campos de la plantilla")
        win.transient(self.winfo_toplevel())
        ttk.Label(win, text="Distancia en la línea de detalle:", font=self.font).pack(
            anchor="w", padx=10, pady=(10, 2))
        textos = [t for _, t in self.MODOS_DIST]
        v_modo = tk.StringVar(value=dict(self.MODOS_DIST)[self.modo_dist])
        ttk.Combobox(win, textvariable=v_modo, values=textos, state="readonly",
                     font=self.font, width=44).pack(anchor="w", padx=10)
        vs = {}
        for k, titulo, _ in ISRM_FIELDS:
            vs[k] = tk.BooleanVar(value=k in self.visibles)
            tk.Checkbutton(win, text=titulo, variable=vs[k], font=self.font).pack(
                anchor="w", padx=10)
        ttk.Label(win, text="Los campos ocultos no se borran de las medidas que ya los "
                            "tienen.", foreground="#555").pack(anchor="w", padx=10,
                                                               pady=4)

        def ok():
            self.modo_dist = {t: m for m, t in self.MODOS_DIST}[v_modo.get()]
            self.visibles = [k for k, _, _ in ISRM_FIELDS if vs[k].get()]
            if not self.d_visible():
                self.v_dist.set("")
            self._colocar()
            win.destroy()

        fr = ttk.Frame(win)
        fr.pack(pady=8)
        ttk.Button(fr, text="Aceptar", style="Mid.TButton", command=ok).pack(
            side="left", padx=4)
        ttk.Button(fr, text="Cancelar", style="Mid.TButton",
                   command=win.destroy).pack(side="left", padx=4)
        win.grab_set()

    def _boton(self, fila, clave, texto, cmd):
        # objetivo táctil amplio (tableta en campo)
        b = tk.Button(fila, text=texto, font=self.font, relief="groove", bd=1,
                      padx=10, pady=7, command=cmd)
        b.pack(side="left", padx=3, pady=2)
        self.botones[clave] = b

    def _pintar(self):
        for clave, b in self.botones.items():
            if clave[0] == "rug":
                sel = self.rug[clave[1]] == clave[2]
            else:
                sel = self.valores.get(clave[0]) == clave[1]
            b.config(bg=self.SEL_BG if sel else "#f4f4f4",
                     fg=self.SEL_FG if sel else "#202020",
                     relief="sunken" if sel else "groove")
        clase = self.valores.get("rug")
        self.lbl_rug.config(text=f"clase {clase}" if clase else "")
        self._resumen()

    def _tocar(self, k, c):
        self.valores[k] = None if self.valores.get(k) == c else c
        self._pintar()

    def _tocar_rug(self, i, c):
        self.rug[i] = None if self.rug[i] == c else c
        p, q = self.rug
        self.valores["rug"] = rugosidad(p, q) if p and q else None
        self._pintar()

    def _sumar(self, v):
        d = core._num_or_none(self.v_dist.get()) or 0.0
        self.v_dist.set(f"{d + v:.2f}".rstrip("0").rstrip(".").replace(".", ","))

    def _resumen(self):
        txt = isrm_text(self.obtener())
        self.lbl_res.config(text=("Se guardará con la medida: " + txt) if txt else
                            "Sin datos ISRM: la medida se guarda solo con su "
                            "orientación.")

    def obtener(self):
        out = {k: v for k, v in self.valores.items() if v}
        d = core._num_or_none(self.v_dist.get())
        if d is not None and d >= 0:
            out["d"] = f"{d:.2f}".rstrip("0").rstrip(".")
        return out

    def poner(self, isrm):
        isrm = isrm or {}
        self.valores = {k: v for k, v in isrm.items() if k != "d"}
        self.v_dist.set(isrm.get("d", "").replace(".", ","))
        self.forzar_d = bool(isrm.get("d"))
        rug = self.valores.get("rug")
        try:
            self.rug = list(rugosidad_partes(rug)) if rug else [None, None]
        except ValueError:
            self.rug = [None, None]
        self._colocar()
        self._pintar()

    def estado(self):
        return dict(self.valores), self.v_dist.get(), list(self.rug)

    def restaurar(self, est):
        self.valores, dist, self.rug = dict(est[0]), est[1], list(est[2])
        self.forzar_d = False
        self.v_dist.set(dist)
        self._colocar()
        self._pintar()

    def limpiar(self):
        self.valores, self.rug = {}, [None, None]
        self.v_dist.set("")
        self.forzar_d = False
        self._colocar()
        self._pintar()

    def tras_guardar(self):
        if not self.v_mant.get():
            self.limpiar()


class FichaISRM(tk.Toplevel):
    """Ficha de consulta de un campo ISRM: texto, clases, dibujos y referencias.
    Los perfiles de JRC son ilustrativos (familias_core.perfil_jrc, Z2 según Tse y
    Cruden, 1979), no los perfiles tipo de Barton y Choubey (1977)."""

    def __init__(self, master, clave):
        super().__init__(master)
        titulo, parrafos, tabla, refs = ISRM_INFO[clave]
        self.title(titulo)
        self.transient(master.winfo_toplevel())
        self.clave, self.serie, self.semilla = clave, 0, 1
        f = tkfont.Font(size=12)
        fb = tkfont.Font(size=12, weight="bold")
        caja = ttk.Frame(self, padding=10)
        caja.pack(fill="both", expand=True)
        izq = ttk.Frame(caja)
        izq.pack(side="left", fill="both", expand=True)
        txt = tk.Text(izq, wrap="word", font=f, width=58, height=24, relief="flat",
                      padx=6, pady=6)
        txt.pack(fill="both", expand=True)
        txt.tag_configure("b", font=fb)
        txt.tag_configure("t", font=tkfont.Font(size=15, weight="bold"))
        txt.tag_configure("enlace", foreground="#1f5fa8", underline=True)
        txt.insert("end", titulo + "\n\n", "t")
        for p in parrafos:
            txt.insert("end", p + "\n\n")
        for a, b in tabla:
            txt.insert("end", a, "b")
            txt.insert("end", (" – " + b if b else "") + "\n")
        if refs:
            txt.insert("end", "\nReferencias\n", "b")
            for r in refs:
                texto, url = REFERENCIAS[r]
                txt.insert("end", texto + " ")
                tag = f"url_{r}"
                txt.insert("end", url + "\n", ("enlace", tag))
                txt.tag_bind(tag, "<Button-1>",
                             lambda e, u=url: __import__("webbrowser").open(u))
                txt.tag_bind(tag, "<Enter>", lambda e: txt.config(cursor="hand2"))
                txt.tag_bind(tag, "<Leave>", lambda e: txt.config(cursor=""))
        txt.config(state="disabled")
        if clave in ("jrc", "rug", "t"):
            der = ttk.Frame(caja)
            der.pack(side="left", fill="both", padx=(10, 0))
            self.fig = Figure(figsize=(5.2, 6.4 if clave == "jrc" else 4.2), dpi=100)
            self.canvas = FigureCanvasTkAgg(self.fig, master=der)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            if clave == "jrc":
                ctl = ttk.Frame(der)
                ctl.pack(fill="x", pady=4)
                ttk.Button(ctl, text="Otros perfiles", style="Mid.TButton",
                           command=self._otros).pack(side="left")
                ttk.Label(ctl, text="   Generar con JRC:", font=f).pack(side="left")
                self.v_jrc = tk.IntVar(value=10)
                tk.Scale(ctl, from_=0, to=20, orient="horizontal", variable=self.v_jrc,
                         length=140, command=lambda v: self._generar()).pack(side="left")
                ttk.Button(ctl, text="Generar otro", style="Mid.TButton",
                           command=self._generar).pack(side="left", padx=4)
            self._dibujar()
        ttk.Button(self, text="Cerrar", style="Mid.TButton",
                   command=self.destroy).pack(pady=(0, 8))

    def _otros(self):
        self.serie += 1
        self._dibujar()

    def _generar(self):
        self.semilla += 1
        self._dibujar()

    def _dibujar(self):
        fig = self.fig
        fig.clear()
        if self.clave == "jrc":
            gs = fig.add_gridspec(2, 1, height_ratios=[4, 1.2], hspace=0.35)
            ax = fig.add_subplot(gs[0])
            rng = np.random.default_rng(self.serie)
            for i, a in enumerate(range(0, 20, 2)):
                x, y = perfil_jrc(a + 1, rng)
                ax.plot(x, y - 10 * i, color="k", lw=0.9)
                ax.text(-3, -10 * i, f"{a}–{a + 2}", ha="right", va="center", fontsize=9)
            ax.set_xlim(-22, 102)
            ax.set_aspect("equal")
            ax.set_yticks([])
            ax.set_xlabel("mm (escala real; perfiles generados, no los de Barton y "
                          "Choubey)", fontsize=8)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            ax2 = fig.add_subplot(gs[1])
            j = int(self.v_jrc.get())
            x, y = perfil_jrc(j, np.random.default_rng(self.semilla))
            z2 = z2_perfil(y)
            ax2.plot(x, y, color="#1f5fa8", lw=1.2)
            ax2.set_aspect("equal")
            ax2.set_xlim(-22, 102)
            ax2.set_yticks([])
            ax2.set_title(f"Perfil generado: JRC {j}  (Z2 = {z2:.3f} → JRC = "
                          f"{jrc_de_z2(z2):.1f})", fontsize=9)
            for sp in ("left", "right", "top"):
                ax2.spines[sp].set_visible(False)
        elif self.clave == "rug":
            esq = esquemas_rugosidad()
            axs = fig.subplots(3, 3)
            for i, (_, tp) in enumerate(RUG_PERFIL):
                for jj, (_, ts) in enumerate(RUG_SUPERFICIE):
                    ax = axs[i][jj]
                    c = core._RUG[3 * i + jj][0]
                    x, y, pulida = esq[c]
                    ax.plot(x, y, color="k", lw=1.1)
                    if pulida:
                        for k in range(1, 4):
                            ax.plot(x[::8], y[::8] - 0.03 * k, color="0.6", lw=0.5)
                    ax.set_ylim(-0.4, 0.4)
                    ax.axis("off")
                    ax.set_title(c, fontsize=9, color="#1f5fa8", loc="left")
                    if i == 0:
                        ax.set_title(ts, fontsize=9)
                    if jj == 0:
                        ax.text(-0.08, 0, tp, ha="right", va="center", fontsize=9,
                                transform=ax.transData)
            fig.subplots_adjust(left=0.2, right=0.98, top=0.9, bottom=0.05)
        else:
            ax = fig.add_subplot(111)
            for i, (c, t) in enumerate((("x", "en roca intacta"),
                                        ("d", "contra otra discontinuidad"),
                                        ("o", "oculto"))):
                y = -i
                ax.plot([0, 3], [y, y], color="k", lw=2)
                if c == "d":
                    ax.plot([3, 3], [y - 0.3, y + 0.3], color="#8c564b", lw=2)
                elif c == "o":
                    ax.add_patch(matplotlib.patches.Rectangle((2.7, y - 0.3), 1.0, 0.6,
                                                              color="0.75"))
                ax.text(-0.3, y, c, color="#1f5fa8", fontsize=12, fontweight="bold",
                        ha="right", va="center")
                ax.text(4.0, y, t, fontsize=10, va="center")
            ax.set_xlim(-1, 9)
            ax.set_ylim(-2.6, 0.6)
            ax.axis("off")
        self.canvas.draw_idle()


class FieldMode(tk.Toplevel):
    """Libreta de campo a pantalla completa para tableta."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title(f"Libreta de campo – {PROGRAM_NAME}")
        self.records, self.stations, self.undo = [], {}, []
        self.path = None
        sh = self.winfo_screenheight()
        cell = int(min(60, max(34, (sh - 330) / 10)))
        self.v_station = tk.StringVar(value="")
        self.v_comment = tk.StringVar(value="")
        big = tkfont.Font(size=34, weight="bold")
        mid = tkfont.Font(size=13)
        self.f_btn = tkfont.Font(size=16, weight="bold")
        st = ttk.Style(self)
        st.configure("Big.TButton", font=self.f_btn, padding=10)
        st.configure("Mid.TButton", font=mid, padding=6)
        st.configure("Mid.TLabel", font=mid)
        st.configure("Field.Treeview", font=mid, rowheight=int(mid.metrics("linespace") * 1.6))
        st.configure("Field.Treeview.Heading", font=mid)

        # barra superior
        top = ttk.Frame(self, padding=6)
        top.pack(side="top", fill="x")
        self.lbl_nb = ttk.Label(top, text="", style="Mid.TLabel")
        self.lbl_nb.pack(side="left")
        ttk.Button(top, text="Salir (Esc)", style="Mid.TButton",
                   command=self.close).pack(side="right")
        ttk.Button(top, text="Analizar…", style="Mid.TButton",
                   command=self.analyze).pack(side="right", padx=4)
        ttk.Button(top, text="Abrir libreta…", style="Mid.TButton",
                   command=self.open_notebook).pack(side="right", padx=4)
        ttk.Button(top, text="Nueva libreta", style="Mid.TButton",
                   command=self.new_notebook).pack(side="right", padx=4)

        body = ttk.Frame(self, padding=6)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))

        # estación
        row = ttk.Frame(left)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="Estación:", style="Mid.TLabel").pack(side="left")
        self.cb_station = ttk.Combobox(row, textvariable=self.v_station, state="readonly",
                                       width=10, font=mid)
        self.cb_station.pack(side="left", padx=4)
        self.cb_station.bind("<<ComboboxSelected>>", lambda e: self._update_status())
        ttk.Button(row, text="Nueva…", style="Mid.TButton",
                   command=lambda: self.station_dialog(None)).pack(side="left", padx=2)
        ttk.Button(row, text="Editar…", style="Mid.TButton",
                   command=lambda: self.station_dialog(self.v_station.get() or None)
                   ).pack(side="left", padx=2)

        # valor actual
        self.lbl_value = tk.Label(left, text="", font=big, fg="#1f5fa8")
        self.lbl_value.pack(pady=(0, 4))

        # ruedas
        wrow = ttk.Frame(left)
        wrow.pack()
        g1, g2, g3 = ttk.Frame(wrow), ttk.Frame(wrow), ttk.Frame(wrow)
        for g, txt in [(g1, "Dir. buzamiento"), (g2, "Buzamiento"), (g3, "Tipo")]:
            g.pack(side="left", padx=8, anchor="n")
            ttk.Label(g, text=txt, style="Mid.TLabel").pack()
        h1, h2, h3 = ttk.Frame(g1), ttk.Frame(g2), ttk.Frame(g3)
        for h in (h1, h2, h3):
            h.pack()
        fs = max(14, int(cell * 0.45))
        self.w_dd = [Wheel(h1, range(4), cell=cell, font_size=fs, command=self._changed),
                     Wheel(h1, range(10), cell=cell, font_size=fs, command=self._changed),
                     Wheel(h1, range(10), cell=cell, font_size=fs, command=self._changed)]
        self.w_dip = [Wheel(h2, range(10), cell=cell, font_size=fs, command=self._changed),
                      Wheel(h2, range(10), cell=cell, font_size=fs, command=self._changed)]
        for w in self.w_dd + self.w_dip:
            w.pack(side="left", padx=2, anchor="n")
        self.w_type = Wheel(h3, [t[0] for t in FIELD_TYPES],
                            labels=[f"{a}  {b.split(' /')[0]}" for a, b in FIELD_TYPES],
                            width=210, cell=cell, font_size=max(11, int(cell * 0.3)),
                            command=self._changed)
        self.w_type.pack()
        self.w_type.set("J")

        # comentario y botones
        row = ttk.Frame(left)
        row.pack(fill="x", pady=(8, 4))
        ttk.Label(row, text="Comentario:", style="Mid.TLabel").pack(side="left")
        ttk.Entry(row, textvariable=self.v_comment, font=mid).pack(
            side="left", fill="x", expand=True, padx=4)
        row = ttk.Frame(left)
        row.pack(fill="x", pady=4)
        self.b_save = ttk.Button(row, text="GUARDAR", style="Big.TButton",
                                 command=self.add)
        self.b_save.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Deshacer", style="Big.TButton", command=self.undo_last).pack(
            side="left", padx=6)
        ttk.Button(row, text="Editar", style="Big.TButton",
                   command=self.edit_selected).pack(side="left", padx=(0, 6))
        ttk.Button(row, text="Eliminar", style="Big.TButton",
                   command=self.delete_selected).pack(side="left")
        self.lbl_status = ttk.Label(left, text="", style="Mid.TLabel", foreground="#555")
        self.lbl_status.pack(fill="x")
        self.editing, self._prev = None, None
        self.lbl_edit = tk.Label(left, text="", font=mid, bg="#fff1c9")
        self.b_cancel = ttk.Button(left, text="Cancelar la edición", style="Mid.TButton",
                                   command=self.cancel_edit)

        # estereograma en directo o plantilla ISRM, y lista
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        f_st = ttk.Frame(self.tabs)
        self.tabs.add(f_st, text="  Estereograma  ")
        self.fig = Figure(figsize=(5, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=f_st)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # plantilla ISRM con desplazamiento vertical (pantallas bajas)
        f_is = ttk.Frame(self.tabs)
        cv_is = tk.Canvas(f_is, highlightthickness=0)
        sb_is = ttk.Scrollbar(f_is, orient="vertical", command=cv_is.yview)
        cv_is.configure(yscrollcommand=sb_is.set)
        sb_is.pack(side="right", fill="y")
        cv_is.pack(side="left", fill="both", expand=True)
        self.isrm = ISRMPanel(cv_is, tkfont.Font(size=13), tkfont.Font(size=11))
        win_is = cv_is.create_window((0, 0), window=self.isrm, anchor="nw")
        self.isrm.bind("<Configure>", lambda e: cv_is.configure(
            scrollregion=cv_is.bbox("all")))
        cv_is.bind("<Configure>", lambda e: cv_is.itemconfigure(win_is, width=e.width))

        def _rueda(e):
            if self.tabs.select() == str(f_is):
                cv_is.yview_scroll(-1 if (e.num == 4 or e.delta > 0) else 1, "units")
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(ev, _rueda, add="+")
        self.f_isrm = f_is
        self.tabs.add(f_is, text="  Datos ISRM  ")
        cols = [("n", "Nº", 50), ("med", "Dir./Buz.", 110), ("tipo", "Tipo", 60),
                ("est", "Estación", 90), ("hora", "Fecha y hora", 200),
                ("isrm", "Datos ISRM", 260), ("com", "Comentario", 200)]
        self.tree = ttk.Treeview(right, columns=[c[0] for c in cols], show="headings",
                                 height=6, style="Field.Treeview")
        for k, t, wd in cols:
            self.tree.heading(k, text=t)
            self.tree.column(k, width=wd,
                             anchor="center" if k not in ("com", "isrm") else "w")
        self.tree.pack(fill="x", pady=(6, 0))

        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        try:
            self.attributes("-fullscreen", True)
        except Exception:
            pass
        self._changed()
        self._refresh()

    # ---- valores de las ruedas --------------------------------------------
    def _changed(self):
        h = self.w_dd[0].get()
        self.w_dd[1].set_enabled([h < 3 or t <= 5 for t in range(10)])  # máx. 359
        self.w_dip[1].set_enabled([self.w_dip[0].get() < 9 or u == 0 for u in range(10)])
        dd, dip = self.current()
        self.lbl_value.config(text=f"{dd:03d} / {dip:02d}   {self.w_type.get()}")

    def current(self):
        dd = self.w_dd[0].get() * 100 + self.w_dd[1].get() * 10 + self.w_dd[2].get()
        dip = self.w_dip[0].get() * 10 + self.w_dip[1].get()
        return dd, dip

    # ---- medidas --------------------------------------------------------------
    def _distance_ok(self):
        """Distancia en la línea: número y, en una medida nueva, mayor que las
        anteriores de la estación (si no, se pide confirmación)."""
        txt = self.isrm.v_dist.get().strip()
        if not self.isrm.d_visible() or not txt:
            return True
        d = core._num_or_none(txt)
        if d is None or d < 0:
            messagebox.showwarning("Distancia", f"Distancia no válida: «{txt}». "
                                   "Corrígela o bórrala.", parent=self)
            return False
        est = self.v_station.get()
        msg = aviso_distancia(self.records, est, d, self.editing)
        if msg is None:
            return True
        return messagebox.askyesno(
            "Distancia en la línea", msg + "\n\nSi se repite la distancia, el espaciado "
            "de la familia sale mal. ¿Guardar igualmente?", parent=self)

    def add(self):
        dd, dip = self.current()
        if not self._distance_ok():
            return
        if self.editing is not None:
            i = self.editing
            prev = dict(self.records[i])
            self.records[i] = dict(prev, dd=float(dd), dip=float(dip),
                                   tipo=self.w_type.get(),
                                   estacion=self.v_station.get(),
                                   comentario=self.v_comment.get(),
                                   isrm=self.isrm.obtener())
            self.undo.append(("mod", i, prev))
            self._end_edit()
            self._save()
            self._refresh()
            return
        rec = {"dd": float(dd), "dip": float(dip), "tipo": self.w_type.get(),
               "estacion": self.v_station.get(), "comentario": self.v_comment.get(),
               "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
               "isrm": self.isrm.obtener()}
        self.records.append(rec)
        self.undo.append(("add", len(self.records) - 1, rec))
        self.v_comment.set("")
        self.isrm.tras_guardar()
        self._save()
        self._refresh()

    def _set_orientation(self, dd, dip, tipo):
        self.w_dd[1].set_enabled([True] * 10)
        self.w_dip[1].set_enabled([True] * 10)
        self.w_dd[0].set(dd // 100)
        self.w_dd[1].set((dd // 10) % 10)
        self.w_dd[2].set(dd % 10)
        self.w_dip[0].set(dip // 10)
        self.w_dip[1].set(dip % 10)
        self.w_type.set(tipo)
        self._changed()

    def edit_selected(self):
        """Carga la medida seleccionada en las ruedas y en la plantilla ISRM."""
        sel = self.tree.selection()
        if not sel:
            self.lbl_status.config(text="Toca una medida de la lista para editarla.")
            return
        if self.editing is None:
            self._prev = (self.isrm.estado(), self.v_comment.get(), self.current(),
                          self.w_type.get(), self.v_station.get())
        i = self.editing = int(sel[0])
        r = self.records[i]
        self._set_orientation(int(round(r["dd"])) % 360, int(round(r["dip"])),
                              r["tipo"])
        self.v_comment.set(r.get("comentario", ""))
        # la estación también se puede corregir: el desplegable toma la de la medida
        self.v_station.set(r["estacion"] if r["estacion"] in self.stations else "")
        self._update_status()
        self.isrm.poner(r.get("isrm", {}))
        self.tabs.select(self.f_isrm)
        self.b_save.config(text="APLICAR")
        self.lbl_edit.config(text=f"Editando la medida {i + 1}: estación, orientación, "
                                  "tipo, comentario y datos ISRM")
        self.lbl_edit.pack(fill="x", pady=(6, 0))
        self.b_cancel.pack(pady=4)

    def _end_edit(self):
        self.editing = None
        self.b_save.config(text="GUARDAR")
        self.lbl_edit.pack_forget()
        self.b_cancel.pack_forget()
        if self._prev is not None:
            est, com, (dd, dip), tipo, estacion = self._prev
            self.v_station.set(estacion)
            self._update_status()
            self.isrm.restaurar(est)
            self.v_comment.set(com)
            self._set_orientation(dd, dip, tipo)
            self._prev = None

    def cancel_edit(self):
        self._end_edit()
        self._refresh()

    def delete_selected(self):
        sel = self.tree.selection()
        if not sel:
            self.lbl_status.config(text="Toca una medida de la lista para eliminarla.")
            return
        if self.editing is not None:
            self._end_edit()
        i = int(sel[0])
        rec = self.records.pop(i)
        self.undo.append(("del", i, rec))
        self._save()
        self._refresh()

    def undo_last(self):
        if not self.undo:
            return
        if self.editing is not None:
            self._end_edit()
        op, i, rec = self.undo.pop()
        if op == "add":
            self.records.pop(i)
        elif op == "mod":
            self.records[i] = rec
        else:
            self.records.insert(i, rec)
        self._save()
        self._refresh()

    # ---- estaciones ------------------------------------------------------------
    def station_dialog(self, name):
        st = dict(self.stations.get(name, {})) if name else {}
        win = tk.Toplevel(self)
        win.title("Estación")
        win.transient(self)
        mid = tkfont.Font(size=14)
        n = len(self.stations) + 1
        while f"E{n}" in self.stations:
            n += 1
        vals = {"nombre": st.get("nombre", f"E{n}"), "sistema": st.get("sistema", "UTM"),
                "huso": st.get("huso", ""), "x": st.get("x", ""), "y": st.get("y", ""),
                "comentario": st.get("comentario", "")}
        vs = {k: tk.StringVar(value=v) for k, v in vals.items()}
        rows = [("nombre", "Nombre"), ("sistema", "Sistema"), ("huso", "Huso UTM (p. ej. 30N)"),
                ("x", "X (UTM) o longitud"), ("y", "Y (UTM) o latitud"),
                ("comentario", "Comentario")]
        for r, (k, t) in enumerate(rows):
            ttk.Label(win, text=t, font=mid).grid(row=r, column=0, sticky="w", padx=8, pady=4)
            if k == "sistema":
                ttk.Combobox(win, textvariable=vs[k], state="readonly", font=mid, width=22,
                             values=["UTM", "Geográficas (WGS84)"]).grid(
                    row=r, column=1, padx=8, pady=4)
            else:
                ttk.Entry(win, textvariable=vs[k], font=mid, width=24).grid(
                    row=r, column=1, padx=8, pady=4)
        ttk.Label(win, text="Las coordenadas y los datos geotécnicos son opcionales.",
                  foreground="#555").grid(row=len(rows), column=0, columnspan=2, padx=8)
        # datos geotécnicos de la estación (ISRM)
        geo = dict(st.get("geo") or {})
        fr = ttk.LabelFrame(win, text="Datos geotécnicos (ISRM)", padding=6)
        fr.grid(row=0, column=2, rowspan=len(rows) + 2, sticky="n", padx=8, pady=4)
        gv, gmap = {}, {}
        for r, (k, t, ops) in enumerate(STATION_GEO):
            ttk.Label(fr, text=t, font=mid).grid(row=r, column=0, sticky="w", pady=2)
            if ops is None:
                gv[k] = tk.StringVar(value=geo.get(k, ""))
                ttk.Entry(fr, textvariable=gv[k], font=mid, width=22).grid(
                    row=r, column=1, padx=6, pady=2)
            else:
                textos = [""] + [f"{c} – {d}" if k in ("met", "res") else d
                                 for c, _, d in ops]
                gmap[k] = dict(zip(textos, [""] + [c for c, _, _ in ops]))
                actual = next((tx for tx, c in gmap[k].items()
                               if c and c == geo.get(k)), "")
                gv[k] = tk.StringVar(value=actual)
                ttk.Combobox(fr, textvariable=gv[k], values=textos, state="readonly",
                             font=mid, width=28).grid(row=r, column=1, padx=6, pady=2)

        def ok():
            nm = _clean(vs["nombre"].get())
            if not nm:
                messagebox.showwarning("Estación", "Indica un nombre.", parent=win)
                return
            for k in ("x", "y"):
                v = vs[k].get().strip().replace(",", ".")
                if v:
                    try:
                        float(v)
                    except ValueError:
                        messagebox.showwarning("Estación", "Coordenada no numérica.",
                                               parent=win)
                        return
                vs[k].set(v)
            nuevo_geo = {}
            for k, t, ops in STATION_GEO:
                v = gv[k].get().strip()
                if ops is not None:
                    v = gmap[k].get(v, "")
                elif v and k in ("ucs", "ldir", "linm", "llon", "vanc", "valt"):
                    v = v.replace(",", ".")
                    if core._num_or_none(v) is None:
                        messagebox.showwarning("Estación", f"«{t}» debe ser un número.",
                                               parent=win)
                        return
                if v:
                    nuevo_geo[k] = v
            if name and nm != name:  # cambio de nombre: actualiza sus medidas
                self.stations.pop(name, None)
                for r in self.records:
                    if r["estacion"] == name:
                        r["estacion"] = nm
            self.stations[nm] = {k: v.get() for k, v in vs.items()}
            self.stations[nm]["nombre"] = nm
            if nuevo_geo:
                self.stations[nm]["geo"] = nuevo_geo
            self.v_station.set(nm)
            self._save()
            self._refresh()
            win.destroy()

        ttk.Button(win, text="Aceptar", style="Mid.TButton", command=ok).grid(
            row=len(rows) + 1, column=0, pady=8)
        ttk.Button(win, text="Cancelar", style="Mid.TButton", command=win.destroy).grid(
            row=len(rows) + 1, column=1, pady=8)
        win.grab_set()

    # ---- fichero ----------------------------------------------------------------
    def _default_path(self):
        folder = self.app.save_dir or self.app.open_dir or program_dir()
        return os.path.join(folder, f"libreta_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")

    def _save(self):
        """Guardado automático tras cada cambio (crea el fichero la primera vez)."""
        if not self.records and not self.stations and self.path is None:
            return
        if self.path is None:
            self.path = self._default_path()
        try:
            write_notebook(self.path, self.records, self.stations)
            self._saved_ok = True
        except Exception as e:
            self._saved_ok = False
            messagebox.showerror("Libreta", f"No se pudo guardar la libreta:\n{e}",
                                 parent=self)

    def new_notebook(self):
        if self.editing is not None:
            self._end_edit()
        self.records, self.stations, self.undo, self.path = [], {}, [], None
        self.v_station.set("")
        self._refresh()

    def open_notebook(self):
        p = filedialog.askopenfilename(parent=self, initialdir=self.app.open_dir,
                                       title="Abrir libreta",
                                       filetypes=[("Texto", "*.txt"), ("Todos", "*.*")])
        if not p:
            return
        try:
            recs, sts = read_notebook(p)
        except Exception as e:
            messagebox.showerror("Libreta", str(e), parent=self)
            return
        self.app.open_dir = os.path.dirname(os.path.abspath(p))
        if self.editing is not None:
            self._end_edit()
        self.records, self.stations, self.undo, self.path = recs, sts, [], p
        self.v_station.set(recs[-1]["estacion"] if recs else "")
        self._refresh()

    # ---- interfaz --------------------------------------------------------------
    def _update_status(self):
        n = len(self.records)
        est = self.v_station.get() or "sin estación"
        self.lbl_status.config(text=f"{n} medidas · estación actual: {est}")
        # la distancia de la plantilla depende del método de la estación elegida
        st = self.stations.get(self.v_station.get(), {})
        self.isrm.set_metodo((st.get("geo") or {}).get("metodo", ""))

    def _refresh(self):
        self.cb_station["values"] = list(self.stations)
        name = os.path.basename(self.path) if self.path else "(sin guardar aún)"
        self.lbl_nb.config(text=f"Libreta: {name}   ·   guardado automático")
        self.tree.delete(*self.tree.get_children())
        for i in range(len(self.records) - 1, -1, -1):  # la más reciente arriba
            r = self.records[i]
            self.tree.insert("", "end", iid=str(i), values=(
                i + 1, f"{r['dd']:03.0f}/{r['dip']:02.0f}", r["tipo"], r["estacion"],
                r["fecha"].replace("T", " "), isrm_text(r.get("isrm") or {}),
                r["comentario"]))
        self._update_status()
        self._plot()

    def _plot(self):
        ax = stereonet_axes(self.fig, "stereonet", f"{len(self.records)} medidas",
                            right=0.78)
        if self.records:
            dd = np.array([r["dd"] for r in self.records])
            dip = np.array([r["dip"] for r in self.records])
            tipos = [r["tipo"] for r in self.records]
            for t in dict.fromkeys(tipos):
                m = np.array([x == t for x in tipos])
                plot_poles(ax, dd[m], dip[m], markersize=5,
                           color=FIELD_COLORS.get(t, "0.3"), label=f"{t or '–'} ({m.sum()})")
            r = self.records[-1]
            plot_poles(ax, r["dd"], r["dip"], markersize=12, markerfacecolor="none",
                       markeredgecolor="k", markeredgewidth=2, label="última")
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9,
                      frameon=False)
        self.canvas.draw_idle()

    # ---- análisis y salida --------------------------------------------------------
    def analyze(self):
        if not self.records:
            messagebox.showinfo("Analizar", "La libreta no tiene medidas.", parent=self)
            return
        win = tk.Toplevel(self)
        win.title("Medidas para el análisis")
        win.transient(self)
        mid = tkfont.Font(size=14)
        ests = list(dict.fromkeys(r["estacion"] for r in self.records))
        tips = list(dict.fromkeys(r["tipo"] for r in self.records))
        v_e = {e: tk.BooleanVar(value=True) for e in ests}
        v_t = {t: tk.BooleanVar(value=True) for t in tips}
        for c, (titulo, vs) in enumerate([("Estaciones", v_e), ("Tipos", v_t)]):
            fr = ttk.LabelFrame(win, text=titulo, padding=8)
            fr.grid(row=0, column=c, sticky="n", padx=8, pady=8)
            for k, v in vs.items():
                n = sum(1 for r in self.records
                        if (r["estacion"] if vs is v_e else r["tipo"]) == k)
                tk.Checkbutton(fr, text=f"{k or '(sin)'}  ({n})", variable=v,
                               font=mid).pack(anchor="w")

        def go():
            sel = [r for r in self.records if v_e[r["estacion"]].get()
                   and v_t[r["tipo"]].get()]
            if not sel:
                messagebox.showwarning("Analizar", "No hay medidas seleccionadas.",
                                       parent=win)
                return
            if not self.app._confirm_discard():
                return
            data = np.array([[r["dd"], r["dip"]] for r in sel])
            ests_sel = ", ".join(e or "(sin)" for e in ests if v_e[e].get())
            tips_sel = ", ".join(t or "(sin)" for t in tips if v_t[t].get())
            cab = [f"Libreta de campo: {self.path or '(sin guardar)'}",
                   f"Selección: estaciones {ests_sel}; tipos {tips_sel}; "
                   f"{len(sel)} de {len(self.records)} medidas"]
            # estaciones y una línea por medida, como en la libreta: el análisis
            # recupera así los datos ISRM (resumen por familia, cierre de estación)
            com = notebook_comments(sel, self.stations, cab)
            label = (self.path or "libreta") + " (selección)"
            win.destroy()
            self.app.set_dataset(data, com, label)
            self.close()

        ttk.Button(win, text="Cargar en el análisis", style="Mid.TButton",
                   command=go).grid(row=1, column=0, pady=8)
        ttk.Button(win, text="Cancelar", style="Mid.TButton",
                   command=win.destroy).grid(row=1, column=1, pady=8)
        win.grab_set()

    def close(self):
        try:
            self.attributes("-fullscreen", False)
        except Exception:
            pass
        self.destroy()


class SaveOnlyToolbar(NavigationToolbar2Tk):
    """Barra de herramientas del estereograma solo con «Guardar» (el zoom y el
    desplazamiento no aportan nada en un estereograma y se confundirían con el
    arrastre de polos)."""
    toolitems = [t for t in NavigationToolbar2Tk.toolitems if t[0] == "Save"]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Familias de discontinuidades – análisis estereográfico")
        self._place_window()
        self.data = self.U = self.path = None
        self.w = None
        self.solutions, self.result, self.info = [], None, {}
        # configuración por familia: [{'name', 'pts', 'pole', 'plane'}], en el orden
        # de result['stats']; se conserva entre cálculos emparejando por orientación
        self.fam_cfg, self.fam_vars = [], []
        # edición de polos medios
        self.edit_C = None      # polos (vectores) mostrados/editados, orden de stats
        self.subset = None      # máscara de puntos de trabajo (None = todos)
        self.manual = None      # None | {'mode': 'fixed'} | {'mode': 'recalc', 'C0'}
        self.drag, self._drag_pos, self.ax = None, None, None
        self.v_drag = tk.BooleanVar(value=False)
        # carpetas iniciales de los diálogos: abrir parte de la carpeta del programa
        # y luego de la última abierta; guardar, de la última usada para guardar o,
        # si aún no se ha guardado, de la del fichero de datos abierto
        self.open_dir = program_dir()
        self.save_dir = None
        # proyecto
        self.comments = []          # [(nº de línea, texto)] del fichero de datos
        self.project_path = None    # fichero .json del proyecto abierto/guardado
        self._saved_state = None    # estado del último guardado/apertura (cambios)
        self.nvalid = 0

        methods = ["k-means esférico", MIXTURE, "k-medoids"]
        self.v_method = tk.StringVar(value=methods[0])
        self.v_k = tk.IntVar(value=3)
        self.v_runs = tk.IntVar(value=20)
        self.v_fix = tk.BooleanVar(value=False)
        self.v_seed = tk.IntVar(value=42)
        self.v_filt = tk.BooleanVar(value=False)
        self.v_crit = tk.StringVar(value=list(CRITERIA)[0])
        self.v_alpha = tk.DoubleVar(value=0.01)
        self.v_kstd = tk.DoubleVar(value=3.0)
        self.v_tmax = tk.DoubleVar(value=25.0)
        self.v_terz = tk.BooleanVar(value=False)
        self.v_tt = tk.DoubleVar(value=0.0)
        self.v_tp = tk.DoubleVar(value=0.0)
        self.v_wmax = tk.DoubleVar(value=10.0)
        self.v_proj = tk.StringVar(value=list(PROJECTIONS)[0])
        self.v_dpi = tk.IntVar(value=300)
        self.v_comma = tk.BooleanVar(value=True)
        self.v_coord = tk.BooleanVar(value=True)
        self.v_size = {k: tk.DoubleVar(value=v) for k, v in DEFAULT_SIZES.items()}
        self.opt = {n: tk.BooleanVar(value=v) for n, v in
                    [("poles", True), ("density", True), ("planes", True),
                     ("cones", True), ("labels", True), ("outliers", True)]}
        self._build(methods)
        self.redraw()
        self._maximize()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        icon = find_licenses_file("icono.png")  # icono de la ventana (opcional)
        if icon:
            try:
                self._icon = tk.PhotoImage(file=icon)
                self.iconphoto(True, self._icon)
            except Exception:
                pass

    # ---- construcción de la interfaz --------------------------------------
    def _build(self, methods):
        bar = ttk.Frame(self)  # barra inferior (antes que el resto para ocupar el ancho)
        bar.pack(side="bottom", fill="x")
        small = tkfont.nametofont("TkDefaultFont").copy()
        small.configure(size=8)
        ttk.Label(bar, text=COPYRIGHT, foreground="#888", font=small).pack(
            side="left", padx=6, pady=(0, 2))
        ttk.Button(bar, text="Acerca de / Licencias…", command=self.show_about).pack(
            side="left", padx=4, pady=(0, 2))
        # panel izquierdo dentro de un lienzo con barra de desplazamiento vertical
        # (solo visible si el contenido no cabe: pantallas pequeñas o lupa grande)
        lwrap = ttk.Frame(self)
        lwrap.pack(side="left", fill="y", padx=4, pady=4)
        self.lcanvas = tk.Canvas(lwrap, highlightthickness=0, borderwidth=0)
        self.lscroll = ttk.Scrollbar(lwrap, orient="vertical",
                                     command=self.lcanvas.yview)
        self.lcanvas.configure(yscrollcommand=self.lscroll.set)
        self.lcanvas.pack(side="left", fill="y")
        self.linner = ttk.Frame(self.lcanvas)
        self.lcanvas.create_window((0, 0), window=self.linner, anchor="nw")
        self.linner.bind("<Configure>", lambda e: self._update_left_scroll())
        self.lcanvas.bind("<Configure>", lambda e: self._update_left_scroll())
        lwrap.bind("<Enter>", lambda e: self._bind_wheel(True))
        lwrap.bind("<Leave>", lambda e: self._bind_wheel(False))
        # fuentes y estilos propios del panel izquierdo (lupa)
        self.left_zoom, self.res_zoom = 100, 100
        self.f_left = tkfont.nametofont("TkDefaultFont").copy()
        self.f_left_base = self._font_size(self.f_left, 9)
        st = ttk.Style(self)
        for name in ("L.TLabel", "L.TButton", "L.TCheckbutton", "L.TLabelframe.Label",
                     "L.TNotebook.Tab", "L.TRadiobutton"):
            st.configure(name, font=self.f_left)
        self.option_add("*TCombobox*Listbox.font", self.f_left)
        zrow = ttk.Frame(self.linner)
        zrow.pack(fill="x", pady=(0, 2))
        self.lbl_left_zoom = self._zoom_controls(zrow, "Tamaño del panel:",
                                                 self.zoom_left)
        left = ttk.Notebook(self.linner, style="L.TNotebook")
        left.pack(fill="both", expand=True)
        right = ttk.Notebook(self)
        right.pack(side="right", fill="both", expand=True)
        t1 = ttk.Frame(left, padding=8)
        t2 = ttk.Frame(left, padding=8)
        left.add(t1, text="Cálculo")
        left.add(t2, text="Vista y guardado")
        t3 = ttk.Frame(left, padding=8)
        left.add(t3, text="Familias")
        ttk.Label(t3, foreground="#555", wraplength=280, justify="left", text=(
            "Nombre y orientación del polo medio (dir. buz./buz.) de cada familia, y "
            "elementos visibles: Datos = sus polos; Polo = polo medio (con cono y "
            "etiqueta); Plano = círculo máximo del plano medio.")).pack(
            fill="x", pady=(0, 6))
        self.fam_frame = ttk.Frame(t3)
        self.fam_frame.pack(fill="x")
        row = ttk.Frame(t3)
        row.pack(fill="x", pady=(8, 2))
        ttk.Button(row, text="Aplicar cambios", command=self.apply_changes).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="Restaurar nombres", command=self.reset_names).pack(
            side="left", fill="x", expand=True, padx=(4, 0))
        row = ttk.Frame(t3)
        row.pack(fill="x", pady=2)
        ttk.Button(row, text="Mostrar todo", command=lambda: self.set_all_visible(True)
                   ).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Ocultar todo", command=lambda: self.set_all_visible(False)
                   ).pack(side="left", fill="x", expand=True, padx=(4, 0))
        f = ttk.LabelFrame(t3, text="Edición de polos medios", padding=6)
        f.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(f, text="Arrastrar polos medios en el gráfico",
                        variable=self.v_drag).pack(anchor="w")
        self.lbl_edit = ttk.Label(f, text="", foreground="#a33", wraplength=270,
                                  justify="left")
        self.lbl_edit.pack(fill="x", pady=2)
        ttk.Button(f, text="Estadísticas con los polos actuales",
                   command=self.stats_fixed).pack(fill="x", pady=1)
        ttk.Button(f, text="Recalcular desde los polos actuales",
                   command=self.recalc_from_edit).pack(fill="x", pady=1)
        ttk.Button(f, text="Restaurar solución calculada",
                   command=self.restore_solution).pack(fill="x", pady=1)
        ttk.Label(t3, foreground="#555", wraplength=280, justify="left", text=(
            "Estadísticas: los polos quedan fijos y cada punto se reasigna al más "
            "cercano. Recalcular: nuevo cálculo con el método elegido partiendo de "
            "los polos, solo con los puntos no filtrados de las familias con «Datos» "
            "visible (ese subconjunto se mantiene hasta restaurar). Nombres y "
            "visibilidad se conservan al recalcular. Las opciones de «Vista y "
            "guardado» siguen aplicándose a todas las familias.")).pack(
            fill="x", pady=(6, 0))

        # --- pestaña Cálculo
        f = ttk.LabelFrame(t1, text="Datos", padding=6)
        f.pack(fill="x", pady=3)
        ttk.Button(f, text="Abrir fichero de datos…", command=self.open_file).pack(
            fill="x")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(3, 0))
        ttk.Button(row, text="Abrir proyecto…", command=self.open_project).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="Guardar proyecto…", command=self.save_project).pack(
            side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Button(f, text="Libreta de campo (pantalla completa)…",
                   command=self.open_field_mode).pack(fill="x", pady=(3, 0))
        self.lbl_file = ttk.Label(f, text="(ningún fichero)", wraplength=240)
        self.lbl_file.pack(fill="x", pady=2)

        f = ttk.LabelFrame(t1, text="Agrupación", padding=6)
        f.pack(fill="x", pady=3)
        ttk.Label(f, text="Método").grid(row=0, column=0, sticky="w")
        cb = ttk.Combobox(f, textvariable=self.v_method, values=methods,
                          state="readonly", width=22)
        cb.grid(row=0, column=1, pady=1)
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_method())
        ttk.Label(f, text="Nº familias").grid(row=1, column=0, sticky="w")
        row = ttk.Frame(f)
        row.grid(row=1, column=1, sticky="w")
        ttk.Spinbox(row, from_=1, to=12, textvariable=self.v_k, width=5).pack(side="left")
        ttk.Button(row, text="Ayuda para elegir k…", command=self.k_helper).pack(
            side="left", padx=4)
        ttk.Label(f, text="Ejecuciones").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(f, from_=1, to=500, textvariable=self.v_runs, width=6).grid(
            row=2, column=1, sticky="w", pady=1)
        row = ttk.Frame(f)
        row.grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(row, text="Semilla fija:", variable=self.v_fix).pack(side="left")
        ttk.Spinbox(row, from_=0, to=999999, textvariable=self.v_seed, width=8).pack(
            side="left", padx=4)

        f = ttk.LabelFrame(t1, text="Filtrado de atípicos (iterativo)", padding=6)
        f.pack(fill="x", pady=3)
        self.chk_filt = ttk.Checkbutton(f, text="Filtrar atípicos", variable=self.v_filt,
                                        command=self._filter_changed)
        self.chk_filt.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(f, text="Criterio").grid(row=1, column=0, sticky="w")
        cb = ttk.Combobox(f, textvariable=self.v_crit, values=list(CRITERIA),
                          state="readonly", width=22)
        cb.grid(row=1, column=1, sticky="w", pady=1)
        cb.bind("<<ComboboxSelected>>", lambda e: self._filter_changed())
        for r, (txt, var, lo, hi, inc) in enumerate(
                [("α (Fisher)", self.v_alpha, 0.001, 0.2, 0.005),
                 ("k (σ)", self.v_kstd, 0.5, 6, 0.5),
                 ("Ángulo máx. (°)", self.v_tmax, 5, 60, 1)], start=2):
            ttk.Label(f, text=txt).grid(row=r, column=0, sticky="w")
            ttk.Spinbox(f, from_=lo, to=hi, increment=inc, textvariable=var, width=7,
                        command=self._filter_changed).grid(row=r, column=1,
                                                            sticky="w", pady=1)
        ttk.Label(f, text="Solo se usa el parámetro del criterio elegido.\n"
                          "Con la mezcla de Fisher no se aplica (el ruido lo\n"
                          "recoge su componente uniforme).",
                  foreground="#555").grid(row=5, column=0, columnspan=2, sticky="w")

        f = ttk.LabelFrame(t1, text="Corrección de Terzaghi (opcional)", padding=6)
        f.pack(fill="x", pady=3)
        ttk.Checkbutton(f, text="Aplicar corrección por sesgo de muestreo",
                        variable=self.v_terz).grid(row=0, column=0, columnspan=2,
                                                   sticky="w")
        for r, (txt, var, lo, hi) in enumerate(
                [("Rumbo línea muestreo (°)", self.v_tt, 0, 360),
                 ("Inmersión línea (°)", self.v_tp, 0, 90),
                 ("Peso máximo", self.v_wmax, 1, 100)], start=1):
            ttk.Label(f, text=txt).grid(row=r, column=0, sticky="w")
            ttk.Spinbox(f, from_=lo, to=hi, textvariable=var, width=7).grid(
                row=r, column=1, sticky="w", pady=1)
        ttk.Label(f, text="Sondeo vertical: inmersión 90°.\nSe aplica al pulsar Calcular.",
                  foreground="#555").grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Button(f, text="Tomar la línea de la estación",
                   command=self.terzaghi_from_station).grid(row=5, column=0,
                                                            columnspan=2, sticky="w",
                                                            pady=(4, 0))

        ttk.Button(t1, text="Calcular", command=self.calculate).pack(fill="x", pady=(8, 2))
        ttk.Label(t1, text="Solución").pack(anchor="w")
        self.cb_sol = ttk.Combobox(t1, state="readonly", width=36)
        self.cb_sol.pack(fill="x")
        self.cb_sol.bind("<<ComboboxSelected>>", lambda e: self.refresh_solution())
        # (elegir otra solución sale de la edición manual: refresh_solution la anula)

        # --- pestaña Vista y guardado
        f = ttk.LabelFrame(t2, text="Visualización", padding=6)
        f.pack(fill="x", pady=3)
        cb = ttk.Combobox(f, textvariable=self.v_proj, values=list(PROJECTIONS),
                          state="readonly")
        cb.pack(fill="x")
        cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        for key, txt in [("poles", "Polos"), ("density", "Contornos de densidad"),
                         ("planes", "Círculos máximos de centroides"),
                         ("cones", "Cono de confianza 95 %"),
                         ("labels", "Etiquetas de familias"),
                         ("outliers", "Mostrar atípicos")]:
            ttk.Checkbutton(f, text=txt, variable=self.opt[key],
                            command=self.redraw).pack(anchor="w")
        ttk.Checkbutton(f, text="Cursor: polo y plano en dir. buz./buz.\n"
                                "(si no, formato P/B y S/D)",
                        variable=self.v_coord, command=self.redraw).pack(
            anchor="w", pady=(4, 0))

        f = ttk.LabelFrame(t2, text="Tamaños", padding=6)
        f.pack(fill="x", pady=3)
        for r, (key, (txt, _, lo, hi, inc)) in enumerate(SIZES.items()):
            ttk.Label(f, text=txt).grid(row=r, column=0, sticky="w")
            sb = ttk.Spinbox(f, from_=lo, to=hi, increment=inc,
                             textvariable=self.v_size[key], width=5,
                             command=self.redraw)
            sb.grid(row=r, column=1, sticky="w", padx=4, pady=1)
            sb.bind("<Return>", lambda e: self.redraw())
            sb.bind("<FocusOut>", lambda e: self.redraw())
        ttk.Button(f, text="Restaurar tamaños", command=self.reset_sizes).grid(
            row=len(SIZES), column=0, columnspan=2, sticky="we", pady=(4, 0))

        f = ttk.LabelFrame(t2, text="Guardar", padding=6)
        f.pack(fill="x", pady=3)
        r = ttk.Frame(f)
        r.pack(fill="x")
        ttk.Label(r, text="DPI").pack(side="left")
        ttk.Spinbox(r, from_=72, to=1200, increment=50, textvariable=self.v_dpi,
                    width=6).pack(side="left", padx=4)
        ttk.Checkbutton(f, text="Coma decimal en CSV (Excel ES)",
                        variable=self.v_comma).pack(anchor="w")
        for txt, cmd in [("Gráfico…", self.save_figure),
                         ("Estadísticas (CSV)…", self.save_stats),
                         ("Datos con familia (CSV)…", self.save_assigned),
                         ("Orientaciones de familias (TXT)…", self.save_orient),
                         ("Informe (TXT)…", self.save_report)]:
            ttk.Button(f, text=txt, command=cmd).pack(fill="x", pady=1)
        ttk.Button(f, text="Guardar todo en carpeta…", command=self.save_all).pack(
            fill="x", pady=(5, 1))

        # --- pestañas derecha
        tab = ttk.Frame(right)
        right.add(tab, text="Estereograma")
        self.fig = Figure(figsize=(7.5, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab)
        SaveOnlyToolbar(self.canvas, tab).update()
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        tab = ttk.Frame(right)
        right.add(tab, text="Resultados y estadísticas")
        cols = [("id", "Familia", 55), ("n", "N", 45), ("neff", "N ef.", 55),
                ("pct", "%", 50), ("dd", "Dip dir (°)", 75), ("dip", "Dip (°)", 60),
                ("sd_buz", "σ buz. (°)", 70), ("sd_rum", "σ rumbo (°)", 75),
                ("K", "K Fisher", 65), ("aperture", "Apertura (°)", 75),
                ("cone", "Cono 95% (°)", 80), ("mean_ang", "d. media (°)", 75),
                ("max_ang", "d. máx (°)", 70), ("thr", "Umbral (°)", 70)]
        zrow = ttk.Frame(tab)
        zrow.pack(fill="x", padx=6, pady=(4, 0))
        self.f_res = tkfont.nametofont("TkDefaultFont").copy()
        self.f_res_base = self._font_size(self.f_res, 9)
        self.f_mono = tkfont.Font(family="Courier New", size=10)
        self.f_mono_base = 10
        st.configure("R.Treeview", font=self.f_res)
        st.configure("R.Treeview.Heading", font=self.f_res)
        self.lbl_res_zoom = self._zoom_controls(zrow, "Tamaño de los resultados:",
                                                self.zoom_results)
        self.tree = ttk.Treeview(tab, columns=[c[0] for c in cols], show="headings",
                                 height=8, style="R.Treeview")
        self.tree_cols = cols
        for key, txt, wdt in cols:
            self.tree.heading(key, text=txt)
            self.tree.column(key, width=wdt, anchor="center")
        self.tree.pack(fill="x", padx=6, pady=6)
        self.txt = tk.Text(tab, font=self.f_mono, wrap="none")
        self.txt.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        self._style_left(self.linner)
        self._apply_res_zoom()

        tab = ttk.Frame(right)
        right.add(tab, text="Comentarios del fichero")
        self.txt_com = tk.Text(tab, font=("Courier New", 10), wrap="none")
        self.txt_com.pack(fill="both", expand=True, padx=6, pady=6)
        self._show_comments(None)

    # ---- validación --------------------------------------------------------
    @staticmethod
    def _val(var, name, lo=None, hi=None):
        """Lee una variable Tk y comprueba su rango; lanza ValueError legible."""
        try:
            x = var.get()
        except (tk.TclError, ValueError):
            raise ValueError(f"Valor no válido en «{name}».")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            raise ValueError(f"«{name}» debe estar entre {lo:g} y {hi:g}.")
        return x

    def _on_method(self):
        """Con la mezcla de Fisher el filtrado iterativo no se usa."""
        if self.v_method.get() == MIXTURE:
            self.v_filt.set(False)
            self.chk_filt.state(["disabled"])
        else:
            self.chk_filt.state(["!disabled"])

    # ---- diálogos de ficheros (recuerdan la última carpeta) -----------------
    def _ask_open(self, **kw):
        p = filedialog.askopenfilename(initialdir=self.open_dir, **kw)
        if p:
            self.open_dir = os.path.dirname(os.path.abspath(p))
        return p

    def _save_start(self):
        return self.save_dir or self.open_dir

    def _ask_save(self, **kw):
        p = filedialog.asksaveasfilename(initialdir=self._save_start(), **kw)
        if p:
            self.save_dir = os.path.dirname(os.path.abspath(p))
        return p

    def _ask_dir(self, **kw):
        p = filedialog.askdirectory(initialdir=self._save_start(), **kw)
        if p:
            self.save_dir = os.path.abspath(p)
        return p

    # ---- datos -------------------------------------------------------------
    def open_file(self):
        if not self._confirm_discard():
            return
        p = self._ask_open(
            title="Fichero de datos (dip dir / dip)",
            filetypes=[("Texto", "*.txt *.csv *.dat"), ("Todos", "*.*")])
        if not p:
            return
        try:
            data, skipped = read_data(p)
            comments = read_comments(p)
        except Exception as e:
            messagebox.showerror("Error al leer", str(e))
            return
        self.set_dataset(data, comments, p)
        if skipped:
            messagebox.showwarning(
                "Líneas ignoradas",
                f"Se han ignorado {len(skipped)} línea(s) no numéricas o ambiguas "
                f"(líneas: {_list_lines(skipped)}).\n"
                "Si es una cabecera, puede ignorarse este aviso.")

    def set_dataset(self, data, comments, p):
        """Carga un conjunto de medidas (dip_dir, dip) como datos de trabajo."""
        self.data, self.comments = np.asarray(data, float).reshape(-1, 2), comments
        self.project_path, self._saved_state = None, None
        self.path, self.U = p, to_vectors(self.data)
        self.w = np.ones(len(self.data))
        self.solutions, self.result = [], None
        self.fam_cfg = []
        self.edit_C, self.subset, self.manual = None, None, None
        self._build_family_panel()
        self._update_edit_status()
        self._show_comments(p)
        self.nvalid = 0
        self.cb_sol.set("")
        self.cb_sol["values"] = []
        self.lbl_file.config(text=f"{os.path.basename(p)}\n{len(self.data)} medidas")
        self.tree.delete(*self.tree.get_children())
        self.txt.delete("1.0", "end")
        self.redraw()

    # ---- libreta de campo ----------------------------------------------------
    def terzaghi_from_station(self):
        """Rumbo e inmersión de Terzaghi a partir de la línea de detalle guardada en
        una estación de la libreta (datos geotécnicos de la estación)."""
        lineas = lineas_detalle(self.comments)
        if not lineas:
            messagebox.showinfo(
                "Terzaghi", "Los datos no traen ninguna estación con línea de detalle "
                            "orientada (dirección e inmersión en sus datos geotécnicos).")
            return

        def aplicar(tr, pl):
            self.v_tt.set(tr)
            self.v_tp.set(pl)
            self.v_terz.set(True)

        if len(lineas) == 1:
            aplicar(*lineas[0][1:])
            return
        win = tk.Toplevel(self)
        win.title("Línea de detalle")
        win.transient(self)
        ttk.Label(win, text="Hay varias estaciones con línea de detalle. La corrección "
                            "de Terzaghi usa\nuna sola línea: con líneas de "
                            "orientaciones distintas es solo aproximada;\nconviene "
                            "analizar cada estación por separado.",
                  foreground="#555").pack(padx=10, pady=8)
        for n, tr, pl in lineas:
            ttk.Button(win, text=f"{n}: {tr:g}/{pl:g}",
                       command=lambda tr=tr, pl=pl: (aplicar(tr, pl), win.destroy())
                       ).pack(fill="x", padx=10, pady=2)
        ttk.Button(win, text="Cancelar", command=win.destroy).pack(pady=8)
        win.grab_set()

    def open_field_mode(self):
        if getattr(self, "_field", None) is not None and self._field.winfo_exists():
            self._field.lift()
            return
        self._field = FieldMode(self)

    # ---- cálculo -----------------------------------------------------------
    def _weights(self):
        if self.v_terz.get():
            return terzaghi_weights(self.U, self._val(self.v_tt, "Rumbo línea", 0, 360),
                                    self._val(self.v_tp, "Inmersión línea", 0, 90),
                                    self._val(self.v_wmax, "Peso máximo", 1, 1000))
        return np.ones(len(self.U))

    def _rng(self):
        if self.v_fix.get():
            return np.random.default_rng(self._val(self.v_seed, "Semilla", 0))
        return np.random.default_rng()

    def _filter_params(self):
        crit = CRITERIA[self.v_crit.get()]
        if crit == "fisher":
            par = self._val(self.v_alpha, "α (Fisher)", 1e-6, 0.5)
            txt = f"criterio de Fisher, α = {par:g}"
        elif crit == "sigma":
            par = self._val(self.v_kstd, "k (σ)", 0.1, 10)
            txt = f"media + {par:g}·σ"
        else:
            par = self._val(self.v_tmax, "Ángulo máx.", 1, 90)
            txt = f"ángulo máximo {par:g}°"
        return crit, par, txt

    def calculate(self):
        if self.data is None:
            messagebox.showwarning("Sin datos", "Abre primero un fichero de datos.")
            return
        try:
            k = self._val(self.v_k, "Nº familias", 1, len(self.U))
            runs = self._val(self.v_runs, "Ejecuciones", 1, 10000)
            self.w = self._weights()
            rng = self._rng()
        except ValueError as e:
            messagebox.showwarning("Parámetros", str(e))
            return
        method = self.v_method.get()
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            sols, nvalid = solve(self.U, self.w, k, method, runs, rng)
        except Exception as e:
            messagebox.showerror("Error de cálculo", str(e))
            return
        finally:
            self.config(cursor="")
        if not sols:
            messagebox.showwarning("Sin solución",
                                   "No se obtuvo ninguna solución válida. "
                                   "Prueba con menos familias o más ejecuciones.")
            return
        self.solutions, self.nvalid = sols, nvalid
        self._set_solution_labels(method, 0, None)
        terz = (f"sí (línea {self.v_tt.get():g}/{self.v_tp.get():g}, "
                f"peso máx. {self.v_wmax.get():g})" if self.v_terz.get() else "no")
        init = ("k-means++" if method != "k-medoids" else
                "aleatoria ponderada tipo k-means++ + intercambios (SWAP)")
        init += f", semilla fija {self.v_seed.get()}" if self.v_fix.get() else ", semilla aleatoria"
        if method == MIXTURE and self.v_terz.get():
            terz += "; mezcla ajustada sin ponderar, centros y estadísticas ponderados"
        self.info = {"method": method, "k": k, "runs": runs, "nvalid": nvalid,
                     "terz": terz, "init": init}
        self.refresh_solution()

    def _set_solution_labels(self, method, sel, filtered):
        """Textos del cajetín «Solución». A la seleccionada (sel) se le añade entre
        paréntesis la d̄ filtrada, si la hay."""
        labels = []
        for i, s in enumerate(self.solutions):
            ejec = f"{s[3]}/{self.nvalid} ejec."
            if method == MIXTURE:
                labels.append(f"Solución {i + 1}  (logL = {-s[4]:.1f}, {ejec})")
            else:
                extra = (f" (filtrada = {filtered:.2f}°)"
                         if i == sel and filtered is not None else "")
                labels.append(f"Solución {i + 1}  (d̄ sin filtrar = {s[2]:.2f}°"
                              f"{extra}, {ejec})")
        self.cb_sol["values"] = labels
        self.cb_sol.current(sel)

    def refresh_solution(self):
        """Muestra la solución calculada seleccionada (sale de la edición manual)."""
        if not self.solutions or self.cb_sol.current() < 0:
            return
        self.manual, self.subset = None, None
        idx = self.cb_sol.current()
        C, lab, cost, count, _, mix = self.solutions[idx]
        thr = None
        if self.info["method"] == MIXTURE:
            filt = "componente uniforme de la mezcla (sin filtrado iterativo)"
        elif self.v_filt.get():
            try:
                crit, par, txt = self._filter_params()
            except ValueError as e:
                messagebox.showwarning("Parámetros", str(e))
                return
            C, lab, thr = refine(self.U, self.w, C, crit, par)
            filt = f"atípicos eliminados, iterativo ({txt})"
            inl = lab >= 0
            if np.any(inl):
                cost = cost_of(self.U[inl], self.w[inl], C, lab[inl])
        else:
            filt = "sin filtrar"
        self._set_solution_labels(self.info["method"], idx,
                                  cost if thr is not None else None)
        res = build_result(self.U, self.w, C, lab, cost, thr)
        self._install_result(res, None, mix, sol=idx + 1, filt=filt, count=count,
                             manual=None)

    def _install_result(self, res, index_map, mix, **info):
        """Muestra un resultado nuevo: hereda nombres y visibilidad (por índice si
        se da index_map, si no por orientación), actualiza panel, gráfico, tabla e
        informe."""
        prev = self.result
        self.result = res
        self._carry_family_cfg(prev, index_map)
        self._apply_names_to_result()
        self.edit_C = res["C"].copy()
        mixinfo = None
        if mix:
            mixinfo = dict(mix, kappa=[float(mix["kappa"][j]) for j in res["order"]])
        self.info.update(info, mix=mixinfo)
        self._build_family_panel()
        self._update_edit_status()
        self.redraw()
        self.fill_results()
        if res["n_empty"]:
            messagebox.showwarning(
                "Familias vacías",
                f"{res['n_empty']} familia(s) se han quedado sin datos y se han "
                "descartado. Revisa el nº de familias, el criterio o los polos.")

    def fill_results(self):
        self.tree.delete(*self.tree.get_children())
        for r in self.result["stats"]:
            self.tree.insert("", "end", values=(
                r["id"], r["n"], f"{r['neff']:.1f}", f"{r['pct']:.1f}",
                f"{r['dd']:.1f}", f"{r['dip']:.1f}", f"{r['sd_buz']:.1f}",
                f"{r['sd_rum']:.1f}", fmt_k(r["K"]), f"{r['aperture']:.1f}",
                fmt_f(r["cone"]), f"{r['mean_ang']:.1f}", f"{r['max_ang']:.1f}",
                fmt_f(r["thr"])))
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", build_report(self.path, self.data, self.result, self.info,
                                            self.comments))

    def redraw(self):
        self.after_idle(self._update_title)
        self._redraw()

    def _redraw(self):
        opts = {k: v.get() for k, v in self.opt.items()}
        title = os.path.basename(self.path) if self.path else "Estereograma"
        if self.result is not None:
            title += f" – {self.info['method']}, {len(self.result['C'])} familias"
        vis = None
        if self.result is not None and len(self.fam_cfg) == len(self.result["stats"]):
            vis = [{"pts": c["pts"], "pole": c["pole"], "plane": c["plane"]}
                   for c in self.fam_cfg]
        centers = None
        if self.result is not None and self.edit_C is not None and \
                len(self.edit_C) == len(self.result["stats"]):
            centers = [self._dd_dip(c) for c in self.edit_C]
        if self.manual:
            title += " (polos editados)"
        self.ax = draw_stereonet(self.fig, PROJECTIONS[self.v_proj.get()], self.data,
                                 self.result, opts, title, self.w, vis, centers,
                                 self._sizes())
        kind, style = self.ax.proj_kind, "dd" if self.v_coord.get() else "pbsd"
        self.ax.format_coord = lambda x, y: geo.cursor_text(x, y, kind, style)
        self.canvas.draw_idle()

    # ---- acerca de / licencias ---------------------------------------------
    def show_about(self):
        win = tk.Toplevel(self)
        win.title(f"Acerca de – {PROGRAM_NAME}")
        win.geometry("860x620")
        nb = ttk.Notebook(win)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        try:
            tkv = str(self.tk.call("info", "patchlevel"))
        except Exception:
            tkv = str(getattr(tk, "TkVersion", "?"))
        for titulo, texto, mono in [
                ("Acerca de", about_text(tkv), False),
                ("Licencia del programa", self._licenses_text(LICENSE_FILE), True),
                ("Licencias de terceros", self._licenses_text(LICENSES_FILE), True)]:
            fr = ttk.Frame(nb)
            nb.add(fr, text=titulo)
            t = tk.Text(fr, wrap="none" if mono else "word",
                        font=("Courier New", 9) if mono else None, padx=8, pady=8)
            sy = ttk.Scrollbar(fr, orient="vertical", command=t.yview)
            t.configure(yscrollcommand=sy.set)
            if mono:
                sx = ttk.Scrollbar(fr, orient="horizontal", command=t.xview)
                t.configure(xscrollcommand=sx.set)
                sx.pack(side="bottom", fill="x")
            sy.pack(side="right", fill="y")
            t.pack(side="left", fill="both", expand=True)
            t.insert("1.0", texto)
            t.config(state="disabled")
        ttk.Button(win, text="Cerrar", command=win.destroy).pack(pady=(0, 6))

    @staticmethod
    def _licenses_text(name):
        p = find_licenses_file(name)
        if p is None:
            extra = (" Se genera con generar_licencias.py en el entorno con el que "
                     "se construye el ejecutable." if name == LICENSES_FILE else "")
            return (f"No se encuentra el fichero {name}.\n\nDebe acompañar al "
                    "programa (junto al ejecutable o al script)." + extra)
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()

    # ---- comentarios del fichero -------------------------------------------
    def _show_comments(self, path):
        t = self.txt_com
        t.config(state="normal")
        t.delete("1.0", "end")
        if path is None:
            t.insert("1.0", "(ningún fichero abierto)")
        else:
            com = self.comments
            head = f"Fichero: {path}\n"
            if com:
                t.insert("1.0", head + f"{len(com)} línea(s) con comentarios "
                         "(nº de línea | texto tras '#'):\n\n" + "\n".join(
                             f"{n:>5} | {c}" for n, c in com))
            else:
                t.insert("1.0", head + "\nEl fichero no contiene comentarios (#).")
        t.config(state="disabled")

    # ---- familias: nombres y visibilidad -----------------------------------
    def _carry_family_cfg(self, prev, index_map=None):
        """Nueva configuración por familia: cada familia hereda nombre y
        visibilidad de la familia anterior indicada en index_map (familia nueva i
        <- anterior index_map[i]) o, si no se da, de la anterior más próxima
        (< 15°, uno a uno); si no, recibe un nombre Jn libre y todo visible."""
        new_C = self.result["C"]
        old = self.fam_cfg if (prev is not None and
                               len(self.fam_cfg) == len(prev["C"])) else []
        cfg, used = [None] * len(new_C), set()
        if old and index_map is not None:
            for i, j in enumerate(index_map):
                cfg[i] = dict(old[j])
            old = []
        for i, c in enumerate(new_C):
            if not old:
                break
            ang = ang_deg(c, prev["C"])
            for j in np.argsort(ang):
                if ang[j] >= 15.0:
                    break
                if int(j) not in used:
                    used.add(int(j))
                    cfg[i] = dict(old[j])
                    break
        taken = {c["name"] for c in cfg if c}
        for i in range(len(cfg)):
            if cfg[i] is None:
                n = i + 1
                while f"J{n}" in taken:
                    n += 1
                cfg[i] = {"name": f"J{n}", "pts": True, "pole": True, "plane": True}
                taken.add(cfg[i]["name"])
        self.fam_cfg = cfg

    def _apply_names_to_result(self):
        for r, c in zip(self.result["stats"], self.fam_cfg):
            r["id"] = c["name"]

    def _build_family_panel(self):
        for wdg in self.fam_frame.winfo_children():
            wdg.destroy()
        self.fam_vars = []
        if self.result is None or not self.fam_cfg:
            ttk.Label(self.fam_frame, text="Calcula primero las familias.",
                      foreground="#555").grid(row=0, column=0, sticky="w")
            self._style_left(self.fam_frame)
            return
        for col, txt in enumerate(["", "Nombre", "Dir.buz.", "Buz.", "Datos", "Polo",
                                   "Plano"]):
            ttk.Label(self.fam_frame, text=txt).grid(row=0, column=col, padx=1)
        for i, c in enumerate(self.fam_cfg, start=1):
            tk.Label(self.fam_frame, bg=PALETTE[(i - 1) % len(PALETTE)], width=2).grid(
                row=i, column=0, padx=1, pady=1)
            dd, dip = self._dd_dip(self.edit_C[i - 1])
            v = {"name": tk.StringVar(value=c["name"]),
                 "dd": tk.StringVar(value=f"{dd:.1f}"),
                 "dip": tk.StringVar(value=f"{dip:.1f}")}
            for col, key, wdt in [(1, "name", 11), (2, "dd", 6), (3, "dip", 5)]:
                e = ttk.Entry(self.fam_frame, textvariable=v[key], width=wdt)
                e.grid(row=i, column=col, padx=1, pady=1)
                e.bind("<Return>", lambda ev: self.apply_changes())
            for col, key in enumerate(["pts", "pole", "plane"], start=4):
                v[key] = tk.BooleanVar(value=c[key])
                ttk.Checkbutton(self.fam_frame, variable=v[key],
                                command=self._visibility_changed).grid(row=i, column=col)
            self.fam_vars.append(v)
        self._style_left(self.fam_frame)

    def _visibility_changed(self):
        for c, v in zip(self.fam_cfg, self.fam_vars):
            for key in ("pts", "pole", "plane"):
                c[key] = v[key].get()
        self.redraw()

    def set_all_visible(self, flag):
        if not self.fam_vars:
            return
        for v in self.fam_vars:
            for key in ("pts", "pole", "plane"):
                v[key].set(flag)
        self._visibility_changed()

    def apply_changes(self):
        """Aplica los nombres y las orientaciones escritas en el panel."""
        if self.result is None or not self.fam_vars:
            return
        new_C = []
        for i, v in enumerate(self.fam_vars):
            dd0, dip0 = self._dd_dip(self.edit_C[i])
            if (v["dd"].get().strip() == f"{dd0:.1f}" and
                    v["dip"].get().strip() == f"{dip0:.1f}"):
                new_C.append(self.edit_C[i])  # sin cambios: se conserva exacto
                continue
            try:
                dd = float(v["dd"].get().replace(",", "."))
                dip = float(v["dip"].get().replace(",", "."))
            except ValueError:
                messagebox.showwarning("Orientación", "Orientación no válida: "
                                       f"{v['dd'].get()}/{v['dip'].get()}")
                return
            if not (0 <= dd <= 360 and 0 <= dip <= 90):
                messagebox.showwarning("Orientación", "Dirección de buzamiento entre "
                                       "0 y 360° y buzamiento entre 0 y 90°.")
                return
            new_C.append(to_vectors(np.array([[dd, dip]]))[0])
        if not self.apply_names(redraw=False):
            return
        self.edit_C = np.array(new_C)
        self._update_edit_status()
        self.redraw()
        self.fill_results()

    def apply_names(self, redraw=True):
        if self.result is None or not self.fam_vars:
            return False
        names = []
        for i, v in enumerate(self.fam_vars):
            n = v["name"].get().strip() or f"J{i + 1}"
            names.append(n)
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            messagebox.showwarning("Nombres repetidos",
                                   "Cada familia debe tener un nombre distinto: "
                                   + ", ".join(dup))
            return False
        for c, v, n in zip(self.fam_cfg, self.fam_vars, names):
            c["name"] = n
            v["name"].set(n)
        self._apply_names_to_result()
        if redraw:
            self.redraw()
            self.fill_results()
        return True

    def reset_names(self):
        if not self.fam_vars:
            return
        for i, v in enumerate(self.fam_vars):
            v["name"].set(f"J{i + 1}")
        self.apply_names()

    # ---- ventana, desplazamiento y lupa ------------------------------------
    def _place_window(self):
        """Tamaño normal (al restaurar): WINDOW_FRACTION de la pantalla, centrada."""
        try:
            sw, sh = int(self.winfo_screenwidth()), int(self.winfo_screenheight())
            w, h = int(sw * WINDOW_FRACTION), int(sh * WINDOW_FRACTION)
            self.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
        except Exception:
            self.geometry("1400x820")
        self.minsize(800, 500)

    def _maximize(self):
        """Abre maximizada (Windows: state zoomed; Linux/X11: atributo -zoomed). Si
        el sistema no lo admite, queda con el tamaño normal centrado."""
        for f in (lambda: self.state("zoomed"),
                  lambda: self.attributes("-zoomed", True)):
            try:
                f()
                return
            except Exception:
                continue

    def _update_left_scroll(self):
        """Ajusta el lienzo del panel izquierdo al contenido y muestra la barra de
        desplazamiento solo si el contenido no cabe en altura."""
        try:
            self.lcanvas.configure(scrollregion=self.lcanvas.bbox("all"),
                                   width=self.linner.winfo_reqwidth())
            need = self.linner.winfo_reqheight() > self.lcanvas.winfo_height()
            if need and not self.lscroll.winfo_ismapped():
                self.lscroll.pack(side="right", fill="y")
            elif not need and self.lscroll.winfo_ismapped():
                self.lscroll.pack_forget()
                self.lcanvas.yview_moveto(0)
        except Exception:
            pass

    def _bind_wheel(self, on):
        """Rueda del ratón para desplazar el panel izquierdo (solo con el ratón
        encima y si hay algo que desplazar)."""
        if on:
            self.bind_all("<MouseWheel>", self._on_wheel)          # Windows/macOS
            self.bind_all("<Button-4>", lambda e: self._scroll_left(-1))  # Linux
            self.bind_all("<Button-5>", lambda e: self._scroll_left(1))
        else:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.unbind_all(seq)

    def _on_wheel(self, ev):
        self._scroll_left(-1 if ev.delta > 0 else 1)

    def _scroll_left(self, step):
        if self.lscroll.winfo_ismapped():
            self.lcanvas.yview_scroll(step, "units")

    @staticmethod
    def _font_size(font, default):
        try:
            return int(font.cget("size")) or default
        except Exception:
            return default

    @staticmethod
    def _scaled(base, zoom):
        """Tamaño de letra escalado (conserva el signo: en Tk, negativo = píxeles)."""
        v = max(1, int(round(abs(base) * zoom / 100.0)))
        return -v if base < 0 else v

    def _zoom_controls(self, parent, text, cmd):
        ttk.Label(parent, text=text).pack(side="left")
        ttk.Button(parent, text="−", width=2, command=lambda: cmd(-ZOOM_STEP)).pack(
            side="left", padx=(4, 0))
        lbl = ttk.Button(parent, text="100 %", width=6, command=lambda: cmd(0))
        lbl.pack(side="left", padx=1)
        ttk.Button(parent, text="+", width=2, command=lambda: cmd(ZOOM_STEP)).pack(
            side="left")
        return lbl

    def _style_left(self, root):
        """Aplica la fuente escalable del panel izquierdo a todos sus controles."""
        estilos = {"TLabel": "L.TLabel", "TButton": "L.TButton",
                   "TCheckbutton": "L.TCheckbutton", "TLabelframe": "L.TLabelframe",
                   "TRadiobutton": "L.TRadiobutton"}
        pila = [root]
        while pila:
            w = pila.pop()
            try:
                cls = w.winfo_class()
                if cls in estilos:
                    w.configure(style=estilos[cls])
                elif cls in ("TEntry", "TSpinbox", "TCombobox"):
                    w.configure(font=self.f_left)
                pila.extend(w.winfo_children())
            except Exception:
                continue

    def zoom_left(self, delta):
        """Lupa del panel izquierdo: delta en %, 0 = volver al 100 %."""
        z = 100 if delta == 0 else min(ZOOM_MAX, max(ZOOM_MIN, self.left_zoom + delta))
        self.left_zoom = z
        self.f_left.configure(size=self._scaled(self.f_left_base, z))
        self.lbl_left_zoom.configure(text=f"{z} %")
        self.after_idle(self._update_left_scroll)

    def zoom_results(self, delta):
        """Lupa de la pestaña de resultados (tabla e informe)."""
        self.res_zoom = 100 if delta == 0 else min(ZOOM_MAX, max(ZOOM_MIN,
                                                               self.res_zoom + delta))
        self._apply_res_zoom()

    def _apply_res_zoom(self):
        z = self.res_zoom
        self.f_res.configure(size=self._scaled(self.f_res_base, z))
        self.f_mono.configure(size=self._scaled(self.f_mono_base, z))
        try:
            ttk.Style(self).configure("R.Treeview",
                                      rowheight=int(self.f_res.metrics("linespace") * 1.3))
            for key, _, wdt in self.tree_cols:
                self.tree.column(key, width=int(wdt * z / 100))
        except Exception:
            pass
        self.lbl_res_zoom.configure(text=f"{z} %")

    # ---- tamaños de los elementos del gráfico -------------------------------
    def _sizes(self):
        """Tamaños elegidos; un valor no válido o fuera de rango usa el defecto."""
        out = {}
        for k, (_, dflt, lo, hi, _) in SIZES.items():
            try:
                v = float(self.v_size[k].get())
                out[k] = v if lo <= v <= hi else dflt
            except (tk.TclError, ValueError, TypeError):
                out[k] = dflt
        return out

    def reset_sizes(self):
        for k, v in DEFAULT_SIZES.items():
            self.v_size[k].set(v)
        self.redraw()

    # ---- edición de polos medios -------------------------------------------
    @staticmethod
    def _dd_dip(v):
        dd, dip = vec_to_dd_dip(v)
        return float(dd[0]), float(dip[0])

    def _is_edited(self):
        """True si algún polo editado difiere del mostrado en las estadísticas."""
        if self.result is None or self.edit_C is None or \
                len(self.edit_C) != len(self.result["C"]):
            return False
        cosang = np.abs(np.sum(self.edit_C * self.result["C"], axis=1))
        return bool(np.any(cosang < np.cos(np.radians(0.05))))

    def _update_edit_status(self):
        txt = ""
        if self._is_edited():
            txt = ("Polos modificados: las estadísticas aún corresponden a las "
                   "posiciones anteriores. Pulsa «Estadísticas…» o «Recalcular…».")
        elif self.manual and self.manual["mode"] == "fixed":
            txt = "Mostrando estadísticas con los polos fijados por el usuario."
        elif self.manual:
            txt = "Mostrando el resultado recalculado desde los polos editados."
        if self.subset is not None:
            txt += (f" Datos de trabajo: {int(self.subset.sum())} de {len(self.subset)}"
                    " (pulsa «Restaurar…» para volver a todos).")
        self.lbl_edit.config(text=txt.strip())

    def _filter_criterion(self):
        """(crit, par, texto) del filtrado de atípicos o (None, None, texto)."""
        if self.info.get("method") == MIXTURE:
            return None, None, "componente uniforme de la mezcla"
        if self.v_filt.get():
            return self._filter_params()
        return None, None, "sin filtrar"

    def _filter_changed(self):
        """Cambio en el filtrado: se reaplica a lo que se esté mostrando."""
        if self.manual is None:
            self.refresh_solution()
        elif self.manual["mode"] == "fixed":
            self.stats_fixed()
        else:
            self._recalc(self.manual["C0"], None)

    def stats_fixed(self):
        """Estadísticas con los polos actuales fijos (puntos reasignados al polo
        más cercano, atípicos respecto a esos polos, sin iterar)."""
        if self.result is None:
            return
        try:
            crit, par, ftxt = self._filter_criterion()
        except ValueError as e:
            messagebox.showwarning("Parámetros", str(e))
            return
        S = self.subset if self.subset is not None else np.ones(len(self.U), bool)
        C = self.edit_C.copy()
        lab_s, thr, mix = fixed_centers(self.U[S], self.w[S], C, self.info["method"],
                                        crit, par)
        lab = np.full(len(self.U), -2)
        lab[S] = lab_s
        res = build_result(self.U, self.w, C, lab, cost_of(self.U, self.w, C, lab),
                           thr, sort=False, fixed=True)
        if crit:
            ftxt = f"atípicos respecto a los polos fijados ({ftxt}), sin iterar"
        self.manual = {"mode": "fixed"}
        self._install_result(
            res, list(res["order"]), mix, filt=ftxt,
            sol=f"{self.cb_sol.current() + 1} (editada)",
            manual="polos medios fijados por el usuario; cada punto se asigna al polo "
                   "más cercano; los polos no se recalculan")

    def recalc_from_edit(self):
        """Nuevo cálculo partiendo de los polos actuales de las familias con datos
        visibles, solo con puntos no filtrados (subconjunto fijo hasta restaurar)."""
        if self.result is None:
            return
        vis_idx = [i for i, c in enumerate(self.fam_cfg) if c["pts"]]
        if not vis_idx:
            messagebox.showwarning("Sin familias", "Ninguna familia tiene sus datos "
                                   "visibles.")
            return
        lab = self.result["labels"]
        if self.subset is None:
            self.subset = lab >= 0  # se fija una vez: puntos no filtrados
        hidden = [i for i in range(len(self.fam_cfg)) if i not in vis_idx]
        self.subset = self.subset & ~np.isin(lab, hidden)
        self._recalc(self.edit_C[vis_idx], vis_idx)

    def _recalc(self, C0, vis_idx):
        try:
            crit, par, ftxt = self._filter_criterion()
        except ValueError as e:
            messagebox.showwarning("Parámetros", str(e))
            return
        S = self.subset
        if S is None or int(S.sum()) < 2 * len(C0):
            messagebox.showwarning("Datos insuficientes",
                                   "No hay datos suficientes para recalcular.")
            return
        out = recalc_from(self.U[S], self.w[S], C0, self.info["method"], crit, par)
        if out is None:
            messagebox.showwarning(
                "Sin solución", "No se obtuvo una solución válida desde esos polos "
                "(alguna familia se quedó sin datos). Prueba otras posiciones.")
            return
        C, lab_s, thr, mix = out
        lab = np.full(len(self.U), -2)
        lab[S] = lab_s
        res = build_result(self.U, self.w, C, lab, cost_of(self.U, self.w, C, lab),
                           thr, sort=False)
        if crit:
            ftxt = f"atípicos eliminados, iterativo ({ftxt})"
        imap = [vis_idx[j] for j in res["order"]] if vis_idx is not None else None
        self.manual = {"mode": "recalc", "C0": np.array(C0)}
        self._install_result(
            res, imap, mix, filt=ftxt, sol=f"{self.cb_sol.current() + 1} (editada)",
            manual=f"recalculado con {self.info['method']} partiendo de {len(C0)} "
                   "polos editados por el usuario")

    def restore_solution(self):
        if self.solutions:
            self.refresh_solution()

    # ---- arrastre con el ratón ---------------------------------------------
    def _on_press(self, ev):
        if (not self.v_drag.get() or self.result is None or self.ax is None
                or ev.inaxes is not self.ax or ev.button != 1):
            return
        best, dmin = None, 12.0  # píxeles
        for i, art in getattr(self.ax, "fam_artists", {}).items():
            if art["pole"] is None:
                continue
            x, y = art["pole"].get_data()
            px, py = self.ax.transData.transform((float(np.ravel(x)[0]),
                                                  float(np.ravel(y)[0])))
            d = float(np.hypot(px - ev.x, py - ev.y))
            if d < dmin:
                best, dmin = i, d
        self.drag, self._drag_pos = best, None

    def _on_motion(self, ev):
        if self.drag is None or ev.inaxes is not self.ax or ev.xdata is None:
            return
        kind = self.ax.proj_kind
        v = geo.unproject(ev.xdata, ev.ydata, kind)   # polo bajo el cursor
        dd, dip = (float(a[0]) for a in geo.vector_to_plane(v))
        if not (np.isfinite(dd) and np.isfinite(dip)):
            return
        self._drag_pos = (dd, dip)
        art = self.ax.fam_artists[self.drag]
        x, y = geo.project(v, kind)
        art["pole"].set_data(x, y)
        if art["label"] is not None:
            art["label"].xy = (float(x[0]), float(y[0]))
        if art["plane"] is not None:
            art["plane"].set_data(*geo.plane_xy(dd, dip, kind))
        self.canvas.draw_idle()

    def _on_release(self, ev):
        if self.drag is None:
            return
        i, pos = self.drag, self._drag_pos
        self.drag, self._drag_pos = None, None
        if pos is None:
            return
        self.edit_C[i] = to_vectors(np.array([pos]))[0]
        if i < len(self.fam_vars):
            self.fam_vars[i]["dd"].set(f"{pos[0]:.1f}")
            self.fam_vars[i]["dip"].set(f"{pos[1]:.1f}")
        self._update_edit_status()
        self.redraw()

    # ---- proyectos ------------------------------------------------------------
    @staticmethod
    def _tolist(x):
        return None if x is None else np.asarray(x).tolist()

    def _get(self, var, default=None):
        try:
            return var.get()
        except Exception:
            return default

    def _project_state(self):
        """Estado completo del programa como dict serializable en JSON (sin la
        información de guardado), o None si no hay datos."""
        if self.data is None:
            return None
        V = self._get
        sols = [{"C": self._tolist(sl[0]), "labels": self._tolist(sl[1]),
                 "cost": float(sl[2]), "count": int(sl[3]), "score": float(sl[4]),
                 "mix": None if not sl[5] else
                 {k: (self._tolist(v) if isinstance(v, np.ndarray) else v)
                  for k, v in sl[5].items()}} for sl in self.solutions]
        res = None
        if self.result is not None:
            r = self.result
            res = {"C": self._tolist(r["C"]), "labels": self._tolist(r["labels"]),
                   "thr": [x["thr"] for x in r["stats"]], "cost": float(r["cost"]),
                   "fixed": bool(r.get("fixed", False))}
        info = {k: v for k, v in self.info.items() if k != "mix"}
        mix = self.info.get("mix")
        if mix:
            info["mix"] = {k: (self._tolist(v) if isinstance(v, np.ndarray) else v)
                           for k, v in mix.items()}
        manual = None
        if self.manual:
            manual = {"mode": self.manual["mode"],
                      "C0": self._tolist(self.manual.get("C0"))}
        return {
            "datos": {"fichero": self.path, "dip_dir_dip": self._tolist(self.data),
                      "comentarios": [[int(n), c] for n, c in self.comments]},
            "calculo": {k: V(v) for k, v in [
                ("metodo", self.v_method), ("k", self.v_k), ("ejecuciones", self.v_runs),
                ("semilla_fija", self.v_fix), ("semilla", self.v_seed),
                ("filtrar", self.v_filt), ("criterio", self.v_crit),
                ("alfa", self.v_alpha), ("k_sigma", self.v_kstd),
                ("angulo_max", self.v_tmax), ("terzaghi", self.v_terz),
                ("terzaghi_rumbo", self.v_tt), ("terzaghi_inmersion", self.v_tp),
                ("terzaghi_peso_max", self.v_wmax)]},
            "pesos": self._tolist(self.w),
            "soluciones": sols, "ejecuciones_validas": int(self.nvalid),
            "solucion_seleccionada": int(self.cb_sol.current()) if sols else -1,
            "etiquetas_soluciones": [str(x) for x in (self.cb_sol["values"] or [])],
            "info": info, "resultado": res,
            "familias": [dict(c) for c in self.fam_cfg],
            "edicion": {"polos": self._tolist(self.edit_C),
                        "subconjunto": None if self.subset is None else
                        [int(i) for i in np.where(~self.subset)[0]],
                        "manual": manual, "arrastrar": bool(V(self.v_drag, False))},
            "vista": {"proyeccion": V(self.v_proj),
                      "opciones": {k: bool(V(v)) for k, v in self.opt.items()},
                      "cursor_dir_buz": bool(V(self.v_coord, True)),
                      "tamanos": self._sizes(),
                      "lupa_panel": self.left_zoom, "lupa_resultados": self.res_zoom,
                      "dpi": V(self.v_dpi), "coma_decimal": bool(V(self.v_comma, True))},
        }

    @staticmethod
    def _state_key(state):
        return None if state is None else json.dumps(state, sort_keys=True,
                                                     ensure_ascii=False)

    def _is_dirty(self):
        """Hay cambios sin guardar: el estado difiere del último guardado o
        apertura; un proyecto nuevo solo cuenta si ya tiene resultados."""
        state = self._project_state()
        if state is None:
            return False
        if self._saved_state is None:
            return self.result is not None
        return self._state_key(state) != self._saved_state

    def _update_title(self):
        try:
            name = (os.path.basename(self.project_path) if self.project_path else
                    os.path.basename(self.path) if self.path else "")
            mark = " *" if self._is_dirty() else ""
            self.title(f"{name}{mark} – {PROGRAM_NAME}" if name else
                       f"{PROGRAM_NAME} – análisis estereográfico")
        except Exception:
            pass

    def _confirm_discard(self):
        """Pregunta si guardar los cambios pendientes. False = cancelar."""
        if not self._is_dirty():
            return True
        r = messagebox.askyesnocancel(
            "Cambios sin guardar", "Hay cambios que no se han guardado en un "
            "proyecto.\n¿Quieres guardarlos antes de continuar?")
        if r is None:
            return False
        if r:
            return self.save_project()
        return True

    def _on_close(self):
        if self._confirm_discard():
            self.destroy()

    def save_project(self):
        """Guarda el proyecto (JSON). Devuelve True si se ha guardado."""
        state = self._project_state()
        if state is None:
            messagebox.showwarning("Sin datos", "Abre primero un fichero de datos.")
            return False
        ini = (os.path.basename(self.project_path) if self.project_path else
               self._default("proyecto.json"))
        p = self._ask_save(defaultextension=".json", initialfile=ini,
                           title="Guardar proyecto",
                           filetypes=[("Proyecto (JSON)", "*.json")])
        if not p:
            return False
        doc = {"formato": PROJECT_FORMAT, "version_formato": PROJECT_VERSION,
               "programa": f"{PROGRAM_NAME} {VERSION}",
               "guardado": datetime.datetime.now().isoformat(timespec="seconds"),
               **state}
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=1)
        except Exception as e:
            messagebox.showerror("Error al guardar", str(e))
            return False
        self.project_path = p
        self._saved_state = self._state_key(state)
        self.lbl_file.config(text=f"{os.path.basename(p)} (proyecto)\n"
                                  f"{len(self.data)} medidas")
        self._update_title()
        return True

    def open_project(self):
        if not self._confirm_discard():
            return
        p = self._ask_open(title="Abrir proyecto",
                           filetypes=[("Proyecto (JSON)", "*.json"), ("Todos", "*.*")])
        if not p:
            return
        try:
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
            if doc.get("formato") != PROJECT_FORMAT:
                raise ValueError("El fichero no es un proyecto de este programa.")
            if int(doc.get("version_formato", 0)) > PROJECT_VERSION:
                raise ValueError("El proyecto se guardó con una versión más reciente "
                                 "del programa.")
            self._load_state(doc)
        except Exception as e:
            messagebox.showerror("Error al abrir el proyecto", str(e))
            return
        self.project_path = p
        self._saved_state = self._state_key(self._project_state())
        self.lbl_file.config(text=f"{os.path.basename(p)} (proyecto)\n"
                                  f"{len(self.data)} medidas")
        self._update_title()

    def _load_state(self, d):
        """Restaura el estado guardado por _project_state."""
        arr = lambda x, dt=float: None if x is None else np.asarray(x, dtype=dt)
        datos = d["datos"]
        data = arr(datos["dip_dir_dip"]).reshape(-1, 2)
        # opciones de cálculo
        c = d.get("calculo", {})
        for key, var in [("metodo", self.v_method), ("k", self.v_k),
                         ("ejecuciones", self.v_runs), ("semilla_fija", self.v_fix),
                         ("semilla", self.v_seed), ("filtrar", self.v_filt),
                         ("criterio", self.v_crit), ("alfa", self.v_alpha),
                         ("k_sigma", self.v_kstd), ("angulo_max", self.v_tmax),
                         ("terzaghi", self.v_terz), ("terzaghi_rumbo", self.v_tt),
                         ("terzaghi_inmersion", self.v_tp),
                         ("terzaghi_peso_max", self.v_wmax)]:
            if key in c and c[key] is not None:
                var.set(c[key])
        self._on_method()
        # datos
        self.data, self.U = data, to_vectors(data)
        self.path = datos.get("fichero") or "proyecto"
        self.comments = [(int(n), t) for n, t in datos.get("comentarios", [])]
        w = arr(d.get("pesos"))
        self.w = w if w is not None and len(w) == len(data) else np.ones(len(data))
        # soluciones
        self.solutions = []
        for sl in d.get("soluciones", []):
            mix = sl.get("mix")
            if mix:
                mix = {k: (np.asarray(v) if isinstance(v, list) else v)
                       for k, v in mix.items()}
            self.solutions.append([arr(sl["C"]), arr(sl["labels"], int), sl["cost"],
                                   sl["count"], sl["score"], mix])
        self.nvalid = int(d.get("ejecuciones_validas", 0))
        self.info = dict(d.get("info", {}))
        # resultado mostrado
        r = d.get("resultado")
        self.result, self.fam_cfg, self.edit_C = None, [], None
        if r:
            C, lab = arr(r["C"]), arr(r["labels"], int)
            self.result = build_result(self.U, self.w, C, lab, r["cost"],
                                       np.asarray(r["thr"], float), sort=False,
                                       fixed=r.get("fixed", False))
            fam = d.get("familias", [])
            self.fam_cfg = ([dict(x) for x in fam] if len(fam) == len(C) else
                            [{"name": f"J{i + 1}", "pts": True, "pole": True,
                              "plane": True} for i in range(len(C))])
            self._apply_names_to_result()
            e = d.get("edicion", {})
            pol = arr(e.get("polos"))
            self.edit_C = pol if pol is not None and pol.shape == C.shape else C.copy()
            exc = e.get("subconjunto")
            self.subset = None
            if exc is not None:
                self.subset = np.ones(len(data), bool)
                self.subset[np.asarray(exc, int)] = False
            m = e.get("manual")
            self.manual = None
            if m:
                self.manual = {"mode": m["mode"]}
                if m.get("C0") is not None:
                    self.manual["C0"] = arr(m["C0"])
            self.v_drag.set(bool(e.get("arrastrar", False)))
        else:
            self.subset, self.manual = None, None
        # cajetín de soluciones
        sel = int(d.get("solucion_seleccionada", -1))
        etiq = d.get("etiquetas_soluciones") or []
        if self.solutions and 0 <= sel < len(self.solutions) and \
                len(etiq) == len(self.solutions):
            self.cb_sol["values"] = etiq
            self.cb_sol.current(sel)
        elif self.solutions and 0 <= sel < len(self.solutions):
            filtered = None
            if self.result is not None and not self.manual and \
                    any(np.isfinite(x["thr"]) for x in self.result["stats"]):
                filtered = self.result["cost"]
            self._set_solution_labels(self.info.get("method", ""), sel, filtered)
        else:
            self.cb_sol.set("")
            self.cb_sol["values"] = []
        # vista
        v = d.get("vista", {})
        if v.get("proyeccion") in PROJECTIONS:
            self.v_proj.set(v["proyeccion"])
        for k, val in v.get("opciones", {}).items():
            if k in self.opt:
                self.opt[k].set(bool(val))
        self.v_coord.set(bool(v.get("cursor_dir_buz", True)))
        for k, val in v.get("tamanos", {}).items():
            if k in self.v_size:
                self.v_size[k].set(val)
        if "dpi" in v:
            self.v_dpi.set(v["dpi"])
        self.v_comma.set(bool(v.get("coma_decimal", True)))
        z = int(v.get("lupa_panel", 100))
        self.zoom_left(0)              # vuelve al 100 %
        if z != 100:
            self.zoom_left(z - 100)    # y aplica la lupa guardada
        self.res_zoom = int(v.get("lupa_resultados", 100))
        self._apply_res_zoom()
        # interfaz
        self._build_family_panel()
        self._update_edit_status()
        self._show_comments(self.path)
        self.tree.delete(*self.tree.get_children())
        self.txt.delete("1.0", "end")
        if self.result is not None:
            self.fill_results()
        self.redraw()

    # ---- ayuda para elegir k ----------------------------------------------
    def k_helper(self):
        if self.data is None:
            messagebox.showwarning("Sin datos", "Abre primero un fichero de datos.")
            return
        win = tk.Toplevel(self)
        win.title("Ayuda para elegir el número de familias")
        win.geometry("900x560")
        v_kmax = tk.IntVar(value=8)
        state = {"best": None}
        top = ttk.Frame(win, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="k máximo").pack(side="left")
        ttk.Spinbox(top, from_=3, to=15, textvariable=v_kmax, width=5).pack(
            side="left", padx=4)
        lbl = ttk.Label(top, text="")
        fig = Figure(figsize=(9, 4.2), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=win)

        def compute():
            try:
                kmax = min(self._val(v_kmax, "k máximo", 2, 50), len(self.U) - 1)
                w, rng = self._weights(), self._rng()
                runs = min(self._val(self.v_runs, "Ejecuciones", 1, 10000), 15)
            except ValueError as e:
                messagebox.showwarning("Parámetros", str(e), parent=win)
                return
            ks = list(range(2, kmax + 1))
            method = self.v_method.get()
            n = len(self.U)
            sub = np.arange(n) if n <= 3000 else np.sort(rng.choice(n, 3000, replace=False))
            Us = self.U[sub]
            D = np.degrees(np.arccos(np.clip(np.abs(Us @ Us.T), 0, 1)))
            costs, sils, bics = [], [], []
            mix = method == MIXTURE
            win.config(cursor="watch")
            win.update_idletasks()
            try:
                for k in ks:
                    sols, _ = solve(self.U, w, k, method, runs, rng)
                    if not sols:
                        costs.append(np.nan)
                        sils.append(np.nan)
                        bics.append(np.nan)
                        continue
                    C, lab, cost = sols[0][:3]
                    costs.append(cost)
                    lab_s = assign(Us, C)  # silueta con todos los puntos asignados
                    sils.append(silhouette(D, lab_s, k) if len(np.unique(lab_s)) == k
                                else np.nan)
                    bics.append(sols[0][5]["bic"] if mix else np.nan)
            finally:
                win.config(cursor="")
            fig.clear()
            nc = 3 if mix else 2
            a1, a2 = fig.add_subplot(1, nc, 1), fig.add_subplot(1, nc, 2)
            if mix:
                a3 = fig.add_subplot(1, nc, 3)
                a3.plot(ks, bics, "^-", color="tab:green")
                a3.set(title="BIC (mezcla de Fisher)", xlabel="k")
                a3.text(0.5, -0.22, "Cuanto más bajo, mejor", transform=a3.transAxes,
                        ha="center", fontsize=8, color="0.4")
            a1.plot(ks, costs, "o-")
            a1.set(title="Distancia angular media (°)", xlabel="k")
            a1.text(0.5, -0.22, "Busca el 'codo' de la curva", transform=a1.transAxes,
                    ha="center", fontsize=8, color="0.4")
            a2.plot(ks, sils, "s-", color="tab:red")
            a2.set(title="Índice de silueta", xlabel="k")
            a2.text(0.5, -0.22, "Cuanto más alto, mejor separadas", transform=a2.transAxes,
                    ha="center", fontsize=8, color="0.4")
            if mix and np.any(np.isfinite(bics)):
                best = ks[int(np.nanargmin(bics))]
                state["best"] = best
                a3.axvline(best, ls="--", color="0.5")
                lbl.config(text=f"   k sugerido por BIC: {best}")
            elif np.any(np.isfinite(sils)):
                best = ks[int(np.nanargmax(sils))]
                state["best"] = best
                a2.axvline(best, ls="--", color="0.5")
                lbl.config(text=f"   k sugerido por silueta: {best}")
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            canvas.draw_idle()

        def apply_k():
            if state["best"]:
                self.v_k.set(state["best"])
                win.destroy()

        ttk.Button(top, text="Calcular", command=compute).pack(side="left", padx=6)
        ttk.Button(top, text="Usar k sugerido", command=apply_k).pack(side="left")
        lbl.pack(side="left")
        NavigationToolbar2Tk(canvas, win).update()
        nota = ttk.Label(win, foreground="#555", wraplength=860, text=(
            "La distancia media siempre baja al aumentar k: no la uses sola. Combínala "
            "con el índice de silueta y, sobre todo, con el criterio geológico "
            "(familias con sentido estructural y suficientes datos)."))
        nota.pack(side="bottom", fill="x", padx=8, pady=4)
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---- guardado ----------------------------------------------------------
    def _need_result(self):
        if self.result is None:
            messagebox.showwarning("Sin resultados", "Calcula primero las familias.")
            return False
        return True

    def _num(self, x, nd=1):
        if not np.isfinite(x):
            return "inf" if np.isinf(x) else ""
        s = f"{x:.{nd}f}"
        return s.replace(".", ",") if self.v_comma.get() else s

    def _default(self, suffix):
        base = os.path.splitext(os.path.basename(self.path))[0] if self.path else "discontinuidades"
        return f"{base}_{suffix}"

    def save_figure(self, path=None):
        if self.data is None:
            return
        try:
            dpi = self._val(self.v_dpi, "DPI", 50, 2400)
        except ValueError as e:
            messagebox.showwarning("Parámetros", str(e))
            return
        path = path or self._ask_save(
            defaultextension=".png", initialfile=self._default("estereograma"),
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg"),
                       ("JPEG", "*.jpg")])
        if path:
            self.fig.savefig(path, dpi=dpi, bbox_inches="tight")

    def save_stats(self, path=None):
        if not self._need_result():
            return
        path = path or self._ask_save(
            defaultextension=".csv", initialfile=self._default("familias"),
            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["familia", "n", "n_efectivo", "porcentaje", "dip_dir", "dip",
                        "sd_buzamiento", "sd_rumbo", "K_fisher", "apertura_81_sqrtK",
                        "cono95", "dist_media", "dist_max", "umbral_atipicos"])
            for r in self.result["stats"]:
                w.writerow([r["id"], r["n"], self._num(r["neff"]), self._num(r["pct"]),
                            self._num(r["dd"]), self._num(r["dip"]),
                            self._num(r["sd_buz"]), self._num(r["sd_rum"]),
                            self._num(r["K"]), self._num(r["aperture"]),
                            self._num(r["cone"]), self._num(r["mean_ang"]),
                            self._num(r["max_ang"]), self._num(r["thr"])])

    def save_assigned(self, path=None):
        if not self._need_result():
            return
        path = path or self._ask_save(
            defaultextension=".csv", initialfile=self._default("datos_familias"),
            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerows(assigned_rows(self.data, self.result, self.w, self.comments,
                                      self._num))

    def save_orient(self, path=None):
        """Orientaciones de las familias: 'dipdir dip' por línea, punto decimal,
        sin cabecera (fácil de pegar/importar en otros programas)."""
        if not self._need_result():
            return
        path = path or self._ask_save(
            defaultextension=".txt", initialfile=self._default("orientaciones"),
            filetypes=[("Texto", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                for r in self.result["stats"]:
                    f.write(f"{r['dd']:06.2f} {r['dip']:05.2f}\n")

    def save_report(self, path=None):
        if not self._need_result():
            return
        path = path or self._ask_save(
            defaultextension=".txt", initialfile=self._default("informe"),
            filetypes=[("Texto", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(build_report(self.path, self.data, self.result, self.info,
                                     self.comments))

    def save_all(self):
        if not self._need_result():
            return
        folder = self._ask_dir(title="Carpeta de destino")
        if not folder:
            return
        j = lambda s: os.path.join(folder, self._default(s))
        self.save_figure(j("estereograma.png"))
        self.save_figure(j("estereograma.pdf"))
        self.save_stats(j("familias.csv"))
        self.save_assigned(j("datos_familias.csv"))
        self.save_orient(j("orientaciones.txt"))
        self.save_report(j("informe.txt"))
        messagebox.showinfo("Guardado", f"Archivos guardados en:\n{folder}")


if __name__ == "__main__":
    App().mainloop()
