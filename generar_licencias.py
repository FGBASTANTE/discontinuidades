"""
Genera LICENCIAS_TERCEROS.txt para familias_discontinuidades.py
===============================================================
Recoge las licencias de los componentes de terceros que Nuitka incluye en el
ejecutable. Debe ejecutarse en el MISMO entorno con el que se genera el ejecutable:

    python generar_licencias.py

Funciona con entornos pip/venv y con entornos conda:
  - Paquetes de Python instalados con pip: los ficheros de licencia de su
    carpeta .dist-info (solo numpy, matplotlib y sus dependencias).
  - Entornos conda: todos los paquetes del entorno (excepto las herramientas de
    construcción), con los textos de pkgs/<paquete>/info/licenses. En un entorno
    limpio esto coincide con lo que acaba dentro del ejecutable; si incluye algún
    componente de más, no es un problema (sobra un texto, no falta).
  - Python y Tcl/Tk: su LICENSE.txt / license.terms si se encuentran.
  - Carpeta licencias_extra/ (junto a este script): textos que no vienen en los
    paquetes instalados (componentes incluidos dentro de matplotlib: AGG,
    FreeType, Qhull, fuentes… y Tcl/Tk como reserva).
  - Nuitka: su biblioteca de ejecución, compilada dentro del ejecutable, es
    AGPL-3.0 con la «Nuitka Runtime Library Exception», que permite distribuir el
    ejecutable con cualquier licencia; se incluyen ese aviso y las licencias de
    zlib y zstd (descompresores del modo onefile).

En Linux, Nuitka copia además bibliotecas del sistema (Tcl/Tk, X11, fontconfig…).
Después de compilar, vuelve a ejecutarlo indicando la carpeta .dist que deja Nuitka
para añadir sus licencias (las toma de /usr/share/doc/<paquete>/copyright):

    python generar_licencias.py --sistema dist/familias_discontinuidades.dist

Revisa el resultado antes de distribuir: si algún paquete aparece como «texto no
encontrado», añade su licencia a licencias_extra/<paquete>/.

Copyright (c) 2026 FGBASTANTE
Licencia: PolyForm Noncommercial License 1.0.0 (ver LICENSE.txt)
https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright (c) 2026 FGBASTANTE
"""

import argparse
import datetime
import glob
import subprocess
import importlib.metadata as md
import json
import os
import platform
import re
import sys

SALIDA = "LICENCIAS_TERCEROS.txt"
PROGRAMA = "Familias de discontinuidades"
COPYRIGHT = "© 2026 FGBASTANTE"
RAICES = ["numpy", "matplotlib"]
# herramientas de construcción o del entorno que no van dentro del ejecutable
EXCLUIR = {"nuitka", "ordered-set", "zstandard", "imageio", "toml",
           "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile",
           "pywin32-ctypes", "macholib", "pip", "setuptools", "wheel",
           "importlib-metadata", "zipp", "pip-licenses", "prettytable", "wcwidth",
           "tomli", "conda", "conda-package-handling", "mamba", "libmamba",
           "kmedoids", "pytest", "pluggy", "iniconfig", "colorama", "exceptiongroup"}
# nombre legible de la licencia cuando el paquete no la declara bien en sus metadatos
NOMBRE_LIC = {"matplotlib": "Matplotlib License (basada en la PSF)",
              "kiwisolver": "BSD-3-Clause", "cycler": "BSD-3-Clause",
              "python-dateutil": "Apache-2.0 o BSD-3-Clause",
              "numpy": "BSD-3-Clause (y licencias permisivas de componentes incluidos)"}
PATRON_LIC = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|COPYRIGHT|\.TERMS$)", re.I)
BASE = os.path.dirname(os.path.abspath(__file__))
SEP = "=" * 79


def norm(nombre):
    return re.sub(r"[-_.]+", "-", nombre).lower()


def leer(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def licencia_pip(dist):
    m = dist.metadata
    if norm(m["Name"]) in NOMBRE_LIC:
        return NOMBRE_LIC[norm(m["Name"])]
    lic = m.get("License-Expression") or ""
    if not lic:
        lic = (m.get("License") or "").strip().splitlines()[0][:80] if m.get("License") else ""
    clas = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or [])
            if c.startswith("License")]
    if clas and (not lic or len(lic) > 60 or "copyright" in lic.lower()
                 or not re.search(r"[A-Za-z]", lic)):
        lic = "; ".join(clas)
    return lic or "ver texto"


def dependencias_pip(raices):
    """Cierre de dependencias (sin extras) de los paquetes raíz."""
    vistos, pila = {}, list(raices)
    while pila:
        n = norm(pila.pop())
        if n in vistos or n in EXCLUIR:
            continue
        try:
            d = md.distribution(n)
        except md.PackageNotFoundError:
            continue
        vistos[n] = d
        for r in d.requires or []:
            if "extra ==" in r:
                continue
            pila.append(re.split(r"[ ;<>=!~(\[]", r.strip())[0])
    return vistos


def textos_pip(dist):
    out = []
    for f in dist.files or []:
        if PATRON_LIC.search(os.path.basename(str(f))):
            p = dist.locate_file(f)
            if os.path.isfile(p):
                out.append((str(f), leer(p)))
    return out


def paquetes_conda(prefijo):
    meta = os.path.join(prefijo, "conda-meta")
    if not os.path.isdir(meta):
        return None
    out = {}
    for js in glob.glob(os.path.join(meta, "*.json")):
        try:
            with open(js, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        n = norm(d.get("name", ""))
        if not n or n in EXCLUIR or n.startswith(("conda", "mamba", "_")):
            continue
        carpeta = d.get("extracted_package_dir") or (d.get("link") or {}).get("source", "")
        textos = []
        lic_dir = os.path.join(carpeta, "info", "licenses") if carpeta else ""
        if lic_dir and os.path.isdir(lic_dir):
            for raiz, _, ficheros in os.walk(lic_dir):
                for fi in sorted(ficheros):
                    p = os.path.join(raiz, fi)
                    textos.append((os.path.relpath(p, lic_dir), leer(p)))
        out[n] = {"nombre": d.get("name"), "version": d.get("version", ""),
                  "licencia": d.get("license", "") or "ver texto", "textos": textos}
    return out


def python_y_tcl():
    """Licencias de Python y Tcl/Tk en instalaciones python.org / sistema."""
    comps = []
    cand = [os.path.join(sys.base_prefix, "LICENSE.txt"),
            os.path.join(sys.base_prefix, "LICENSE"),
            *glob.glob(os.path.join(sys.base_prefix, "lib", "python3*", "LICENSE.txt"))]
    for p in cand:
        if os.path.isfile(p):
            comps.append(("Python", platform.python_version(), "PSF-2.0",
                          [(os.path.basename(p), leer(p))]))
            break
    tcl = []
    for p in glob.glob(os.path.join(sys.base_prefix, "tcl", "t*8*", "license.terms")):
        tcl.append((os.path.relpath(p, sys.base_prefix), leer(p)))
    if tcl:
        comps.append(("Tcl/Tk", "", "TCL (estilo BSD)", tcl))
    return comps


def extras():
    comps = []
    raiz = os.path.join(BASE, "licencias_extra")
    titulos = {"matplotlib": ("matplotlib – componentes incluidos (AGG, FreeType, "
                              "Qhull, fuentes BaKoMa/STIX/AMS/Courier 10, ColorBrewer…)",
                              "varias (permisivas)"),
               "tcl-tk": ("Tcl/Tk", "TCL (estilo BSD)")}
    if not os.path.isdir(raiz):
        return comps
    for sub in sorted(os.listdir(raiz)):
        d = os.path.join(raiz, sub)
        if not os.path.isdir(d):
            continue
        textos = [(fi, leer(os.path.join(d, fi))) for fi in sorted(os.listdir(d))
                  if os.path.isfile(os.path.join(d, fi))]
        titulo, lic = titulos.get(sub, (sub, "ver texto"))
        comps.append((titulo, "", lic, textos))
    return comps


def nuitka_runtime():
    """Biblioteca de ejecución de Nuitka y código que incluye en el ejecutable."""
    try:
        d = md.distribution("nuitka")
    except md.PackageNotFoundError:
        print("AVISO: Nuitka no está instalado en este entorno; no se incluye su "
              "aviso de licencia.")
        return []
    textos = []
    for f in d.files or []:
        nf = str(f).replace("\\", "/")
        if nf.endswith(("licenses/NOTICE.txt", "licenses/LICENSE-RUNTIME.txt",
                        "inline_copy/zlib/LICENSE", "inline_copy/zstd/LICENSE.txt")):
            p = d.locate_file(f)
            if os.path.isfile(p):
                textos.append((nf.split("nuitka/build/")[-1], leer(p)))
    textos.append(("AGPL-3.0", "Texto de la GNU Affero General Public License v3, "
                   "a la que se añade la excepción anterior:\n"
                   "https://www.gnu.org/licenses/agpl-3.0.txt"))
    return [("Nuitka – biblioteca de ejecución compilada en el ejecutable "
             "(incluye zlib y zstd)", d.version,
             "AGPL-3.0 con Nuitka Runtime Library Exception 1.0 (permite cualquier "
             "licencia para el ejecutable); zlib: Zlib; zstd: BSD-3-Clause",
             textos)]


def bibliotecas_sistema(carpeta):
    """Linux: paquetes del sistema (dpkg) de los que proceden las bibliotecas .so
    que Nuitka ha copiado en la carpeta .dist, con su fichero de copyright."""
    libs = set()
    for raiz, _, ficheros in os.walk(carpeta):
        for fi in ficheros:
            if re.search(r"\.so(\.|$)", fi):
                libs.add(fi)
    paquetes, sin_origen = {}, []
    for lib in sorted(libs):
        try:
            r = subprocess.run(["dpkg", "-S", lib], capture_output=True, text=True)
        except FileNotFoundError:
            print("AVISO: dpkg no disponible; no se identifican bibliotecas del sistema.")
            return []
        pk = None
        for linea in r.stdout.splitlines():
            nombre, _, ruta = linea.partition(": ")
            if ruta.strip().endswith("/" + lib):
                pk = nombre.split(":")[0].strip()
                break
        if pk:
            paquetes.setdefault(pk, []).append(lib)
        else:
            sin_origen.append(lib)
    comps = []
    for pk, ls in sorted(paquetes.items()):
        ver = subprocess.run(["dpkg-query", "-W", "-f=${Version}", pk],
                             capture_output=True, text=True).stdout.strip()
        cp = f"/usr/share/doc/{pk}/copyright"
        textos = [(cp, leer(cp))] if os.path.isfile(cp) else []
        comps.append((f"{pk} (biblioteca del sistema: {', '.join(ls)})", ver,
                      "ver texto (copyright de Debian/Ubuntu)", textos))
    if sin_origen:
        print("Bibliotecas sin paquete del sistema (de Python o de los paquetes de "
              "Python, ya cubiertas por sus licencias):", ", ".join(sin_origen))
    return comps


def main():
    ap = argparse.ArgumentParser(description="Genera LICENCIAS_TERCEROS.txt")
    ap.add_argument("--sistema", metavar="CARPETA_DIST",
                    help="Linux: carpeta .dist de Nuitka para añadir las licencias "
                         "de las bibliotecas del sistema que incluye")
    args = ap.parse_args()
    comps = []          # (nombre, versión, licencia, [(fichero, texto)])
    conda = paquetes_conda(sys.prefix)
    pip = dependencias_pip(RAICES)
    if conda is not None:
        for n, d in sorted(conda.items()):
            textos = d["textos"]
            if not textos and n in pip:  # reserva: dist-info del paquete de Python
                textos = textos_pip(pip[n])
            comps.append((d["nombre"], d["version"], d["licencia"], textos))
        for n, dist in sorted(pip.items()):  # instalados con pip dentro de conda
            if n not in conda:
                comps.append((dist.metadata["Name"], dist.version, licencia_pip(dist),
                              textos_pip(dist)))
    else:
        for n, dist in sorted(pip.items()):
            comps.append((dist.metadata["Name"], dist.version, licencia_pip(dist),
                          textos_pip(dist)))
        comps += python_y_tcl()
    nombres = {norm(c[0]) for c in comps}
    for c in extras():
        if c[0] == "Tcl/Tk" and ({"tk", "tcl", "tcl-tk"} & nombres or
                                 any(x[0] == "Tcl/Tk" for x in comps)):
            continue  # ya incluido desde el entorno
        comps.append(c)
    comps += nuitka_runtime()
    if args.sistema:
        comps += bibliotecas_sistema(args.sistema)

    L = ["LICENCIAS DE TERCEROS", SEP, "",
         f"{PROGRAMA} – {COPYRIGHT}", "",
         "Este programa incluye los componentes de software de terceros que se "
         "indican abajo.", "Cada uno se distribuye bajo su propia licencia, cuyo "
         "texto completo se reproduce en este fichero.",
         "Las licencias de terceros no se aplican al código propio del programa, que "
         "se distribuye bajo la", "PolyForm Noncommercial License 1.0.0 (LICENSE.txt).",
         "",
         f"Generado el {datetime.date.today():%d/%m/%Y} con Python "
         f"{platform.python_version()} ({'entorno conda' if conda is not None else 'entorno pip'}).",
         "", "RESUMEN", "-" * 7]
    for nombre, ver, lic, _ in comps:
        L.append(f"  - {nombre}" + (f" {ver}" if ver else "") + f": {lic}")
    faltan = [c[0] for c in comps if not c[3]]
    L += ["", SEP, "TEXTOS COMPLETOS DE LAS LICENCIAS", SEP]
    for nombre, ver, lic, textos in comps:
        L += ["", SEP, f"{nombre} {ver}".strip(), f"Licencia: {lic}", SEP]
        if not textos:
            L.append("(texto no encontrado en el entorno: añádelo en "
                     "licencias_extra/ antes de distribuir)")
        for fi, txt in textos:
            L += ["", f"--- {fi} ---", "", txt]
    with open(os.path.join(BASE, SALIDA), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"{SALIDA}: {len(comps)} componentes")
    if faltan:
        print("ATENCIÓN, sin texto de licencia:", ", ".join(faltan))


if __name__ == "__main__":
    main()
