# CLAUDE.md

Instrucciones para Claude (y cualquier colaborador) en este repositorio.

## Qué es

Programa de escritorio (Python + Tkinter) para identificar **familias de
discontinuidades** a partir de medidas de campo (dirección de buzamiento / buzamiento)
y analizarlas en proyección estereográfica: agrupación de datos axiales, estadística de
Fisher, corrección de Terzaghi, filtrado de atípicos, edición manual de familias,
libreta de campo y descripción geotécnica ISRM.
Herramienta docente y de investigación. Autor: Fernando García Bastante
(CINTECX, Universidade de Vigo · GESSMin · Escola de Enxeñaría de Minas e Enerxía).

## Idioma y estilo

- Todo en **español**: interfaz, mensajes, informe, README, comentarios, commits y PR.
- Coma decimal en la interfaz. Los CSV pueden llevar coma decimal opcional para Excel
  en español; los ficheros de datos admiten `;` con coma decimal.
- Terminología del programa y del README: dirección de buzamiento, buzamiento, polo,
  K de Fisher, cono del 95 %, apertura 81/√K, atípicos, corrección de Terzaghi, clases ISRM.
- Mensajes de commit breves, en español, que digan qué cambia.
- Trabaja en una rama y abre un pull request en español con una sección «Pruebas»;
  no hagas push directo a `main`. La fusión la hace el autor.

## Arquitectura (no romper)

| Fichero | Papel | Dependencias |
|---|---|---|
| `familias_core.py` | Núcleo de cálculo: lectura de datos, agrupación, atípicos, estadística, informe, libreta e ISRM | solo numpy |
| `familias_geometria.py` | Geometría de la proyección (Schmidt/Wulff), redes, contornos | solo numpy |
| `familias_mpl.py` | Dibujo del estereograma | matplotlib |
| `familias_discontinuidades.py` | Interfaz de escritorio | Tkinter, matplotlib |
| `ejemplo_core.py` | Flujo completo sin interfaz (`python ejemplo_core.py datos.txt 3`) | numpy, matplotlib |

- **El núcleo no puede importar Tkinter ni matplotlib**: está pensado para servir a
  otras interfaces (p. ej. una app Android). `familias_core.py` y `familias_geometria.py`
  deben seguir importándose en un Python sin Tk.
- La interfaz hace `from familias_core import *`: el `__all__` del final de
  `familias_core.py` exporta todo salvo `datetime`, `os` y `np`. Si añades módulos
  importados al núcleo, exclúyelos ahí.
- **Semillas:** todo lo aleatorio recibe un `np.random.default_rng(...)`. La interfaz usa
  semilla fija (42 por defecto) si se marca; el banco de pruebas usa `SEMILLA = 2026`.
  No uses `np.random` global ni `random` en el núcleo.
- Los tres métodos (`"k-means esférico"`, `MIXTURE` = `"mezcla de Fisher (EM)"`,
  `"k-medoids"`) se identifican por su nombre en texto: lo usan la interfaz, el
  proyecto JSON, el informe y las pruebas. No los renombres.
- **Compatibilidad de ficheros:**
  - Proyecto JSON: `PROJECT_FORMAT` y `PROJECT_VERSION` en `familias_core.py`. Si
    cambias la estructura, sube `PROJECT_VERSION` y sigue leyendo los proyectos antiguos.
  - Libreta de campo (texto con comentarios `# ESTACION | …` y `isrm: …`): las
    versiones 1.0 deben poder leerla sin error. No cambies el significado de las claves
    existentes (`d`, `p`, `t`, `ap`, `rug`, `jrc`, `rel`, `er`, `alt`, `res`, `agua`, `geo: …`).
- Las clases ISRM y las correlaciones (Tse y Cruden para el JRC, Priest y Hudson para
  el RQD, Jn del sistema Q, Jv) siguen las publicaciones citadas en las fichas del
  programa: no cambies umbrales ni fórmulas sin que el autor lo pida.

## Pruebas

Requieren Python 3.11 o 3.12 con numpy y matplotlib (Tkinter es opcional) (`pip install numpy
matplotlib pytest`).

```bash
pytest test_familias_discontinuidades.py              # niveles 1 y 2 (40 casos), ~2 min
python test_familias_discontinuidades.py              # 100 casos: informe_test.md y CSV
python test_familias_discontinuidades.py --datos      # además, datos_simulados/
python test_familias_discontinuidades.py --solo-datos # solo los datos simulados
```

- Ejecuta `pytest` antes de proponer cualquier cambio en el núcleo. Si cambias la
  agrupación, el filtrado o la estadística, ejecuta también los 100 casos y compara
  el compendio de `informe_test.md` antes y después; resume la diferencia en el PR.
- Los casos son sintéticos (distribución de Fisher con orientación, K y tamaño
  conocidos) y reproducibles con `SEMILLA = 2026`. No cambies la semilla, los umbrales
  de `test_nivel_facil` (todos correctos) y `test_nivel_moderado` (≥ 18 de 20 y ningún
  fallo) ni la generación de casos para que una prueba pase.
- Los ficheros que genera el banco (`informe_test.md`, `resultados_test.csv`,
  `casos_simulados.csv`, `datos_simulados/`) no se suben al repositorio.
- CI: `.github/workflows/pruebas.yml` lo repite en cada PR, en cada push a `main` y a
  mano, con Python 3.11 y 3.12. Comprueba también que `familias_core.py` y
  `familias_geometria.py` se importan sin cargar Tkinter ni matplotlib.
- Notas para sesiones en la nube:
  - Sin Tkinter, el banco sustituye `tkinter` por módulos vacíos (cualquier nombre que
    se pida es `object`) y funciona igual. Si una clase nueva de la interfaz necesita
    algo más al importarse, amplía el sustituto en lugar de saltarte la prueba.
  - Sin pantalla, no abras la interfaz; prueba el núcleo con `ejemplo_core.py`.

## Compilación y publicación

- `.github/workflows/build.yml` («Compilar escritorio (Nuitka, Linux y Windows)»), a mano:
  compila con Nuitka un único `.exe` y `.bin`, con `LICENSE.txt`,
  `LICENCIAS_TERCEROS.txt` e `icono.png` dentro. Usa Python 3.11.
- `.github/workflows/publicar.yml` («Publicar release del escritorio»), a mano: toma los
  artefactos de un run de compilación (`run_id`) y crea la release `v<versión>` sin
  recompilar. Con `reemplazar` marcado, sustituye los ficheros de esa release, que
  ya debe existir, sin cambiar su etiqueta, título, notas ni fecha.
- `generar_licencias.py` crea `LICENCIAS_TERCEROS.txt`; en Linux se ejecuta otra vez con
  `--sistema dist/familias_discontinuidades.dist` tras compilar. Si añades una
  dependencia, comprueba que sus licencias entran en ese fichero.
- **Al cambiar de versión**, actualiza a la vez `VERSION` en `familias_core.py`,
  `version` y `date-released` en `CITATION.cff` y la versión de la cita y del BibTeX en
  el `README.md`. `build.yml` toma la versión del ejecutable de Windows
  (`--file-version`) de `VERSION`, así que no hay que tocarlo.
- No lances compilaciones ni publiques releases: lo hace el autor.

## Licencia y créditos

- PolyForm Noncommercial 1.0.0 (`LICENSE.txt`). Cada fichero `.py` lleva en su cabecera
  la licencia y la línea `Required Notice:`; mantenla en los ficheros nuevos.
- En licencias, créditos y citas va el nombre completo, Fernando García Bastante, con
  ORCID 0000-0003-1974-1549; `FGBASTANTE` es el usuario de GitHub. Hoy `LICENSE.txt`,
  las cabeceras, los workflows y el README dicen «© 2026 FGBASTANTE»: cambiarlo es
  decisión del autor.
- Aún no hay DOI de Zenodo.

## Documentación

- `README.md`: encabezado común de las apps del autor (icono, título, lema
  «Herramienta docente y de investigación», autoría con ORCID y afiliación), sección
  «Cómo citar» con cita y BibTeX, y la tabla del contenido del repositorio: si añades
  o quitas ficheros, actualízala.
- Capturas del README en `docs/img/`.
- `CITATION.cff`: CFF 1.2.0; valídalo con el esquema oficial si lo cambias.
