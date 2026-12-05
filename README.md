# Familias de discontinuidades

Programa de escritorio para identificar **familias de discontinuidades** a partir de
medidas de campo (dirección de buzamiento / buzamiento) y analizarlas en
**proyección estereográfica**: agrupación automática, estadística de Fisher,
corrección de Terzaghi, filtrado de atípicos y edición manual de las familias.

![Ventana principal](docs/img/principal.png)

## Características principales

- Lectura de ficheros de texto con dos columnas (dirección de buzamiento, buzamiento).
- Tres métodos de agrupación de datos axiales:
  - **k-means esférico** (inicialización k-means++, semilla opcional);
  - **mezcla de distribuciones de Fisher** (EM) con componente uniforme de ruido;
  - **k-medoids** ponderado (implementación propia).
- Ayuda para elegir el número de familias (distancia media, índice de silueta y BIC).
- Varias ejecuciones con soluciones ordenadas por calidad y **estabilidad** (nº de
  ejecuciones que llegan a cada solución).
- **Filtrado iterativo de atípicos**: criterio de Fisher (probabilidad α), media + k·σ
  o ángulo máximo.
- **Corrección de Terzaghi** opcional por sesgo de muestreo (scanline o sondeo).
- Estadísticas por familia: orientación media, dispersión según buzamiento y rumbo,
  K de Fisher, apertura, cono de confianza del 95 %, nº efectivo de datos.
- Familias con **nombre propio**, visibilidad independiente de datos, polo medio y
  plano, y **edición manual de los polos medios** (arrastrando o por teclado).
- Proyección de Schmidt (igual área) o Wulff (igual ángulo), contornos de densidad y
  **tamaño ajustable** de cada elemento del gráfico.
- Exportación del gráfico (PNG, PDF, SVG, JPG), estadísticas y datos clasificados
  (CSV), orientaciones de las familias (TXT) e informe (TXT).
- **Libreta de campo** a pantalla completa (tableta): ruedas por cifras, tipo de
  estructura, estaciones, guardado automático, edición de medidas y paso de la
  selección al análisis.
- **Descripción geotécnica ISRM** de cada discontinuidad con una plantilla de un
  toque, datos geotécnicos de la estación, **resumen por familia** (espaciado real,
  valores más frecuentes) y **cierre de estación** (λ, RQD, Jn, Jv).

## Instalación y ejecución

### Desde el código fuente

Requiere Python 3.11 o 3.12 con Tkinter (incluido en el instalador de python.org;
en Linux, paquete `python3-tk`).

```bash
pip install numpy matplotlib
python familias_discontinuidades.py
```

### Ejecutables para Windows y Linux

El flujo de GitHub Actions `.github/workflows/build.yml` compila el programa con
[Nuitka](https://nuitka.net) en un único ejecutable para Windows (`.exe`) y Linux
(`.bin`):

1. Pestaña **Actions** → *Compilar escritorio (Nuitka, Linux y Windows)* →
   **Run workflow**.
2. Al terminar, descarga los artefactos `FamiliasDiscontinuidades-windows` y
   `FamiliasDiscontinuidades-linux`. Cada uno contiene el ejecutable, `LICENSE.txt`
   y `LICENCIAS_TERCEROS.txt`.

No hace falta tener Python instalado para usar el ejecutable.

Para compilar en local (Windows), con las dependencias anteriores y Nuitka:

```bat
pip install nuitka zstandard
python generar_licencias.py
python -m nuitka --onefile --enable-plugin=tk-inter --enable-plugin=no-qt ^
  --windows-console-mode=disable ^
  --include-data-files=LICENSE.txt=LICENSE.txt ^
  --include-data-files=LICENCIAS_TERCEROS.txt=LICENCIAS_TERCEROS.txt ^
  --windows-icon-from-ico=icono.ico --include-data-files=icono.png=icono.png ^
  familias_discontinuidades.py
```

## Formato de los datos

Fichero de texto con una medida por línea: **dirección de buzamiento** (0–360°) y
**buzamiento** (0–90°).

```text
# Afloramiento A-3, talud norte          ← comentario (se muestra en el programa)
029.5   68.2
225     37
142,1;86,9                               ← también con ';' y coma decimal
```

- Separadores admitidos: espacio, tabulador, `,` o `;` (con `;` se admite coma decimal).
- Las líneas o el texto tras `#` son comentarios; se pueden consultar en la pestaña
  *Comentarios del fichero*.
- Las columnas adicionales se ignoran. El programa avisa de las líneas no numéricas
  y de los valores fuera de rango.

### Libreta de campo y datos ISRM

La libreta es un fichero de datos válido: cada medida lleva en su comentario el tipo,
la estación, la fecha, un comentario y, opcionalmente, los datos ISRM; cada estación,
sus coordenadas y, opcionalmente, sus datos geotécnicos.

```text
# ESTACION | E1 | UTM | 30N | 431250 | 4478930 | talud | geo: lit=granito; met=II; metodo=linea; ldir=135; linm=10; llon=20
45	62	# J | E1 | 2026-12-05T10:31:12 |  | isrm: d=7.35; p=1-3; t=xd; ap=0.25-0.5; rug=IV; jrc=8-10; rel=D; er=1-5; alt=II; res=R4; agua=S
```

| Campo ISRM | Opciones (un toque) |
|---|---|
| Distancia (`d`) | distancia en la línea de detalle (m), con incrementos rápidos |
| Persistencia (`p`) | < 1, 1–3, 3–10, 10–20, > 20 m |
| Terminaciones (`t`) | xx, xd, xo, dd, do, oo (x: en roca, d: contra otra discontinuidad, o: oculto) |
| Apertura (`ap`) | < 0,1; 0,1–0,25; 0,25–0,5; 0,5–2,5; 2,5–10; > 10 mm |
| Rugosidad (`rug`) | perfil (escalonada, ondulada, plana) y superficie (rugosa, lisa, pulida): clase I–IX |
| JRC (`jrc`) | 0–2 … 18–20 (perfiles de Barton y Choubey) |
| Relleno (`rel`) y espesor (`er`) | limpia, duro, duro reblandecible, blando; < 1, 1–5, 5–20, > 20 mm |
| Meteorización (`alt`) y resistencia (`res`) de las paredes | I–VI (ISRM 1978); R0–R6 |
| Agua (`agua`) | seca, húmeda, goteo, flujo |

Cada campo tiene una **ficha de consulta** (botón «?»): definición y clases ISRM,
identificación de campo de la resistencia (R0–R6), grados de meteorización, esquemas
de las nueve clases de rugosidad y de las terminaciones, y referencias con DOI. La
ficha del JRC muestra perfiles ilustrativos de 100 mm con escala y un generador de
perfiles con el JRC elegido: los genera el programa con la correlación de Tse y
Cruden (1979), JRC = 32,2 + 32,47 · log10 Z2 (Δx = 0,5 mm); no son los perfiles tipo
de Barton y Choubey (1977), que se citan para la comparación de referencia.

La distancia en la línea de detalle se muestra sola cuando la estación elegida usa
ese método; con «Campos…» puede fijarse en siempre o nunca, y ocultarse cualquier
otro campo.

Con los datos ISRM, el informe y el CSV de datos con familia incluyen:

- por familia: espaciado real (espaciado aparente entre medidas consecutivas de la
  familia en la línea de detalle × |cos δ|, con δ el ángulo entre la línea y la
  normal de la familia; se marca como poco fiable si δ > 70° o hay menos de 3
  intervalos, y entonces no entra en Jv), valor más frecuente de cada campo e índice
  de terminación;
- por estación (línea de detalle): N, L, λ = N/L y RQD de Priest y Hudson;
- en conjunto: Jn del sistema Q (las aleatorias se cuentan si los atípicos son al
  menos el 5 % de las medidas) y Jv = Σ 1/S de las familias con espaciado.

Al guardar una medida, la libreta avisa si la distancia no es un número o no es
mayor que la última de la estación. En el análisis, «Tomar la línea de la estación»
rellena la corrección de Terzaghi con la línea de detalle de la estación.

Las versiones 1.0 leen estas libretas sin error, pero ignoran y pierden los campos
nuevos si las vuelven a guardar.

## Uso

### 1. Cálculo

En la pestaña **Cálculo**: abrir el fichero, elegir el método y el número de
familias, y pulsar **Calcular**.

- **Ayuda para elegir k…** representa la distancia angular media (buscar el
  «codo»), el índice de silueta y, con la mezcla de Fisher, el BIC, y sugiere un
  valor. La decisión final debe tener sentido geológico.

  ![Ayuda para elegir k](docs/img/ayuda_k.png)

- **Solución**: lista las soluciones distintas encontradas en las ejecuciones,
  ordenadas por calidad, con su distancia media (sin filtrar y, si procede, filtrada)
  y el nº de ejecuciones que la alcanzan. Una solución alcanzada en pocas
  ejecuciones indica familias mal definidas.
- **Filtrado de atípicos**: marca como atípicos los polos alejados de su familia y
  recalcula las familias de forma iterativa.
- **Corrección de Terzaghi**: pondera cada medida por 1/|cos δ| respecto a la línea
  de muestreo (rumbo e inmersión; sondeo vertical = inmersión 90°).

### 2. Resultados y estadísticas

Tabla por familia e informe de texto con los parámetros del cálculo.

![Resultados](docs/img/resultados.png)

| Columna | Significado |
|---|---|
| N / N ef. | nº de medidas / nº efectivo con pesos de Terzaghi, (Σw)²/Σw² |
| Dip dir, Dip | orientación media de la familia |
| σ buz., σ rumbo | dispersión angular de los polos según el buzamiento y según el rumbo |
| K Fisher | concentración de la familia (mayor K = familia más agrupada) |
| Apertura | 81/√K: ángulo que contiene ≈ 63 % de los polos |
| Cono 95 % | precisión de la orientación media |
| d. media, d. máx | distancia angular de los polos a la orientación media |
| Umbral | distancia a partir de la cual un polo se considera atípico |

### 3. Familias

En la pestaña **Familias**:

- **Nombre** de cada familia: se aplica al gráfico, la tabla, el informe y los CSV.
- **Visibilidad** independiente de sus datos, su polo medio (con cono y etiqueta) y
  su plano medio.
- **Edición de polos medios**, arrastrándolos en el gráfico (casilla *Arrastrar
  polos medios*) o escribiendo su orientación. Después:
  - *Estadísticas con los polos actuales*: los polos quedan fijos y cada medida se
    reasigna al más cercano; el informe compara el polo fijado con la media real.
  - *Recalcular desde los polos actuales*: nuevo cálculo partiendo de esos polos,
    solo con los datos no filtrados de las familias visibles.
  - *Restaurar solución calculada*.

![Familias](docs/img/familias.png)

### 4. Vista y guardado

- Proyección de Schmidt o Wulff y elementos visibles (polos, contornos de densidad,
  planos medios, conos de confianza, etiquetas y atípicos).
- Lectura del cursor en dirección de buzamiento/buzamiento (o en el formato P/B y
  S/D).
- **Tamaños**: control independiente del tamaño de los datos, polos medios, conos,
  planos, atípicos y etiquetas.
- **Guardar**: gráfico con el DPI elegido, estadísticas y datos con su familia
  (CSV, con coma decimal opcional para Excel en español), orientaciones de las
  familias, informe, o todo a la vez en una carpeta.

![Vista y guardado](docs/img/vista.png)

## Banco de pruebas

`test_familias_discontinuidades.py` genera 100 casos sintéticos de dificultad
creciente (nº de familias, dispersión, separación, ruido, sesgo de muestreo),
evalúa los tres métodos frente a la solución conocida y escribe un informe con el
análisis de cada caso y un compendio.

```bash
python test_familias_discontinuidades.py              # informe_test.md y CSV de resultados
python test_familias_discontinuidades.py --solo-datos # solo los ficheros de datos simulados
pytest test_familias_discontinuidades.py              # comprobaciones mínimas
```

## Estructura del repositorio

```text
familias_discontinuidades.py        programa (interfaz de escritorio)
familias_core.py                    núcleo de cálculo, sin interfaz (solo numpy)
familias_geometria.py               geometría de la proyección estereográfica (solo numpy)
familias_mpl.py                     dibujo del estereograma con matplotlib
ejemplo_core.py                     ejemplo de uso del núcleo sin interfaz
test_familias_discontinuidades.py   banco de pruebas
generar_licencias.py                genera LICENCIAS_TERCEROS.txt
licencias_extra/                    (opcional) licencias que no incluyen los paquetes instalados
LICENSE.txt                         licencia del programa
icono.ico, icono.png                icono
.github/workflows/build.yml         compilación con Nuitka (Windows y Linux)
docs/img/                           capturas de este README
```

## Licencia

© 2026 FGBASTANTE. Distribuido bajo la
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
(ver `LICENSE.txt`).

Los componentes de terceros (Python, Tcl/Tk, numpy, matplotlib y sus
dependencias, y la biblioteca de ejecución de Nuitka) mantienen sus propias
licencias, recogidas en `LICENCIAS_TERCEROS.txt` y en *Acerca de / Licencias*
dentro del programa.
