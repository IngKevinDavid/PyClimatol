# PyClimatol

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)
[![Climatol 4.5-0 Parity](https://img.shields.io/badge/Climatol%204.5--0-100%25%20Parity-brightgreen.svg)](https://climatol.eu)

**PyClimatol** es una implementación en Python del paquete de R **climatol (v4.5-0)** para el control de calidad, homogeneización automática y relleno de datos faltantes en series climáticas e hidrometeorológicas. Está acelerada con kernels compilados en **Numba (`nogil=True`)** y procesamiento multihilo determinista bit a bit, logrando **100 % de paridad numérica exacta** con R `climatol 4.5-0` y **interoperabilidad nativa bidireccional de archivos `.rda` (formato binario `RDX3` comprimido con gzip de R, sin necesidad de tener R instalado)**.

---

## Instalación rápida

Instala `pyclimatol` directamente desde GitHub con `pip` (instala automáticamente todas sus dependencias: `numpy`, `pandas`, `scipy`, `matplotlib` y `numba`; no requiere R):

```bash
pip install git+https://github.com/IngKevinDavid/PyClimatol.git
```

Para actualizar una instalación previa a la última revisión de `main` sin reinstalar dependencias:

```bash
pip install --force-reinstall --no-deps git+https://github.com/IngKevinDavid/PyClimatol.git
```

Para fijar la etiqueta `v4.5.0`:

```bash
pip install git+https://github.com/IngKevinDavid/PyClimatol.git@v4.5.0
```

Para desarrollo local y ejecución de pruebas:

```bash
git clone https://github.com/IngKevinDavid/PyClimatol.git
cd PyClimatol
pip install -e ".[dev]"
```

Verificación rápida de instalación:

```bash
python -c "import pyclimatol; print(pyclimatol.__version__, pyclimatol.__author__)"
```

---

## Inicio rápido

### 1. Precipitación diaria (`pr`) con homogenización guiada por metadatos (`dd2m` → `homogen` → `dahstat`)

```python
import pyclimatol

# 1. Agregar datos diarios a series mensuales (valm=1: suma mensual)
pyclimatol.dd2m("pr", 2024, 2025, valm=1, n_threads=12)

# 2. Detección de quiebres sobre series mensuales (std=2: razón normalizada)
pyclimatol.homogen(
    "pr-m", 2024, 2025,
    std=2, annual="total", inht=20.0, vmin=0.0,
    tol=0.02, maxite=50, mindat=1,
    graphics=False, n_threads=12,
)

# 3. Homogeneización diaria usando los quiebres mensuales (*-m_*_brk.csv)
pyclimatol.homogen(
    "pr", 2024, 2025,
    std=2, annual="total", inht=20.0, vmin=0.0,
    metad=True, sufbrk="m",
    tol=0.02, maxite=50, mindat=1,
    graphics=False, n_threads=12,
)

# 4. Exportar series homogeneizadas y banderas (flags)
pyclimatol.dahstat("pr", 2024, 2025, stat="series")
```

### 2. Temperatura máxima diaria (`tmax`)

```python
import pyclimatol

# valm=2 (promedio mensual), std=3 (estandarización completa Z), inht=25
pyclimatol.dd2m("tmax", 2024, 2025, valm=2, n_threads=8)
pyclimatol.homogen("tmax-m", 2024, 2025, std=3, annual="mean", inht=25.0, mindat=1, graphics=False, n_threads=8)
pyclimatol.homogen("tmax", 2024, 2025, std=3, annual="mean", inht=25.0, metad=True, sufbrk="m", mindat=1, graphics=False, n_threads=8)
pyclimatol.dahstat("tmax", 2024, 2025, stat="series")
```

### 3. Homogeneización mensual directa

```python
import pyclimatol

res = pyclimatol.homogen("Temp", 1961, 2005, n_threads=4)
pyclimatol.dahstat("Temp", 1961, 2005, stat="series")
```

---

## API pública principal

| Función | Descripción | Referencia en R (`climatol 4.5-0`) |
|---|---|---|
| `homogen()` | Flujo completo: QC inicial, detección SNHT/CuCT en 3 etapas, división binaria, relleno iterativo y PDF diagnóstico con motor **PDF 1.4 nativo multihilo (Numba + `zlib`)** en paridad exacta con R 4.5-0 (`7×7 in`, curvas `min.d.`/`n.ref.` y mapa mundial embebido) | `homogen()` |
| `dd2m()` | Agregación de series diarias/subdiarias a mensuales (`sum`, `mean`, `max`, `min`, `sd`) en paralelo | `dd2m()` |
| `dahstat()` | Extracción de series homogeneizadas, banderas (`flags`), medias, medianas, cuantiles y tendencias OLS (`tnd`/`pval`) | `dahstat()` |
| `read_dat()` | Lector de archivos `.dat` y `.est` con mapeo `mmap` y parseo paralelo | `dat2mat` / lectura interna |
| `save_rda()` / `load_rda()` | Escritura y lectura nativa de archivos `.rda` (`RDX3` gzip) compatibles en ambos sentidos con `load()`, `dahstat()` y `dahgrid()` de R | `save()` / `load()` de R |
| `quality_control()` | Control de rango, outliers extremos (`niqd`), picos y rachas constantes (`rle` con umbral Poisson) | Fase QC en `homogen()` |
| `snht()` / `cuct()` / `wtest()` | Tests de homogeneidad estándar normal (SNHT), Cucconi y ventanas deslizantes | `snht()`, `cuct()`, `wtest()` |
| `datsubset()` | Recorte temporal y filtrado por años mínimos disponibles (`minny`) | `datsubset()` |
| `datrestore()` | Restauración de pares recíprocos de outliers marcados (`Deleted < 0`) en `.rda` | `datrestore()` |
| `outrename()` | Renombrado de archivos de salida en modo `onlyQC` | `outrename()` |
| `QCthresholds()` | Cálculo de umbrales estadísticos de control de calidad a partir de `.rda` (o `.pkl` heredados) | `QCthresholds()` |

---

## Paridad verificada y rendimiento (1–24 hilos)

Todas las verificaciones numéricas se ejecutaron directamente frente a **R 4.6.1 + `climatol 4.5-0`** en redes reales de precipitación (`pr`) y temperatura máxima (`tmax`) para la ventana 2024–2025, incluyendo soporte exacto para el algoritmo de redondeo decimal `fround ("3d.C")` de R 4.0+.

### Paridad numérica contra R `climatol 4.5-0`

| Caso de validación | Periodo | Estaciones (obs + grilla) | Quiebres / Outliers | Series diarias exactas | Diff máx. | Flags exactos |
|---|---|---:|---:|---:|---:|---:|
| `pr` (subred real, `valm=1, std=2, vmin=0`) | 2024–2025 | 211 + 139 | 0 / 327 (100 %) | 154,241 / 154,241 (100 %) | **0.0 mm** | 100.00 % |
| `tmax` (subred real, `valm=2, std=3`) | 2024–2025 | 154 + 196 | 0 / 229 (100 %) | 112,574 / 112,574 (100 %) | **0.0 °C** | 100.00 % |
| `tmax` (red completa Bolivia, 8 hilos) | 1981–2025 | 293 + 1,385 | 621 / 621 quiebres | **4,815,748 / 4,815,748 (100 %)** | **0.0 °C** | **100.00 %** |
| `tmin` (red completa Bolivia, 8 hilos) | 1981–2025 | 295 + 1,395 | 622 / 622 quiebres | **4,848,620 / 4,848,620 (100 %)** | **0.0 °C** | **100.00 %** |

> En las pruebas de 2 años (`N = 350`), `pyclimatol` con 24 hilos fue **62.6x más rápido en `pr`** (`1.359 s` vs `85.07 s` en R) y **92.1x más rápido en `tmax`** (`0.507 s` vs `46.72 s` en R). En la red completa de 45 años (1981–2025, 8 hilos), completó `tmax` en `133.5 s` y `tmin` en `98.5 s` incluyendo acumulación compensada Knuth `TwoSum`, división en lote para `metad=True`, almacenamiento binario nativo `.rda` (`RDX3` gzip) y logs `.txt` equivalentes a R.

### Escalado multihilo (red completa Bolivia 2024–2025, determinista bit a bit) y memoria RAM

| Variable (red completa) | 1 hilo | 4 hilos | 8 hilos | 12 hilos | 16 hilos | 24 hilos | Pico OS RAM (24h) | RSS final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pr` (3,685 estaciones) | 3.466 s | 2.255 s (1.54x) | 2.111 s (1.64x) | **2.008 s (1.73x)** | 2.024 s (1.71x) | 2.120 s (1.63x) | 643.6 MB | 231.8 MB |
| `tmax` (1,539 estaciones) | 1.208 s | 0.879 s (1.37x) | **0.793 s (1.52x)** | 0.896 s (1.35x) | 0.867 s (1.39x) | 0.949 s (1.27x) | 360.9 MB | 233.9 MB |

![Benchmark 24 hilos, Memoria RAM y Paridad Exacta](docs/assets/benchmark_24threads_pr_tmax_2yr.png)

> **Recomendación práctica sobre `n_threads`:**
> - En ventanas de pocos años (1–5 años), **8–12 hilos** ofrecen el punto óptimo antes de saturar el ancho de banda de memoria.
> - Al leer archivos `.dat` ASCII muy pesados (> 500 MB) en máquinas con memoria ajustada, usar `n_threads=4` a `8` en `read_dat()` evita el pico transitorio de buffers paralelos de parseo CSV.

---

## Pruebas y documentación técnica

Para ejecutar la suite de paridad y determinismo (requiere R + paquete `climatol` instalado para las pruebas de comparación en vivo):

```bash
pytest -v tests/test_parity_rclimatol.py
```

Consulta la arquitectura interna paso a paso en [docs/pyclimatol_workflow.md](docs/pyclimatol_workflow.md).

---

## Autor y contacto

- **Autor y mantenedor:** Ing. Kevin David Condori
- **Correo electrónico:** [ingkevindavid@gmail.com](mailto:ingkevindavid@gmail.com)
- **Teléfono / WhatsApp:** +591 75148380
- **GitHub:** [https://github.com/IngKevinDavid](https://github.com/IngKevinDavid)
- **Repositorio oficial:** [https://github.com/IngKevinDavid/PyClimatol](https://github.com/IngKevinDavid/PyClimatol)

---

## Créditos y licencia

**PyClimatol** replica fielmente la metodología y algoritmos del paquete **climatol** en R desarrollado por **José A. Guijarro** ([jaguijarro21@gmail.com](mailto:jaguijarro21@gmail.com), [https://climatol.eu](https://climatol.eu)).

Distribuido bajo licencia **GNU General Public License v3.0 o posterior (`GPL-3.0-or-later`)**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
