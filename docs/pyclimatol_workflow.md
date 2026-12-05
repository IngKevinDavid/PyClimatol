# Documentación Técnica: pyclimatol - Flujo de Homogenización

## Índice
1. [Introducción](#introducción)
2. [Arquitectura del Proyecto](#arquitectura-del-proyecto)
3. [Flujo de Datos](#flujo-de-datos)
4. [Fase 1: Carga de Datos](#fase-1-carga-de-datos)
5. [Fase 2: Control de Calidad](#fase-2-control-de-calidad)
6. [Fase 3: Cálculo de Distancias y Pesos](#fase-3-cálculo-de-distancias-y-pesos)
7. [Fase 4: Clustering](#fase-4-clustering)
8. [Fase 5: Homogenización (3 Etapas)](#fase-5-homogenización-3-etapas)
9. [Fase 6: Resultados Finales](#fase-6-resultados-finales)
10. [Archivos de Salida](#archivos-de-salida)
11. [Funciones Auxiliares](#funciones-auxiliares)

---

## Introducción

**pyclimatol** es una réplica en Python del paquete R **climatol** desarrollado por José A. Guijarro para la homogeneización automática de series climáticas. El algoritmo detecta y corrige inhomogeneidades (cambios bruscos) en series temporales causadas por cambios en instrumentación, ubicación de estaciones, o métodos de observación.

### Principio del Método

El método se basa en:
1. **Comparación relativa**: Cada serie se compara con las series vecinas (referencias)
2. **Detección estadística**: El test SNHT (Standard Normal Homogeneity Test) detecta puntos de cambio
3. **División binaria**: Las series inhomogéneas se dividen en el punto de ruptura
4. **Relleno iterativo**: Los datos faltantes se estiman usando vecinos ponderados

---

## Arquitectura del Proyecto

```
pyclimatol/
├── __init__.py          # Exportaciones públicas
├── _kernels.py          # Kernels Numba (nogil=True), TwoSum y redondeo fround R
├── homogen.py           # Función principal de homogeneización
├── dd2m.py              # Conversión diaria → mensual en paralelo
├── dahstat.py           # Extracción de estadísticas/series y banderas
├── tests.py             # Tests SNHT, CuCT, wtest
├── quality_control.py   # Control de calidad inicial
├── tools.py             # datsubset, datrestore, outrename, QCthresholds
├── utils.py             # Funciones auxiliares
├── graphics.py          # Generación de gráficos diagnósticos PDF
└── io/
    ├── read_dat.py      # Lectura paralela de archivos .dat/.est
    └── rda.py           # Lectura/escritura nativa bidireccional de .rda (RDX3 gzip)
```

### Módulos Principales

| Módulo | Función | Líneas R equivalentes |
|--------|---------|----------------------|
| `homogen.py` | Homogenización automática | 1230-2740 |
| `read_dat.py` | Lectura de datos | 1020-1090 |
| `dd2m.py` | Agregación temporal | 1099-1153 |
| `dahstat.py` | Extracción de resultados | 707-939 |
| `tests.py` | Tests de homogeneidad | 3071-3146 |

---

## Flujo de Datos

```mermaid
flowchart TD
    A[Archivos .dat/.est] --> B[read_dat]
    B --> C[Control de Calidad]
    C --> D[Cálculo de Distancias]
    D --> E[Clustering]
    E --> F[Stage 1: SNHT en ventanas]
    F --> G[Stage 2: SNHT serie completa]
    G --> H[Stage 3: Relleno iterativo]
    H --> I[Estadísticas finales]
    I --> J[Archivos de salida]
    
    F -->|Splits| F
    G -->|Splits| G
```

---

## Fase 1: Carga de Datos

### Función: `read_dat()`

**Archivo**: `io/read_dat.py`

```python
def read_dat(varcli, anyi, anyf, x=None, ini=None, na_strings=['NA'], tz='utc')
```

**Proceso**:

1. **Leer archivo de estaciones** (`.est`):
   ```
   X        Y       Z     Code    Name
   -2.5059  39.0583  210  "st01"  "Station 1"
   ```
   
2. **Leer archivo de datos** (`.dat`):
   - Formato: valores separados por espacios, `NA` para faltantes
   - Estructura columnar: cada estación es una columna
   
3. **Detectar frecuencia temporal**:
   ```python
   nm = nd // na  # Datos por año
   # nm = 12: mensual
   # nm = 365/366: diario
   # nm = 1: anual
   ```

4. **Generar vector temporal** `x`:
   ```python
   x = pd.date_range(start=f'{anyi}-01-01', periods=nd, freq=freq)
   ```

**Retorno**:
```python
{
    'dat': np.ndarray,    # Matriz de datos (nd x ne)
    'est_c': pd.DataFrame, # Metadatos de estaciones
    'ne': int,            # Número de estaciones
    'nd': int,            # Número de datos (filas)
    'na': int,            # Número de años
    'nm': int,            # Datos por año
    'x': DatetimeIndex    # Vector temporal
}
```

---

## Fase 2: Control de Calidad

### Función: `quality_control()`

**Archivo**: `quality_control.py`

```python
def quality_control(dat, niqd=[4, 6, 1], vmin=None, vmax=None, verbose=True)
```

**Proceso**:

1. **Detección de outliers extremos** (niqd[0] = 4 IQR):
   ```python
   Q1, Q3 = np.percentile(dat, [25, 75])
   IQR = Q3 - Q1
   limite_sup = Q3 + 4 * IQR
   limite_inf = Q1 - 4 * IQR
   ```

2. **Detección de runs repetidos** (secuencias de valores idénticos):
   ```python
   # Eliminar secuencias de más de X valores consecutivos iguales
   if run_length > max_run:
       dat[run_start:run_end] = np.nan
   ```

3. **Límites físicos** (opcional):
   ```python
   if vmin is not None:
       dat[dat < vmin] = np.nan
   if vmax is not None:
       dat[dat > vmax] = np.nan
   ```

**Ejemplo de salida**:
```
Warning: 1 big outliers deleted before homogenization:
1 st01 : -99.9
Warning: excessive long runs of identical values deleted in series:
["st04"]
```

---

## Fase 3: Cálculo de Distancias y Pesos

### Función: `compute_distances()`

**Líneas R**: 1805-1820

```python
def compute_distances(est_c: pd.DataFrame, wz: float = 0.001) -> np.ndarray
```

**Fórmula**:
```
d(i,j) = √[(Xi - Xj)² + (Yi - Yj)² + (wz·(Zi - Zj))²]
```

Donde:
- `X, Y`: Coordenadas geográficas
- `Z`: Elevación
- `wz = 0.001`: Factor de escala para elevación (1000m ≈ 1° lat/lon)

### Función: `compute_proximity_matrix()`

```python
def compute_proximity_matrix(est_d: np.ndarray) -> np.ndarray
```

Genera matriz `est_p` donde `est_p[i,:]` contiene los índices de estaciones ordenados por cercanía a la estación `i`.

### Función: `compute_weights()`

**Líneas R**: 2062-2065

```python
def compute_weights(est_d: np.ndarray, wd: float = 100.0) -> np.ndarray
```

**Fórmula de peso inverso**:
```
w(i,j) = wd² / (wd² + d(i,j)²) = 1 / (1 + (d(i,j)/wd)²)
```

El peso decrece con la distancia. `wd=100` significa que a 100km el peso se reduce a la mitad.

---

## Fase 4: Clustering

### Proceso de Clustering Jerárquico

**Objetivo**: Agrupar estaciones similares para procesarlas en grupos manejables.

```python
# 1. Calcular primeras diferencias
difd = np.diff(dat, axis=0)

# 2. Matriz de correlación
corr_matrix = np.corrcoef(difd.T)

# 3. Distancia = 1 - correlación
dist_matrix = 1 - corr_matrix

# 4. Clustering jerárquico (método Ward)
from scipy.cluster.hierarchy import linkage, fcluster
linkage_matrix = linkage(squareform(dist_matrix), method='ward')
clusters = fcluster(linkage_matrix, t=cutlev, criterion='distance')
```

### Pseudocódigo del clustering

```
Para cada estación i:
    Para cada estación j:
        1. Calcular correlación entre ∆dat[i] y ∆dat[j]
        2. Distancia = 1 - correlación
    
Agrupar estaciones con Ward's method
Dividir en clusters si distancia > cutlev
```

**Ejemplo de salida**:
```
Stations in the 2 clusters:
$`1`: [1, 3, 5]
$`2`: [2, 4]
```

---

## Fase 5: Homogenización (3 Etapas)

La homogenización consta de **3 etapas iterativas** con diferentes niveles de análisis.

### Estructura General del Loop

```python
for ks in [1, 2, 3]:  # 3 etapas
    inh = inht[min(ks-1, len(inht)-1)]  # Umbral SNHT
    nref_k = nref[min(ks-1, len(nref)-1)]  # Número de referencias
    wd_k = wd[min(ks-1, len(wd)-1)]  # Distancia de peso
    
    # Recalcular pesos
    est_w = compute_weights(est_d, wd_k)
    
    repeat:  # Loop interno hasta convergencia
        1. Normalizar datos
        2. Estimar datos faltantes
        3. Calcular anomalías
        4. Detectar/corregir outliers
        5. Aplicar test SNHT
        6. Dividir series con breaks
        until no_more_splits
```

### Stage 1: SNHT en Ventanas Superpuestas

**Test aplicado**: `wtest()` - SNHT en ventanas móviles

```python
# Tamaño de ventana
swa = 5 * nm  # 60 meses para datos mensuales

# Aplicar wtest a cada serie
for j in range(ne):
    yj = sanom[:, j]  # Anomalías estandarizadas
    tV, kp = wtest(yj, nt=swa, sts=5, test='snht')
    tVx[j] = tV  # Valor máximo del test
    kpx[j] = kp  # Posición del máximo
```

**wtest** aplica SNHT en ventanas de 2×`swa` términos deslizándolas a lo largo de la serie:

```
Serie: |----Ventana 1----|
           |----Ventana 2----|
               |----Ventana 3----|
```

### Stage 2: SNHT en Serie Completa

**Test aplicado**: `snht()` directamente sobre toda la serie

```python
for j in range(ne):
    yj = sanom[:, j]
    tV, kp = snht(yj, mints=5)
```

El test SNHT detecta un cambio en la media:

```
        μ₁              μ₂
    ▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔
    |                    |
  serie           punto de ruptura
```

**Estadístico SNHT**:
```
T(k) = n₁·z̄₁² + n₂·z̄₂²
```

Donde:
- `n₁, n₂`: número de observaciones antes/después de k
- `z̄₁, z̄₂`: medias normalizadas antes/después de k

### Stage 3: Relleno Iterativo

En esta etapa **no se detectan más breaks**, solo se rellenan datos faltantes hasta convergencia.

```python
if ks > 2:  # Stage 3
    while True:
        ite += 1
        
        # Actualizar estadísticas
        dat_m = np.nanmean(dat_d, axis=0)
        dat_s = np.nanstd(dat_d, axis=0)
        
        # Normalizar y estimar
        dat_e, dat_c = estimate_data(...)
        
        # Actualizar datos faltantes
        dat_d[missing] = dat_c[missing]
        
        # Verificar convergencia
        maxdif = np.max(|dat_d - dat_d_anterior|)
        if maxdif <= 0.05:
            print("Prescribed convergence reached")
            break
```

---

## Función: `estimate_data()`

**Corazón del algoritmo de estimación**

**Líneas R**: 2055-2096

```python
def estimate_data(dat, dat_z, dat_m, dat_s, dat_na,
                  est_d, est_p, est_w, iest, nei, std, nref, refhom)
```

### Proceso de Estimación

Para cada dato faltante en posición `(t, i)`:

```
1. Seleccionar las nref estaciones más cercanas con datos en t
2. Calcular peso combinado de cada referencia
3. Estimar valor normalizado como media ponderada
4. Desnormalizar según tipo de estandarización (std)
```

### Tipos de Normalización (`std`)

| std | Fórmula Normalización | Fórmula Desnormalización |
|-----|----------------------|--------------------------|
| 1 | `z = x - μ` | `x = z + μᵢ` |
| 2 | `z = x / μ` | `x = z × μᵢ` |
| 3 | `z = (x - μ) / σ` | `x = z × σᵢ + μᵢ` |

### Pseudocódigo Estimación

```python
for t in range(nd):  # Para cada tiempo
    for i in range(ne):  # Para cada estación
        if is_missing(dat[t, i]):
            # Buscar referencias cercanas con datos
            refs = []
            for j in est_p[i]:  # Ordenadas por cercanía
                if not is_missing(dat_z[t, j]) and len(refs) < nref:
                    refs.append(j)
            
            if len(refs) > 0:
                # Media ponderada
                weights = [est_w[i, j] for j in refs]
                values = [dat_z[t, j] for j in refs]
                dat_e[t, i] = sum(w*v for w,v in zip(weights, values)) / sum(weights)
                
                # Desnormalizar
                if std == 3:
                    dat_c[t, i] = dat_e[t, i] * dat_s[i] + dat_m[i]
```

---

## Función: `split_series()`

**División de series en puntos de ruptura**

**Líneas R**: 2401-2442

```python
def split_series(dat, est_c, est_i, iest, nsp, kp, i,
                 dat_m, dat_s, nd, mindat, std, verb)
```

### Proceso de Split

```
Serie Original (i):
    |------ Fragmento 1 ------|------- Fragmento 2 -------|
                              kp (breakpoint)

Resultado:
    Serie i:     |------ NaN ------|------- Fragmento 2 -------|
    Nueva serie: |------ Fragmento 1 ------|------ NaN --------|
```

### Condiciones para Split

```python
# Contar datos en cada fragmento
nd1 = sum(!is.na(dat[0:kp, i]))  # Antes del break
nd2 = sum(!is.na(dat[kp:nd, i]))  # Después del break

# Verificar mínimo de datos
if nd1 < mindat and nd2 < mindat:
    raise Error("Ambos fragmentos muy pequeños")

if nd1 < mindat:
    # Eliminar fragmento 1
    dat[0:kp, i] = NA
    
elif nd2 < mindat:
    # Eliminar fragmento 2
    dat[kp:nd, i] = NA
    
else:
    # Crear nueva serie con fragmento 1
    new_series = dat[0:kp, i].copy()
    dat[0:kp, i] = NA
    
    # Añadir a est_c con sufijo
    est_c.append({
        'Code': 'st01-2',  # Código original + sufijo
        'Name': 'Station 1-2'
    })
```

---

## Fase 6: Resultados Finales

### Cálculos Estadísticos

**1. RMSE (Root Mean Squared Error)**
```python
# Diferencia entre datos estimados y observados
rmse = np.sqrt(np.mean((dat_c - dat_o)², axis=0))
```

**2. POD (Percentage of Original Data)**
```python
pod = 100 * (nd - n_missing) / nd
```

**3. SNHT Final**
```python
for i in range(ne):
    y = sanom[:, i]  # Anomalías finales
    tV, _ = snht(y, mints=sts)
    final_snht[i] = tV
```

### Estadísticas de Diagnóstico

```
SNHT: Standard normal homogeneity test (on anomaly series)
   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.
  1.9     5.6     6.7      8.6     7.9    20.1

RMSE: Root mean squared error of the estimated data
   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.
  0.31    0.43    0.44    0.52    0.63    0.75

POD: Percentage of original data
   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.
     3      25      28      32      39      68
```

---

## Archivos de Salida

### 1. `{varcli}_{anyi}-{anyf}.rda`

Archivo binario nativo de R (`RDX3` comprimido con gzip), compatible en ambos sentidos con `load()`, `dahstat()` y `dahgrid()` de R `climatol 4.5-0` (se mantiene lectura de respaldo para archivos `.pkl` heredados):

```python
{
    'dat': np.ndarray,      # Datos originales con outliers eliminados (nd x nei)
    'dah': np.ndarray,      # Datos homogeneizados completos (nd x ne)
    'est_c': pd.DataFrame,  # Estaciones (incluyendo fragmentos, pod, snht, rmse)
    'nd': int,              # Número de pasos temporales
    'ndec': int,            # Decimales de salida
    'uni': str,             # Unidades de la variable
    'nei': int,             # Número de estaciones iniciales
    'ne': int,              # Número total de series/fragmentos
    'nm': int,              # Datos por año
    'std': int,             # Tipo de estandarización
    'x': pd.DatetimeIndex,  # Vector de fechas (Date/POSIXct en R)
    'ini': str,             # Fecha inicial
}
```

### 2. `{varcli}_{anyi}-{anyf}_brk.csv`

Lista de breakpoints detectados:

```csv
Code,Date,SNHT
st05,1994-07-01,46.9
st01,1994-06-01,49.7
st03,1973-12-01,146.0
```

### 3. `{varcli}_{anyi}-{anyf}_stats.csv`

Estadísticas por estación (incluyendo fragmentos):

```csv
X,Y,Z,Code,Name,SNHT,RMSE,POD
-2.5059,39.0583,210.0,st01,Station 1,15.9,0.31,25
-2.4663,38.9885,125.0,st05-2,Station 5-2,8.7,0.56,47
```

### 4. `{varcli}_{anyi}-{anyf}_series.csv`

Series homogeneizadas (usando `dahstat`):

```csv
Date,st01,st02,st03,st04,st05
1961-01-01,12.3,14.5,11.2,NA,13.1
```

### 5. `{varcli}_{anyi}-{anyf}_flags.csv`

Flags indicando origen de cada dato:

```csv
Date,st01,st02,st03,st04,st05
1961-01-01,0,0,1,0,0
```

| Flag | Significado |
|------|-------------|
| 0 | Dato original observado |
| 1 | Dato rellenado (faltante original) |
| 2 | Dato corregido (valor modificado) |

---

## Funciones Auxiliares

### `dd2m()` - Conversión Diaria a Mensual

```python
def dd2m(varcli, anyi, anyf, valm=2, namax=30)
```

Agrega datos diarios a mensuales:
- `valm=1`: suma
- `valm=2`: media
- `valm=3`: máximo
- `valm=4`: mínimo
- `namax=30`: máximo 30% de faltantes por mes

### `dahstat()` - Extracción de Estadísticas

```python
def dahstat(varcli, anyi, anyf, stat='series')
```

Tipos de estadísticas:
- `'series'`: series completas homogeneizadas
- `'me'`: medias
- `'mdn'`: medianas
- `'tnd'`: tendencias y p-values

### Tests de Homogeneidad

**`snht()`**: Standard Normal Homogeneity Test

```python
def snht(y, mints=3) -> (T_max, position)
```

**`cuct()`**: Cucconi Test (alternativa robusta)

```python
def cuct(y, mints=3) -> (T_max, position)
```

**`wtest()`**: Test en ventanas superpuestas

```python
def wtest(x, nt=48, sts=3, test='snht') -> (T_max, position)
```

---

## Parámetros Clave

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `inht` | [25] | Umbral SNHT para detectar breaks |
| `nref` | [10,10,4] | Número de referencias por etapa |
| `wd` | [0,0,100] | Distancia de peso (km) por etapa |
| `std` | 3 | Tipo de normalización |
| `swa` | 5×nm | Semi-amplitud de ventana para wtest |
| `sts` | 5 | Tamaño mínimo de cola para tests |
| `mindat` | 12/nm | Mínimo datos por fragmento |
| `tol` | 0.02 | Factor de tolerancia |
| `maxdif` | 0.05 | Diferencia máxima para convergencia |
| `maxite` | 999 | Máximo de iteraciones |

---

## Diagrama de Secuencia Completo

```mermaid
sequenceDiagram
    participant U as Usuario
    participant H as homogen()
    participant R as read_dat()
    participant Q as quality_control()
    participant E as estimate_data()
    participant S as split_series()
    participant T as snht/wtest()
    
    U->>H: homogen('Temp', 1961, 2005)
    H->>R: read_dat('Temp', 1961, 2005)
    R-->>H: dat, est_c, x
    
    H->>Q: quality_control(dat)
    Q-->>H: dat limpio, qc_info
    
    H->>H: compute_distances()
    H->>H: compute_weights()
    H->>H: clustering()
    
    loop Stage 1, 2, 3
        loop Until no splits
            H->>E: estimate_data()
            E-->>H: dat_e, dat_c
            
            H->>H: Calcular anomalías
            
            alt Stage 1 o 2
                H->>T: wtest/snht(sanom)
                T-->>H: tVx, kpx
                
                alt tVx > threshold
                    H->>S: split_series()
                    S-->>H: dat expandido
                end
            end
        end
    end
    
    H->>H: Calcular RMSE, POD, SNHT
    H->>U: results, archivos CSV/RDA
```

---

## Referencias

- **Climatol R Package**: [CRAN climatol](https://cran.r-project.org/package=climatol)
- **Guijarro, J.A.** (2018): Homogenization of climatic series with Climatol
- **Alexandersson, H.** (1986): A homogeneity test applied to precipitation data. J. Climatol., 6, 661-675.

---

*Documentación actualizada para pyclimatol v4.5.0*
