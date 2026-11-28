# Riesgo de entrega tardía y demanda en una cadena de suministro global (DataCo Global)

Trabajo Final del Máster Universitario en Análisis y Visualización de Datos Masivos (UNIR).
**Equipo 1045 C:** Percy Saby Canales, Andrés Mora Calderón, Rodrigo Pérez Nacar, Eduardo Pérez Palau Flores y Paulina Alejandra Rodríguez Alvarado.
**Director:** Dr. Abel Alejandro Coronado Iruegas.

## Objetivo
Analizar la cadena de suministro de DataCo Global para anticipar las entregas tardías (54,8 % de las líneas de pedido) y la demanda mensual, siguiendo CRISP-DM.

## Estructura del repositorio
```
├── data/
│   ├── README.md          # fuente, licencia y cómo descargar los datos
│   ├── dataco.duckdb      # base de datos analítica (modelo en estrella)
│   ├── raw/               # archivos originales (no se versionan)
│   └── processed/         # Parquet intermedios (se regeneran)
├── sql/
│   └── modelo_estrella.sql  # creación de dimensiones y tablas de hechos
├── src/                   # scripts del análisis, en el orden de run_all.py
├── figuras/               # figuras del documento
├── resultados/            # métricas y tablas de resultados
├── docs/
│   └── bitacora_limpieza.md
└── requirements.txt
```

## Cómo reproducir
```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copiar los CSV originales en data/raw/ (ver data/README.md)
python src/run_all.py
```
El proceso completo tarda unos 15 minutos y regenera la base de datos, las figuras y los resultados. Las semillas aleatorias están fijadas (42).

## Scripts
| Script | Entrega | Qué hace |
|---|---|---|
| 01_preparacion.py | 2 | Limpieza, eliminación de datos personales y exportación a Parquet |
| 02_modelo_estrella.py | 2 | Crea `data/dataco.duckdb` con `sql/modelo_estrella.sql` |
| 03_eda_estadisticos.py | 2 | Estadísticos, atípicos, correlaciones, chi-cuadrado y V de Cramér |
| 04_eda_hipotesis.py | 2 | Contraste de hipótesis con intervalos bootstrap por pedido |
| 05, 06, 10 (figuras) | 2 | Figuras del análisis exploratorio y del modelado |
| 07_modelo_riesgo.py | 2 | Línea base, regresión logística, Random Forest y LightGBM con partición temporal |
| 08_sensibilidad.py | 2 | Pruebas de sensibilidad e importancia por permutación |
| 09_plazos_entrega.py | 2 | Plazo de entrega recomendado por modo de envío |
| 11_pronostico_demanda.py | 3 | Pronóstico mensual por departamento con siete orígenes móviles |

## Datos y privacidad
Datos públicos de Constante, Silva y Pereira (2019), Mendeley Data, https://doi.org/10.17632/8gx2fvg2k6.5 (CC BY 4.0). Los nombres, correos, contraseñas y calles de los clientes se eliminan antes de crear la base de datos; los identificadores de cliente se usan solo como claves.
