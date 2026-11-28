# Datos

## Fuente
Constante, F., Silva, F. y Pereira, A. (2019). *DataCo smart supply chain for big data analysis* (Versión 5) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/8gx2fvg2k6.5 — Licencia CC BY 4.0.

## Cómo obtenerlos
1. Descarga el archivo comprimido desde el DOI anterior.
2. Copia en `data/raw/` los tres archivos:
   - `DataCoSupplyChainDataset.csv` (180 519 × 53, codificación Latin-1)
   - `tokenized_access_logs.csv` (469 977 × 8)
   - `DescriptionDataCoSupplyChain.csv`
3. Ejecuta `python src/run_all.py` desde la raíz del repositorio.

## Qué se versiona
- `data/raw/` y `data/processed/` **no** se suben: los datos originales se descargan de la fuente y los Parquet intermedios se regeneran.
- `data/dataco.duckdb` **sí** se sube (8 MB): es la base de datos analítica con el modelo en estrella, sin datos personales (nombres, correos, contraseñas y calles se eliminan en `01_preparacion.py`).

## Modelo en estrella (`data/dataco.duckdb`)
| Tabla | Tipo | Filas |
|---|---|---|
| fact_order_item | Hechos | 180 519 |
| fact_web_visit | Hechos | 10 991 |
| dim_date | Dimensión | 26 839 |
| dim_customer | Dimensión | 20 652 |
| dim_product | Dimensión | 118 |
| dim_geography | Dimensión | 3 772 |
| dim_shipping | Dimensión | 4 |

Ejemplo de consulta:
```python
import duckdb
con = duckdb.connect("data/dataco.duckdb", read_only=True)
con.sql("""
  SELECT s.modo, avg(f.retraso) AS tasa_retraso, count(*) AS lineas
  FROM fact_order_item f JOIN dim_shipping s USING (shipping_key)
  WHERE f.estado_entrega <> 'Shipping canceled'
  GROUP BY 1 ORDER BY 2 DESC
""").show()
```
