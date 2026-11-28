"""Crea la base de datos analítica data/dataco.duckdb (modelo en estrella) a partir de los Parquet depurados."""
import duckdb, os
TMP, DB = "data/_tmp.duckdb", "data/dataco.duckdb"
for f in (TMP, DB):
    if os.path.exists(f): os.remove(f)
con = duckdb.connect(TMP)
con.execute(open("sql/modelo_estrella.sql", encoding="utf-8").read())
con.close()
# copia compacta (sin el espacio de las tablas de trabajo eliminadas)
con = duckdb.connect()
con.execute(f"ATTACH '{TMP}' AS a; ATTACH '{DB}' AS b; COPY FROM DATABASE a TO b;")
con.close(); os.remove(TMP)
con = duckdb.connect(DB)
for (t,) in con.execute("SHOW TABLES").fetchall():
    print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
# visitas web frente a unidades vendidas por producto (septiembre de 2017 a enero de 2018)
os.makedirs("resultados", exist_ok=True)
con.execute("""
COPY (
  WITH v AS (SELECT product_key, sum(visitas) vis FROM fact_web_visit WHERE product_key IS NOT NULL GROUP BY 1),
       s AS (SELECT product_key, sum(cantidad) uds FROM fact_order_item f JOIN dim_date d USING (date_key)
             WHERE d.fecha >= DATE '2017-09-01' GROUP BY 1)
  SELECT v.product_key, vis, coalesce(uds, 0) AS uds FROM v LEFT JOIN s USING (product_key) ORDER BY vis DESC
) TO 'resultados/visitas_ventas.csv' (HEADER)""")
con.close()
