-- Modelo en estrella de DataCo Global (DuckDB, SQL estándar).
-- Se ejecuta desde la raíz del repositorio después de src/01_preparacion.py.

CREATE OR REPLACE TABLE stg AS SELECT * FROM read_parquet('data/processed/clean.parquet');
CREATE OR REPLACE TABLE logs AS SELECT * FROM read_parquet('data/processed/logs.parquet');

-- dim_date
CREATE OR REPLACE TABLE dim_date AS SELECT DISTINCT CAST(strftime(od,'%Y%m%d%H') AS INTEGER) AS date_key, CAST(od AS DATE) AS fecha, year(od) anio, month(od) mes, dayofweek(od) dia_semana, hour(od) hora FROM stg;

-- dim_customer
CREATE OR REPLACE TABLE dim_customer AS SELECT DISTINCT "Customer Id" AS customer_key, "Customer Segment" segmento, "Customer City" ciudad, "Customer State" estado, "Customer Country" pais FROM stg;

-- dim_product
CREATE OR REPLACE TABLE dim_product AS SELECT DISTINCT "Product Card Id" product_key, "Product Name" producto, "Product Price" precio, "Category Name" categoria, "Department Name" departamento FROM stg;

-- dim_geography
CREATE OR REPLACE TABLE dim_geography AS SELECT row_number() OVER () geo_key, * FROM (SELECT DISTINCT Market mercado, "Order Region" region, "Order Country" pais, "Order State" estado, "Order City" ciudad FROM stg);

-- dim_shipping
CREATE OR REPLACE TABLE dim_shipping AS SELECT row_number() OVER () shipping_key, * FROM (SELECT DISTINCT "Shipping Mode" modo, "Days for shipment (scheduled)" dias_programados FROM stg);

-- fact_order_item
CREATE OR REPLACE TABLE fact_order_item AS SELECT s."Order Item Id" order_item_id, s."Order Id" order_id, CAST(strftime(s.od,'%Y%m%d%H') AS INTEGER) date_key, s."Customer Id" customer_key, s."Product Card Id" product_key, g.geo_key, sh.shipping_key,
 s."Order Item Quantity" cantidad, s.Sales ventas, s."Order Item Discount" descuento, s."Order Item Total" total, s."Order Profit Per Order" beneficio, s."Days for shipping (real)" dias_reales, s.Late_delivery_risk retraso, s."Delivery Status" estado_entrega, s."Order Status" estado_pedido
 FROM stg s JOIN dim_geography g ON g.mercado=s.Market AND g.region=s."Order Region" AND g.pais=s."Order Country" AND g.estado=s."Order State" AND g.ciudad=s."Order City"
 JOIN dim_shipping sh ON sh.modo=s."Shipping Mode" AND sh.dias_programados=s."Days for shipment (scheduled)";

-- fact_web_visit
CREATE OR REPLACE TABLE fact_web_visit AS SELECT p.product_key, CAST(l.dt AS DATE) fecha, count(*) visitas, count(DISTINCT l.ip) ip_unicas FROM logs l LEFT JOIN (SELECT DISTINCT product_key, producto FROM dim_product) p ON p.producto=l.Product GROUP BY 1,2;

-- Las tablas de trabajo no forman parte del modelo final
DROP TABLE stg;
DROP TABLE logs;