# Bitácora de limpieza

| Regla | Filas afectadas | Decisión | Motivo |
|---|---|---|---|
| Product Description vacía | 180 519 (100 %) | Eliminar columna | Sin información |
| Order Zipcode faltante | 155 679 (86,2 %) | Eliminar columna | Solo existe para USCA (faltante estructural); la ubicación se cubre con ciudad, estado y país |
| Product Status constante (0) | 180 519 | Eliminar columna | Sin variación |
| Datos personales (nombre, apellido, correo, contraseña, calle) | 180 519 | Eliminar columnas | Minimización (RGPD) |
| Columnas duplicadas (6 pares) | — | Conservar una de cada par | Benefit per order, Sales per customer, Order Customer Id, Order Item Cardprod Id, Product Category Id, Order Item Product Price |
| Customer State con código postal | 3 | Marcar y corregir | Columnas desplazadas |
| Espacios dobles en Order Region | «South of  USA» | Normalizar | Consistencia de categorías |
| Fechas como texto | 180 519 | Convertir a fecha-hora | Variables de calendario |
| Pedidos cancelados o sospechosos de fraude | 7 754 | Excluir del modelo de retraso | No hubo entrega |
| Pedidos desde octubre de 2017 | 8 193 (no cancelados) | Excluir del modelado | Cambio de catálogo y de volumen |

Filas: 180 519 (original) → 172 765 (sin cancelados) → 164 572 (hasta septiembre de 2017) → 119 880 / 14 853 / 29 839 (entrenamiento / validación / prueba).
