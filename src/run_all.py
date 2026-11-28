"""Ejecuta todo el análisis en orden desde la raíz del repositorio: python src/run_all.py"""
import runpy, os
pasos = ["01_preparacion", "02_modelo_estrella", "03_eda_estadisticos",
         "07_modelo_riesgo", "08_sensibilidad", "04_eda_hipotesis", "09_plazos_entrega", "11_pronostico_demanda",
         "05_figuras_eda", "06_figuras_complementarias", "10_figuras_modelado"]
os.makedirs("figuras", exist_ok=True); os.makedirs("data/processed", exist_ok=True)
for p in pasos:
    print(f"\n=== {p} ===")
    runpy.run_path(f"src/{p}.py", run_name="__main__")
