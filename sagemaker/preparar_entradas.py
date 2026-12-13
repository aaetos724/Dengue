import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
SALIDA = DATOS / "entradas_pronostico"
SALIDA.mkdir(exist_ok=True)

df = pd.read_parquet(DATOS / "dengue.parquet")
df["MUN"] = df["ENTIDAD_RES"] + df["MUNICIPIO_RES"]
casos = df[(df["ESTATUS"] != "DESCARTADO") & df["SEMANA"].notna()]
conteo = casos.groupby(["MUN", "SEMANA"]).size().rename("casos").reset_index()
conteo.to_csv(SALIDA / "casos_semanales.csv.gz", index=False)

cortes = {int(a): str(f.date()) for a, f in df.groupby("ANIO_BASE")["FECHA_ACTUALIZACION"].max().items()}
(SALIDA / "cortes.json").write_text(json.dumps(cortes, indent=1))

nombres = (df.dropna(subset=["NOMBRE_MUNICIPIO_RES"]).groupby("MUN")[["NOMBRE_ENTIDAD_RES", "NOMBRE_MUNICIPIO_RES"]]
           .first().rename(columns={"NOMBRE_ENTIDAD_RES": "estado", "NOMBRE_MUNICIPIO_RES": "municipio"}))
nombres.reset_index().to_csv(SALIDA / "municipios.csv", index=False)

clima = pd.read_parquet(DATOS / "clima_diario.parquet")
clima["SEMANA"] = clima["FECHA"].dt.to_period("W-SAT").dt.start_time
g = clima.groupby(["MUN", "SEMANA"])
semanal = pd.DataFrame({
    "lluvia": g["lluvia_mm"].sum(min_count=7),
    "temp_media": g["temp_media"].mean().where(g["temp_media"].count() == 7),
    "humedad": g["humedad"].mean().where(g["humedad"].count() == 7),
}).reset_index()
semanal.to_csv(SALIDA / "clima_semanal.csv.gz", index=False)

print(f"Casos: {len(conteo):,} filas   municipios: {len(nombres):,}   clima: {len(semanal):,} filas")
print("Cortes:", cortes)
