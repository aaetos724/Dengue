import argparse
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HORIZONTE = 4
SEMANAS_HISTORIAL = 26


def crecimiento(recientes, anteriores):
    return np.log1p(recientes) - np.log1p(anteriores)


def construir_variables(s):
    proximas_4 = sum(s.shift(-k) for k in range(1, HORIZONTE + 1))
    v = {
        "casos_sem_t": s,
        "casos_2sem": s.rolling(2).sum(),
        "casos_4sem": s.rolling(4).sum(),
        "casos_8sem": s.rolling(8).sum(),
    }
    v["crec_2sem"] = crecimiento(v["casos_2sem"], s.shift(2).rolling(2).sum())
    v["crec_4sem"] = crecimiento(v["casos_4sem"], s.shift(4).rolling(4).sum())
    v["anio_pasado_mismo_periodo"] = proximas_4.shift(52)
    v["anio_pasado_4sem"] = v["casos_4sem"].shift(52)
    v["promedio_anios_previos"] = pd.concat([proximas_4.shift(52 * k) for k in (1, 2, 3)]).groupby(level=0).mean()
    v["promedio_historico_mun"] = s.expanding().mean()

    estado = s.T.groupby(s.columns.str[:2]).sum(min_count=1).T
    estado_4 = estado.rolling(4).sum()
    estado_crec = crecimiento(estado_4, estado.shift(4).rolling(4).sum())
    por_mun = s.columns.str[:2]
    v["estado_4sem"] = pd.DataFrame(estado_4[por_mun].values, index=s.index, columns=s.columns)
    v["estado_crec_4sem"] = pd.DataFrame(estado_crec[por_mun].values, index=s.index, columns=s.columns)

    t = pd.concat({k: x.stack(future_stack=True) for k, x in v.items()}, axis=1).reset_index()
    semana_anio = (t["SEMANA"].dt.day_of_year - 1) // 7 + 1
    t["semana_sin"] = np.sin(2 * np.pi * semana_anio / 52)
    t["semana_cos"] = np.cos(2 * np.pi * semana_anio / 52)
    t["entidad"] = t["MUN"].str[:2].astype(int)
    return t


def normal_del_periodo(s, semana):
    promedio_4 = pd.concat([s.shift(-j) for j in range(1, HORIZONTE + 1)]).groupby(level=0).mean() * HORIZONTE
    anios = pd.concat({k: promedio_4.shift(52 * k).loc[semana] for k in (1, 2, 3)}, axis=1)
    return anios.mean(axis=1), anios[1]


def nivel_alerta(esperados, normal):
    normal = np.nan_to_num(np.asarray(normal, dtype=float))
    esperados = np.asarray(esperados, dtype=float)
    return np.select([(esperados >= 20) & (esperados > 2 * normal), (esperados >= 5) & (esperados > normal)],
                     ["alto", "medio"], "bajo")


def serie_y_confiables(datos):
    conteo = pd.read_csv(datos / "casos_semanales.csv.gz", dtype={"MUN": str}, parse_dates=["SEMANA"])
    cortes = {int(a): pd.Timestamp(f) for a, f in json.loads((datos / "cortes.json").read_text()).items()}
    semanas = pd.date_range(conteo["SEMANA"].min(), max(cortes.values()), freq="7D")
    serie = (conteo.set_index(["MUN", "SEMANA"])["casos"].unstack("MUN")
             .reindex(semanas, fill_value=0).fillna(0).astype(float))
    serie.index.name = "SEMANA"
    ultima_confiable = {}
    for anio, fecha in cortes.items():
        terminadas = semanas[semanas + pd.Timedelta(days=6) < fecha]
        ultima_confiable[anio] = terminadas[-2]
    serie_var = serie.copy()
    for anio, ultima in ultima_confiable.items():
        serie_var.loc[(serie_var.index.year == anio) & (serie_var.index > ultima)] = np.nan
    return serie_var, ultima_confiable, max(cortes.values())


def contexto_clima(datos, semana):
    c = pd.read_csv(datos / "clima_semanal.csv.gz", dtype={"MUN": str}, parse_dates=["SEMANA"])
    ancho = {v: c.pivot(index="SEMANA", columns="MUN", values=v).sort_index() for v in ["lluvia", "temp_media", "humedad"]}
    lluvia_4 = ancho["lluvia"].rolling(4).sum()
    temp_4 = ancho["temp_media"].rolling(4).mean()
    previo = lambda x: pd.concat([x.shift(52 * k) for k in (1, 2, 3)]).groupby(level=0).mean()
    return pd.DataFrame({
        "lluvia_4sem_mm": lluvia_4.loc[semana],
        "lluvia_4sem_normal_mm": previo(lluvia_4).loc[semana],
        "temp_media_4sem": temp_4.loc[semana],
        "temp_media_4sem_normal": previo(temp_4).loc[semana],
        "humedad_4sem": ancho["humedad"].rolling(4).mean().loc[semana],
    }).round(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datos", default="/opt/ml/processing/input/datos")
    p.add_argument("--modelo", default="/opt/ml/processing/input/modelo")
    p.add_argument("--salida", default="/opt/ml/processing/output")
    a = p.parse_args()
    datos, carpeta_modelo, salida = Path(a.datos), Path(a.modelo), Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    with tarfile.open(carpeta_modelo / "model.tar.gz") as tar:
        tar.extractall(carpeta_modelo, filter="data")
    config = json.loads((carpeta_modelo / "config.json").read_text())
    modelo = xgb.Booster()
    modelo.load_model(carpeta_modelo / "modelo.json")

    serie_var, ultima_confiable, corte = serie_y_confiables(datos)
    semana_base = ultima_confiable[corte.year]
    variables = construir_variables(serie_var)
    actual = variables[variables["SEMANA"] == semana_base].reset_index(drop=True)

    persistencia = actual["casos_4sem"].fillna(actual["casos_2sem"] * 2).fillna(actual["casos_sem_t"] * 4)
    matriz = xgb.DMatrix(actual[config["variables"]], base_margin=np.log1p(persistencia))
    actual["casos_esperados"] = modelo.predict(matriz)
    normal, anio_pasado = normal_del_periodo(serie_var, semana_base)
    actual["normal"] = actual["MUN"].map(normal)
    actual["anio_pasado_mismo_periodo"] = actual["MUN"].map(anio_pasado).round(1)
    actual["nivel"] = nivel_alerta(actual["casos_esperados"], actual["normal"])

    nombres = pd.read_csv(datos / "municipios.csv", dtype={"MUN": str}).set_index("MUN")
    actual = actual.join(nombres, on="MUN").join(contexto_clima(datos, semana_base), on="MUN")
    actual = actual[actual["municipio"].notna()]

    historial = serie_var.loc[:semana_base].tail(SEMANAS_HISTORIAL)
    inicio_periodo = semana_base + pd.Timedelta(weeks=1)
    fin_periodo = semana_base + pd.Timedelta(weeks=HORIZONTE, days=6)

    columnas = ["MUN", "estado", "municipio", "nivel", "casos_esperados", "normal", "casos_4sem", "crec_4sem",
                "anio_pasado_mismo_periodo", "estado_4sem", "lluvia_4sem_mm", "lluvia_4sem_normal_mm",
                "temp_media_4sem", "temp_media_4sem_normal", "humedad_4sem"]
    tabla = actual[columnas].copy()
    tabla["casos_esperados"] = tabla["casos_esperados"].astype(float).round(1)
    tabla["normal"] = tabla["normal"].round(1)
    tabla["crec_4sem_pct"] = ((np.exp(actual["crec_4sem"]) - 1) * 100).round(0)
    tabla["orden"] = tabla["nivel"].map({"alto": 0, "medio": 1, "bajo": 2})
    tabla = tabla.drop(columns="crec_4sem").sort_values(["orden", "casos_esperados"], ascending=[True, False])
    tabla = tabla.drop(columns="orden")
    tabla.to_csv(salida / "pronostico_actual.csv", index=False)

    registros = []
    for fila in tabla.to_dict("records"):
        fila["historial"] = [{"semana": f"{s:%Y-%m-%d}", "casos": int(c)} for s, c in historial[fila["MUN"]].items()]
        registros.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in fila.items()})
    resumen = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corte_datos": f"{corte:%Y-%m-%d}",
        "semana_base": f"{semana_base:%Y-%m-%d}",
        "periodo_pronosticado": [f"{inicio_periodo:%Y-%m-%d}", f"{fin_periodo:%Y-%m-%d}"],
        "municipios_por_nivel": tabla["nivel"].value_counts().to_dict(),
        "municipios": registros,
    }
    (salida / "pronostico_actual.json").write_text(json.dumps(resumen, ensure_ascii=False))
    print(f"Semana base: {semana_base:%d/%m/%Y}   periodo: {inicio_periodo:%d/%m/%Y} a {fin_periodo:%d/%m/%Y}")
    print("Municipios por nivel:", resumen["municipios_por_nivel"])


if __name__ == "__main__":
    main()
