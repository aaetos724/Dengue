import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

VARIABLES = [
    "casos_sem_t", "casos_2sem", "casos_4sem", "casos_8sem", "crec_2sem", "crec_4sem",
    "anio_pasado_mismo_periodo", "anio_pasado_4sem", "promedio_anios_previos", "promedio_historico_mun",
    "estado_4sem", "estado_crec_4sem", "semana_sin", "semana_cos", "entidad",
]


def persistencia(d):
    return d["casos_4sem"].fillna(d["casos_2sem"] * 2).fillna(d["casos_sem_t"] * 4)


def matriz(d):
    return xgb.DMatrix(d[VARIABLES], label=d["target"], base_margin=np.log1p(persistencia(d)))


def nivel_alerta(esperados, normal):
    normal = np.nan_to_num(np.asarray(normal, dtype=float))
    esperados = np.asarray(esperados, dtype=float)
    return np.select([(esperados >= 20) & (esperados > 2 * normal), (esperados >= 5) & (esperados > normal)],
                     ["alto", "medio"], "bajo")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arboles", type=int, default=109)
    p.add_argument("--max_depth", type=int, default=8)
    p.add_argument("--min_child_weight", type=float, default=100)
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample_bytree", type=float, default=0.8)
    p.add_argument("--datos", default="/opt/ml/input/data/train")
    p.add_argument("--modelo", default="/opt/ml/model")
    a = p.parse_args()

    params = {"objective": "count:poisson", "eta": a.learning_rate, "max_depth": a.max_depth,
              "min_child_weight": a.min_child_weight, "subsample": a.subsample,
              "colsample_bytree": a.colsample_bytree, "tree_method": "hist", "seed": 42}

    tabla = pd.read_csv(Path(a.datos) / "tabla_modelo.csv.gz", dtype={"MUN": str}, parse_dates=["SEMANA"])
    entren = tabla[tabla["conjunto"] == "entrenamiento"]
    valid = tabla[tabla["conjunto"] == "validacion"]

    revision = xgb.train(params, matriz(entren), num_boost_round=a.arboles)
    pred = revision.predict(matriz(valid))
    real = valid["target"].to_numpy()
    activos = real >= 20
    alto_real = nivel_alerta(real, valid["promedio_anios_previos"]) == "alto"
    alto_pred = nivel_alerta(pred, valid["promedio_anios_previos"]) == "alto"
    print(f"validacion_mae={np.abs(real - pred).mean():.4f};")
    print(f"validacion_mae20={np.abs(real - pred)[activos].mean():.4f};")
    print(f"validacion_sesgo={pred.sum() / real.sum():.4f};")
    print(f"validacion_detecta={(alto_real & alto_pred).sum() / alto_real.sum() * 100:.2f};")

    final = tabla[tabla["target"].notna()]
    modelo = xgb.train(params, matriz(final), num_boost_round=a.arboles)
    salida = Path(a.modelo)
    salida.mkdir(parents=True, exist_ok=True)
    modelo.save_model(salida / "modelo.json")
    (salida / "config.json").write_text(json.dumps({
        "variables": VARIABLES, "params": params, "arboles": a.arboles,
        "filas_entrenamiento": len(final),
        "semanas": [str(final["SEMANA"].min().date()), str(final["SEMANA"].max().date())],
    }, indent=1))
    print(f"Modelo final entrenado con {len(final):,} filas")


if __name__ == "__main__":
    main()
