import json
import os

import boto3

BUCKET = os.environ["BUCKET"]
CLAVE_PRONOSTICO = os.environ.get("CLAVE_PRONOSTICO", "pronostico/actual/pronostico_actual.json")
MODELO = os.environ.get("MODELO_BEDROCK", "us.amazon.nova-2-lite-v1:0")

s3 = boto3.client("s3")
bedrock = boto3.client("bedrock-runtime")
_cache = {}

PERFILES = {
    "poblacion": "una persona que vive en el municipio, sin conocimientos médicos",
    "salud": "personal de la jurisdicción sanitaria o del ayuntamiento que decide acciones de control del mosquito",
}

SISTEMA = """Eres un copiloto de vigilancia epidemiológica de dengue en México. Recibes el pronóstico de un modelo de \
aprendizaje automático (XGBoost entrenado en Amazon SageMaker con datos abiertos de la Dirección General de \
Epidemiología) y lo conviertes en una recomendación clara para quien lo va a leer.

Reglas:
- Escribe en español de México, con palabras sencillas y frases cortas. Háblale de tú al lector.
- Usa solo los números que vienen en los datos. No inventes cifras, fechas ni fuentes.
- El pronóstico es una estimación: dilo una vez, sin exagerar ni minimizar.
- No diagnostiques ni recetes medicamentos. Ante fiebre, indica acudir al médico y evitar automedicarse.
- Si la lluvia reciente está por encima de lo normal, menciónalo como motivo para eliminar criaderos.
- Para la población, recomienda solo medidas oficiales de la Secretaría de Salud: "lava, tapa, voltea y tira" recipientes con agua, patio limpio, repelente, mosquiteros, ropa de manga larga y facilitar la visita de las brigadas. No inventes otras medidas.
- Usa las comparaciones que ya vienen calculadas en los datos; no hagas tus propias divisiones.
- Formato en Markdown, sin encabezados con #; cada sección empieza con su nombre en negritas:
  1. **Qué significa** (2 o 3 frases: nivel, casos esperados contra lo normal y tendencia).
  2. **Qué hacer** (3 a 5 viñetas concretas para este lector).
  3. **Cuándo buscar atención médica** (1 o 2 viñetas; si el lector es personal de salud, cambia esta sección por \
**Qué vigilar**).
- Máximo 180 palabras."""


def pronostico():
    if "datos" not in _cache:
        cuerpo = s3.get_object(Bucket=BUCKET, Key=CLAVE_PRONOSTICO)["Body"].read()
        datos = json.loads(cuerpo)
        datos["por_mun"] = {m["MUN"]: m for m in datos["municipios"]}
        _cache["datos"] = datos
    return _cache["datos"]


def respuesta(codigo, cuerpo):
    return {"statusCode": codigo, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(cuerpo, ensure_ascii=False)}


def comparar(valor, normal, unidad=""):
    if valor is None or normal is None:
        return "sin dato para comparar"
    if normal == 0:
        return "lo normal es 0" if valor == 0 else "por encima de lo normal (normalmente no hay)"
    veces = valor / normal
    if veces >= 1.5:
        return f"{veces:.1f} veces lo normal"
    if veces > 1.1:
        return "un poco por encima de lo normal"
    if veces >= 0.9:
        return "parecido a lo normal"
    return "por debajo de lo normal"


def redondear(valor):
    return "sin dato" if valor is None else round(valor)


def describir(m, datos):
    lineas = [
        f"Municipio: {m['municipio'].title()}, {m['estado'].title()}",
        f"Periodo pronosticado: {datos['periodo_pronosticado'][0]} a {datos['periodo_pronosticado'][1]}",
        f"Nivel de alerta: {m['nivel']} (alto = al menos 20 casos esperados y más del doble de lo normal; "
        f"medio = al menos 5 casos y más de lo normal; bajo = lo demás)",
        f"Casos esperados en esas 4 semanas: {round(m['casos_esperados'])}",
        f"Lo normal en esas semanas (promedio de años previos): {redondear(m['normal'])}",
        f"Casos esperados comparados con lo normal: {comparar(m['casos_esperados'], m['normal'])}",
        f"Mismo periodo del año pasado: {redondear(m['anio_pasado_mismo_periodo'])}",
        f"Casos en las últimas 4 semanas con datos completos: {redondear(m['casos_4sem'])}",
        f"Cambio contra las 4 semanas anteriores: {redondear(m['crec_4sem_pct'])} %",
        f"Casos en todo el estado en las últimas 4 semanas: {redondear(m['estado_4sem'])}",
        f"Lluvia de las últimas 4 semanas: {m['lluvia_4sem_mm']} mm (normal: {m['lluvia_4sem_normal_mm']} mm; "
        f"{comparar(m['lluvia_4sem_mm'], m['lluvia_4sem_normal_mm'])})",
        f"Temperatura media de las últimas 4 semanas: {m['temp_media_4sem']} °C "
        f"(normal: {m['temp_media_4sem_normal']} °C)",
        f"Humedad relativa media: {m['humedad_4sem']} %",
    ]
    return "\n".join(lineas)


def recomendar(m, datos, perfil):
    mensaje = (f"Lector: {PERFILES[perfil]}.\n\nDatos del pronóstico:\n{describir(m, datos)}\n\n"
               "Escribe la recomendación.")
    r = bedrock.converse(
        modelId=MODELO,
        system=[{"text": SISTEMA}],
        messages=[{"role": "user", "content": [{"text": mensaje}]}],
        inferenceConfig={"maxTokens": 600, "temperature": 0.3},
    )
    return r["output"]["message"]["content"][0]["text"]


def handler(event, context):
    ruta = event.get("rawPath", "")
    params = event.get("queryStringParameters") or {}
    datos = pronostico()
    general = {k: datos[k] for k in ("generado", "corte_datos", "semana_base", "periodo_pronosticado",
                                     "municipios_por_nivel")}

    if ruta.endswith("/municipios"):
        lista = [{k: m[k] for k in ("MUN", "estado", "municipio", "nivel", "casos_esperados")}
                 for m in datos["municipios"]]
        return respuesta(200, {**general, "municipios": lista})

    if ruta.endswith("/pronostico") or ruta.endswith("/recomendacion"):
        m = datos["por_mun"].get(params.get("mun", ""))
        if m is None:
            return respuesta(404, {"error": "Municipio no encontrado"})
        cuerpo = {**general, "municipio": m}
        if ruta.endswith("/recomendacion"):
            perfil = params.get("perfil", "poblacion")
            if perfil not in PERFILES:
                return respuesta(400, {"error": "perfil debe ser poblacion o salud"})
            cuerpo["perfil"] = perfil
            cuerpo["recomendacion"] = recomendar(m, datos, perfil)
            cuerpo["modelo_bedrock"] = MODELO
        return respuesta(200, cuerpo)

    return respuesta(404, {"error": "Ruta no encontrada"})
