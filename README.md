# Copiloto Dengue

Copiloto que pronostica cuántos casos de dengue habrá en cada municipio de México en las próximas 4 semanas y convierte ese pronóstico en una recomendación clara para la población o para el personal de salud.

**Demo en línea:** https://main.d26nbtr7pkeynw.amplifyapp.com

Proyecto para el **Reto 1: Copilotos inteligentes** (Amazon SageMaker + Amazon Bedrock).

## Problema

El dengue en México crece cada año en temporada de lluvias, y en 2024 tuvo el brote más grande del periodo 2020-2026. Los datos abiertos de la Dirección General de Epidemiología (DGE) se publican casi a diario, pero son tablas con más de un millón de registros: una jurisdicción sanitaria o una persona no puede leerlas para saber si su municipio va a tener un brote ni qué hacer al respecto.

## Solución

1. Un modelo **XGBoost entrenado en Amazon SageMaker** pronostica los casos de las próximas 4 semanas para los 2,074 municipios con casos registrados.
2. El pronóstico se compara con lo normal de esas semanas en cada municipio y se asigna un **nivel de alerta**: alto, medio o bajo.
3. **Amazon Bedrock** convierte los números en una recomendación en lenguaje sencillo, adaptada a quien la lee:
   - **Población:** qué significa, medidas de "lava, tapa, voltea y tira" y cuándo ir al médico.
   - **Personal de salud:** operativos, campañas y qué vigilar.
4. Una página web permite buscar cualquier municipio y ver su pronóstico, su historial y la recomendación.

## Arquitectura

```mermaid
flowchart LR
    DGE[Datos abiertos DGE<br/>dengue 2020-2026] --> PREP[Preparación<br/>casos por semana]
    NASA[NASA POWER<br/>clima diario] --> PREP
    PREP --> S3[(Amazon S3)]
    S3 --> TRAIN[SageMaker<br/>Training Job<br/>XGBoost]
    TRAIN --> MODELO[(Modelo en S3)]
    MODELO --> PROC[SageMaker<br/>Processing Job<br/>pronóstico actual]
    S3 --> PROC
    PROC --> PRON[(Pronóstico por<br/>municipio en S3)]
    WEB[Página web<br/>AWS Amplify] --> API[Amazon API Gateway]
    API --> LAMBDA[AWS Lambda<br/>copiloto]
    PRON --> LAMBDA
    LAMBDA --> BEDROCK[Amazon Bedrock<br/>recomendación]
    BEDROCK --> LAMBDA
```

| Servicio | Para qué se usa |
|---|---|
| **Amazon SageMaker Training Job** | Entrena el modelo, lo valida con 2024 y lo reentrena con todos los datos |
| **Amazon SageMaker Processing Job** | Calcula las variables y el pronóstico actual de todos los municipios |
| **Amazon Bedrock** | Redacta la recomendación a partir del pronóstico (Amazon Nova 2 Lite; el código también admite Claude Haiku 4.5) |
| **AWS Lambda** | Lee el pronóstico de un municipio, arma el contexto y llama a Bedrock |
| **Amazon API Gateway** | API HTTP pública con límite de peticiones |
| **Amazon S3** | Datos, modelo entrenado y pronósticos (privado y cifrado) |
| **AWS Amplify Hosting** | Página web de la demo |
| **AWS CDK** | Toda la infraestructura como código (`infra/app.py`) |

El pronóstico se calcula para todos los municipios de una sola vez y se guarda; la página solo lo consulta. Así no hace falta un endpoint de SageMaker encendido todo el tiempo y el costo es mínimo. Por ahora el cálculo se lanza con un script (`sagemaker/lanzar_pronostico.py`); automatizarlo cada semana con Amazon EventBridge es el siguiente paso.

## Datos

- **Casos:** [bases históricas de enfermedades transmitidas por vector](https://www.gob.mx/salud/documentos/datos-abiertos-bases-historicas-de-enfermedades-transmitidas-por-vector), DGE, 2020-2026. Se cuentan los casos probables y confirmados por municipio de residencia y semana de inicio de síntomas. El diccionario de datos está en `diccionario/`.
- **Coordenadas:** Catálogo Único de Claves Geoestadísticas del INEGI (cabeceras municipales).
- **Clima:** NASA POWER, lluvia, temperatura y humedad diarias de 2019 a 2026.

## Modelo

**Target:** casos de las semanas t+1 a t+4 en cada municipio. Como los casos recientes tardan en registrarse, cada pronóstico parte de la penúltima semana terminada, que ya está completa.

**Separación por tiempo, sin fuga de información:**

| Conjunto | Años | Uso |
|---|---|---|
| Entrenamiento | 2020-2023 | Aprender |
| Validación | 2024 | Elegir el modelo y sus parámetros |
| Prueba | 2025-2026 | Medir una sola vez, al final |

Todas las variables usan solo el pasado. Una prueba de recorte confirmó que recalcularlas con los datos cortados en cuatro fechas distintas da exactamente lo mismo.

**Variables (15):** casos recientes del municipio y su tendencia, mismo periodo del año pasado, promedio de años previos, promedio histórico del municipio, casos y tendencia del estado, semana del año y entidad.

**Modelo elegido:** XGBoost con objetivo Poisson que parte de la persistencia (repetir los casos de las últimas 4 semanas) y aprende cuánto van a subir o bajar. Así puede pronosticar brotes más grandes que los vistos al entrenar.

**Nivel de alerta** (reglas fijadas antes de ver resultados):

| Nivel | Regla |
|---|---|
| Alto | Al menos 20 casos esperados y más del doble de lo normal |
| Medio | Al menos 5 casos esperados y más de lo normal |
| Bajo | Todo lo demás |

### Resultados en la prueba (2025-2026)

| | Persistencia | Modelo |
|---|---|---|
| Error en casos (MAE, filas con 20 casos o más) | 29.4 | **25.1** |
| Alertas altas detectadas | 60 % | **68 %** |
| Avisos que eran reales | 60 % | 61 % |
| Municipios con brote sin aviso (de 184) | 12 | **8** |
| Semanas de atraso al inicio del brote (promedio) | 2.1 | **1.0** |

La persistencia es la línea base: pronosticar que las próximas 4 semanas tendrán los mismos casos que las últimas 4.

### Lo que probamos y no funcionó

- **Aprender en logaritmos:** pronosticaba alrededor de 3/4 de los casos reales y avisaba tarde. Se cambió a Poisson.
- **Clima (lluvia, temperatura y humedad):** se agregaron 8 variables sin fuga y se compararon en validación. Mejoró apenas el error en casos, pero detectó menos alertas y avisó más tarde, así que no se adoptó. El clima se usa solo como contexto en la recomendación.

### Limitaciones

- En años tranquilos pronostica de más (sesgo de 1.15 en la prueba), lo que genera falsas alarmas.
- Con datos de casos no se puede anticipar el inicio de un brote: el modelo reacciona cuando los casos empiezan a subir.
- Los brotes pequeños y cortos son los que más se escapan.
- El nivel compara contra lo normal de cada municipio. Un municipio con muchos casos puede salir en "bajo" si así es cada año; por eso la página siempre muestra también el número de casos.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `dengue_eda.ipynb` | Descarga los datos de la DGE, los une en parquet y genera las gráficas de exploración |
| `modelo_pronostico.ipynb` | Los 7 pasos del modelo: target, separación, variables, línea base, entrenamiento, ajuste y prueba final |
| `clima.ipynb` | Coordenadas, descarga del clima, variables y comparación con y sin clima |
| `datos/bronze/` | Datos crudos de la DGE (CSV por año) y su versión unida en parquet |
| `graficas/` | Gráficas de exploración |
| `diccionario/` | Diccionario de datos de la DGE |
| `sagemaker/` | Entrenamiento y pronóstico en SageMaker |
| `lambda/copiloto.py` | Lambda que une el pronóstico con Bedrock |
| `infra/app.py` | Infraestructura con AWS CDK |
| `web/` | Página de la demo y su despliegue en Amplify |
| `pyproject.toml`, `uv.lock` | Dependencias del análisis con uv |
| `requirements.txt` | Dependencias completas, incluidas las de AWS |
| `explicacion_copiloto_dengue.pdf` | Resumen visual del proyecto |

## Cómo reproducirlo

Requisitos: Python 3.12 o más reciente, Node.js (para CDK) y una cuenta de AWS con acceso a Amazon Bedrock.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Ejecutar en orden `dengue_eda.ipynb`, `modelo_pronostico.ipynb` y `clima.ipynb`. Los datos crudos están en `datos/bronze/`; los archivos que generan los notebooks en `datos/` no se suben al repositorio.
2. Desplegar la infraestructura:

   ```bash
   cd infra
   npx aws-cdk bootstrap
   npx aws-cdk deploy DengueBase --outputs-file salidas.json
   ```

3. Exportar la tabla del modelo, entrenar y pronosticar en SageMaker:

   ```bash
   python -c "import pandas as pd; pd.read_parquet('datos/tabla_modelo.parquet').to_csv('datos/tabla_modelo.csv.gz', index=False)"
   python sagemaker/lanzar_entrenamiento.py
   python sagemaker/preparar_entradas.py
   python sagemaker/lanzar_pronostico.py
   ```

4. Publicar la página (antes, cambiar la constante `API` de `web/index.html` por la salida `ApiUrl` del paso 2):

   ```bash
   python web/desplegar.py
   ```

Para borrar todo: `npx aws-cdk destroy DengueBase` y eliminar la app `copiloto-dengue` en Amplify.

## Costos

Todo corre por demanda:

- El entrenamiento tomó 84 segundos facturados y el pronóstico unos 2 minutos.
- Lambda, API Gateway y Amplify están dentro de la capa gratuita para el uso de una demo.
- Bedrock cobra por cada recomendación generada, que cuesta fracciones de centavo.

## Siguientes pasos

- **Automatizar con Amazon EventBridge:** descargar los datos nuevos y recalcular el pronóstico cada semana.
- **Agente de Amazon Bedrock:** que el usuario converse con el copiloto ("¿cómo está Tapachula comparado con el año pasado?") y el agente consulte el pronóstico y el histórico como herramientas.
- **Datos que anticipen el inicio de los brotes:** serotipos circulantes e índices entomológicos de las brigadas.
- **Validar las recomendaciones** con personal de salud.

## Aviso

Es un pronóstico estadístico con fines demostrativos. No sustituye la valoración médica ni las indicaciones de las autoridades de salud.
