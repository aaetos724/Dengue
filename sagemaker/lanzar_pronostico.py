import json
import time
from pathlib import Path

import boto3
from sagemaker.core import image_uris

RAIZ = Path(__file__).resolve().parent.parent
REGION = "us-east-2"
salidas = json.loads((RAIZ / "infra" / "salidas.json").read_text())["DengueBase"]
BUCKET, ROL = salidas["Bucket"], salidas["RolSageMakerArn"]

s3 = boto3.client("s3", region_name=REGION)
sm = boto3.client("sagemaker", region_name=REGION)

entrenamientos = sm.list_training_jobs(NameContains="dengue-xgboost", StatusEquals="Completed",
                                       SortBy="CreationTime", SortOrder="Descending")["TrainingJobSummaries"]
modelo = sm.describe_training_job(TrainingJobName=entrenamientos[0]["TrainingJobName"])["ModelArtifacts"]["S3ModelArtifacts"]
print("Modelo:", modelo)

for archivo in (RAIZ / "datos" / "entradas_pronostico").iterdir():
    s3.upload_file(str(archivo), BUCKET, f"pronostico/entradas/{archivo.name}")
s3.upload_file(str(RAIZ / "sagemaker" / "pronostico.py"), BUCKET, "codigo/pronostico/pronostico.py")

nombre = f"dengue-pronostico-{time.strftime('%Y%m%d-%H%M%S')}"
entrada = lambda nombre_canal, uri, destino: {"InputName": nombre_canal, "S3Input": {
    "S3Uri": uri, "LocalPath": destino, "S3DataType": "S3Prefix", "S3InputMode": "File"}}
sm.create_processing_job(
    ProcessingJobName=nombre,
    RoleArn=ROL,
    AppSpecification={"ImageUri": image_uris.retrieve("xgboost", region=REGION, version="3.2-0"),
                      "ContainerEntrypoint": ["python3", "/opt/ml/processing/input/codigo/pronostico.py"]},
    ProcessingInputs=[
        entrada("codigo", f"s3://{BUCKET}/codigo/pronostico/", "/opt/ml/processing/input/codigo"),
        entrada("datos", f"s3://{BUCKET}/pronostico/entradas/", "/opt/ml/processing/input/datos"),
        entrada("modelo", modelo, "/opt/ml/processing/input/modelo"),
    ],
    ProcessingOutputConfig={"Outputs": [{"OutputName": "pronostico", "S3Output": {
        "S3Uri": f"s3://{BUCKET}/pronostico/actual/", "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"}}]},
    ProcessingResources={"ClusterConfig": {"InstanceType": "ml.t3.large", "InstanceCount": 1, "VolumeSizeInGB": 10}},
    StoppingCondition={"MaxRuntimeInSeconds": 1800},
    Tags=[{"Key": "proyecto", "Value": "reto-dengue"}],
)
print("Processing Job:", nombre)
sm.get_waiter("processing_job_completed_or_stopped").wait(ProcessingJobName=nombre,
                                                         WaiterConfig={"Delay": 30, "MaxAttempts": 60})
info = sm.describe_processing_job(ProcessingJobName=nombre)
print("Estado:", info["ProcessingJobStatus"], info.get("FailureReason", ""))
inicio, fin = info.get("ProcessingStartTime"), info.get("ProcessingEndTime")
if inicio and fin:
    print(f"Duración: {(fin - inicio).total_seconds():.0f} s")

logs = boto3.client("logs", region_name=REGION)
for flujo in logs.describe_log_streams(logGroupName="/aws/sagemaker/ProcessingJobs", logStreamNamePrefix=nombre)["logStreams"]:
    for e in logs.get_log_events(logGroupName="/aws/sagemaker/ProcessingJobs", logStreamName=flujo["logStreamName"],
                                 startFromHead=True)["events"]:
        print(" ", e["message"].rstrip())

if info["ProcessingJobStatus"] == "Completed":
    destino = RAIZ / "datos" / "pronostico_actual.json"
    s3.download_file(BUCKET, "pronostico/actual/pronostico_actual.json", str(destino))
    print("Descargado en datos/pronostico_actual.json")
