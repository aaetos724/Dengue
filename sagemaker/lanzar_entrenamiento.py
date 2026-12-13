import io
import json
import tarfile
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

s3.upload_file(str(RAIZ / "datos" / "tabla_modelo.csv.gz"), BUCKET, "entrenamiento/tabla_modelo.csv.gz")

codigo = io.BytesIO()
with tarfile.open(fileobj=codigo, mode="w:gz") as tar:
    tar.add(RAIZ / "sagemaker" / "train.py", arcname="train.py")
s3.put_object(Bucket=BUCKET, Key="codigo/sourcedir.tar.gz", Body=codigo.getvalue())

nombre = f"dengue-xgboost-{time.strftime('%Y%m%d-%H%M%S')}"
hiper = {"arboles": "109", "max_depth": "8", "min_child_weight": "100", "learning_rate": "0.05",
         "subsample": "0.8", "colsample_bytree": "0.8",
         "sagemaker_program": json.dumps("train.py"),
         "sagemaker_submit_directory": json.dumps(f"s3://{BUCKET}/codigo/sourcedir.tar.gz")}

sm.create_training_job(
    TrainingJobName=nombre,
    RoleArn=ROL,
    AlgorithmSpecification={"TrainingImage": image_uris.retrieve("xgboost", region=REGION, version="3.2-0"),
                            "TrainingInputMode": "File"},
    HyperParameters=hiper,
    InputDataConfig=[{"ChannelName": "train", "DataSource": {"S3DataSource": {
        "S3DataType": "S3Prefix", "S3Uri": f"s3://{BUCKET}/entrenamiento/", "S3DataDistributionType": "FullyReplicated"}}}],
    OutputDataConfig={"S3OutputPath": f"s3://{BUCKET}/modelos/"},
    ResourceConfig={"InstanceType": "ml.g5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 10},
    StoppingCondition={"MaxRuntimeInSeconds": 1800},
    Tags=[{"Key": "proyecto", "Value": "reto-dengue"}],
)
print("Training Job:", nombre)
sm.get_waiter("training_job_completed_or_stopped").wait(TrainingJobName=nombre,
                                                       WaiterConfig={"Delay": 30, "MaxAttempts": 60})
info = sm.describe_training_job(TrainingJobName=nombre)
print("Estado:", info["TrainingJobStatus"], info.get("FailureReason", ""))
print("Segundos facturados:", info.get("BillableTimeInSeconds"))
logs = boto3.client("logs", region_name=REGION)
flujos = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=nombre)
for flujo in flujos["logStreams"]:
    eventos = logs.get_log_events(logGroupName="/aws/sagemaker/TrainingJobs",
                                  logStreamName=flujo["logStreamName"], startFromHead=True)["events"]
    for e in eventos:
        if e["message"].startswith(("validacion_", "Modelo final")):
            print(" ", e["message"].strip())
print("Modelo:", info["ModelArtifacts"]["S3ModelArtifacts"])
