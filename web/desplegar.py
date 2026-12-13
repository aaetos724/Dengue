import io
import ssl
import time
import urllib.request
import zipfile
from pathlib import Path

import boto3
import certifi

REGION = "us-east-2"
NOMBRE = "copiloto-dengue"
RAMA = "main"
CARPETA = Path(__file__).resolve().parent

amplify = boto3.client("amplify", region_name=REGION)
apps = [a for a in amplify.list_apps()["apps"] if a["name"] == NOMBRE]
app = apps[0] if apps else amplify.create_app(name=NOMBRE, platform="WEB", tags={"proyecto": "reto-dengue"})["app"]
ramas = [b["branchName"] for b in amplify.list_branches(appId=app["appId"])["branches"]]
if RAMA not in ramas:
    amplify.create_branch(appId=app["appId"], branchName=RAMA, stage="PRODUCTION")

paquete = io.BytesIO()
with zipfile.ZipFile(paquete, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(CARPETA / "index.html", "index.html")

despliegue = amplify.create_deployment(appId=app["appId"], branchName=RAMA)
urllib.request.urlopen(urllib.request.Request(despliegue["zipUploadUrl"], data=paquete.getvalue(), method="PUT",
                                              headers={"Content-Type": "application/zip"}),
                       context=ssl.create_default_context(cafile=certifi.where()))
amplify.start_deployment(appId=app["appId"], branchName=RAMA, jobId=despliegue["jobId"])
while True:
    estado = amplify.get_job(appId=app["appId"], branchName=RAMA, jobId=despliegue["jobId"])["job"]["summary"]["status"]
    if estado in ("SUCCEED", "FAILED", "CANCELLED"):
        break
    time.sleep(5)
print("Estado:", estado)
print(f"URL: https://{RAMA}.{app['defaultDomain']}")
