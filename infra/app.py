from pathlib import Path

import aws_cdk as cdk
from aws_cdk import aws_apigatewayv2 as apigw
from aws_cdk import aws_apigatewayv2_integrations as integraciones
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from constructs import Construct

RAIZ = Path(__file__).resolve().parent.parent
MODELOS_BEDROCK = {
    "us.amazon.nova-2-lite-v1:0": "amazon.nova-2-lite-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": "anthropic.claude-haiku-4-5-20251001-v1:0",
}
MODELO_ACTIVO = "us.amazon.nova-2-lite-v1:0"


class DengueBase(cdk.Stack):
    def __init__(self, scope: Construct, id: str, **kwargs):
        super().__init__(scope, id, **kwargs)

        bucket = s3.Bucket(
            self, "Datos",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            removal_policy=cdk.RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        rol_sagemaker = iam.Role(
            self, "RolSageMaker",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Entrenamiento y procesamiento del modelo de dengue",
        )
        bucket.grant_read_write(rol_sagemaker)
        rol_sagemaker.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
            resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/sagemaker/*"],
        ))
        rol_sagemaker.add_to_policy(iam.PolicyStatement(
            actions=["cloudwatch:PutMetricData"],
            resources=["*"],
            conditions={"StringEquals": {"cloudwatch:namespace": "/aws/sagemaker/TrainingJobs"}},
        ))
        rol_sagemaker.add_to_policy(iam.PolicyStatement(
            actions=["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
                     "ecr:BatchCheckLayerAvailability"],
            resources=["*"],
        ))

        copiloto = _lambda.Function(
            self, "Copiloto",
            runtime=_lambda.Runtime.PYTHON_3_13,
            handler="copiloto.handler",
            code=_lambda.Code.from_asset(str(RAIZ / "lambda")),
            timeout=cdk.Duration.seconds(30),
            memory_size=512,
            environment={"BUCKET": bucket.bucket_name, "MODELO_BEDROCK": MODELO_ACTIVO},
            log_retention=logs.RetentionDays.ONE_MONTH,
        )
        bucket.grant_read(copiloto, "pronostico/actual/*")
        copiloto.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{p}" for p in MODELOS_BEDROCK]
            + [f"arn:aws:bedrock:*::foundation-model/{m}" for m in MODELOS_BEDROCK.values()],
        ))

        api = apigw.HttpApi(
            self, "Api",
            cors_preflight=apigw.CorsPreflightOptions(allow_origins=["*"], allow_methods=[apigw.CorsHttpMethod.GET]),
        )
        integracion = integraciones.HttpLambdaIntegration("CopilotoIntegracion", copiloto)
        for ruta in ["/municipios", "/pronostico", "/recomendacion"]:
            api.add_routes(path=ruta, methods=[apigw.HttpMethod.GET], integration=integracion)
        api.default_stage.node.default_child.default_route_settings = \
            apigw.CfnStage.RouteSettingsProperty(throttling_rate_limit=5, throttling_burst_limit=10)

        cdk.CfnOutput(self, "Bucket", value=bucket.bucket_name)
        cdk.CfnOutput(self, "RolSageMakerArn", value=rol_sagemaker.role_arn)
        cdk.CfnOutput(self, "ApiUrl", value=api.api_endpoint)


app = cdk.App()
DengueBase(app, "DengueBase", env=cdk.Environment(region="us-east-2"))
cdk.Tags.of(app).add("proyecto", "reto-dengue")
app.synth()
