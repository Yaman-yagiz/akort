# MLflow sunucusu + Postgres ve S3 suruculeri (akort/mlflow:1).
#
# Eskiden resmi imaj her acilista `pip install psycopg2-binary boto3`
# yapiyordu: internete cikisi olmayan bir sunucuda (izole ag, DGX Spark
# kilavuzu Faz 6) MLflow hic acilmiyordu ve surumler sabit degildi. Suruculer
# artik derlemede, sabit surumlerle kurulur; acilis internet istemez.
FROM ghcr.io/mlflow/mlflow:v2.19.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.10 boto3==1.35.36
