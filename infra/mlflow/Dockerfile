# MLflow server + Postgres and S3 drivers (akort/mlflow:1).
#
# The official image used to run `pip install psycopg2-binary boto3` on every
# start: on a server without internet access (isolated network, DGX Spark
# guide Phase 6) MLflow never started and the versions were not pinned. The drivers
# are now installed at build time with pinned versions; startup needs no internet.
FROM ghcr.io/mlflow/mlflow:v2.19.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.10 boto3==1.35.36
