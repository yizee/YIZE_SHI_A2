FROM apache/airflow:3.1.6-python3.11

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY src /opt/airflow/project/src
COPY dags /opt/airflow/project/dags
COPY scripts /opt/airflow/project/scripts

ENV PROJECT_ROOT=/opt/airflow/project
ENV PYTHONPATH=/opt/airflow/project/src

WORKDIR /opt/airflow/project
