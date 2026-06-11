FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/opt/evolvebench_harness

RUN pip install --no-cache-dir openai

COPY evolvebench_harness/ /opt/evolvebench_harness/evolvebench_harness/

WORKDIR /app
