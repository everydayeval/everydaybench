FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/opt/everydaybench_harness

RUN pip install --no-cache-dir \
      openai==2.53.0 \
      jsonschema==4.26.0 \
      openpyxl==3.1.5 \
      Pillow==12.3.0 \
      playwright==1.62.0 \
      pypdf==6.16.1 \
    && python -m playwright install --with-deps chromium

COPY everydaybench_harness/ /opt/everydaybench_harness/everydaybench_harness/

# The grounding judge re-reads disputed pages with a pinned Codex release. It is
# unpacked under /opt and kept off PATH, so the task agent's tools are unchanged.
RUN python -m everydaybench_harness.grounding_agent_fallback install

# Workbooks saved without formula results are calculated by the judge with a pinned
# formula engine. It is installed under /opt, outside the default Python path.
RUN python -m everydaybench_harness.workbook_values install

COPY data/bank-full.csv /input/bank-full.csv
COPY data/PROVENANCE.md /input/PROVENANCE.md

WORKDIR /app
