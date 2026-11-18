FROM python:3.12-slim

WORKDIR /app
COPY weekly_demand.py ./
COPY data/raw/sales_with_sku.csv ./data/raw/sales_with_sku.csv

ENTRYPOINT ["python", "weekly_demand.py"]
