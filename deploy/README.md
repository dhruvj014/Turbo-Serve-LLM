# Deployment & Observability

Standard visibility stack using Prometheus and Grafana.

## Running

```bash
docker-compose up -d
```

- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3000` (User/Pass: admin/admin)

## Dashboards

A pre-configured dashboard is available in `grafana/dashboards/llm_inference_dashboard.json`.
Import this JSON in Grafana to view:
- Request QPS
- P50/P95 Latency
- Token Throughput
