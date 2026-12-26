# VIGILIA — Deployment & Operations Handbook

**Version:** 1.0.0 (`VIGILIA ASCENDANT`)

---

## 1. Local Development Deployment (Docker Compose)

1. Copy `.env.example` to `.env` and replace all `CHANGE_ME_*` secrets.
2. Confirm `VIGILIA_AUTONOMY_MODE=MINIMUM` (factory-safe default, **INV-01**).
3. Launch the core infrastructure stack:
   ```bash
   docker compose up -d --build
   ```
4. Provision the 9 canonical Kafka topics and 9 DLQs:
   ```bash
   python scripts/setup/init_kafka_topics.py
   ```
5. Verify platform readiness and Prometheus telemetry:
   - `GET http://localhost:8000/health/live`
   - `GET http://localhost:8000/health/ready`
   - `GET http://localhost:8000/metrics`
   - Grafana: `http://localhost:3001`

---

## 2. Launching the Security Command Center (Next.js)

```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`. Use demo mode immediately or enter a JWT token obtained from `POST /api/v1/auth/login` to sync live telemetry, approve HITL actions, and control Emergency Stop.

---

## 3. Production-Oriented Kubernetes Deployment

Manifests in [vigilia-api.yaml](file:///c:/Users/Dev%20Mehta/Desktop/Vigila/infrastructure/k8s/vigilia-api.yaml) enforce:
- Restricted Pod Security Standards (`runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `drop: ["ALL"]`)
- Namespace-scoped `NetworkPolicy` allowing egress only to PostgreSQL (`5432`), Redis (`6379`), Kafka (`9092`), Elasticsearch (`9200`), and Neo4j (`7687`)
- Factory-default `VIGILIA_AUTONOMY_MODE=MINIMUM`

```bash
kubectl apply -f infrastructure/k8s/vigilia-api.yaml
```

---

## 4. Backup, Restore & Emergency Operations

- **PostgreSQL Backup:** `python scripts/setup/backup_postgres.py backup --output-dir backups`
- **PostgreSQL Restore:** `python scripts/setup/backup_postgres.py restore --dump-file backups/<file>.dump`
- **Audit Chain Integrity Check:** `GET /api/v1/audit/verify` (verifies SHA-256 chain from genesis)
- **Emergency Stop:** `POST /api/v1/config/emergency-stop` (`{"active": true, "reason": "..."}`) — halts all automated response execution immediately and fails closed if Redis state becomes unreachable (`INV-04`).
