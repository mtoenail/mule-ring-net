# SentinelNet (AegisGraph) — Network Intelligence Engine

**SentinelNet** is a real-time transaction intelligence platform designed to detect offshore money mule rings, smurfing cells, funnel-and-flush layering chains, and shared-device fraud networks in financial networks.

It shifts the paradigm of fraud detection from standard transactional anomalies (*"Does this transaction look suspicious?"*) to network topological intelligence (*"What criminal group does this account belong to?"*), combining a **Custom Graph Neural Network (GNN)**, a **behavioral XGBoost Risk Fusion engine**, rule-based typology detectors, and an **Explainable AI SAR Copilot** into a single glassmorphic visual web console.

---

## 🚀 Key Features

* **Layer 1: Real-Time Ingestion**: Simulates high-throughput financial streams, blending normal consumer behaviors (salary, shopping, peer-to-peer) with injected money laundering cells.
* **Layer 2: Dynamic Heterogeneous Graph Store**: Maintains in-memory connections between `Account`, `Device`, `IP`, `Location`, `Merchant`, and `Country` nodes.
* **Layer 3: Sub-50ms k-Hop Context Engine**: Dynamically retrieves local 2-hop/3-hop graph context around accounts when a transaction initiates.
* **Layer 4: Custom GraphSAGE GNN**: 2-layer Graph Neural Network written in pure PyTorch that generates 128-dimensional topological structural embeddings.
* **Layer 5: XGBoost Risk Fusion**: Combines GNN embeddings, network graph centrality metrics (PageRank, clustering), and transaction velocity into a final risk probability.
* **Layer 6: Typology Engine**: Heuristically detects structured patterns (Smurfing, Funnel-and-Flush, Device Rings, and Offshore Cash-outs).
* **Layer 7: SAR Copilot**: Instantly drafts regulator-ready Suspicious Activity Reports (SAR) based on graph structural and behavioral evidence.
* **Layer 8: Interactive UI**: A glassmorphic dark-mode web console with real-time risk feeds, Cytoscape network diagrams, click-to-expand graph nodes, and SAR draft copy/download tools.

---

## 🛠️ Quick Start

### Option A: Local Run (Recommended)

1. **Install Python Dependencies**:
   ```bash
   python -m pip install fastapi uvicorn websockets pandas scikit-learn xgboost networkx torch
   ```

2. **Launch Server**:
   ```bash
   python backend/main.py
   ```

3. **Access Dashboard**:
   Open a browser and navigate to: **`http://localhost:8000/`**

---

### Option B: Docker Compose

1. **Build and Run**:
   ```bash
   docker-compose up --build
   ```

2. **Access Dashboard**:
   Open a browser and navigate to: **`http://localhost:8000/`**

---

## 🔍 API Documentation

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `GET /` | `GET` | Serves the interactive visual web dashboard |
| `GET /api/transactions` | `GET` | Returns lists of recently analyzed transactions |
| `POST /api/analyze` | `POST` | Ingests and analyzes a transaction payload in real time |
| `GET /api/subgraph/{node_id}` | `GET` | Extracts a k-hop local subgraph around the selected node |
| `GET /api/sar/{txn_id}` | `GET` | Fetches the auto-generated regulator SAR draft report |
| `POST /api/demo/trigger` | `POST` | Initiates the 60-second hackathon judge showcase scenario |
| `POST /api/demo/stop` | `POST` | Stops the live simulation stream |
| `WS /ws/live-stream` | `WS` | WebSocket endpoint streaming transaction risk analytics |

---

## 🔬 Hackathon Showcase Demo Flow (60 Seconds)

1. Open **`http://localhost:8000/`** in a browser.
2. Observe the initial state populated by synthetic transactions.
3. Click the **"Run 60s Demo Showcase"** button in the top-right corner.
4. A series of legitimate retail, salary, and standard P2P transfers streams into the feed first, scoring low (~0.1% risk score).
5. Suddenly, four high-impact criminal networks initiate:
   * **Device Ring**: Accounts share a device ID, sweeping funds instantly (scores 100% - Critical).
   * **Smurfing Consolidation**: Multiple accounts dump small amounts to a hub, which flushes them (scores 100% - Critical).
   * **Offshore Extraction**: Domestic funds accumulate, then exit to a Cayman Islands account (scores 100% - Critical).
6. Click on the flagged red transaction. The **Network visualizer** dynamically shifts, highlighting the mule accounts (red) and shared device fingerprints (purple).
7. Click the **"Inspect Regulatory SAR Draft"** button to view the compliance draft. Copy or download it.
