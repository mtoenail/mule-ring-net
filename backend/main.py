import asyncio
import json
import os
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from data_generator import FinancialDataGenerator, generate_and_save_data
from graph_engine import HeteroGraphEngine
from feature_extractor import FeatureExtractor
from gnn_model import SubgraphGNNProcessor
from risk_fusion import RiskFusionEngine
from typology_engine import TypologyDetectionEngine
from copilot_sar import SARCopilotEngine

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="SentinelNet Network Intelligence API", version="1.0.0")

# CORS middleware config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure static folder exists and mount it
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse("static/index.html")

# Global instances
graph_engine = HeteroGraphEngine()
feature_extractor = FeatureExtractor(graph_engine)
gnn_processor = SubgraphGNNProcessor()
risk_engine = RiskFusionEngine()
typology_engine = TypologyDetectionEngine()
sar_engine = SARCopilotEngine()

# Keep a list of all transactions and details in memory
all_transactions = []
transaction_cache = {} # txn_id -> analysis results
active_websockets: List[WebSocket] = []
simulation_task = None
is_simulating = False

class TransactionPayload(BaseModel):
    transaction_id: str
    sender: str
    receiver: str
    amount: float
    currency: str = "INR"
    timestamp: str
    device_hash: Optional[str] = "JA3_default"
    ip: Optional[str] = "127.0.0.1"
    location: Optional[str] = "Mumbai"

@app.on_event("startup")
async def startup_event():
    print("Starting up SentinelNet Engines...")
    
    # 1. Generate or load synthetic data
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    
    # Run data generator
    generator = FinancialDataGenerator()
    generator.generate_entities(num_accounts=500, num_devices=80, num_merchants=20)
    generator.inject_typologies()
    generator.generate_normal_transactions(total_transactions=3000) # smaller for quick startup
    
    tx_df, acct_df, dev_df = generator.get_dataframe()
    
    # 2. Populate graph
    graph_engine.load_from_dataframes(tx_df, acct_df, dev_df)
    feature_extractor.fit_global_features()
    
    # 3. Pre-train GNN
    print("Pre-training GNN on synthetic dataset...")
    gnn_processor.train_unsupervised(tx_df, acct_df, dev_df, epochs=3)
    
    # 4. Fit Risk Fusion Engine
    print("Training XGBoost Risk Fusion model...")
    X, y = risk_engine.prepare_training_data(tx_df, acct_df, dev_df, graph_engine, feature_extractor, gnn_processor)
    risk_engine.train(X, y)
    
    # Save transactions in list
    global all_transactions
    all_transactions = generator.txn_list
    
    # Perform pre-analysis on known typology txns to prime the cache
    print("Pre-analyzing injected fraud scenarios...")
    for txn in all_transactions:
        # Index typologies and cache them
        if "txn_smurf" in txn["transaction_id"] or "txn_layer" in txn["transaction_id"] or "txn_dev" in txn["transaction_id"] or "txn_offshore" in txn["transaction_id"]:
            analyze_transaction_sync(txn)
            
    print("Startup setup finalized! Ready for clients.")

def analyze_transaction_sync(txn: Dict[str, Any]) -> Dict[str, Any]:
    txn_id = txn["transaction_id"]
    sender = txn["sender"]
    receiver = txn["receiver"]
    amount = float(txn["amount"])
    
    # 1. Update graph in real time with new transaction edge
    graph_engine.add_transaction_edge(
        txn_id, sender, receiver, amount, txn["timestamp"], txn.get("currency", "INR")
    )
    
    # 2. Extract local subgraphs
    sub = graph_engine.get_k_hop_subgraph([sender, receiver], k=2)
    
    # 3. Risk prediction
    risk = risk_engine.predict_risk(sender, receiver, amount, graph_engine, feature_extractor, gnn_processor)
    
    # 4. Check typologies
    s_typs = typology_engine.detect_typologies(sender, graph_engine, feature_extractor)
    r_typs = typology_engine.detect_typologies(receiver, graph_engine, feature_extractor)
    all_typs = s_typs + r_typs
    
    # Deduplicate typologies
    seen_typs = set()
    dedup_typs = []
    for t in all_typs:
        if t["typology"] not in seen_typs:
            seen_typs.add(t["typology"])
            dedup_typs.append(t)
            
    # Inject typology score bumps
    if dedup_typs:
        # Boost score if a specific structured typology is detected
        max_conf = max(t["confidence"] for t in dedup_typs)
        current_prob = risk["fraud_probability"]
        risk["fraud_probability"] = round(max(current_prob, max_conf + 0.05), 4)
        if risk["fraud_probability"] >= 0.85:
            risk["risk_level"] = "Critical"
        elif risk["fraud_probability"] >= 0.60:
            risk["risk_level"] = "High"
            
    # 5. Generate SAR Draft if suspicious
    sar_report = None
    if risk["fraud_probability"] >= 0.50:
        sar_report = sar_engine.generate_narrative(
            txn_id, sender, receiver, amount, txn.get("currency", "INR"), risk, dedup_typs, graph_engine
        )
        
    analysis = {
        "transaction_id": txn_id,
        "sender": sender,
        "receiver": receiver,
        "amount": amount,
        "currency": txn.get("currency", "INR"),
        "timestamp": txn["timestamp"],
        "device_hash": txn.get("device_hash"),
        "location": txn.get("location"),
        "risk_score": risk["fraud_probability"],
        "risk_level": risk["risk_level"],
        "explanations": risk["explanation_factors"],
        "typologies": dedup_typs,
        "sar_report": sar_report
    }
    
    transaction_cache[txn_id] = analysis
    return analysis

@app.post("/api/analyze")
async def analyze_transaction(payload: TransactionPayload):
    txn = payload.dict()
    analysis = analyze_transaction_sync(txn)
    return analysis

@app.get("/api/transactions")
async def get_transactions(limit: int = 100, risk_level: Optional[str] = None):
    # Sort transactions by timestamp desc
    results = []
    
    # Process from cache or construct basic data
    for txn in reversed(all_transactions):
        txn_id = txn["transaction_id"]
        if txn_id in transaction_cache:
            results.append(transaction_cache[txn_id])
        else:
            # Quick default for standard normal transactions
            results.append({
                "transaction_id": txn_id,
                "sender": txn["sender"],
                "receiver": txn["receiver"],
                "amount": float(txn["amount"]),
                "currency": txn.get("currency", "INR"),
                "timestamp": txn["timestamp"],
                "device_hash": txn.get("device_hash"),
                "location": txn.get("location"),
                "risk_score": 0.02,
                "risk_level": "Low",
                "explanations": ["Normal transaction activity"],
                "typologies": []
            })
            
    if risk_level:
        results = [r for r in results if r["risk_level"] == risk_level]
        
    return results[:limit]

@app.get("/api/subgraph/{node_id}")
async def get_subgraph(node_id: str, k: int = 2):
    if node_id not in graph_engine.G:
        # Check if the node matches device hash, etc.
        # Find corresponding node
        possible_nodes = [n for n in graph_engine.G.nodes() if node_id in n]
        if possible_nodes:
            node_id = possible_nodes[0]
        else:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found in the transaction network.")
            
    sub = graph_engine.get_k_hop_subgraph([node_id], k=k)
    return sub

@app.get("/api/sar/{txn_id}")
async def get_sar_report(txn_id: str):
    if txn_id in transaction_cache and transaction_cache[txn_id].get("sar_report"):
        return transaction_cache[txn_id]["sar_report"]
        
    # Check historical transactions and analyze on the fly
    txn_found = [t for t in all_transactions if t["transaction_id"] == txn_id]
    if txn_found:
        analysis = analyze_transaction_sync(txn_found[0])
        if analysis.get("sar_report"):
            return analysis["sar_report"]
            
    raise HTTPException(status_code=404, detail="SAR report not available for this transaction ID.")

# Websocket server for streaming transactions
@app.websocket("/ws/live-stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    print(f"WS Client connected. Active clients: {len(active_websockets)}")
    try:
        while True:
            # Just maintain connection; data is pushed asynchronously
            await websocket.receive_text()
    except WebSocketDisconnect:
        active_websockets.remove(websocket)
        print("WS Client disconnected.")

async def broadcast_transaction(analysis_data: Dict[str, Any]):
    dead_sockets = []
    for ws in active_websockets:
        try:
            await ws.send_text(json.dumps(analysis_data))
        except Exception:
            dead_sockets.append(ws)
            
    for ws in dead_sockets:
        if ws in active_websockets:
            active_websockets.remove(ws)

# Live stream simulation runner
async def simulation_loop():
    global is_simulating
    print("Starting transaction simulation loop...")
    
    # Ingesting synthetic list
    txn_index = 0
    # Filter to get a mix of normal and flagged typology transactions
    while is_simulating and txn_index < len(all_transactions):
        txn = all_transactions[txn_index]
        # Ingest and analyze
        analysis = analyze_transaction_sync(txn)
        
        # Broadcast via WebSockets
        await broadcast_transaction(analysis)
        
        # Interval delay between streaming events
        # Slow down on flagged fraud so the user can inspect in the dashboard
        delay = 2.5 if analysis["risk_score"] > 0.4 else 0.8
        await asyncio.sleep(delay)
        txn_index += 1
        
    is_simulating = False
    print("Simulation stream completed.")

@app.post("/api/demo/trigger")
async def trigger_demo_simulation(background_tasks: BackgroundTasks):
    """
    Spawns the transaction stream in the background
    """
    global is_simulating, simulation_task
    if is_simulating:
        return {"status": "running", "message": "Simulation is already active."}
        
    is_simulating = True
    background_tasks.add_task(run_demo_simulation_task)
    return {"status": "started", "message": "Demo transaction simulation started."}

async def run_demo_simulation_task():
    # Inject a set of 5 dramatic fraud transactions one by one
    demo_txns = [
        # 1. Device Ring Mule Transaction
        {
            "transaction_id": "txn_demo_device_ring_1",
            "sender": "acct_1701",
            "receiver": "acct_1710",
            "amount": 14200.0,
            "currency": "INR",
            "timestamp": "2026-07-23T07:15:00Z",
            "device_hash": "JA3_8899x77B",
            "ip": "185.220.101.5",
            "location": "Bengaluru"
        },
        # 2. Funnel-and-Flush Node 2
        {
            "transaction_id": "txn_demo_funnel_flush_2",
            "sender": "acct_1602",
            "receiver": "acct_1603",
            "amount": 78500.0,
            "currency": "INR",
            "timestamp": "2026-07-23T07:16:00Z",
            "device_hash": "JA3_7731x99B",
            "ip": "103.111.45.51",
            "location": "Mumbai"
        },
        # 3. Smurfing consolidation flush
        {
            "transaction_id": "txn_demo_smurf_flush",
            "sender": "acct_1500",
            "receiver": "acct_1999",
            "amount": 37200.0,
            "currency": "INR",
            "timestamp": "2026-07-23T07:17:00Z",
            "device_hash": "JA3_9981x12B",
            "ip": "198.51.100.42",
            "location": "Delhi"
        },
        # 4. Offshore Exit Transfer ( Cayman Islands )
        {
            "transaction_id": "txn_demo_offshore_laundering",
            "sender": "acct_1901",
            "receiver": "acct_1902",
            "amount": 745000.0,
            "currency": "USD",
            "timestamp": "2026-07-23T07:18:00Z",
            "device_hash": "JA3_1204x88B",
            "ip": "203.0.113.195",
            "location": "Mumbai"
        }
    ]
    
    # Broadcast standard normal txns first, then the critical ones
    # Normal transaction stream (5 items)
    normal_templates = [
        ("acct_1010", "merch_501", 120.0, "Retail", "Mumbai"),
        ("acct_1020", "acct_1030", 5000.0, "P2P", "Pune"),
        ("acct_1045", "merch_508", 1200.0, "Retail", "Delhi"),
        ("acct_1001", "acct_1100", 85000.0, "Salary", "Bengaluru"),
        ("acct_1090", "merch_512", 450.0, "Retail", "Hyderabad")
    ]
    
    for i, t_info in enumerate(normal_templates):
        norm_txn = {
            "transaction_id": f"txn_demo_norm_{i}",
            "sender": t_info[0],
            "receiver": t_info[1],
            "amount": t_info[2],
            "currency": "INR",
            "timestamp": datetime.datetime.now().isoformat() + "Z",
            "device_hash": "JA3_default",
            "ip": "127.0.0.1",
            "location": t_info[4]
        }
        # Ingest and broadcast
        analysis = analyze_transaction_sync(norm_txn)
        await broadcast_transaction(analysis)
        await asyncio.sleep(1.0)
        
    # Stream the fraud ones
    for fraud_txn in demo_txns:
        # Ingest and broadcast
        fraud_txn["timestamp"] = datetime.datetime.now().isoformat() + "Z"
        analysis = analyze_transaction_sync(fraud_txn)
        await broadcast_transaction(analysis)
        await asyncio.sleep(3.0) # longer pause so judges can read the SAR & inspect graph

    global is_simulating
    is_simulating = False

@app.post("/api/demo/stop")
async def stop_simulation():
    global is_simulating
    is_simulating = False
    return {"status": "stopped", "message": "Demo simulation stopped."}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
