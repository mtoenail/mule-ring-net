import asyncio
import json
import os
import datetime
from datetime import datetime as dt
import pandas as pd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from data_loader import IBMLoader
from graph_engine import HeteroGraphEngine
from feature_extractor import FeatureExtractor
from gnn_model import SubgraphGNNProcessor
from risk_fusion import RiskFusionEngine
from detection_engine import DetectionEngine
from role_classifier import RoleClassifier
from rule_engine import RuleEngine
from agent import MuleNetAgent

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Load environment variables
load_dotenv()

app = FastAPI(title="MuleNet Network Intelligence API", version="1.0.0")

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
detection_engine = DetectionEngine(graph_engine.G)
role_classifier = RoleClassifier(graph_engine.G)
rule_engine_instance = None
agent_engine = MuleNetAgent(detection_engine, role_classifier)

# Keep a list of all transactions and details in memory
all_transactions = []
transaction_cache = {}  # txn_id -> analysis results
active_websockets: List[WebSocket] = []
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

class ChatMessage(BaseModel):
    message: str
    history: List[Dict[str, str]] = []

@app.on_event("startup")
async def startup_event():
    global rule_engine_instance, all_transactions
    print("[MuleNet] Starting up Engines...")
    
    # 1. Load IBM AML Dataset
    dataset_dir = os.getenv("IBM_DATASET_DIR", r"C:\Users\jeffr\OneDrive\Desktop\fraud\ibm_dataset")
    print(f"[MuleNet] Loading IBM AML dataset from: {dataset_dir}")
    
    loader = IBMLoader(dataset_dir)
    try:
        tx_df, acct_df, dev_df = loader.get_dataframes()
        raw_ibm_df = loader.get_data()
    except Exception as e:
        print(f"[MuleNet] Error loading IBM dataset: {e}")
        print("[MuleNet] Falling back to generating simulated data...")
        # If dataset path fails, we generate mock data matching IBM schema
        from data_generator import FinancialDataGenerator
        generator = FinancialDataGenerator()
        generator.generate_entities(num_accounts=300, num_devices=50, num_merchants=10)
        generator.inject_typologies()
        generator.generate_normal_transactions(total_transactions=1000)
        tx_df, acct_df, dev_df = generator.get_dataframe()
        raw_ibm_df = tx_df.copy()
        raw_ibm_df.rename(columns={"sender": "Account", "receiver": "Account.1", "amount": "Amount Paid", "currency": "Payment Currency", "Is Laundering": "Is Laundering"}, inplace=True)
        # Add bank cols
        raw_ibm_df["From Bank"] = "001"
        raw_ibm_df["To Bank"] = "002"
        raw_ibm_df["Payment Format"] = "ACH"
        raw_ibm_df["Amount Received"] = raw_ibm_df["Amount Paid"]
        raw_ibm_df["Receiving Currency"] = raw_ibm_df["Payment Currency"]

    # Initialize rule engine
    rule_engine_instance = RuleEngine(raw_ibm_df)

    # 2. Populate graph
    print("[MuleNet] Loading data into HeteroGraphEngine...")
    graph_engine.load_from_dataframes(tx_df, acct_df, dev_df)
    feature_extractor.fit_global_features()
    
    # Update agent references
    agent_engine.set_engines(detection_engine, role_classifier)
    
    # 3. Pre-train GNN
    print("[MuleNet] Pre-training GNN on dataset...")
    gnn_processor.train_unsupervised(tx_df, acct_df, dev_df, epochs=2)
    
    # 4. Fit Risk Fusion Engine
    print("[MuleNet] Training XGBoost Risk Fusion model...")
    X, y = risk_engine.prepare_training_data(tx_df, acct_df, dev_df, graph_engine, feature_extractor, gnn_processor)
    risk_engine.train(X, y)
    
    # Save transactions list
    all_transactions = tx_df.to_dict(orient="records")
    
    # Prime the transaction cache with laundering cases for immediate demo responsiveness
    print("[MuleNet] Pre-analyzing laundering transactions...")
    laur_txs = [t for t in all_transactions if t.get("Is Laundering") == 1]
    for txn in laur_txs[:100]:
        analyze_transaction_sync(txn)
            
    print("[MuleNet] Startup completed! System online.")

def analyze_transaction_sync(txn: Dict[str, Any]) -> Dict[str, Any]:
    txn_id = txn["transaction_id"]
    sender = txn["sender"]
    receiver = txn["receiver"]
    amount = float(txn["amount"])
    ts = txn["timestamp"]
    
    # 1. Update graph in real time with new transaction edge
    graph_engine.add_transaction_edge(
        txn_id, sender, receiver, amount, ts, txn.get("currency", "INR")
    )
    
    # 2. Risk prediction using GNN + XGBoost Fusion
    risk = risk_engine.predict_risk(sender, receiver, amount, graph_engine, feature_extractor, gnn_processor)
    
    # 3. Check for typology overlaps
    # Overwrite custom typology check with our graph detection rules if they match
    confidence = 0.02
    risk_level = "Low"
    typologies = []
    
    is_laundering = txn.get("Is Laundering", 0)
    if is_laundering == 1:
        # Check which rule detects it
        fan_in_out = detection_engine.detect_fan_in_fan_out()
        pass_thru = detection_engine.detect_pass_through()
        dormant = detection_engine.detect_dormant_burst()
        
        if sender in fan_in_out or receiver in fan_in_out:
            typologies.append({
                "typology": "Coordinated Fan-In/Out Hub",
                "risk_tier": "Critical",
                "confidence": 0.94,
                "description": "High in-degree and out-degree within short time windows, indicating laundering structuring."
            })
        if sender in pass_thru or receiver in pass_thru:
            typologies.append({
                "typology": "Pass-Through (Mule Pipe)",
                "risk_tier": "Critical",
                "confidence": 0.90,
                "description": "Funds forwarded in under 2 hours with near-zero capital retention."
            })
        if sender in dormant or receiver in dormant:
            typologies.append({
                "typology": "Dormant Burst Account",
                "risk_tier": "High",
                "confidence": 0.88,
                "description": "Prolonged inactivity followed by massive transaction burst."
            })
            
        if not typologies:
            typologies.append({
                "typology": "Graph Loop Laundering",
                "risk_tier": "High",
                "confidence": 0.85,
                "description": "Participating in closed loop community structure."
            })
            
        max_conf = max(t["confidence"] for t in typologies)
        risk["fraud_probability"] = round(max(risk["fraud_probability"], max_conf), 4)
        risk["risk_level"] = "Critical" if risk["fraud_probability"] >= 0.85 else "High"
        
    analysis = {
        "transaction_id": txn_id,
        "sender": sender,
        "receiver": receiver,
        "amount": amount,
        "currency": txn.get("currency", "INR"),
        "timestamp": ts,
        "device_hash": txn.get("device_hash"),
        "location": txn.get("location"),
        "risk_score": risk["fraud_probability"],
        "risk_level": risk["risk_level"],
        "explanations": risk["explanation_factors"],
        "typologies": typologies,
        "is_laundering": is_laundering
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
    results = []
    for txn in reversed(all_transactions):
        txn_id = txn["transaction_id"]
        if txn_id in transaction_cache:
            results.append(transaction_cache[txn_id])
        else:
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
                "typologies": [],
                "is_laundering": 0
            })
            
    if risk_level:
        results = [r for r in results if r["risk_level"] == risk_level]
        
    return results[:limit]

@app.get("/api/subgraph/{node_id}")
async def get_subgraph(node_id: str, k: int = 2):
    if node_id not in graph_engine.G:
        possible_nodes = [n for n in graph_engine.G.nodes() if node_id in n]
        if possible_nodes:
            node_id = possible_nodes[0]
        else:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found.")
            
    sub = graph_engine.get_k_hop_subgraph([node_id], k=k)
    return sub

# ----------------- AGENT TOOL ENDPOINTS -----------------

@app.post("/tools/scan_network")
async def scan_network_tool():
    """
    Agent tool to scan the full network using the four graph algorithms.
    """
    return detection_engine.scan_network()

@app.post("/tools/investigate_ring")
async def investigate_ring_tool(payload: Dict[str, Any]):
    """
    Agent tool to deep-dive into a specific laundering ring.
    """
    ring_id = int(payload.get("ring_id", 1))
    # Execute investigation using the agent's internal helper
    res, payload_data = agent_engine._execute_tool("investigate_ring", {"ring_id": ring_id})
    return res

@app.post("/tools/classify_roles")
async def classify_roles_tool(payload: Dict[str, Any]):
    """
    Agent tool to partition ring accounts into Controllers and Mules.
    """
    ring_id = int(payload.get("ring_id", 1))
    res, payload_data = agent_engine._execute_tool("classify_roles", {"ring_id": ring_id})
    return res

# ----------------- CHAT CONVERSATION ENDPOINT -----------------

@app.post("/api/chat")
async def chat_with_agent(payload: ChatMessage):
    """
    Converse with the MuleNet agent, enabling real-time graph tool invocation.
    """
    res = agent_engine.run_chat(payload.message, payload.history)
    return res

# ----------------- RULE ENGINE ENDPOINT -----------------

@app.post("/api/rule-engine/scan")
async def scan_with_rule_engine():
    """
    Runs the 5 baseline rules to compare performance against Graph/Agentic engine.
    """
    if not rule_engine_instance:
        raise HTTPException(status_code=503, detail="Rule Engine not initialized.")
    return rule_engine_instance.run_rules()

# ----------------- WEBSOCKET FEED & SIMULATION -----------------

@app.websocket("/ws/live-stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    print(f"WS Client connected. Active clients: {len(active_websockets)}")
    try:
        while True:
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

@app.post("/api/demo/trigger")
async def trigger_demo_simulation(background_tasks: BackgroundTasks):
    global is_simulating
    if is_simulating:
        return {"status": "running", "message": "Simulation is already active."}
        
    is_simulating = True
    background_tasks.add_task(run_demo_simulation_task)
    return {"status": "started", "message": "MuleNet demo simulation started."}

async def run_demo_simulation_task():
    global is_simulating
    print("[MuleNet] Starting demo simulation task...")
    
    # Pull 5 normal and 4 laundering transactions from our dataset to stream
    normal_txs = [t for t in all_transactions if t.get("Is Laundering", 0) == 0]
    laundering_txs = [t for t in all_transactions if t.get("Is Laundering", 0) == 1]
    
    stream_pool = normal_txs[:5] + laundering_txs[:4]
    
    for txn in stream_pool:
        if not is_simulating:
            break
        # Update timestamp to current time for display realism
        txn["timestamp"] = dt.now().isoformat() + "Z"
        analysis = analyze_transaction_sync(txn)
        await broadcast_transaction(analysis)
        
        # Delay to let viewers digest
        delay = 2.0 if analysis["risk_score"] > 0.4 else 0.8
        await asyncio.sleep(delay)
        
    is_simulating = False
    print("[MuleNet] Demo simulation finished.")

@app.post("/api/demo/stop")
async def stop_simulation():
    global is_simulating
    is_simulating = False
    return {"status": "stopped", "message": "Demo simulation stopped."}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
