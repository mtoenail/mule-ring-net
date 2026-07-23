import os
import sys
import pandas as pd
import numpy as np

# Add current path to python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generator import FinancialDataGenerator
from graph_engine import HeteroGraphEngine
from feature_extractor import FeatureExtractor
from gnn_model import SubgraphGNNProcessor
from risk_fusion import RiskFusionEngine
from typology_engine import TypologyDetectionEngine
from copilot_sar import SARCopilotEngine

def test_pipeline():
    print("=== Testing SentinelNet ML & Graph Pipeline ===")
    
    # 1. Synthesize data
    print("Generating entities and injecting typologies...")
    generator = FinancialDataGenerator()
    generator.generate_entities(num_accounts=200, num_devices=40, num_merchants=10)
    generator.inject_typologies()
    generator.generate_normal_transactions(total_transactions=500)
    
    tx_df, acct_df, dev_df = generator.get_dataframe()
    print(f"Generated {len(tx_df)} txns, {len(acct_df)} accounts.")
    
    # 2. Graph Ingestion
    print("Ingesting data into Graph Engine...")
    ge = HeteroGraphEngine()
    ge.load_from_dataframes(tx_df, acct_df, dev_df)
    
    # Fit features
    fe = FeatureExtractor(ge)
    fe.fit_global_features()
    
    # 3. GNN Embedding
    print("Training GNN...")
    gnn = SubgraphGNNProcessor()
    gnn.train_unsupervised(tx_df, acct_df, dev_df, epochs=3)
    
    # 4. XGBoost Fusion training
    print("Training Risk Fusion Classifier...")
    risk_eng = RiskFusionEngine()
    X, y = risk_eng.prepare_training_data(tx_df, acct_df, dev_df, ge, fe, gnn)
    risk_eng.train(X, y)
    
    # 5. Evaluate critical test accounts
    # Smurf Hub: acct_1500
    # Layering chain: acct_1601, acct_1602
    # Normal account: acct_1050
    test_cases = [
        ("acct_1500", "acct_1999", 35000.0, "Smurf Hub Target"),
        ("acct_1602", "acct_1603", 78000.0, "Funnel-and-Flush Chain Node"),
        ("acct_1701", "acct_1710", 14000.0, "Coordinated Device Sharing Node"),
        ("acct_1901", "acct_1902", 745000.0, "Offshore Cash-Out"),
        ("acct_1050", "merch_502", 120.0, "Standard Retail Purchase")
    ]
    
    typ_det = TypologyDetectionEngine()
    sar_copilot = SARCopilotEngine()
    
    print("\n=== Single-Inference Validation Results ===")
    for sender, receiver, amount, desc in test_cases:
        print(f"\nEvaluating: {desc} ({sender} -> {receiver}, Amt: {amount})")
        
        # Real-time k-hop subgraph
        sub = ge.get_k_hop_subgraph([sender, receiver], k=2)
        
        # Risk prediction
        risk = risk_eng.predict_risk(sender, receiver, amount, ge, fe, gnn)
        
        # Typology heuristics
        s_typs = typ_det.detect_typologies(sender, ge, fe)
        r_typs = typ_det.detect_typologies(receiver, ge, fe)
        all_typs = s_typs + r_typs
        
        # Deduplicate
        seen = set()
        typs = []
        for t in all_typs:
            if t["typology"] not in seen:
                seen.add(t["typology"])
                typs.append(t)
                
        # Typology score boost
        if typs:
            max_conf = max(t["confidence"] for t in typs)
            current_prob = risk["fraud_probability"]
            risk["fraud_probability"] = max(current_prob, max_conf + 0.05)
            if risk["fraud_probability"] >= 0.85:
                risk["risk_level"] = "Critical"
            elif risk["fraud_probability"] >= 0.60:
                risk["risk_level"] = "High"
                
        print(f"Risk Score (Probability): {risk['fraud_probability']*100.0:.2f}%")
        print(f"Risk Level: {risk['risk_level']}")
        print(f"Explanations: {risk['explanation_factors']}")
        
        if typs:
            print("Detected Typologies:")
            for t in typs:
                print(f"  - [{t['risk_tier']}] {t['typology']}: {t['description']}")
                
        if risk["fraud_probability"] >= 0.5:
            report = sar_copilot.generate_narrative(
                "txn_test_id", sender, receiver, amount, "INR", risk, typs, ge
            )
            print("SAR Report generated: Yes")
            print("--- Brief Narrative Preview ---")
            lines = report["sar_draft"].split("\n")
            # print first 15 lines of draft
            for l in lines[:15]:
                print(l)
            print("-------------------------------")
        else:
            print("SAR Report generated: No")
            
    print("\nPipeline integration test successfully completed!")

if __name__ == "__main__":
    test_pipeline()
