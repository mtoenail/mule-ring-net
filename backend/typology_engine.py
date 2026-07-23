import datetime
from datetime import datetime as dt
from typing import Dict, List, Any

class TypologyDetectionEngine:
    def __init__(self):
        pass
        
    def detect_typologies(self, account_id: str, graph_engine, feature_extractor) -> List[Dict[str, Any]]:
        """
        Runs heuristics to identify distinct money laundering typologies.
        Returns a list of detected typology records.
        """
        G = graph_engine.G
        detected = []
        
        if account_id not in G:
            return detected
            
        feats = feature_extractor.extract_features(account_id)
        
        # 1. Device Ring Detection
        # Checks if this account shares devices with multiple other accounts
        if feats["device_overlap_score"] >= 3:
            detected.append({
                "typology": "Coordinated Device Ring",
                "risk_tier": "Critical",
                "confidence": 0.95,
                "description": f"Account shares device fingerprints with {feats['device_overlap_score']} other distinct accounts, indicating single-operator control."
            })
            
        # 2. Funnel-and-Flush Detection (Layering)
        # Fast transit of funds with low retention
        time_to_forward = feats["time_to_forward_sec"]
        percent_flushed = feats["percent_balance_flushed"]
        
        if 0 < time_to_forward < 600 and percent_flushed > 0.90:
            detected.append({
                "typology": "Funnel-and-Flush (Layering)",
                "risk_tier": "Critical",
                "confidence": 0.90,
                "description": f"Funds are forwarded within {time_to_forward:.1f} seconds on average. Balance retention is extremely low (flushed {percent_flushed*100.0:.1f}%)."
            })
            
        # 3. Smurfing Detection
        # Gather incoming edges
        in_edges = G.in_edges(account_id, data=True)
        in_txns = [d for u, v, d in in_edges if d.get("type") == "TRANSFERRED_TO"]
        
        # Count distinct senders
        senders = set(u for u, v, d in in_edges if d.get("type") == "TRANSFERRED_TO")
        
        # Find if multiple small transfers consolidate to a single flush
        out_edges = G.out_edges(account_id, data=True)
        out_txns = [d for u, v, d in out_edges if d.get("type") == "TRANSFERRED_TO"]
        
        if len(senders) >= 4 and len(in_txns) >= 4 and len(out_txns) == 1:
            # Check if out amount is close to the sum of in amounts
            sum_in = sum(tx["amount"] for tx in in_txns)
            out_amt = out_txns[0]["amount"]
            
            if sum_in > 0 and 0.80 <= (out_amt / sum_in) <= 1.05:
                detected.append({
                    "typology": "Smurfing (Structured Consolidation)",
                    "risk_tier": "High",
                    "confidence": 0.85,
                    "description": f"Consolidated {len(in_txns)} incoming payments from {len(senders)} senders into a single outbound sweep of {out_amt:.2f} INR."
                })
                
        # 4. Mule Hub Detection
        # High incoming degree with high velocity, coupled with high risk neighbors
        if feats["incoming_tx_count"] >= 6 and feats["outgoing_tx_count"] >= 2:
            # Check if any counterparts are flagged or if retention is low
            if percent_flushed > 0.80 or feats["shortest_path_to_risky_node"] <= 1:
                detected.append({
                    "typology": "Tier-2 Money Mule Hub",
                    "risk_tier": "Critical",
                    "confidence": 0.88,
                    "description": f"High inbound transaction diversity (count: {feats['incoming_tx_count']}) combined with rapid sweep behaviors."
                })
                
        # 5. Offshore Cash-Out / Laundering
        # Domestic inflows with international outflows in high-risk countries
        out_to_high_risk = feats["high_risk_country_score"]
        foreign_tx = feats["foreign_transfer_count"]
        
        if out_to_high_risk > 0 and feats["incoming_tx_count"] >= 2:
            detected.append({
                "typology": "Offshore Cash-Out (Laundering)",
                "risk_tier": "Critical",
                "confidence": 0.92,
                "description": f"Accumulated domestic payments followed by cross-border transfer to high-risk jurisdiction (Cayman/Panama/BVI)."
            })
            
        return detected

if __name__ == "__main__":
    print("Typology Engine ready.")
