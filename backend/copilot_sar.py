from typing import Dict, List, Any
import datetime

class SARCopilotEngine:
    def __init__(self):
        pass
        
    def generate_narrative(self, txn_id: str, sender: str, receiver: str, amount: float, currency: str,
                           risk_result: Dict[str, Any], typologies: List[Dict[str, Any]], 
                           graph_engine) -> Dict[str, Any]:
        """
        Generates a regulator-ready narrative and draft SAR report
        """
        G = graph_engine.G
        
        # Gather sender/receiver node details
        s_data = G.nodes.get(sender, {})
        r_data = G.nodes.get(receiver, {})
        
        s_device = s_data.get("primary_device", "Unknown")
        s_ip = s_data.get("primary_ip", "Unknown")
        s_loc = s_data.get("location", "Unknown")
        s_country = s_data.get("country", "Unknown")
        
        r_device = r_data.get("primary_device", "Unknown")
        r_ip = r_data.get("primary_ip", "Unknown")
        r_loc = r_data.get("location", "Unknown")
        r_country = r_data.get("country", "Unknown")
        
        typology_list = [t["typology"] for t in typologies]
        typology_str = ", ".join(typology_list) if typology_list else "Coordinated Network Anomaly"
        
        # Primary reason indicators
        reasons = risk_result.get("explanation_factors", [])
        
        # Construct regulatory draft narrative
        timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        
        draft = f"""SUSPICIOUS ACTIVITY REPORT (SAR) DRAFT
--------------------------------------------------
Filing Institution: SentinelNet Transaction Intelligence
Filing Date: {datetime.datetime.now().strftime("%Y-%m-%d")}
Filing ID: SAR-{txn_id[:8].upper()}

PART I: SUBJECT INFORMATION
---------------------------
Sender Account:
  Account ID: {sender}
  Location: {s_loc}, Country: {s_country}
  Device Signature: {s_device}
  IP Address: {s_ip}

Receiver Account/Entity:
  Account ID: {receiver}
  Location: {r_loc}, Country: {r_country}
  Device Signature: {r_device}
  IP Address: {r_ip}

PART II: SUSPICIOUS TRANSACTION DETAILS
---------------------------------------
Transaction ID: {txn_id}
Amount: {amount:,.2f} {currency}
Risk Score: {risk_result.get('fraud_probability', 0.99) * 100.0:.1f}%
Risk Level: {risk_result.get('risk_level', 'High')}
Primary Typology Identified: {typology_str}

PART III: COMPLIANCE NARRATIVE
------------------------------
On {timestamp_str}, the transaction monitoring system flagged transaction {txn_id} involving account {sender} and counterparty {receiver} for critical indicators of financial crime.

The transaction exhibits clear structural characteristics of: {typology_str}.

Our Graph Intelligence Layer analyzed the 2-hop local subgraph around the nodes and identified the following material anomalies:
"""
        # Append bulleted explanations
        for idx, reason in enumerate(reasons):
            draft += f"  - Indicator {idx+1}: {reason}\n"
            
        # Append specific typology context
        if "Coordinated Device Ring" in typology_list:
            draft += f"  - Topological Risk: Device intelligence reveals multiple distinct client identities sharing the identical device signature ({s_device}) and IP address ({s_ip}), representing a consolidated control ring or money mule farm.\n"
        if "Funnel-and-Flush (Layering)" in typology_list:
            draft += "  - Behavioral Risk: The account exhibits immediate forwarding behavior (rapid velocity layering). Funds are swept to third-party endpoints within minutes of arrival, maintaining a near-zero capital retention ratio in violation of ordinary personal/business transactional behavior.\n"
        if "Offshore Cash-Out (Laundering)" in typology_list:
            draft += f"  - Cross-Border Risk: Funds were accumulated from multiple local domestic origins, consolidated, and immediately routed to an offshore account in a high-risk jurisdiction ({r_country}), representing a classic cash-out integration phase.\n"

        draft += f"""
Our Machine Learning Fusion Engine (Graph Neural Network embedding coupled with XGBoost behavioral model) confirms a highly suspicious network configuration with {risk_result.get('fraud_probability', 0.99) * 100.0:.1f}% probability of laundering coordination.

PART IV: ACTION RECOMMENDED
---------------------------
1. Place immediate administrative hold on account {sender}.
2. Block device fingerprint {s_device} and IP node {s_ip} from mobile/online banking gateways.
3. Submit formal Suspicious Transaction Report (STR) to national Financial Intelligence Unit (FIU).
4. Conduct review of adjacent counterparties linked within 2 hops of the subject accounts.
"""
        
        # Combine JSON output for dashboard consumption
        return {
            "txn_id": txn_id,
            "fraud_score": risk_result.get("fraud_probability", 0.95),
            "risk_level": risk_result.get("risk_level", "High"),
            "typology": typology_list[0] if typology_list else "Network Anomaly",
            "reasoning": reasons,
            "sar_draft": draft.strip()
        }

if __name__ == "__main__":
    print("SAR Copilot Engine initialized.")
