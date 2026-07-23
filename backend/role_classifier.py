import networkx as nx
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Set

class RoleClassifier:
    def __init__(self, G: nx.MultiDiGraph):
        self.G = G

    def parse_time(self, ts_str: str) -> datetime:
        try:
            return datetime.strptime(ts_str, "%Y/%m/%d %H:%M")
        except ValueError:
            try:
                return datetime.fromisoformat(ts_str.replace("Z", ""))
            except ValueError:
                return datetime.now()

    def classify_ring_roles(self, ring_id: int, ring_accounts: List[str], all_rings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Scores and classifies each account within a ring as a Controller or a Recruited Mule.
        """
        # Create a subgraph of the ring to analyze internal flows
        sub_G = self.G.subgraph(ring_accounts)
        
        controllers = []
        mules = []
        
        # Helper to find how many rings an account belongs to
        def get_cross_ring_count(acct: str) -> int:
            count = 0
            for r in all_rings:
                if acct in r["accounts"]:
                    count += 1
            return count

        # Find first transaction timestamp in this ring
        txn_times = []
        for u, v, key, data in sub_G.edges(keys=True, data=True):
            if "timestamp" in data:
                txn_times.append((u, self.parse_time(data["timestamp"])))
                
        first_sender = None
        if txn_times:
            # Sort by timestamp
            txn_times.sort(key=lambda x: x[1])
            first_sender = txn_times[0][0]

        for acct in ring_accounts:
            # Check node attributes from global graph
            acct_data = self.G.nodes.get(acct, {})
            
            in_deg_ring = sub_G.in_degree(acct)
            out_deg_ring = sub_G.out_degree(acct)
            
            cross_count = get_cross_ring_count(acct)
            
            # Analyze transaction history for hold time
            hold_times = []
            in_edges = self.G.in_edges(acct, data=True)
            out_edges = self.G.out_edges(acct, data=True)
            
            in_timestamps = [self.parse_time(d["timestamp"]) for u, v, d in in_edges if "timestamp" in d]
            out_timestamps = [self.parse_time(d["timestamp"]) for u, v, d in out_edges if "timestamp" in d]
            
            for out_t in out_timestamps:
                preceding = [in_t for in_t in in_timestamps if in_t <= out_t]
                if preceding:
                    hold_times.append((out_t - max(preceding)).total_seconds() / 60.0)
                    
            median_hold = np.median(hold_times) if hold_times else 999.0
            
            # Controller scoring signals:
            # 1. Initiates the flow (first sender in the ring)
            # 2. Serves as source (in-degree in ring is 0) or sink (out-degree in ring is 0)
            # 3. Connects to multiple rings (cross_count > 1)
            is_controller = False
            role_desc = "recruited_mule"
            score = 0.0
            
            if cross_count > 1:
                score += 0.4
            if acct == first_sender:
                score += 0.3
            if in_deg_ring == 0 and out_deg_ring > 0:
                score += 0.3
                role_desc = "source_controller"
            elif out_deg_ring == 0 and in_deg_ring > 0:
                score += 0.2
                role_desc = "cashout_sink"
            else:
                # Intermediary
                score -= 0.1
                
            if median_hold < 120:  # holds money under 2 hours -> typical mule sign
                score -= 0.2
                
            if score >= 0.3:
                is_controller = True
                if role_desc not in ["source_controller", "cashout_sink"]:
                    role_desc = "hub_controller"
            
            # Formulate action recommendations
            if is_controller:
                controllers.append({
                    "account": acct,
                    "role": role_desc,
                    "cross_ring_count": cross_count,
                    "action": "freeze_and_investigate"
                })
            else:
                mules.append({
                    "account": acct,
                    "role": "recruited_mule",
                    "hold_minutes": round(median_hold, 1) if median_hold != 999.0 else None,
                    "rings_appeared": cross_count,
                    "action": "contact_and_warn"
                })

        return {
            "ring_id": ring_id,
            "controllers": controllers,
            "mules": mules
        }
