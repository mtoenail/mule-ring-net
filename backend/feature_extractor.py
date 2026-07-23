import numpy as np
import networkx as nx
from typing import Dict, List, Any
import datetime
from datetime import datetime as dt

class FeatureExtractor:
    def __init__(self, graph_engine):
        self.ge = graph_engine
        
        # Precompute global graph features to speed up real-time queries
        self.pagerank = {}
        self.degree_cent = {}
        self.clustering_coeff = {}
        self.device_accounts = {} # Maps device_id to list of account_ids
        self.mule_nodes = set()
        
    def fit_global_features(self):
        """
        Calculates heavy topological properties of the global graph.
        Should be updated periodically or in batches.
        """
        G = self.ge.G
        
        # Calculate PageRank on the transaction layer only (subgraph with TRANSFERRED_TO edges)
        txn_edges = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d.get("type") == "TRANSFERRED_TO"]
        txn_sub = G.edge_subgraph(txn_edges) if txn_edges else nx.DiGraph()
        
        if len(txn_sub) > 0:
            simple_txn_sub = nx.Graph(txn_sub)
            self.pagerank = nx.pagerank(simple_txn_sub, alpha=0.85)
            self.degree_cent = nx.degree_centrality(txn_sub)
            self.clustering_coeff = nx.clustering(simple_txn_sub)
        else:
            self.pagerank = {}
            self.degree_cent = {}
            self.clustering_coeff = {}
            
        # Map device relationships
        self.device_accounts = {}
        self.mule_nodes = set()
        for node, data in G.nodes(data=True):
            if data.get("type") == "Account":
                if data.get("is_mule"):
                    self.mule_nodes.add(node)
            elif data.get("type") == "Device":
                # Find accounts connected to this device
                in_accts = [u for u, v, d in G.in_edges(node, data=True) if d.get("type") in ["LOGGED_IN_WITH", "OWNS"]]
                out_accts = [v for u, v, d in G.out_edges(node, data=True) if d.get("type") in ["LOGGED_IN_WITH", "OWNS"]]
                accts = list(set(in_accts + out_accts))
                self.device_accounts[node] = accts

    def extract_features(self, account_id: str) -> Dict[str, Any]:
        """
        Extracts structural, behavior, and network properties for a specific account.
        """
        G = self.ge.G
        
        # Baseline attributes
        features = {
            "account_id": account_id,
            "incoming_tx_count": 0,
            "outgoing_tx_count": 0,
            "avg_amount": 0.0,
            "total_incoming_amount": 0.0,
            "total_outgoing_amount": 0.0,
            "velocity_score": 0.0,
            "account_age_days": 180, # default fallback
            "degree_centrality": 0.0,
            "pagerank": 0.0,
            "clustering_coefficient": 0.0,
            "device_overlap_score": 0, # count of distinct accounts sharing its device(s)
            "shortest_path_to_risky_node": 99, # 99 means disconnected
            "time_to_forward_sec": -1, # -1 means no forwarding seen
            "balance_retention_ratio": 1.0,
            "percent_balance_flushed": 0.0,
            "foreign_transfer_count": 0,
            "high_risk_country_score": 0,
            "first_time_international_transfer": 0
        }
        
        if account_id not in G:
            return features
            
        # Copy node attributes
        node_data = G.nodes[account_id]
        features["account_age_days"] = node_data.get("account_age_days", 180)
        
        # 1. Topological Metrics (lookups from fitted values)
        features["pagerank"] = self.pagerank.get(account_id, 0.0)
        features["degree_centrality"] = self.degree_cent.get(account_id, 0.0)
        features["clustering_coefficient"] = self.clustering_coeff.get(account_id, 0.0)
        
        # 2. Shortest path to known mule nodes
        if self.mule_nodes and account_id not in self.mule_nodes:
            min_path = 99
            for mule in self.mule_nodes:
                try:
                    # Treat graph as undirected for connection checking
                    undirected_view = G.to_undirected(as_view=True)
                    path_len = nx.shortest_path_length(undirected_view, account_id, mule)
                    if path_len < min_path:
                        min_path = path_len
                except nx.NetworkXNoPath:
                    pass
            features["shortest_path_to_risky_node"] = min_path
        elif account_id in self.mule_nodes:
            features["shortest_path_to_risky_node"] = 0

        # 3. Analyze transactions associated with account
        in_edges = G.in_edges(account_id, data=True)
        out_edges = G.out_edges(account_id, data=True)
        
        in_txns = []
        out_txns = []
        
        for u, v, d in in_edges:
            if d.get("type") == "TRANSFERRED_TO":
                in_txns.append(d)
                features["incoming_tx_count"] += 1
                features["total_incoming_amount"] += d.get("amount", 0.0)
                
                # Check for country risk
                s_country = G.nodes.get(u, {}).get("country")
                if s_country and s_country != "IN":
                    features["foreign_transfer_count"] += 1
                    
        for u, v, d in out_edges:
            if d.get("type") == "TRANSFERRED_TO":
                out_txns.append(d)
                features["outgoing_tx_count"] += 1
                features["total_outgoing_amount"] += d.get("amount", 0.0)
                
                # Check for high-risk offshore destinations
                r_country = G.nodes.get(v, {}).get("country")
                if r_country and r_country != "IN":
                    features["foreign_transfer_count"] += 1
                    if r_country in ["KY", "PA", "VG", "CY", "BS", "MU", "SC", "LU"]:
                        features["high_risk_country_score"] += 1
                        
        all_txns = in_txns + out_txns
        if all_txns:
            features["avg_amount"] = float(np.mean([t.get("amount", 0.0) for t in all_txns]))
            
        # 4. Device sharing analysis
        shared_devices = [v for u, v, d in G.out_edges(account_id, data=True) if d.get("type") in ["LOGGED_IN_WITH", "OWNS"]]
        accounts_sharing = set()
        for dev in shared_devices:
            sharing_accts = self.device_accounts.get(dev, [])
            for acct in sharing_accts:
                if acct != account_id:
                    accounts_sharing.add(acct)
        features["device_overlap_score"] = len(accounts_sharing)

        # 5. Funnel / Time-to-Forward analysis
        # Sort transaction timestamps
        in_times = []
        for t in in_txns:
            try:
                in_times.append((dt.fromisoformat(t["timestamp"].replace("Z", "+00:00")), t["amount"]))
            except:
                pass
                
        out_times = []
        for t in out_txns:
            try:
                out_times.append((dt.fromisoformat(t["timestamp"].replace("Z", "+00:00")), t["amount"]))
            except:
                pass
                
        in_times.sort(key=lambda x: x[0])
        out_times.sort(key=lambda x: x[0])
        
        # Calculate time difference to forward
        forwarding_times = []
        for o_time, o_amt in out_times:
            # find the latest inbound transaction preceding this outbound
            preceding_in = [i_time for i_time, i_amt in in_times if i_time < o_time]
            if preceding_in:
                diff = (o_time - preceding_in[-1]).total_seconds()
                forwarding_times.append(diff)
                
        if forwarding_times:
            features["time_to_forward_sec"] = float(np.mean(forwarding_times))
            
        # 6. Retention and Flush ratios
        tot_in = features["total_incoming_amount"]
        tot_out = features["total_outgoing_amount"]
        if tot_in > 0:
            features["balance_retention_ratio"] = float(max(0.0, (tot_in - tot_out) / tot_in))
            features["percent_balance_flushed"] = float(min(1.0, tot_out / tot_in))
            
        # Velocity metric (last 2 hours count)
        # For simplicity, if there are transactions, we measure the frequency per day
        all_times = [dt.fromisoformat(t["timestamp"].replace("Z", "+00:00")) for t in all_txns if "timestamp" in t]
        if len(all_times) > 1:
            time_span_days = (max(all_times) - min(all_times)).days
            if time_span_days > 0:
                features["velocity_score"] = len(all_times) / time_span_days
            else:
                features["velocity_score"] = len(all_times) # high burst frequency
        else:
            features["velocity_score"] = len(all_times)
            
        # First-time international transfer check
        if features["foreign_transfer_count"] == 1 and out_txns:
            # Check if the only foreign transfer is the latest one
            features["first_time_international_transfer"] = 1
            
        return features

if __name__ == "__main__":
    from graph_engine import HeteroGraphEngine
    ge = HeteroGraphEngine()
    ge.add_account("acct_1", {"is_mule": False, "account_age_days": 300, "country": "IN", "primary_device": "dev_1", "primary_ip": "1.1.1.1", "location": "Mumbai"})
    ge.add_account("acct_2", {"is_mule": True, "account_age_days": 10, "country": "KY", "primary_device": "dev_1", "primary_ip": "1.1.1.1", "location": "Cayman"})
    ge.add_transaction_edge("t1", "acct_1", "acct_2", 150000.0, "2026-07-01T10:00:00Z")
    
    fe = FeatureExtractor(ge)
    fe.fit_global_features()
    feats = fe.extract_features("acct_1")
    print("acct_1 PageRank:", feats["pagerank"])
    print("acct_1 shortest path to risky:", feats["shortest_path_to_risky_node"])
    print("acct_1 Device overlap:", feats["device_overlap_score"])
    print("acct_1 balance retention:", feats["balance_retention_ratio"])
    print("acct_1 percent flushed:", feats["percent_balance_flushed"])
