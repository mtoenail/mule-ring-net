import time
import networkx as nx
from typing import Dict, List, Tuple, Any

class HeteroGraphEngine:
    def __init__(self):
        # Create a NetworkX MultiDiGraph to support multiple directed edges (transactions, logins, etc.)
        self.G = nx.MultiDiGraph()
        
    def clear(self):
        self.G.clear()
        
    def add_account(self, account_id: str, attributes: Dict[str, Any]):
        self.G.add_node(account_id, type="Account", **attributes)
        
    def add_device(self, device_id: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_node(device_id, type="Device", **attrs)
        
    def add_ip(self, ip_address: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_node(ip_address, type="IP", **attrs)
        
    def add_merchant(self, merchant_id: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_node(merchant_id, type="Merchant", **attrs)
        
    def add_country(self, country_code: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_node(country_code, type="Country", **attrs)
        
    def add_location(self, location_name: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_node(location_name, type="Location", **attrs)
        
    def add_transaction_edge(self, txn_id: str, sender: str, receiver: str, amount: float, timestamp: str, currency: str = "INR"):
        # Add a directed transaction edge
        self.G.add_edge(
            sender, 
            receiver, 
            key=txn_id, 
            type="TRANSFERRED_TO", 
            amount=amount, 
            timestamp=timestamp, 
            currency=currency
        )
        
    def add_link_edge(self, node_a: str, node_b: str, edge_type: str, attributes: Dict[str, Any] = None):
        attrs = attributes or {}
        self.G.add_edge(node_a, node_b, type=edge_type, **attrs)

    def load_from_dataframes(self, tx_df, acct_df, dev_df):
        """
        Loads the entire graph structure from pandas dataframes
        """
        self.clear()
        
        # Load Accounts
        for _, row in acct_df.iterrows():
            acct_id = row["account_id"]
            self.add_account(acct_id, {
                "created_at": row["created_at"],
                "account_age_days": row["account_age_days"],
                "country": row["country"],
                "is_mule": bool(row["is_mule"]),
                "mule_typology": row["mule_typology"],
                "base_balance": float(row["base_balance"])
            })
            
            # Country link
            self.add_country(row["country"])
            self.add_link_edge(acct_id, row["country"], "LOCATED_IN")
            
            # Primary Device link
            dev_id = row["primary_device"]
            self.add_device(dev_id)
            self.add_link_edge(acct_id, dev_id, "OWNS")
            
            # Primary IP link
            ip_val = row["primary_ip"]
            self.add_ip(ip_val)
            self.add_link_edge(acct_id, ip_val, "LOGGED_IN_WITH")
            
            # Location link
            loc_val = row["location"]
            self.add_location(loc_val)
            self.add_link_edge(acct_id, loc_val, "LOCATED_IN")

        # Load Devices metadata
        for _, row in dev_df.iterrows():
            dev_id = row["device_id"]
            if dev_id in self.G:
                self.G.nodes[dev_id]["device_hash"] = row["device_hash"]
                self.G.nodes[dev_id]["user_agent"] = row["user_agent"]
                self.G.nodes[dev_id]["device_risk_score"] = float(row["risk_score"])
            else:
                self.add_device(dev_id, {
                    "device_hash": row["device_hash"],
                    "user_agent": row["user_agent"],
                    "device_risk_score": float(row["risk_score"])
                })

        # Load Transactions
        for _, row in tx_df.iterrows():
            txn_id = row["transaction_id"]
            sender = row["sender"]
            receiver = row["receiver"]
            amount = float(row["amount"])
            ts = row["timestamp"]
            
            # If nodes don't exist (e.g. outer merchants or accounts not in details), add them
            if sender not in self.G:
                self.add_account(sender, {"is_mule": False, "mule_typology": "None"})
            if receiver not in self.G:
                if receiver.startswith("merch_"):
                    self.add_merchant(receiver)
                else:
                    self.add_account(receiver, {"is_mule": False, "mule_typology": "None"})
                    
            self.add_transaction_edge(txn_id, sender, receiver, amount, ts)
            
            # Link device if available
            if "device_hash" in row and row["device_hash"] != "JA3_default":
                # Find device node or create one
                dev_hash = row["device_hash"]
                dev_node_id = f"dev_hash_{dev_hash}"
                self.add_device(dev_node_id, {"device_hash": dev_hash})
                self.add_link_edge(sender, dev_node_id, "LOGGED_IN_WITH")
                
            # Link IP if available
            if "ip" in row and row["ip"] != "127.0.0.1":
                ip_addr = row["ip"]
                self.add_ip(ip_addr)
                self.add_link_edge(sender, ip_addr, "LOGGED_IN_WITH")

    def get_k_hop_subgraph(self, center_nodes: List[str], k: int = 2) -> Dict[str, Any]:
        """
        Retrieves a k-hop subgraph centered around a list of nodes (typically sender & receiver).
        Designed to execute in <50ms.
        """
        start_time = time.time()
        
        # Valid nodes check
        existing_centers = [n for n in center_nodes if n in self.G]
        if not existing_centers:
            return {"nodes": [], "edges": [], "latency_ms": 0.0}
            
        # BFS traversal up to k hops (treating edge directionality as undirected for context retrieval)
        visited = set(existing_centers)
        current_layer = set(existing_centers)
        
        # Build undirected view for neighborhood search
        undirected_G = self.G.to_undirected(as_view=True)
        
        for _ in range(k):
            next_layer = set()
            for node in current_layer:
                neighbors = undirected_G.neighbors(node)
                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_layer.add(neighbor)
            current_layer = next_layer
            
        # Extract subgraph from directed graph
        subgraph = self.G.subgraph(visited)
        
        # Map nodes to serializable list
        nodes_list = []
        for n_id, n_data in subgraph.nodes(data=True):
            node_info = {"id": n_id}
            # Copy all features
            node_info.update(n_data)
            nodes_list.append(node_info)
            
        # Map edges to serializable list
        edges_list = []
        for u, v, key, e_data in subgraph.edges(keys=True, data=True):
            edge_info = {
                "source": u,
                "target": v,
                "key": key
            }
            edge_info.update(e_data)
            edges_list.append(edge_info)
            
        latency_ms = (time.time() - start_time) * 1000.0
        
        return {
            "center_nodes": center_nodes,
            "nodes": nodes_list,
            "edges": edges_list,
            "latency_ms": round(latency_ms, 3)
        }

if __name__ == "__main__":
    import pandas as pd
    # Quick test
    engine = HeteroGraphEngine()
    engine.add_account("acct_1", {"created_at": "2026-07-01", "is_mule": False, "mule_typology": "None", "base_balance": 1000.0})
    engine.add_account("acct_2", {"created_at": "2026-07-01", "is_mule": True, "mule_typology": "Mule", "base_balance": 5000.0})
    engine.add_transaction_edge("t1", "acct_1", "acct_2", 500.0, "2026-07-01T10:00:00Z")
    
    sub = engine.get_k_hop_subgraph(["acct_1"], k=2)
    print("Nodes:", len(sub["nodes"]))
    print("Edges:", len(sub["edges"]))
    print("Latency:", sub["latency_ms"], "ms")
