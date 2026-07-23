import networkx as nx
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Set, Tuple, Any

class DetectionEngine:
    def __init__(self, G: nx.MultiDiGraph):
        self.G = G

    def parse_time(self, ts_str: str) -> datetime:
        """Parses IBM timestamp formats: e.g., '2022/09/01 00:08' or ISO format."""
        try:
            return datetime.strptime(ts_str, "%Y/%m/%d %H:%M")
        except ValueError:
            try:
                # Fallback to ISO format
                return datetime.fromisoformat(ts_str.replace("Z", ""))
            except ValueError:
                # Default fallback
                return datetime.now()

    def detect_fan_in_fan_out(self) -> Set[str]:
        """
        Flag nodes with abnormally high in-degree AND out-degree within the transaction graph.
        """
        flagged = set()
        for node in self.G.nodes():
            # Check only Account nodes
            node_type = self.G.nodes[node].get("type", "Account")
            if node_type != "Account":
                continue
                
            in_deg = self.G.in_degree(node)
            out_deg = self.G.out_degree(node)
            
            # A hub has multiple connections.
            # In LI-Small, typical laundering nodes gather from 3+ sources and scatter to 3+ targets.
            if in_deg >= 3 and out_deg >= 3:
                flagged.add(node)
        return flagged

    def detect_pass_through(self) -> Set[str]:
        """
        Flag accounts where money arrives and leaves within 2 hours,
        and the net balance change is near zero (< 5% of throughput).
        """
        flagged = set()
        
        for node in self.G.nodes():
            node_type = self.G.nodes[node].get("type", "Account")
            if node_type != "Account":
                continue

            # Gather incoming and outgoing transaction details
            in_txs = []
            out_txs = []
            
            for u, v, key, data in self.G.in_edges(node, keys=True, data=True):
                if data.get("type") == "TRANSFERRED_TO" or "amount" in data:
                    in_txs.append((self.parse_time(data["timestamp"]), data["amount"]))
                    
            for u, v, key, data in self.G.out_edges(node, keys=True, data=True):
                if data.get("type") == "TRANSFERRED_TO" or "amount" in data:
                    out_txs.append((self.parse_time(data["timestamp"]), data["amount"]))

            if not in_txs or not out_txs:
                continue

            # Calculate total incoming and outgoing amounts
            sum_in = sum(amt for ts, amt in in_txs)
            sum_out = sum(amt for ts, amt in out_txs)
            
            if sum_in == 0 or sum_out == 0:
                continue
                
            # Check balance retention (< 5% of throughput)
            throughput = max(sum_in, sum_out)
            balance_retention = abs(sum_in - sum_out) / throughput
            
            if balance_retention > 0.05:
                continue

            # Calculate hold times
            # Sort incoming and outgoing by timestamp
            in_txs.sort(key=lambda x: x[0])
            out_txs.sort(key=lambda x: x[0])
            
            # Measure median hold time
            hold_times_min = []
            for out_ts, out_amt in out_txs:
                # Find the closest preceding incoming transaction
                preceding = [in_ts for in_ts, in_amt in in_txs if in_ts <= out_ts]
                if preceding:
                    closest_in_ts = max(preceding)
                    delta_min = (out_ts - closest_in_ts).total_seconds() / 60.0
                    hold_times_min.append(delta_min)
            
            if hold_times_min:
                median_hold = np.median(hold_times_min)
                # Flag if median hold time is under 120 minutes (2 hours)
                if median_hold < 120.0:
                    flagged.add(node)
                    
        return flagged

    def detect_communities(self) -> List[Set[str]]:
        """
        Identifies community structures in the transaction graph using Louvain.
        Returns a list of node sets (communities).
        """
        # Convert G to an undirected simple Graph where edge weights equal total transaction volume
        U = nx.Graph()
        for u, v, key, data in self.G.edges(keys=True, data=True):
            # Only track accounts in community partitioning
            u_type = self.G.nodes[u].get("type", "Account")
            v_type = self.G.nodes[v].get("type", "Account")
            if u_type != "Account" or v_type != "Account":
                continue
                
            amt = data.get("amount", 1.0)
            if U.has_edge(u, v):
                U[u][v]["weight"] += amt
            else:
                U.add_edge(u, v, weight=amt)
                
        if len(U.nodes) == 0:
            return []

        # Run built-in NetworkX Louvain community detection
        try:
            communities = list(nx.community.louvain_communities(U, weight="weight"))
            return [set(c) for c in communities]
        except Exception as e:
            print(f"[DetectionEngine] Louvain failed, fallback to connected components: {e}")
            return [set(c) for c in nx.connected_components(U)]

    def detect_dormant_burst(self) -> Set[str]:
        """
        Flag accounts that were dormant (inactive for > 5 days or long initial gap)
        and then moved > 90% of their volume in a 48-hour window.
        """
        flagged = set()
        
        for node in self.G.nodes():
            node_type = self.G.nodes[node].get("type", "Account")
            if node_type != "Account":
                continue
                
            tx_times = []
            tx_volumes = []
            
            # Combine incoming and outgoing
            for u, v, key, data in self.G.in_edges(node, keys=True, data=True):
                if "amount" in data:
                    tx_times.append(self.parse_time(data["timestamp"]))
                    tx_volumes.append(data["amount"])
            for u, v, key, data in self.G.out_edges(node, keys=True, data=True):
                if "amount" in data:
                    tx_times.append(self.parse_time(data["timestamp"]))
                    tx_volumes.append(data["amount"])

            if not tx_times:
                continue
                
            # Sort chronologically
            sorted_indices = np.argsort(tx_times)
            tx_times = [tx_times[i] for i in sorted_indices]
            tx_volumes = [tx_volumes[i] for i in sorted_indices]
            total_vol = sum(tx_volumes)
            
            if total_vol == 0:
                continue

            # Calculate gaps
            gaps_days = []
            for i in range(1, len(tx_times)):
                gaps_days.append((tx_times[i] - tx_times[i-1]).days)
                
            max_gap = max(gaps_days) if gaps_days else 0
            
            # Also check gap from simulation start (using baseline of Sep 1 2022)
            sim_start = datetime(2022, 9, 1, 0, 0)
            initial_gap_days = (tx_times[0] - sim_start).days
            dormancy_period = max(max_gap, initial_gap_days)

            # Flag if dormant for more than 5 days (dataset spans only ~15 days)
            if dormancy_period >= 5:
                # Check for a 48-hour window containing > 90% of volume
                for i in range(len(tx_times)):
                    start_t = tx_times[i]
                    window_vol = 0
                    for j in range(i, len(tx_times)):
                        if (tx_times[j] - start_t).total_seconds() <= 172800: # 48 hours
                            window_vol += tx_volumes[j]
                        else:
                            break
                    if window_vol / total_vol >= 0.90:
                        flagged.add(node)
                        break
                        
        return flagged

    def scan_network(self) -> Dict[str, Any]:
        """
        Runs all four detection algorithms, correlates signals, and groups them
        into cohesive rings based on Louvain community membership.
        """
        # 1. Run detection algorithms
        fan_in_out = self.detect_fan_in_fan_out()
        pass_thru = self.detect_pass_through()
        dormant_burst = self.detect_dormant_burst()
        communities = self.detect_communities()
        
        # 2. Map signals to nodes
        all_flagged_nodes = fan_in_out.union(pass_thru).union(dormant_burst)
        
        rings = []
        ring_counter = 1
        total_accounts_flagged = set()
        total_amount_traced = 0.0
        
        # 3. Group co-flagged accounts into rings using communities
        for comm in communities:
            # Intersection of flagged nodes in this community
            comm_flagged = comm.intersection(all_flagged_nodes)
            
            # A ring requires at least 3 flagged accounts in the same community
            if len(comm_flagged) >= 3:
                # Find all transactions between nodes in this community
                comm_txs = []
                ring_amount = 0.0
                patterns = []
                
                # Check patterns present in this community
                if comm.intersection(fan_in_out):
                    patterns.append("fan_out_fan_in")
                if comm.intersection(pass_thru):
                    patterns.append("pass_through")
                if comm.intersection(dormant_burst):
                    patterns.append("dormant_burst")
                    
                pattern_desc = ", ".join(patterns) if patterns else "complex_layering"
                
                for u, v, key, data in self.G.edges(keys=True, data=True):
                    if u in comm and v in comm:
                        comm_txs.append(data)
                        ring_amount += data.get("amount", 0.0)

                confidence = round(min(0.50 + 0.15 * len(comm_flagged), 0.99), 2)
                
                rings.append({
                    "ring_id": ring_counter,
                    "accounts": list(comm),
                    "flagged_accounts": list(comm_flagged),
                    "amount": round(ring_amount, 2),
                    "pattern": pattern_desc,
                    "confidence": confidence
                })
                
                total_accounts_flagged.update(comm)
                total_amount_traced += ring_amount
                ring_counter += 1

        return {
            "rings_detected": len(rings),
            "total_accounts_flagged": len(total_accounts_flagged),
            "total_amount_traced": round(total_amount_traced, 2),
            "rings": rings
        }
