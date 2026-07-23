import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Any, Tuple

# Mapping of node types to integers
NODE_TYPE_MAP = {
    "Account": 0,
    "Device": 1,
    "IP": 2,
    "Merchant": 3,
    "Country": 4,
    "Location": 5
}

class CustomGraphSAGELayer(nn.Module):
    """
    Custom GraphSAGE layer implementing Mean Aggregation.
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear_self = nn.Linear(in_features, out_features)
        self.linear_neigh = nn.Linear(in_features, out_features)
        self.act = nn.ReLU()
        self.layer_norm = nn.LayerNorm(out_features)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # x: [num_nodes, in_features]
        # edge_index: [2, num_edges] (source, target)
        num_nodes = x.size(0)
        
        # Accumulate neighbor features
        # If no edges, neighbor agg is zero
        neigh_agg = torch.zeros_like(x)
        if edge_index.size(1) > 0:
            sources = edge_index[0]
            targets = edge_index[1]
            
            # Simple average aggregation
            # Count incoming degrees for scaling
            deg = torch.zeros(num_nodes, device=x.device)
            deg.scatter_add_(0, targets, torch.ones_like(targets, dtype=x.dtype))
            deg = torch.clamp(deg, min=1.0).unsqueeze(1)
            
            # Sum source features into target slots
            neigh_features = x[sources]
            neigh_agg.index_add_(0, targets, neigh_features)
            neigh_agg = neigh_agg / deg
            
        # Combine self representation and neighborhood representation
        out_self = self.linear_self(x)
        out_neigh = self.linear_neigh(neigh_agg)
        out = self.act(out_self + out_neigh)
        return self.layer_norm(out)

class TransactionGNN(nn.Module):
    """
    2-Layer GraphSAGE model generating 128-dimensional topological node embeddings.
    """
    def __init__(self, node_type_dim: int = 6, attr_dim: int = 10, hidden_dim: int = 64, embed_dim: int = 128):
        super().__init__()
        self.node_type_embed = nn.Embedding(node_type_dim, hidden_dim)
        self.attr_projection = nn.Linear(attr_dim, hidden_dim)
        
        self.input_merge = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # GNN Layers
        self.sage1 = CustomGraphSAGELayer(hidden_dim, hidden_dim)
        self.sage2 = CustomGraphSAGELayer(hidden_dim, embed_dim)
        
    def forward(self, node_types: torch.Tensor, node_attrs: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Get categorical and continuous projection
        t_emb = self.node_type_embed(node_types)
        a_emb = F.relu(self.attr_projection(node_attrs))
        
        # Concat type and continuous features
        h = torch.cat([t_emb, a_emb], dim=-1)
        h = F.relu(self.input_merge(h))
        
        # Apply GNN message passing
        h = self.sage1(h, edge_index)
        h = self.sage2(h, edge_index)
        
        return h

class SubgraphGNNProcessor:
    def __init__(self):
        # Initialize model
        self.model = TransactionGNN()
        self.model.eval() # inference mode
        
    def _subgraph_to_tensors(self, subgraph_dict: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        """
        Converts k-hop subgraph dictionary to PyTorch tensors.
        """
        nodes = subgraph_dict.get("nodes", [])
        edges = subgraph_dict.get("edges", [])
        
        node_ids = [n["id"] for n in nodes]
        node_id_to_idx = {n_id: idx for idx, n_id in enumerate(node_ids)}
        
        num_nodes = len(nodes)
        
        # Build node types and attributes
        # Node Type: 6 choices
        node_types = torch.zeros(num_nodes, dtype=torch.long)
        
        # Node attributes: 10 features
        # 1. Base Balance (normalized)
        # 2. Account Age (normalized)
        # 3. Device Risk
        # 4. Inbound transfer volume (customizable)
        # 5-10. One-hot node type representations (redundancy for robust signals)
        node_attrs = torch.zeros((num_nodes, 10), dtype=torch.float)
        
        for idx, n in enumerate(nodes):
            n_type = n.get("type", "Account")
            node_types[idx] = NODE_TYPE_MAP.get(n_type, 0)
            
            # Continuous attributes representation
            bal = float(n.get("base_balance", 0.0)) / 100000.0 # simple scaling
            age = float(n.get("account_age_days", 365)) / 365.0
            dev_risk = float(n.get("device_risk_score", 0.0))
            
            node_attrs[idx, 0] = bal
            node_attrs[idx, 1] = age
            node_attrs[idx, 2] = dev_risk
            node_attrs[idx, 3] = 1.0 if n.get("is_mule") else 0.0
            
            # One-hots representing categories in continuous array
            type_idx = NODE_TYPE_MAP.get(n_type, 0)
            node_attrs[idx, 4 + type_idx] = 1.0
            
        # Build edge_index tensor
        sources = []
        targets = []
        for e in edges:
            src = e.get("source")
            tgt = e.get("target")
            if src in node_id_to_idx and tgt in node_id_to_idx:
                sources.append(node_id_to_idx[src])
                targets.append(node_id_to_idx[tgt])
                
                # Make bidirectional to ensure GNN information propagation in sparse networks
                sources.append(node_id_to_idx[tgt])
                targets.append(node_id_to_idx[src])
                
        edge_index = torch.tensor([sources, targets], dtype=torch.long) if sources else torch.empty((2, 0), dtype=torch.long)
        
        return node_types, node_attrs, edge_index, node_ids

    def generate_embeddings(self, subgraph_dict: Dict[str, Any]) -> Dict[str, List[float]]:
        """
        Runs GNN forward pass on subgraph, returning 128-dimensional embedding vectors for each node.
        """
        if not subgraph_dict.get("nodes"):
            return {}
            
        node_types, node_attrs, edge_index, node_ids = self._subgraph_to_tensors(subgraph_dict)
        
        with torch.no_grad():
            embeddings = self.model(node_types, node_attrs, edge_index)
            
        # Convert to dictionary
        embedding_dict = {}
        for idx, n_id in enumerate(node_ids):
            embedding_dict[n_id] = embeddings[idx].tolist()
            
        return embedding_dict

    def train_unsupervised(self, tx_df, acct_df, dev_df, epochs=5):
        """
        Self-supervised pre-training using custom link prediction loss.
        Optimizes weights to capture local community structural contexts.
        """
        from graph_engine import HeteroGraphEngine
        ge = HeteroGraphEngine()
        ge.load_from_dataframes(tx_df, acct_df, dev_df)
        subgraph = ge.get_k_hop_subgraph(list(ge.G.nodes())[:100], k=2) # train on a representative subset
        
        node_types, node_attrs, edge_index, node_ids = self._subgraph_to_tensors(subgraph)
        if edge_index.size(1) == 0:
            return # no edges to train on
            
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.model.train()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            embeds = self.model(node_types, node_attrs, edge_index)
            
            # Simple dot product link prediction loss
            sources = edge_index[0]
            targets = edge_index[1]
            
            pos_scores = torch.sum(embeds[sources] * embeds[targets], dim=-1)
            pos_loss = -torch.log(torch.sigmoid(pos_scores) + 1e-15).mean()
            
            # Negative sampling (random nodes not necessarily connected)
            neg_src = torch.randint(0, embeds.size(0), (sources.size(0),))
            neg_tgt = torch.randint(0, embeds.size(0), (sources.size(0),))
            neg_scores = torch.sum(embeds[neg_src] * embeds[neg_tgt], dim=-1)
            neg_loss = -torch.log(1.0 - torch.sigmoid(neg_scores) + 1e-15).mean()
            
            loss = pos_loss + neg_loss
            loss.backward()
            optimizer.step()
            
        self.model.eval()

if __name__ == "__main__":
    from graph_engine import HeteroGraphEngine
    ge = HeteroGraphEngine()
    ge.add_account("acct_1", {"is_mule": False, "account_age_days": 180, "base_balance": 1000.0})
    ge.add_account("acct_2", {"is_mule": True, "account_age_days": 180, "base_balance": 2000.0})
    ge.add_transaction_edge("t1", "acct_1", "acct_2", 1500.0, "2026-07-01T10:00:00Z")
    
    sub = ge.get_k_hop_subgraph(["acct_1", "acct_2"], k=2)
    processor = SubgraphGNNProcessor()
    embeds = processor.generate_embeddings(sub)
    print("Embedded nodes:", len(embeds))
    print("Embedding size:", len(embeds["acct_1"]))
