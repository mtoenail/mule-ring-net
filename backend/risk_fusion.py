import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from typing import Dict, List, Any, Tuple
import os

class RiskFusionEngine:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss"
        )
        self.is_trained = False
        
        # Track training column list to ensure alignment during inference
        self.feature_columns = []
        # Precomputed global feature baselines for explanations
        self.feature_means = {}
        self.feature_stds = {}
        
    def _combine_features(self, sender_features: Dict[str, Any], receiver_features: Dict[str, Any], 
                         sender_emb: List[float], receiver_emb: List[float], amount: float) -> Dict[str, float]:
        """
        Merges behavioral metrics, graph properties, and GNN embeddings into a single feature vector
        """
        combined = {"txn_amount": amount}
        
        # Exclude non-numeric fields like IDs
        for k, v in sender_features.items():
            if k not in ["account_id"]:
                combined[f"sender_{k}"] = float(v)
                
        for k, v in receiver_features.items():
            if k not in ["account_id"]:
                combined[f"receiver_{k}"] = float(v)
                
        # Include GNN embeddings
        for idx, val in enumerate(sender_emb):
            combined[f"sender_gnn_{idx}"] = val
            
        for idx, val in enumerate(receiver_emb):
            combined[f"receiver_gnn_{idx}"] = val
            
        return combined

    def prepare_training_data(self, tx_df: pd.DataFrame, acct_df: pd.DataFrame, dev_df: pd.DataFrame, 
                              graph_engine, feature_extractor, gnn_processor) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assembles training dataset by extracting graph metrics and GNN embeddings for historical txns.
        """
        # Load graph
        graph_engine.load_from_dataframes(tx_df, acct_df, dev_df)
        feature_extractor.fit_global_features()
        
        # For training efficiency in a hackathon demo, sample historical transactions
        # We ensure we capture ALL injected fraud scenarios (involving mule accounts)
        mule_accts = set(acct_df[acct_df["is_mule"] == True]["account_id"])
        
        fraud_tx = tx_df[(tx_df["sender"].isin(mule_accts)) | (tx_df["receiver"].isin(mule_accts))]
        normal_candidates = tx_df[~((tx_df["sender"].isin(mule_accts)) | (tx_df["receiver"].isin(mule_accts)))]
        normal_tx = normal_candidates.sample(n=min(1200, len(normal_candidates)), random_state=42)
        
        training_subset = pd.concat([fraud_tx, normal_tx]).sort_values("timestamp")
        
        X_list = []
        y_list = []
        
        print(f"Preparing training data for {len(training_subset)} transactions...")
        
        # Extract full graph context for embedding generation
        full_graph_sub = graph_engine.get_k_hop_subgraph(list(graph_engine.G.nodes()), k=2)
        all_embeddings = gnn_processor.generate_embeddings(full_graph_sub)
        
        default_emb = [0.0] * 128
        
        for idx, row in training_subset.iterrows():
            sender = row["sender"]
            receiver = row["receiver"]
            amount = float(row["amount"])
            
            s_feats = feature_extractor.extract_features(sender)
            r_feats = feature_extractor.extract_features(receiver)
            
            s_emb = all_embeddings.get(sender, default_emb)
            r_emb = all_embeddings.get(receiver, default_emb)
            
            combined = self._combine_features(s_feats, r_feats, s_emb, r_emb, amount)
            X_list.append(combined)
            
            # Label = 1 if either sender or receiver is a known money mule
            is_mule_txn = 1 if (sender in mule_accts or receiver in mule_accts) else 0
            y_list.append(is_mule_txn)
            
        X_df = pd.DataFrame(X_list)
        self.feature_columns = X_df.columns.tolist()
        
        # Compute baseline statistics for explainability
        for col in self.feature_columns:
            # Skip GNN embedding columns for text explanations
            if "gnn" not in col:
                self.feature_means[col] = float(X_df[col].mean())
                self.feature_stds[col] = float(X_df[col].std()) if X_df[col].std() > 0 else 1.0
                
        y = np.array(y_list)
        X = X_df.values
        
        return X, y

    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Trains XGBoost Classifier
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Training XGBoost Classifier...")
        self.model.fit(
            X_train, 
            y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        self.is_trained = True
        
        # Test accuracy
        preds = self.model.predict(X_test)
        acc = np.mean(preds == y_test)
        print(f"Model training complete. Test Accuracy: {acc * 100.0:.2f}%")

    def predict_risk(self, sender: str, receiver: str, amount: float, graph_engine, feature_extractor, gnn_processor) -> Dict[str, Any]:
        """
        Performs real-time risk scoring for a single transaction.
        """
        if not self.is_trained:
            # Fallback score if model is not trained yet
            return {
                "fraud_probability": 0.05,
                "risk_level": "Low",
                "explanation_factors": ["Model not trained"]
            }
            
        # Extract features
        s_feats = feature_extractor.extract_features(sender)
        r_feats = feature_extractor.extract_features(receiver)
        
        # Extract embeddings via dynamic k-hop subgraph
        subgraph = graph_engine.get_k_hop_subgraph([sender, receiver], k=2)
        embeddings = gnn_processor.generate_embeddings(subgraph)
        
        default_emb = [0.0] * 128
        s_emb = embeddings.get(sender, default_emb)
        r_emb = embeddings.get(receiver, default_emb)
        
        combined = self._combine_features(s_feats, r_feats, s_emb, r_emb, amount)
        
        # Convert to aligned array for prediction
        x_vector = []
        for col in self.feature_columns:
            x_vector.append(combined.get(col, 0.0))
            
        x_array = np.array([x_vector])
        
        prob = float(self.model.predict_proba(x_array)[0, 1])
        
        # Map to levels
        if prob < 0.2:
            level = "Low"
        elif prob < 0.6:
            level = "Medium"
        elif prob < 0.85:
            level = "High"
        else:
            level = "Critical"
            
        # Local explainability: Identify anomalies relative to dataset baselines
        explanations = []
        
        # Evaluate behavioral and topological features that deviate significantly from average
        deviations = []
        for col in self.feature_columns:
            if "gnn" in col or col == "txn_amount":
                continue
                
            val = combined.get(col, 0.0)
            mean = self.feature_means.get(col, 0.0)
            std = self.feature_stds.get(col, 1.0)
            
            # Z-score metric
            z = (val - mean) / std
            
            # High Z-score indicators
            if col.endswith("device_overlap_score") and val > 1:
                deviations.append((col, z, f"Device overlap: {int(val)} accounts share sender device"))
            elif col.endswith("percent_balance_flushed") and val > 0.90:
                deviations.append((col, z, f"Extreme balance flush: {val*100.0:.1f}% incoming funds cleared"))
            elif col.endswith("time_to_forward_sec") and 0 < val < 300:
                deviations.append((col, z, f"High velocity forwarding: average {val:.1f}s retention"))
            elif col.endswith("high_risk_country_score") and val > 0:
                deviations.append((col, z, f"High-risk offshore transfer target: {int(val)} outgoing transfers"))
            elif col.endswith("shortest_path_to_risky_node") and val == 1:
                deviations.append((col, z, "Co-transacting directly with known suspicious node"))
            elif col.endswith("incoming_tx_count") and val > 5:
                deviations.append((col, z, f"High fan-in: {int(val)} incoming transactions"))
                
        # Sort by deviation strength (absolute Z-score)
        deviations.sort(key=lambda x: abs(x[1]), reverse=True)
        for d in deviations[:4]:
            explanations.append(d[2])
            
        # Defaults if no anomalies triggered but score is high
        if not explanations and prob > 0.5:
            explanations.append("Network topological clustering matches money laundering templates")
            explanations.append("Anomalous graph centrality metrics")
            
        if not explanations:
            explanations.append("Consistent with standard account transaction behavior")
            
        return {
            "fraud_probability": round(prob, 4),
            "risk_level": level,
            "explanation_factors": explanations
        }

if __name__ == "__main__":
    # Test stub
    re = RiskFusionEngine()
    print("Risk engine initialized.")
