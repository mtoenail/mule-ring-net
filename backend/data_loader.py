import os
import pandas as pd
import csv
import random
from datetime import datetime, timedelta
from typing import Tuple

class IBMLoader:
    def __init__(self, dataset_dir: str, data_cache_dir: str = "./data"):
        self.dataset_dir = dataset_dir
        self.data_cache_dir = data_cache_dir
        self.subset_path = os.path.join(self.data_cache_dir, "ibm_subset.csv")
        
        # Set seed for reproducible entity generation
        random.seed(42)
        
        # High-risk countries
        self.high_risk_countries = ["KY", "PA", "VG", "CY", "BS", "MU", "SC", "LU"]
        self.domestic_country = "IN"
        self.locations = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad"]

        # Ensure cache directory exists
        os.makedirs(self.data_cache_dir, exist_ok=True)

    def get_data(self, force_rebuild: bool = False) -> pd.DataFrame:
        """
        Loads the IBM transactions dataset.
        If a cached subset exists, loads it instantly.
        Otherwise, stream-parses the large 650MB LI-Small_Trans.csv to extract
        100% of the laundering records + a sample of normal records, saving it to cache.
        """
        if os.path.exists(self.subset_path) and not force_rebuild:
            print(f"[IBMLoader] Loading cached subset from {self.subset_path}...")
            df = pd.read_csv(self.subset_path)
            print(f"[IBMLoader] Loaded {len(df)} transactions.")
            return df

        # Otherwise, we need to extract from LI-Small_Trans.csv
        raw_csv_path = os.path.join(self.dataset_dir, "LI-Small_Trans.csv")
        if not os.path.exists(raw_csv_path):
            raise FileNotFoundError(
                f"IBM transactions file not found at {raw_csv_path}. Please check your dataset path."
            )

        print(f"[IBMLoader] Cached subset not found. Stream-parsing large file: {raw_csv_path}...")
        print("[IBMLoader] This happens only on the first run to build a fast demo cache.")

        laundering_txs = []
        normal_txs = []
        target_normal_count = 35000  # sample size of normal transactions for the graph context

        # Stream row-by-row using standard csv reader to avoid memory overhead
        with open(raw_csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            
            # Map header to rename duplicate 'Account' fields
            new_header = []
            account_seen = False
            for col in header:
                if col == "Account":
                    if not account_seen:
                        new_header.append("Account")
                        account_seen = True
                    else:
                        new_header.append("Account.1")
                else:
                    new_header.append(col)

            for idx, row in enumerate(reader):
                if not row:
                    continue
                # Is Laundering is the last column
                is_laundering = int(row[10])
                if is_laundering == 1:
                    laundering_txs.append(row)
                else:
                    # Collect up to sample size
                    if len(normal_txs) < target_normal_count:
                        normal_txs.append(row)
                        
                if idx > 0 and idx % 1000000 == 0:
                    print(f"[IBMLoader] Processed {idx} rows...")

        print(f"[IBMLoader] Ingested {len(laundering_txs)} laundering transactions and {len(normal_txs)} normal transactions.")
        
        # Combine and write to cache CSV
        all_txs = laundering_txs + normal_txs
        with open(self.subset_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(new_header)
            writer.writerows(all_txs)

        print(f"[IBMLoader] Saved optimized subset to {self.subset_path}.")
        df = pd.DataFrame(all_txs, columns=new_header)
        
        # Cast columns properly
        df["Amount Received"] = pd.to_numeric(df["Amount Received"])
        df["Amount Paid"] = pd.to_numeric(df["Amount Paid"])
        df["Is Laundering"] = pd.to_numeric(df["Is Laundering"])
        return df

    def get_dataframes(self, force_rebuild: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Processes the IBM transactions and extracts enriched Account, Device, and Transaction dataframes
        compatible with the GNN model, feature extractor, and XGBoost Risk Fusion engines.
        """
        df = self.get_data(force_rebuild)

        print("[IBMLoader] Enriching dataset with device, location, and network identities...")

        # 1. Identify all unique accounts
        unique_accounts = pd.concat([df["Account"], df["Account.1"]]).unique()
        
        # Pre-assign properties to accounts to maintain topological consistency
        account_profiles = {}
        devices = []
        
        # Create a pool of devices
        num_devices = max(len(unique_accounts) // 10, 50)
        for i in range(num_devices):
            d_id = f"dev_{100 + i}"
            devices.append({
                "device_id": d_id,
                "device_hash": f"JA3_{random.randint(1000, 9999)}x{random.randint(10, 99)}B",
                "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "risk_score": 0.05 if random.random() > 0.15 else 0.60
            })
        dev_df = pd.DataFrame(devices)

        # Pre-generate IPs
        ips = [f"{random.randint(49, 223)}.{random.randint(10, 250)}.{random.randint(1, 254)}.{random.randint(1, 254)}" for _ in range(num_devices * 2)]

        # Group accounts in communities to share devices and IPs (laurdering rings)
        laundering_accounts = set(df[df["Is Laundering"] == 1]["Account"]).union(
            set(df[df["Is Laundering"] == 1]["Account.1"])
        )

        # Assign profiles
        start_date = datetime(2022, 1, 1)
        
        # Group laundering accounts to share device IDs and IPs to simulate Coordinated Device Rings
        laundering_list = list(laundering_accounts)
        mule_shared_device = f"dev_mule_ring_999"
        mule_shared_device_hash = "JA3_mule_shared_999"
        
        # Append shared mule device to dev_df
        dev_df = pd.concat([dev_df, pd.DataFrame([{
            "device_id": mule_shared_device,
            "device_hash": mule_shared_device_hash,
            "user_agent": "Mozilla/5.0 (Linux; Android 13; Mule-Farm) AppleWebKit/537.36",
            "risk_score": 0.95
        }])], ignore_index=True)

        for acct_id in unique_accounts:
            is_laundering_acct = acct_id in laundering_accounts
            
            # Laundering accounts share a device or have high-risk parameters
            if is_laundering_acct:
                # Share the device fingerprint to create high device_overlap_score
                device_id = mule_shared_device
                device_hash = mule_shared_device_hash
                ip = "185.220.101.5" # typical high-risk exit node IP
                loc = "Coimbatore"
                # Some are offshore cashouts, Cayman/Panama
                country = random.choice(self.high_risk_countries) if random.random() > 0.6 else self.domestic_country
                age_days = random.randint(1, 15)  # recently opened
            else:
                chosen_device = random.choice(devices)
                device_id = chosen_device["device_id"]
                device_hash = chosen_device["device_hash"]
                ip = random.choice(ips)
                loc = random.choice(self.locations)
                country = self.domestic_country
                age_days = random.randint(30, 1000)

            created_at = start_date + timedelta(days=random.randint(0, 200))
            
            account_profiles[acct_id] = {
                "account_id": acct_id,
                "created_at": created_at.isoformat() + "Z",
                "account_age_days": age_days,
                "primary_device": device_id,
                "primary_ip": ip,
                "location": loc,
                "country": country,
                "is_mule": is_laundering_acct,
                "mule_typology": "Mule Ring Participant" if is_laundering_acct else "None",
                "base_balance": float(random.randint(5000, 200000))
            }

        acct_df = pd.DataFrame(account_profiles.values())

        # 3. Create enriched tx_df mapping IBM schema to GNN/XGBoost schema
        txs = []
        for idx, row in df.iterrows():
            sender = str(row["Account"])
            receiver = str(row["Account.1"])
            
            # Pull profiles
            s_prof = account_profiles.get(sender)
            
            txs.append({
                "transaction_id": f"txn_{idx}",
                "sender": sender,
                "receiver": receiver,
                "amount": float(row["Amount Paid"]),
                "timestamp": datetime.strptime(row["Timestamp"], "%Y/%m/%d %H:%M").isoformat() + "Z",
                "currency": str(row["Payment Currency"]),
                "device_hash": s_prof["primary_device"] if s_prof else "JA3_default",
                "ip": s_prof["primary_ip"] if s_prof else "127.0.0.1",
                "location": s_prof["location"] if s_prof else "Mumbai",
                "Is Laundering": int(row["Is Laundering"])
            })
            
        tx_df = pd.DataFrame(txs)
        print(f"[IBMLoader] Enrichment finished. Extracted {len(tx_df)} transactions, {len(acct_df)} accounts, {len(dev_df)} devices.")
        return tx_df, acct_df, dev_df

if __name__ == "__main__":
    loader = IBMLoader(r"C:\Users\jeffr\OneDrive\Desktop\fraud\ibm_dataset")
    tx_df, acct_df, dev_df = loader.get_dataframes()
    print(acct_df.head())
