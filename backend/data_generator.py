import random
import uuid
import datetime
from datetime import timedelta
import pandas as pd
import numpy as np

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# High-risk countries
HIGH_RISK_COUNTRIES = ["KY", "PA", "VG", "CY", "BS", "MU", "SC", "LU"] # Cayman, Panama, BVI, Cyprus, etc.
DOMESTIC_COUNTRY = "IN" # Domestic country

class FinancialDataGenerator:
    def __init__(self):
        self.accounts = []
        self.devices = []
        self.locations = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad"]
        self.ips = []
        self.merchants = []
        
        # Generated dataset components
        self.txn_list = []
        
        # Track profiles
        self.account_profiles = {}
        self.device_profiles = {}
        
    def generate_entities(self, num_accounts=1000, num_devices=150, num_merchants=50):
        # 1. Generate devices (JA3 signatures, User-Agents)
        for i in range(num_devices):
            d_id = f"dev_{100 + i}"
            self.devices.append({
                "device_id": d_id,
                "device_hash": f"JA3_{random.randint(1000, 9999)}x{random.randint(10, 99)}B",
                "user_agent": random.choice([
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_5 like Mac OS X) AppleWebKit/605.1.15",
                    "Mozilla/5.0 (Linux; Android 13; SM-S908B) AppleWebKit/537.36",
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
                ]),
                "risk_score": 0.05 if random.random() > 0.1 else 0.45 # some inherently risky devices
            })
            
        # 2. Generate IPs
        for i in range(num_devices * 2):
            self.ips.append(f"{random.randint(49, 223)}.{random.randint(10, 250)}.{random.randint(1, 254)}.{random.randint(1, 254)}")
            
        # 3. Generate Merchants
        for i in range(num_merchants):
            self.merchants.append(f"merch_{500 + i}")
            
        # 4. Generate Accounts
        start_date = datetime.datetime(2025, 1, 1)
        for i in range(num_accounts):
            acct_id = f"acct_{1000 + i}"
            age_days = random.randint(30, 1000)
            created_at = start_date + timedelta(days=random.randint(0, 300))
            is_mule = False
            
            # Select primary device
            primary_device = random.choice(self.devices)
            primary_ip = random.choice(self.ips)
            primary_loc = random.choice(self.locations)
            country = DOMESTIC_COUNTRY if random.random() > 0.05 else random.choice(HIGH_RISK_COUNTRIES)
            
            acct = {
                "account_id": acct_id,
                "created_at": created_at.isoformat() + "Z",
                "account_age_days": age_days,
                "primary_device": primary_device["device_id"],
                "primary_ip": primary_ip,
                "location": primary_loc,
                "country": country,
                "is_mule": is_mule,
                "mule_typology": "None",
                "base_balance": float(random.randint(5000, 200000))
            }
            self.accounts.append(acct)
            self.account_profiles[acct_id] = acct

    def inject_typologies(self):
        """
        Injects specialized money laundering and coordinated fraud communities
        """
        # Ensure we have entities generated
        if not self.accounts:
            self.generate_entities()
            
        def ensure_account(acct_id, is_mule=True, typology="Mule"):
            if acct_id not in self.account_profiles:
                primary_device = random.choice(self.devices)
                primary_ip = random.choice(self.ips)
                primary_loc = random.choice(self.locations)
                country = DOMESTIC_COUNTRY
                acct = {
                    "account_id": acct_id,
                    "created_at": (datetime.datetime(2025, 1, 1) + timedelta(days=random.randint(0, 300))).isoformat() + "Z",
                    "account_age_days": random.randint(30, 1000),
                    "primary_device": primary_device["device_id"],
                    "primary_ip": primary_ip,
                    "location": primary_loc,
                    "country": country,
                    "is_mule": is_mule,
                    "mule_typology": typology,
                    "base_balance": float(random.randint(5000, 200000))
                }
                self.accounts.append(acct)
                self.account_profiles[acct_id] = acct
            else:
                self.account_profiles[acct_id]["is_mule"] = is_mule
                self.account_profiles[acct_id]["mule_typology"] = typology

        # Typology 1: Smurfing Ring (Many-to-One -> Flush)
        # 1 Mule Hub, 8 Smurfs
        smurf_hub_id = "acct_1500" # Mule Hub
        ensure_account(smurf_hub_id, is_mule=True, typology="Mule Hub")
        
        smurfs = [f"acct_{1501 + i}" for i in range(8)]
        for s_id in smurfs:
            ensure_account(s_id, is_mule=True, typology="Smurf Sender")
                
        # Inject Smurfing transactions
        base_time = datetime.datetime(2026, 7, 1, 10, 0, 0)
        shared_dev = "dev_120"
        shared_ip = "198.51.100.42"
        for i, s_id in enumerate(smurfs):
            # Smurfs transfer tiny amounts to hub
            txn_time = base_time + timedelta(minutes=i * 2 + random.randint(0, 60))
            self.txn_list.append({
                "transaction_id": f"txn_smurf_in_{i}",
                "sender": s_id,
                "receiver": smurf_hub_id,
                "amount": float(random.randint(2000, 5000)), # small amounts
                "currency": "INR",
                "timestamp": txn_time.isoformat() + "Z",
                "device_hash": "JA3_9981x12B", # shared or unique fingerprints
                "ip": shared_ip,
                "location": "Delhi"
            })
            
        # Consolidation transfer (Flush)
        flush_time = base_time + timedelta(minutes=45)
        self.txn_list.append({
            "transaction_id": "txn_smurf_flush",
            "sender": smurf_hub_id,
            "receiver": "acct_1999", # exit account
            "amount": float(random.randint(25000, 38000)), # consolidated sum
            "currency": "INR",
            "timestamp": flush_time.isoformat() + "Z",
            "device_hash": "JA3_9981x12B",
            "ip": shared_ip,
            "location": "Delhi"
        })
        ensure_account("acct_1999", is_mule=True, typology="Offshore Exit")
        self.account_profiles["acct_1999"]["country"] = random.choice(HIGH_RISK_COUNTRIES)

        # Typology 2: Funnel-and-Flush (Rapid Layering Chain)
        # acct_1601 -> acct_1602 -> acct_1603 -> acct_1604 (each step in <5 minutes, 98% balance flushed)
        layering_chain = [f"acct_{1601 + i}" for i in range(4)]
        for acct_id in layering_chain:
            ensure_account(acct_id, is_mule=True, typology="Layering Node")
                
        base_time = datetime.datetime(2026, 7, 1, 14, 0, 0)
        chain_amounts = [80000.0, 78500.0, 77000.0, 75500.0] # slight haircut for fees/commissions
        for idx in range(len(layering_chain) - 1):
            txn_time = base_time + timedelta(minutes=idx * 3)
            self.txn_list.append({
                "transaction_id": f"txn_layer_{idx}",
                "sender": layering_chain[idx],
                "receiver": layering_chain[idx+1],
                "amount": chain_amounts[idx],
                "currency": "INR",
                "timestamp": txn_time.isoformat() + "Z",
                "device_hash": f"JA3_773{idx}x99B",
                "ip": f"103.111.45.{50+idx}",
                "location": "Mumbai"
            })
            
        # Typology 3: Coordinated Device-Sharing Mule Ring
        # 6 distinct accounts sharing a single device ID & IP. They all receive money and transfer to a central account.
        sharing_device = "dev_135"
        sharing_ip = "185.220.101.5" # Tor exit node or VPN IP
        device_mules = [f"acct_{1701 + i}" for i in range(6)]
        device_hub = "acct_1710"
        
        ensure_account(device_hub, is_mule=True, typology="Device Ring Hub")
            
        for m_id in device_mules:
            ensure_account(m_id, is_mule=True, typology="Device Mule Node")
            # Override their primary device
            self.account_profiles[m_id]["primary_device"] = sharing_device
            self.account_profiles[m_id]["primary_ip"] = sharing_ip
                
        base_time = datetime.datetime(2026, 7, 2, 9, 0, 0)
        for i, m_id in enumerate(device_mules):
            # Inbound standard transactions (e.g. cash deposit/transfer from external victim account)
            txn_in_time = base_time + timedelta(minutes=i * 10)
            ensure_account(f"acct_{1800 + i}", is_mule=False, typology="None")
            self.txn_list.append({
                "transaction_id": f"txn_dev_in_{i}",
                "sender": f"acct_{1800 + i}", # normal or external accounts
                "receiver": m_id,
                "amount": float(random.randint(12000, 15000)),
                "currency": "INR",
                "timestamp": txn_in_time.isoformat() + "Z",
                "device_hash": "JA3_8899x77B", # shared JA3 fingerprint
                "ip": sharing_ip,
                "location": "Bengaluru"
            })
            
            # Instant sweep to the Device Hub
            txn_out_time = txn_in_time + timedelta(minutes=2)
            self.txn_list.append({
                "transaction_id": f"txn_dev_out_{i}",
                "sender": m_id,
                "receiver": device_hub,
                "amount": float(random.randint(11800, 14800)), # quick sweep
                "currency": "INR",
                "timestamp": txn_out_time.isoformat() + "Z",
                "device_hash": "JA3_8899x77B",
                "ip": sharing_ip,
                "location": "Bengaluru"
            })

        # Typology 4: Offshore Cash-Out Operations
        # High volume local incoming, followed immediately by transfer to high-risk offshore locations
        offshore_mule = "acct_1901"
        offshore_exit = "acct_1902"
        
        ensure_account(offshore_mule, is_mule=True, typology="Offshore Mule")
        ensure_account(offshore_exit, is_mule=True, typology="Offshore Shell Account")
        self.account_profiles[offshore_exit]["country"] = "KY" # Cayman Islands (High-risk)
        
        base_time = datetime.datetime(2026, 7, 2, 16, 0, 0)
        # Large domestic inbounds
        for i in range(3):
            ensure_account(f"acct_{1010 + i * 5}", is_mule=False, typology="None")
            self.txn_list.append({
                "transaction_id": f"txn_offshore_in_{i}",
                "sender": f"acct_{1010 + i * 5}",
                "receiver": offshore_mule,
                "amount": 250000.0,
                "currency": "INR",
                "timestamp": (base_time + timedelta(minutes=i * 15)).isoformat() + "Z",
                "device_hash": "JA3_1204x88B",
                "ip": "203.0.113.195",
                "location": "Mumbai"
            })
            
        # Major international exit transfer
        self.txn_list.append({
            "transaction_id": "txn_offshore_out_exit",
            "sender": offshore_mule,
            "receiver": offshore_exit,
            "amount": 745000.0, # consolidated
            "currency": "USD",
            "timestamp": (base_time + timedelta(minutes=50)).isoformat() + "Z",
            "device_hash": "JA3_1204x88B",
            "ip": "203.0.113.195",
            "location": "Mumbai"
        })

    def generate_normal_transactions(self, total_transactions=10000):
        all_acct_ids = [a["account_id"] for a in self.accounts]
        base_time = datetime.datetime(2026, 6, 1)
        
        # Mix of salary, retail payments, utility, and standard P2P
        for idx in range(total_transactions):
            # Check if this txn index has been populated by typology injection
            if len(self.txn_list) >= total_transactions + 500:
                break
                
            sender_id = random.choice(all_acct_ids)
            receiver_id = random.choice(all_acct_ids)
            
            # Avoid self-transfers
            while receiver_id == sender_id:
                receiver_id = random.choice(all_acct_ids)
                
            # Pick a type
            rand_val = random.random()
            
            if rand_val < 0.15:
                # Salary payment (legitimate incoming)
                sender_id = "acct_1001" # mock corporate salary distributor
                amount = float(random.randint(40000, 150000))
                txn_type = "Salary"
            elif rand_val < 0.60:
                # Retail / Merchant Purchase
                receiver_id = random.choice(self.merchants)
                amount = float(random.randint(50, 8000))
                txn_type = "Retail"
            else:
                # Standard P2P
                amount = float(random.randint(200, 25000))
                txn_type = "P2P"
                
            # Random date within June/July 2026
            delta_seconds = random.randint(0, 3600 * 24 * 40)
            txn_time = base_time + timedelta(seconds=delta_seconds)
            
            sender_prof = self.account_profiles.get(sender_id)
            device_hash = "JA3_default"
            ip = "127.0.0.1"
            loc = "Mumbai"
            if sender_prof:
                # Use account's registered device hash and location
                dev_id = sender_prof["primary_device"]
                dev_list = [d for d in self.devices if d["device_id"] == dev_id]
                if dev_list:
                    device_hash = dev_list[0]["device_hash"]
                ip = sender_prof["primary_ip"]
                loc = sender_prof["location"]
                
            self.txn_list.append({
                "transaction_id": f"txn_norm_{idx}",
                "sender": sender_id,
                "receiver": receiver_id,
                "amount": amount,
                "currency": "INR",
                "timestamp": txn_time.isoformat() + "Z",
                "device_hash": device_hash,
                "ip": ip,
                "location": loc
            })
            
        # Sort all transactions chronologically
        self.txn_list.sort(key=lambda x: x["timestamp"])

    def get_dataframe(self):
        tx_df = pd.DataFrame(self.txn_list)
        acct_df = pd.DataFrame(self.accounts)
        dev_df = pd.DataFrame(self.devices)
        return tx_df, acct_df, dev_df

# Helper function to generate and save local files for verification
def generate_and_save_data(path_prefix="c:/Users/jeffr/OneDrive/Desktop/fraud/backend/"):
    import os
    os.makedirs(path_prefix, exist_ok=True)
    gen = FinancialDataGenerator()
    gen.generate_entities()
    gen.inject_typologies()
    gen.generate_normal_transactions()
    
    tx_df, acct_df, dev_df = gen.get_dataframe()
    
    tx_df.to_csv(os.path.join(path_prefix, "transactions.csv"), index=False)
    acct_df.to_csv(os.path.join(path_prefix, "accounts.csv"), index=False)
    dev_df.to_csv(os.path.join(path_prefix, "devices.csv"), index=False)
    print(f"Generated {len(tx_df)} transactions, {len(acct_df)} accounts, {len(dev_df)} devices.")
    return gen

if __name__ == "__main__":
    generate_and_save_data("./")
