import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Set

class RuleEngine:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def parse_time(self, ts_str: str) -> datetime:
        try:
            return datetime.strptime(str(ts_str), "%Y/%m/%d %H:%M")
        except ValueError:
            try:
                return datetime.fromisoformat(str(ts_str).replace("Z", ""))
            except ValueError:
                return datetime.now()

    def run_rules(self) -> Dict[str, Any]:
        """
        Runs 5 basic threshold rules on the transactions:
        1. Single transaction > ₹10L (1,000,000)
        2. Daily account volume > ₹50L (5,000,000)
        3. Transaction between 1am - 5am (night transaction)
        4. High frequency (> 10 transactions in an hour for a single account)
        5. International transfer > ₹5L (500,000)
        """
        flagged_txs = []
        flagged_accounts = set()
        total_amount_flagged = 0.0

        # We'll parse timestamp and payment fields
        df = self.df.copy()
        df["dt"] = df["Timestamp"].apply(self.parse_time)
        df["hour"] = df["dt"].apply(lambda x: x.hour)
        df["date"] = df["dt"].apply(lambda x: x.date())

        # Group-by operations for aggregate rules
        # Rule 2: Daily volume > 5,000,000
        daily_sender = df.groupby(["Account", "date"])["Amount Paid"].sum().reset_index()
        high_daily_senders = set(daily_sender[daily_sender["Amount Paid"] > 5000000.0]["Account"])
        
        daily_receiver = df.groupby(["Account.1", "date"])["Amount Received"].sum().reset_index()
        high_daily_receivers = set(daily_receiver[daily_receiver["Amount Received"] > 5000000.0]["Account.1"])
        
        high_daily_volume_accts = high_daily_senders.union(high_daily_receivers)

        # Rule 4: High velocity (>10 txns/hr)
        df["hour_group"] = df["dt"].apply(lambda x: x.strftime("%Y-%m-%d %H"))
        sender_hourly = df.groupby(["Account", "hour_group"]).size().reset_index(name="count")
        high_freq_senders = set(sender_hourly[sender_hourly["count"] > 10]["Account"])

        # Scan rows
        for idx, row in df.iterrows():
            sender = str(row["Account"])
            receiver = str(row["Account.1"])
            amount = float(row["Amount Paid"])
            currency = str(row["Payment Currency"])
            format_type = str(row["Payment Format"])
            hour = int(row["hour"])
            is_laundering = int(row["Is Laundering"])

            rules_triggered = []

            # Rule 1: Single txn > 1,000,000
            if amount > 1000000.0:
                rules_triggered.append("Amount > ₹10L")

            # Rule 2: Account daily volume > 5,000,000
            if sender in high_daily_volume_accts or receiver in high_daily_volume_accts:
                rules_triggered.append("Daily Volume > ₹50L")

            # Rule 3: Night transaction (1am - 5am)
            if 1 <= hour <= 5:
                rules_triggered.append("Night Activity (1-5 AM)")

            # Rule 4: High velocity
            if sender in high_freq_senders:
                rules_triggered.append("High Hourly Velocity")

            # Rule 5: International transfer > 500,000 (Different bank IDs represent cross-bank/international in synthetic format)
            # In IBM dataset, 'From Bank' and 'To Bank' represent banks. If From Bank != To Bank and amount > 500,000
            if str(row["From Bank"]) != str(row["To Bank"]) and amount > 500000.0:
                rules_triggered.append("Cross-Bank/Intl > ₹5L")

            if rules_triggered:
                flagged_txs.append({
                    "transaction_id": f"txn_{idx}",
                    "sender": sender,
                    "receiver": receiver,
                    "amount": amount,
                    "currency": currency,
                    "timestamp": row["Timestamp"],
                    "rules": rules_triggered,
                    "is_laundering": is_laundering
                })
                flagged_accounts.add(sender)
                flagged_accounts.add(receiver)
                total_amount_flagged += amount

        # Compare metrics with Graph Engine
        total_laundering_txs = int(df["Is Laundering"].sum())
        # How many laundering txs did we catch?
        laundering_caught = sum(1 for tx in flagged_txs if tx["is_laundering"] == 1)
        
        return {
            "total_scanned": len(df),
            "flagged_transactions_count": len(flagged_txs),
            "flagged_accounts_count": len(flagged_accounts),
            "total_amount_flagged": round(total_amount_flagged, 2),
            "laundering_transactions_present": total_laundering_txs,
            "laundering_transactions_caught": laundering_caught,
            "missed_laundering": total_laundering_txs - laundering_caught,
            "flagged_transactions": flagged_txs[:100]  # Return top 100 for display
        }
