import os
import sys
import pandas as pd
from dotenv import load_dotenv

# Ensure backend directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import IBMLoader
from graph_engine import HeteroGraphEngine
from detection_engine import DetectionEngine
from role_classifier import RoleClassifier

def run_tests():
    load_dotenv()
    print("====================================================")
    print("           STARTING MULENET PIPELINE TESTS           ")
    print("====================================================")
    
    # 1. Test Data Loader
    dataset_dir = os.getenv("IBM_DATASET_DIR", r"C:\Users\jeffr\OneDrive\Desktop\fraud\ibm_dataset")
    print(f"Dataset Dir: {dataset_dir}")
    
    loader = IBMLoader(dataset_dir)
    try:
        tx_df, acct_df, dev_df = loader.get_dataframes()
        print(f"[SUCCESS] Loader returned DataFrames:")
        print(f"   - Transactions: {len(tx_df)} rows")
        print(f"   - Accounts: {len(acct_df)} rows")
        print(f"   - Devices: {len(dev_df)} rows")
    except Exception as e:
        print(f"[FAIL] Loader failed: {e}")
        return False

    # 2. Test Graph Loading
    print("\nLoading data into Graph Engine...")
    ge = HeteroGraphEngine()
    try:
        ge.load_from_dataframes(tx_df, acct_df, dev_df)
        print(f"[SUCCESS] Graph loaded:")
        print(f"   - Nodes count: {len(ge.G.nodes())}")
        print(f"   - Edges count: {len(ge.G.edges())}")
    except Exception as e:
        print(f"[FAIL] Graph Engine loading failed: {e}")
        return False

    # 3. Test Detection Engine
    print("\nRunning Detection Engine algorithms...")
    de = DetectionEngine(ge.G)
    try:
        scan_res = de.scan_network()
        print(f"[SUCCESS] Scan completed:")
        print(f"   - Laundering Rings detected: {scan_res['rings_detected']}")
        print(f"   - Flagged accounts: {scan_res['total_accounts_flagged']}")
        print(f"   - Traced volume: {scan_res['total_amount_traced']}")
        for ring in scan_res["rings"][:3]:
            print(f"     * Ring {ring['ring_id']}: Accounts={len(ring['accounts'])}, Confidence={ring['confidence']}, Pattern={ring['pattern']}")
    except Exception as e:
        print(f"[FAIL] Detection Engine failed: {e}")
        return False

    # 4. Test Role Classification
    print("\nRunning Role Classification...")
    rc = RoleClassifier(ge.G)
    try:
        if scan_res["rings"]:
            target_ring = scan_res["rings"][0]
            roles = rc.classify_ring_roles(target_ring["ring_id"], target_ring["accounts"], scan_res["rings"])
            print(f"[SUCCESS] Role Classification for Ring {target_ring['ring_id']} completed:")
            print(f"   - Controllers: {len(roles['controllers'])}")
            for c in roles["controllers"][:3]:
                print(f"     * Account: {c['account']}, Role: {c['role']}, Action: {c['action']}")
            print(f"   - Mules: {len(roles['mules'])}")
            for m in roles["mules"][:3]:
                print(f"     * Account: {m['account']}, Role: {m['role']}, Action: {m['action']}, HoldMinutes: {m.get('hold_minutes')}")
        else:
            print("[WARNING] Skipping Role Classification test because no rings were detected in subset.")
    except Exception as e:
        print(f"[FAIL] Role Classification failed: {e}")
        return False

    print("\n====================================================")
    print("        ALL MULENET PIPELINE TESTS PASSED           ")
    print("====================================================")
    return True

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
