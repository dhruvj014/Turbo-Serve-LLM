import os
import subprocess
import time

def simulate():
    print("### SIMULATING FAULTS ###")
    
    # 1. Normal Run
    print("\n[Phase 1] Normal Operation")
    subprocess.run(["python", "scripts/run_load_test.py", "--requests", "50", "--concurrency", "5"])
    
    # 2. Inject Failures
    print("\n[Phase 2] High Failure Rate (20%)")
    env = os.environ.copy()
    env["FAULT_INJECTION_RATE"] = "0.2"
    # Note: In a real scenario we'd need to restart the server with these env vars.
    # For this script we assume the user reads the docs or we spin up the server here.
    # Since spinning up server is complex in a script that might be running outside it, 
    # we just print the instruction.
    
    print("\nTo test faults, restart the server with:")
    print("  export FAULT_INJECTION_RATE=0.2")
    print("  export LATENCY_SPIKE_MS=500")
    print("Then run the load test again.")

if __name__ == "__main__":
    simulate()
