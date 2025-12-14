import os
import random
import time
import logging

logger = logging.getLogger(__name__)

class FaultInjector:
    def __init__(self):
        self.failure_rate = float(os.getenv("FAULT_INJECTION_RATE", "0.0"))
        self.latency_spike_ms = int(os.getenv("LATENCY_SPIKE_MS", "0"))
    
    def check_failure(self):
        if self.failure_rate > 0 and random.random() < self.failure_rate:
            logger.warning("FAULT INJECTION: Simulating request failure")
            raise RuntimeError("Fault Injection: Simulated Dependency Failure")
    
    def apply_latency(self):
        if self.latency_spike_ms > 0 and random.random() < 0.1: # 10% chance of spike if configured
            delay = self.latency_spike_ms / 1000.0
            logger.warning(f"FAULT INJECTION: Simulating latency spike of {delay}s")
            time.sleep(delay)
