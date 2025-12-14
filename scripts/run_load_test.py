import sys
import time
import grpc
import threading
import numpy as np
import argparse

# Hack to import pb2
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../server'))
from turbo_serve.schemas import llm_pb2, llm_pb2_grpc

def send_request(stub, request_id):
    start = time.time()
    try:
        responses = stub.GenerateStream(llm_pb2.GenerateRequest(
            model_name="test-model",
            prompt="Hello world",
            max_tokens=20,
            temperature=0.7,
            request_id=request_id
        ))
        tokens = 0
        for _ in responses:
            tokens += 1
        latency = time.time() - start
        return latency, tokens
    except Exception as e:
        print(f"Request {request_id} failed: {e}")
        return None, 0

def run_load_test(concurrency, total_requests, engine):
    channel = grpc.insecure_channel('localhost:50051')
    stub = llm_pb2_grpc.LLMServiceStub(channel)
    
    threads = []
    latencies = []
    
    print(f"Starting load test with {engine} engine, concurrency={concurrency}...")
    
    start_time = time.time()
    
    def worker(n):
        for i in range(n):
            lat, _ = send_request(stub, f"req_{threading.get_ident()}_{i}")
            if lat:
                latencies.append(lat)

    reqs_per_thread = total_requests // concurrency
    for _ in range(concurrency):
        t = threading.Thread(target=worker, args=(reqs_per_thread,))
        t.start()
        threads.append(t)
        
    for t in threads:
        t.join()
        
    duration = time.time() - start_time
    
    p50 = np.percentile(latencies, 50) * 1000
    p95 = np.percentile(latencies, 95) * 1000
    throughput = len(latencies) / duration
    
    print(f"\nResults for {engine}:")
    print(f"Total Requests: {len(latencies)}/{total_requests}")
    print(f"Duration: {duration:.2f}s")
    print(f"Throughput: {throughput:.2f} req/s")
    print(f"P50 Latency: {p50:.2f}ms")
    print(f"P95 Latency: {p95:.2f}ms")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--engine", type=str, default="vllm")
    args = parser.parse_args()
    
    run_load_test(args.concurrency, args.requests, args.engine)
