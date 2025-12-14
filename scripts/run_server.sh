#!/bin/bash

# Ensure PYTHONPATH includes the server directory
export PYTHONPATH=$PYTHONPATH:$(pwd)/server

# Generate protos if not exists
python -m grpc_tools.protoc -I server/ --python_out=server/ --grpc_python_out=server/ server/turbo_serve/schemas/llm.proto

echo "Starting HTTP Metrics Gateway..."
python -m turbo_serve.http_gateway &
GATEWAY_PID=$!

echo "Starting gRPC Inference Server..."
python -m turbo_serve.grpc_server &
SERVER_PID=$!

wait $SERVER_PID $GATEWAY_PID
