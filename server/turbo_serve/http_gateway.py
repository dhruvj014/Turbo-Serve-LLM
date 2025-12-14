from fastapi import FastAPI
from prometheus_client import make_asgi_app
import uvicorn
from .config import Config

app = FastAPI()

# Add prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

@app.get("/health")
async def health():
    return {"status": "ok", "service": "turbo_serve"}

def run_gateway():
    uvicorn.run(app, host="0.0.0.0", port=Config.HTTP_PORT)

if __name__ == "__main__":
    run_gateway()
