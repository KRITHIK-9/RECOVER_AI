import os
import sys

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from backend.database.database import init_db  # noqa: E402
from backend.api import (upload, training, prediction, recovery, analysis, agent_api,  # noqa: E402
                         policy_api, evaluation_api)
from backend.agent.recovery_agent import llm_configured  # noqa: E402
from backend.policy.policy_engine import load_policy  # noqa: E402

init_db()

app = FastAPI(
    title="RecoverAI Backend API",
    description=("Agentic AI payment recovery: ML failure prediction, diagnosis, Gemini agent, "
                 "deterministic policy enforcement, human escalation and comparative evaluation."),
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

for module in (upload, training, prediction, recovery, analysis, agent_api, policy_api, evaluation_api):
    app.include_router(module.router)


@app.get("/api/health", tags=["Health"])
def health_check():
    from backend.providers.factory import get_payment_provider
    provider = get_payment_provider()
    return {
        "status": "healthy",
        "service": "RecoverAI Agentic Engine",
        "version": "3.0.0",
        "llm_configured": llm_configured(),
        "llm_model": os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        "payment_provider": getattr(provider, "name", type(provider).__name__),
        "provider_status": getattr(provider, "status_reason", "simulation"),
        "leakage_mode": os.getenv("LEAKAGE_MODE", "strict"),
        "policy": load_policy().to_dict(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host=os.getenv("BACKEND_HOST", "127.0.0.1"),
                port=int(os.getenv("BACKEND_PORT", 8000)), reload=False)
