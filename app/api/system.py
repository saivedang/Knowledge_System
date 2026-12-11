from fastapi import APIRouter, Depends

from app.api.deps import get_services
from app.services import Services

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health")
def health(services: Services = Depends(get_services)):
    llm = services.llm.status()
    return {
        "status": "ok" if llm["reachable"] and llm["model_available"] else "degraded",
        "llm": llm,
        "library": services.library.stats(),
    }
