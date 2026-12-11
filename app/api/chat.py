import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.answer import HistoryTurn
from app.api.deps import get_services
from app.schemas import ChatRequest
from app.services import Services

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("")
def chat(request: ChatRequest, services: Services = Depends(get_services)):
    """Stream the answer as newline-delimited JSON events: sources → token* → done | error."""
    history = [HistoryTurn(m.role, m.content) for m in request.history]
    question = request.message.strip()

    # A sync generator: Starlette iterates it in a threadpool, so the blocking model calls don't stall the server
    def events() -> Iterator[str]:
        try:
            for event in services.answers.answer(question, history, request.doc_ids or None, request.web_search):
                yield json.dumps(event) + "\n"
        except Exception:
            log.exception("Answer generation failed")
            yield json.dumps({"type": "error", "message": "Internal error while answering. See the server log."}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
