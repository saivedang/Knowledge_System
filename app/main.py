import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.system import router as system_router
from app.config import BASE_DIR, Settings, get_settings
from app.services import Services, build_services

log = logging.getLogger(__name__)

CSP = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Ollama call is noise


def create_app(
    settings: Settings | None = None, services_factory: Callable[[Settings], Services] | None = None
) -> FastAPI:
    settings = settings or get_settings()
    factory = services_factory or build_services

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = factory(settings)
        log.info("Ready. Open http://%s:%s", settings.host, settings.port)
        try:
            yield
        finally:
            app.state.services.close()

    app = FastAPI(title="Personal Knowledge System", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers.setdefault("Content-Security-Policy", CSP)
        if not request.url.path.startswith("/api/"):
            # UI files: make browsers revalidate (cheap ETag check) so an updated UI is never mixed with stale CSS/JS
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error. See the server log."})

    app.include_router(system_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")
    return app


def app_factory() -> FastAPI:
    """Entry point for uvicorn (``--factory``)."""
    settings = get_settings()
    configure_logging(settings.log_level)
    return create_app(settings)
