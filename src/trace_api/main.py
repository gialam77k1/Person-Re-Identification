from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import date

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from src.trace_api.clients import TraceUpstreamError
from src.trace_api.config import TraceSettings
from src.trace_api.service import TraceService, TraceServiceError
from src.trace_api.simulation import UploadedAsset


def create_app(service: TraceService | None = None) -> FastAPI:
    async def champion_watcher(configured: TraceService) -> None:
        while True:
            try:
                if await asyncio.to_thread(configured.needs_reindex):
                    await asyncio.to_thread(configured.reindex)
            except Exception:
                # The status endpoint exposes dependency/re-index failures; a
                # temporary outage must not terminate the application lifespan.
                pass
            await asyncio.sleep(configured.settings.champion_poll_seconds)

    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        configured = service or TraceService(TraceSettings.from_env())
        api.state.trace = configured
        configured.initialize()
        watcher = asyncio.create_task(champion_watcher(configured))
        try:
            yield
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
            configured.close()

    api = FastAPI(
        title="ReID Trace API",
        version="0.1.0",
        description="Champion-aware cross-camera person search over a persistent simulated gallery.",
        lifespan=lifespan,
    )
    settings = service.settings if service is not None else TraceSettings.from_env()
    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    if service is not None:
        api.state.trace = service

    def active() -> TraceService:
        return api.state.trace

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/status")
    def status(background: BackgroundTasks) -> dict:
        result = active().status()
        if active().needs_reindex():
            background.add_task(active().reindex)
        return result

    @api.post("/gallery/import")
    async def import_gallery(
        background: BackgroundTasks,
        files: list[UploadFile] = File(...),
        week_start: date = Query(...),
        identity_limit: int = Query(default=50, ge=1, le=500),
        min_images: int = Query(default=4, ge=2, le=20),
        max_images: int = Query(default=8, ge=2, le=30),
        seed: int = Query(default=42, ge=0),
    ) -> dict:
        assets: list[UploadedAsset] = []
        total_bytes = 0
        for upload in files:
            raw = await upload.read(settings.max_upload_bytes + 1)
            await upload.close()
            if len(raw) > settings.max_upload_bytes:
                raise HTTPException(status_code=413, detail=f"{upload.filename} is too large")
            total_bytes += len(raw)
            if total_bytes > settings.max_gallery_upload_bytes:
                raise HTTPException(status_code=413, detail="Gallery upload is too large")
            assets.append(
                UploadedAsset(
                    filename=upload.filename or "upload",
                    content_type=upload.content_type or "application/octet-stream",
                    content=raw,
                )
            )
        try:
            result = active().import_gallery(
                assets,
                week_start=week_start,
                identity_limit=identity_limit,
                min_images=min_images,
                max_images=max_images,
                seed=seed,
            )
        except (ValueError, TraceUpstreamError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        background.add_task(active().reindex)
        return {"status": "IMPORTED", **result}

    @api.post("/search")
    async def search(image: UploadFile = File(...)) -> dict:
        raw = await image.read(settings.max_upload_bytes + 1)
        await image.close()
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Query image is too large")
        try:
            return active().search(
                raw,
                image.filename or "query.jpg",
                image.content_type or "application/octet-stream",
            )
        except TraceServiceError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TraceUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @api.get("/gallery/images/{occurrence_id}")
    def gallery_image(occurrence_id: str) -> Response:
        try:
            content, content_type, filename = active().image(occurrence_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Gallery image not found") from exc
        return Response(
            content,
            media_type=content_type,
            headers={"Content-Disposition": f'inline; filename="{filename}"'},
        )

    return api


app = create_app()
