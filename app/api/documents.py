from pathlib import Path as FsPath

from fastapi import APIRouter, Depends, File, HTTPException, Path, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.api.deps import get_services
from app.ingest import DocumentBusy, UploadRejected
from app.schemas import DocumentOut, SummaryOut, UploadOut
from app.services import Services

router = APIRouter(prefix="/api/documents", tags=["Documents"])

DocId = Path(pattern=r"^[0-9a-f]{64}$")

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _get(services: Services, doc_id: str):
    doc = services.library.get_document(doc_id)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(services: Services = Depends(get_services)):
    return [DocumentOut.of(d) for d in services.library.list_documents()]


# Handlers are sync defs: FastAPI runs them in a threadpool, so hashing/disk I/O never blocks the event loop
@router.post("", response_model=UploadOut, status_code=status.HTTP_202_ACCEPTED)
def upload_document(response: Response, file: UploadFile = File(...), services: Services = Depends(get_services)):
    try:
        doc, created = services.ingestor.add_file(file.file, file.filename)
    except UploadRejected as e:
        raise HTTPException(e.status_code, str(e)) from e
    finally:
        file.file.close()
    if not created:
        response.status_code = status.HTTP_200_OK
    return UploadOut(document=DocumentOut.of(doc), duplicate=not created)


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str = DocId, services: Services = Depends(get_services)):
    return DocumentOut.of(_get(services, doc_id))


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str = DocId, services: Services = Depends(get_services)):
    try:
        deleted = services.ingestor.delete(doc_id)
    except DocumentBusy as e:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document is being indexed; try again when it finishes.") from e
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")


@router.post("/{doc_id}/retry", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def retry_document(doc_id: str = DocId, services: Services = Depends(get_services)):
    doc = _get(services, doc_id)
    if doc.status != "failed":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only failed documents can be retried.")
    services.ingestor.enqueue(doc_id)
    return DocumentOut.of(_get(services, doc_id))


@router.get("/{doc_id}/summary", response_model=SummaryOut)
def get_summary(doc_id: str = DocId, services: Services = Depends(get_services)):
    return SummaryOut.of(_get(services, doc_id))


@router.post("/{doc_id}/summary", response_model=SummaryOut, status_code=status.HTTP_202_ACCEPTED)
def regenerate_summary(doc_id: str = DocId, services: Services = Depends(get_services)):
    doc = _get(services, doc_id)
    if doc.status != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, "The document must finish indexing first.")
    if doc.summary_status == "running":
        raise HTTPException(status.HTTP_409_CONFLICT, "A summary is already being written.")
    services.summarizer.enqueue(doc_id)
    return SummaryOut.of(_get(services, doc_id))


@router.get("/{doc_id}/file")
def open_document(doc_id: str = DocId, services: Services = Depends(get_services)):
    doc = _get(services, doc_id)
    path = FsPath(doc.file_path).resolve()
    if not path.is_relative_to(services.settings.files_dir.resolve()) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The original file is missing from storage.")
    media_type = MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    # inline: open in the browser's viewer (so links can jump to #page=N) instead of downloading
    return FileResponse(path, media_type=media_type, filename=doc.filename, content_disposition_type="inline")
