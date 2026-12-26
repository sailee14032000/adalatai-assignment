from app.models import DocumentStatus

ALLOWED_TRANSITIONS: dict[DocumentStatus, set[DocumentStatus]] = {
    DocumentStatus.UPLOADING: {
        DocumentStatus.OCR_IN_PROGRESS,
        DocumentStatus.UPLOAD_FAILED,
    },
    DocumentStatus.OCR_IN_PROGRESS: {
        DocumentStatus.OCR_COMPLETED,
        DocumentStatus.OCR_FAILED,
    },
    DocumentStatus.OCR_COMPLETED: {DocumentStatus.INDEXING_IN_PROGRESS},
    DocumentStatus.INDEXING_IN_PROGRESS: {
        DocumentStatus.INDEXING_COMPLETED,
        DocumentStatus.INDEXING_FAILED,
    },
    DocumentStatus.INDEXING_COMPLETED: {DocumentStatus.SUMMARIZING},
    DocumentStatus.SUMMARIZING: {
        DocumentStatus.COMPLETED,
        DocumentStatus.SUMMARY_FAILED,
    },
}


def ensure_transition(current: DocumentStatus, target: DocumentStatus) -> None:
    if target not in ALLOWED_TRANSITIONS.get(current, set()):
        raise ValueError(f"Invalid document transition: {current.value} -> {target.value}")