import pytest

from app.models import DocumentStatus
from app.state_machine import ALLOWED_TRANSITIONS, ensure_transition


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (current, target)
        for current, targets in ALLOWED_TRANSITIONS.items()
        for target in targets
    ],
)
def test_all_declared_document_transitions_are_allowed(
    current: DocumentStatus, target: DocumentStatus
) -> None:
    ensure_transition(current, target)


def test_undeclared_document_transition_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid document transition"):
        ensure_transition(DocumentStatus.UPLOADING, DocumentStatus.COMPLETED)