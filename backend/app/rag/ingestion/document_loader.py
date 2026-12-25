import json
import warnings
from pathlib import Path

from langchain_core.documents import Document


def load_incidents(file_path: str) -> list[Document]:
    """Load valid historical incident records as LangChain documents.

    Records must contain non-empty strings for all incident fields. Invalid
    records are skipped with a warning; file and JSON parsing errors propagate
    to the caller with their original exception details.
    """
    path = Path(file_path)

    with path.open("r", encoding="utf-8-sig") as file:
        incidents = json.load(file)

    if not isinstance(incidents, list):
        raise ValueError(f"Incident dataset must contain a JSON list: {path}")

    if not incidents:
        warnings.warn(f"Incident dataset is empty: {path}", UserWarning, stacklevel=2)
        return []

    required_fields = (
        "incident_id",
        "title",
        "description",
        "service",
        "severity",
        "root_cause",
        "resolution",
        "status",
        "created_at",
    )
    documents: list[Document] = []
    for incident in incidents:
        if not isinstance(incident, dict):
            warnings.warn(
                "Skipping incident record: expected a JSON object.",
                UserWarning,
                stacklevel=2,
            )
            continue

        invalid_fields = [
            field
            for field in required_fields
            if not isinstance(incident.get(field), str)
            or not incident[field].strip()
        ]
        if invalid_fields:
            warnings.warn(
                "Skipping incident record with missing, empty, or non-string "
                f"required field(s): {', '.join(invalid_fields)}.",
                UserWarning,
                stacklevel=2,
            )
            continue

        content = (
            f"Incident ID: {incident['incident_id']}\n"
            f"Title: {incident['title']}\n"
            f"Description: {incident['description']}\n"
            f"Service: {incident['service']}\n"
            f"Severity: {incident['severity']}\n"
            f"Root Cause: {incident['root_cause']}\n"
            f"Resolution: {incident['resolution']}\n"
            f"Status: {incident['status']}\n"
            f"Created At: {incident['created_at']}"
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "incident_id": incident["incident_id"],
                    "service": incident["service"],
                    "severity": incident["severity"],
                    "status": incident["status"],
                    "created_at": incident["created_at"],
                },
            )
        )

    return documents
