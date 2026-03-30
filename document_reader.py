import os
import google.auth
from googleapiclient.discovery import build

DOCUMENT_ID = os.getenv("DOCUMENT_ID")

def get_document_text():
    print("Reading document...\n")

    creds, project = google.auth.default(
        scopes=["https://www.googleapis.com/auth/documents.readonly"]
    )

    service = build("docs", "v1", credentials=creds)
    document = service.documents().get(documentId=DOCUMENT_ID).execute()
    
    content = document.get("body").get("content")
    text = ""

    for element in content:
        if "paragraph" in element:
            for run in element["paragraph"].get("elements", []):
                if "textRun" in run:
                    text += run["textRun"]["content"]

    return text