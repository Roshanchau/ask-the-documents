"""Fixed user-facing messages, in the question's language."""

from app.retrieval.text_tokens import contains_hebrew

NOT_IN_DOCUMENTS = {
    "en": "The documents do not contain the answer to this question.",
    "he": "המסמכים אינם מכילים תשובה לשאלה זו.",
}


def not_in_documents(question: str) -> str:
    return NOT_IN_DOCUMENTS["he" if contains_hebrew(question) else "en"]
