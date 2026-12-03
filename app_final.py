import io
import os
import random
import re
import time
from typing import Optional

import streamlit as st
from PIL import Image, UnidentifiedImageError
from gtts import gTTS
from google import genai
from google.genai import types

# RAG is optional: if the heavy embedding stack is unavailable, the app uses
# a lightweight keyword retriever instead of failing during startup.
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    RAG_STACK_AVAILABLE = True
except Exception:
    SentenceTransformer = None
    faiss = None
    np = None
    RAG_STACK_AVAILABLE = False


# -------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI Brand Voice & Multi-Modal Ad Generator",
    page_icon="✨",
    layout="wide",
)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_IMAGE_SIZE_MB = 10

BRAND_KNOWLEDGE_BASE = [
    "Instagram Reels Rule: Hooks must appear within the first 3 seconds. Use bright contrast and clear text overlays.",
    "Sephora Hydrate Brand Voice: Fresh, bubbly, scientific yet accessible, clean aesthetic, emphasizing moisture and dewy glass skin.",
    "TikTok Reel Rule: Keep pacing fast, dynamic lighting changes, authentic conversational audio, 15 to 30 second optimal duration.",
    "Luxury Brand Tone: Slow cinematic motion, deep elegant voiceover, minimal clutter, focal lighting on product textures.",
    "Call to Action Strategy: Always offer clear single-step CTAs like 'Tap to Shop' or 'Link in Bio'.",
]


# -------------------------------------------------------------------
# 2. ERROR HANDLING / RETRIES
# -------------------------------------------------------------------
def is_transient_error(exc: Exception) -> bool:
    """Return True only for errors that may succeed when retried."""
    message = str(exc).lower()
    transient_markers = (
        "503", "unavailable", "500", "internal",
        "502", "bad gateway", "504", "gateway timeout",
        "429", "resource_exhausted", "rate limit",
        "408", "timeout", "timed out", "temporarily",
    )
    return any(marker in message for marker in transient_markers)


def friendly_api_error(exc: Exception) -> str:
    message = str(exc).lower()
    if "503" in message or "unavailable" in message:
        return (
            "Google's Gemini service is temporarily busy (503 UNAVAILABLE). "
            "Please wait a little and try again. Your app is still running; "
            "this is a temporary provider-side issue."
        )
    if "429" in message or "resource_exhausted" in message or "rate" in message:
        return (
            "The Gemini API rate limit or quota has been reached (429). "
            "Wait before retrying, and check your API usage and billing limits."
        )
    if "401" in message or "403" in message or "api key" in message or "permission" in message:
        return "The API key was rejected or does not have permission. Check that you copied a valid Gemini API key."
    if "404" in message or "not found" in message:
        return "The selected Gemini model or API endpoint was not found. Check the model name and API availability."
    if "timeout" in message or "timed out" in message:
        return "The request timed out. Try again with a shorter prompt or after checking your connection."
    return f"Request failed: {str(exc)[:500]}"


def call_with_retry(operation, *, label="Google AI request", max_attempts=3):
    """
    Bounded retry for transient failures. The Google Gen AI SDK may also
    perform its own retries; this outer layer handles failures that remain.
    """
    for attempt in range(max_attempts):
        try:
            return operation()
        except Exception as exc:
            if not is_transient_error(exc) or attempt == max_attempts - 1:
                raise
