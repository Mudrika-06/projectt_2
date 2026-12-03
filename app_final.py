import io
import os
import random
import re
import time

import streamlit as st
from PIL import Image, UnidentifiedImageError
from gtts import gTTS
from google import genai
from google.genai import types

# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI Brand Voice & Multi-Modal Ad Generator",
    page_icon="✨",
    layout="wide",
)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_IMAGE_SIZE_MB = 10

BRAND_KNOWLEDGE_BASE = [
    "Instagram Reels: Put a strong hook in the first 3 seconds. Use bright contrast and clear text overlays.",
    "Sephora Hydrate brand voice: Fresh, bubbly, scientific yet accessible, clean aesthetic, emphasizing moisture and dewy glass skin.",
    "TikTok: Keep pacing fast, use dynamic visual changes, authentic conversational audio, and aim for 15 to 30 seconds.",
    "Luxury tone: Use slow cinematic motion, elegant voiceover, minimal clutter, and focal lighting on product textures.",
    "Call to action: Use one clear CTA such as 'Tap to Shop' or 'Link in Bio'.",
]


# -------------------------------------------------------------------
# RELIABLE API HELPERS
# -------------------------------------------------------------------
def is_temporary_api_error(exc):
    message = str(exc).lower()
    return any(term in message for term in (
        "503", "unavailable", "500", "internal server",
        "502", "bad gateway", "504", "gateway timeout",
        "429", "resource_exhausted", "rate limit",
        "timeout", "timed out", "temporarily",
    ))


def explain_api_error(exc):
    message = str(exc).lower()
    if "503" in message or "unavailable" in message:
        return (
            "Gemini is temporarily overloaded (503 UNAVAILABLE). "
            "The app handled the failure safely. Wait briefly and try again."
        )
    if "429" in message or "resource_exhausted" in message or "rate" in message:
        return (
            "Gemini rate limit or quota reached (429). Check your Google AI Studio "
            "project's API quota/billing and retry after the limit resets."
        )
    if "401" in message or "403" in message or "api key" in message or "permission" in message:
        return "API key or permissions problem. Check that the key is valid and the Gemini API is enabled."
    if "404" in message or "not found" in message or "unsupported" in message:
        return "The selected model/API endpoint is unavailable for this key. Check the model name and API access."
    if "timeout" in message or "timed out" in message:
        return "The request timed out. Try again, use a smaller image, or check your connection."
    return f"Request failed: {str(exc)[:400]}"


def call_with_retry(fn, label="Gemini request", attempts=3):
    """Retry temporary provider failures only; don't retry invalid keys/models."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_temporary_api_error(exc) or attempt == attempts - 1:
                raise
            delay = min(2 ** attempt, 8) + random.uniform(0.2, 0.8)
            st.warning(
                f"{label} is temporarily unavailable. "
                f"Retrying in {delay:.1f} seconds ({attempt + 1}/{attempts - 1})..."
            )
            time.sleep(delay)


# -------------------------------------------------------------------
# LIGHTWEIGHT RAG (NO TORCH / FAISS / SENTENCE-TRANSFORMERS)
# -------------------------------------------------------------------
def query_rag(query, k=3):
    """Small local keyword retriever; no model downloads or heavy dependencies."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = sorted(
        BRAND_KNOWLEDGE_BASE,
        key=lambda line: sum(
            1 for word in words if len(word) > 2 and word in line.lower()
        ),
        reverse=True,
    )
