import io
import time
import streamlit as st
from PIL import Image, UnidentifiedImageError
from gtts import gTTS
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Brand Voice & Multi-Modal Ad Generator",
    page_icon="✨",
    layout="wide"
)

# ---------------------------------------------------------
# 2. LIGHTWEIGHT LOCAL RAG
#    No model downloads or FAISS initialization at startup.
# ---------------------------------------------------------
BRAND_KNOWLEDGE_BASE = [
    "Instagram Reels: Place a strong hook in the first 3 seconds. Use clear text overlays and bright contrast.",
    "Sephora Hydrate brand voice: Fresh, bubbly, scientific yet accessible. Emphasize moisture and dewy glass skin.",
    "TikTok: Use fast pacing, dynamic visuals, conversational audio, and concise 15 to 30 second storytelling.",
    "Luxury brand tone: Use cinematic visuals, elegant language, minimal clutter, and focus on product textures.",
    "Call to action: Use one clear action such as Tap to Shop, Shop Now, or Link in Bio."
]

def query_rag(query_text: str, k: int = 3) -> str:
    """Simple keyword retrieval; works without downloading embedding models."""
    query_words = {
        word.lower().strip(".,!?;:()[]{}")
        for word in query_text.split()
        if len(word) > 2
    }
    scored = []
    for item in BRAND_KNOWLEDGE_BASE:
        item_words = {
            word.lower().strip(".,!?;:()[]{}")
            for word in item.split()
        }
        score = len(query_words.intersection(item_words))
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [item for score, item in scored[:k] if score > 0]
    if not selected:
        selected = BRAND_KNOWLEDGE_BASE[:k]
    return "\n".join(f"- {item}" for item in selected)


# ---------------------------------------------------------
# 3. AI AGENTS
# ---------------------------------------------------------
class CopywritingAgent:
    def __init__(self, client, model_name: str):
        self.client = client
        self.model_name = model_name

    def run(
        self,
        image: Image.Image,
        brand: str,
        product: str,
        audience: str,
        tone: str,
        platform: str,
        length_sec: int,
        user_context: str,
        rag_context: str
    ) -> str:
        prompt = f"""
You are an expert advertising strategist and creative director.
Analyze the uploaded product image and create a complete, practical ad campaign.

BRAND AND CAMPAIGN DETAILS
Brand: {brand}
Product: {product}
Target audience: {audience}
Brand tone: {tone}
Platform: {platform}
Target video duration: {length_sec} seconds
Additional instructions: {user_context}

RETRIEVED BRAND GUIDELINES
{rag_context}

Return the result using these clearly labelled sections:
1. PRODUCT IMAGE ANALYSIS
2. CAMPAIGN CONCEPT
3. AD COPY AND SOCIAL-MEDIA CAPTION (include relevant hashtags)
4. VOICEOVER SCRIPT (suitable for approximately {length_sec} seconds)
5. IMAGE-GENERATION PROMPT (detailed commercial photography prompt)
6. VIDEO REEL PROMPT (scene-by-scene visual and camera directions)
7. CALL TO ACTION
