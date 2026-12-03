import io
import os
import streamlit as st
from gtts import gTTS
from PIL import Image, UnidentifiedImageError
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Brand Voice & Multi-Modal Ad Generator",
    page_icon="✨",
    layout="wide",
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
    "Call to action: Use one clear action such as Tap to Shop, Shop Now, or Link in Bio.",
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
# 3. AI AGENTS & HELPERS
# ---------------------------------------------------------
class CopywritingAgent:
    def __init__(self, client: genai.Client, model_name: str):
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
        rag_context: str,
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
Additional instructions: {user_context or "None"}

RETRIEVED BRAND GUIDELINES
{rag_context}

Return the result using these clearly labelled sections:
1. PRODUCT IMAGE ANALYSIS
2. CAMPAIGN CONCEPT
3. AD COPY AND SOCIAL-MEDIA CAPTION (include relevant hashtags)
4. VOICEOVER SCRIPT (suitable for approximately {length_sec} seconds; write spoken narration only, without stage directions or bracketed cues)
5. IMAGE-GENERATION PROMPT (detailed commercial photography prompt)
6. VIDEO REEL PROMPT (scene-by-scene visual and camera directions)
7. CALL TO ACTION
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[image, prompt],
            config=types.GenerateContentConfig(temperature=0.7),
        )
        return response.text or ""


def extract_voiceover_script(campaign_text: str) -> str:
    """Extracts section 4 ('VOICEOVER SCRIPT') if present, otherwise returns full text."""
    lines = campaign_text.splitlines()
    collecting = False
    script_lines = []

    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if "4." in upper and "VOICEOVER SCRIPT" in upper:
            collecting = True
            continue
        if collecting and stripped.startswith(("5.", "6.", "7.")):
            break
        if collecting:
            cleaned = stripped.lstrip("*#- ").strip()
            if cleaned:
                script_lines.append(cleaned)

    return " ".join(script_lines).strip() if script_lines else campaign_text.strip()


def synthesize_voiceover(script_text: str, lang: str = "en") -> bytes:
    """Converts voiceover text to MP3 bytes in memory."""
    tts = gTTS(text=script_text, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def get_api_key(ui_key: str) -> str:
    """Reads API key from sidebar input, Streamlit secrets, or environment."""
    if ui_key and ui_key.strip():
        return ui_key.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


# ---------------------------------------------------------
# 4. STREAMLIT UI
# ---------------------------------------------------------
st.title("✨ AI Brand Voice & Multi-Modal Ad Generator")
st.caption("Upload a product photo, apply brand guidelines, and generate copy + voiceover audio.")

with st.sidebar:
    st.header("Configuration")
    ui_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Optional if GEMINI_API_KEY is set in Streamlit Secrets or environment variables.",
    )
    model_name = st.text_input(
        "Model Name",
        value="gemini-3.8-flash",
        help="Update to the Gemini model ID enabled for your API key.",
    )
    voice_lang = st.selectbox("Voiceover Language", options=["en", "hi", "es", "fr", "de"], index=0)

col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.subheader("1. Product & Campaign Inputs")
    uploaded_file = st.file_uploader(
        "Upload Product Image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    pil_image = None
    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.image(pil_image, caption="Uploaded Product", use_container_width=True)
        except UnidentifiedImageError:
            st.error("Could not read that image file. Please upload a valid PNG, JPG, JPEG, or WEBP image.")

    brand = st.text_input("Brand Name", value="Sephora Hydrate")
    product = st.text_input("Product Name", value="Dewy Moisture Mist")
    audience = st.text_input("Target Audience", value="Gen Z and millennial skincare fans")
    tone = st.selectbox(
        "Brand Tone",
        options=["Fresh & Playful", "Luxury & Minimal", "Scientific & Clean", "Bold & Energetic"],
        index=0,
    )
    platform = st.selectbox(
        "Platform",
        options=["Instagram Reels", "TikTok", "YouTube Shorts", "Paid Social"],
        index=0,
    )
    length_sec = st.slider("Target Video Length (seconds)", min_value=10, max_value=60, value=30, step=5)
    user_context = st.text_area(
        "Additional Instructions",
        placeholder="Mention key ingredients, promotions, or visual preferences...",
    )
    generate_btn = st.button("Generate Ad Campaign", type="primary", use_container_width=True)

with col_right:
    st.subheader("2. Generated Campaign")

    if generate_btn:
        api_key = get_api_key(ui_api_key)
        if not api_key:
            st.error("Please enter a Gemini API key in the sidebar or set `GEMINI_API_KEY` in Secrets.")
        elif pil_image is None:
            st.error("Please upload a valid product image first.")
        elif not brand.strip() or not product.strip():
            st.error("Please enter both a Brand Name and a Product Name.")
        else:
            rag_query = f"{brand} {product} {tone} {platform} {user_context}"
            rag_context = query_rag(rag_query)

            with st.expander("Retrieved Brand Guidelines (RAG Context)", expanded=False):
                st.markdown(rag_context)

            try:
                with st.spinner("Generating campaign copy and creative prompts..."):
                    client = genai.Client(api_key=api_key)
                    agent = CopywritingAgent(client=client, model_name=model_name.strip())
                    campaign_output = agent.run(
                        image=pil_image,
                        brand=brand.strip(),
                        product=product.strip(),
                        audience=audience.strip(),
                        tone=tone,
                        platform=platform,
                        length_sec=length_sec,
                        user_context=user_context.strip(),
                        rag_context=rag_context,
                    )

                st.session_state["campaign_output"] = campaign_output
                script_for_audio = extract_voiceover_script(campaign_output)
                with st.spinner("Generating voiceover audio..."):
                    st.session_state["audio_bytes"] = synthesize_voiceover(script_for_audio, lang=voice_lang)
                    st.session_state["voiceover_script"] = script_for_audio

            except Exception as exc:
                st.error(f"Generation failed: {exc}")

    if "campaign_output" in st.session_state:
        st.markdown(st.session_state["campaign_output"])

        if st.session_state.get("audio_bytes"):
            st.divider()
            st.subheader("3. Voiceover Audio")
            st.audio(st.session_state["audio_bytes"], format="audio/mp3")
            st.download_button(
                label="Download Voiceover (MP3)",
                data=st.session_state["audio_bytes"],
                file_name="voiceover.mp3",
                mime="audio/mpeg",
            )
            with st.expander("Voiceover Script Sent to TTS", expanded=False):
                st.write(st.session_state.get("voiceover_script", ""))
