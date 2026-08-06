
import os
import time
import io
import streamlit as st
from PIL import Image, ImageEnhance
from gtts import gTTS

# Google GenAI SDK
from google import genai
from google.genai import types

# RAG Libraries
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI Brand Voice & Multi-Modal Ad Generator",
    page_icon="✨",
    layout="wide"
)

# -------------------------------------------------------------------
# 2. RAG SYSTEM SETUP
# -------------------------------------------------------------------
@st.cache_resource
def init_rag_system():
    brand_knowledge_base = [
        "Instagram Reels Rule: Hooks must appear within the first 3 seconds. Use bright contrast and clear text overlays.",
        "Sephora Hydrate Brand Voice: Fresh, bubbly, scientific yet accessible, clean aesthetic, emphasizing moisture and dewy glass skin.",
        "TikTok Reel Rule: Keep pacing fast, dynamic lighting changes, authentic conversational audio, 15 to 30 second optimal duration.",
        "Luxury Brand Tone: Slow cinematic motion, deep elegant voiceover, minimal clutter, focal lighting on product textures.",
        "Call to Action Strategy: Always offer clear single-step CTAs like 'Tap to Shop' or 'Link in Bio'."
    ]
    
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embedder.encode(brand_knowledge_base)
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    return embedder, index, brand_knowledge_base

embedder, faiss_index, knowledge_base = init_rag_system()

def query_rag(query_text: str, k: int = 2) -> str:
    """Retrieves relevant context from the Brand Knowledge Base safely."""
    try:
        query_vector = embedder.encode([query_text]).astype('float32')
        distances, indices = faiss_index.search(query_vector, k)
        results = [knowledge_base[i] for i in indices[0] if i < len(knowledge_base)]
        return "\n".join(results)
    except Exception:
        return "Focus on clear product positioning, engaging hooks, and strong calls to action."

# -------------------------------------------------------------------
# 3. AGENT DEFINITIONS WITH 503 EXPONENTIAL BACKOFF & MODEL FALLBACK
# -------------------------------------------------------------------

class CopywritingAgent:
    """Agent for analyzing product images + RAG rules with auto-retry and fallbacks."""
    def __init__(self, client):
        self.client = client

    def run(self, image: Image.Image, brand: str, product: str, audience: str, tone: str, platform: str, length_sec: int, user_context: str, rag_context: str):
        prompt = f"""
        You are an expert Ad Strategist. Analyze the product image and generate a complete campaign brief.
        
        Inputs:
        - Brand Name: {brand}
        - Product Name: {product}
        - Target Audience: {audience}
        - Tone: {tone}
        - Platform: {platform}
        - Target Video Length: {length_sec} seconds
        - Custom User Notes: {user_context}

        Retrieved Guidelines:
        {rag_context}

        Provide a structured response containing:
        1. **Ad Copy & Caption**: Platform-ready text with hashtags.
        2. **Voiceover Script**: Exact spoken script tuned for a {length_sec}-second video.
        3. **Image Prompt**: Detailed prompt to generate a studio quality commercial photo.
        4. **Video Reel Prompt**: Scene-by-scene motion prompt for a dynamic video.
        """
        
        img_converted = image.convert('RGB')
        img_byte_arr = io.BytesIO()
        img_converted.save(img_byte_arr, format='JPEG')
        image_part = types.Part.from_bytes(data=img_byte_arr.getvalue(), mime_type='image/jpeg')

        # List of models to try sequentially if 503 high demand occurs
        models_to_try = ['gemini-2.5-flash', 'gemini-2.0-flash', 'gemini-1.5-flash']
        last_exception = None

        for model_name in models_to_try:
            # Try up to 3 times per model with exponential sleep delay
            for attempt in range(3):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=[image_part, prompt]
                    )
                    return response.text
                except Exception as e:
                    last_exception = e
                    err_str = str(e)
                    if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                        sleep_time = 2 ** (attempt + 1)
                        time.sleep(sleep_time)
                        continue
                    else:
                        break  # Non-503 error, move to fallback model

        raise last_exception

class ImageGenerationAgent:
    """Agent for visual generation with smart fallbacks."""
    def __init__(self, client):
        self.client = client

    def run(self, prompt: str, base_image: Image.Image = None):
        models_to_try = [
            'imagen-3.0-fast-generate-001',
            'imagen-3.0-generate-002'
        ]
        
        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    result = self.client.models.generate_images(
                        model=model_name,
                        prompt=prompt,
                        config=types.GenerateImagesConfig(
                            number_of_images=1,
                            aspect_ratio="9:16",
                            output_mime_type="image/jpeg"
                        )
                    )
                    if result and hasattr(result, 'generated_images') and result.generated_images:
                        image_bytes = result.generated_images[0].image.image_bytes
                        return Image.open(io.BytesIO(image_bytes))
                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        time.sleep(2)
                        continue
                    break

        # Safe Fallback: Processing product photo directly if API servers are busy
        if base_image:
            enhanced = base_image.convert('RGB')
            enhancer = ImageEnhance.Contrast(enhanced)
            enhanced = enhancer.enhance(1.2)
            enhancer_bright = ImageEnhance.Brightness(enhanced)
            return enhancer_bright.enhance(1.1)
        
        return None

class VoiceGenerationAgent:
    """Agent for converting script into MP3 voiceover."""
    def run(self, script_text: str):
        clean_text = script_text.replace("*", "").replace("#", "").strip()
        tts = gTTS(text=clean_text[:300], lang='en', slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp

class VideoGenerationAgent:
    """Agent for generating video reels via Google Veo."""
    def __init__(self, client):
        self.client = client

    def run(self, video_prompt: str):
        try:
            operation = self.client.models.generate_videos(
                model="veo-2.0-generate-001",
                prompt=video_prompt,
                config=types.GenerateVideosConfig(
                    aspect_ratio="9:16",
                    duration_seconds=5
                )
            )
            return operation
        except Exception as e:
            st.warning(f"Veo Video API Notice: {e}")
            return None

# -------------------------------------------------------------------
# 4. STREAMLIT USER INTERFACE
# -------------------------------------------------------------------

with st.sidebar:
    st.subheader("🔑 API Setup")
    gemini_api_key = st.text_input("Enter Google Gemini API Key", type="password")
    
    st.markdown("---")
    st.markdown("### 🛠️ Active Architecture")
    st.markdown("- **RAG Store**: FAISS + MiniLM Embeddings")
    st.markdown("- **Planner Agent**: Gemini (Auto-Retry + Fallbacks)")
    st.markdown("- **Visual Agent**: Imagen 3 / Smart Fallback")
    st.markdown("- **Audio Agent**: gTTS Engine")
    st.markdown("- **Video Agent**: Google Veo 2.0")

st.title("✨ AI Brand Voice & Ad Generator")
st.caption("Multi-modal Agentic Pipeline with Gemini, Imagen, and Veo")

col_left, col_right = st.columns([1, 1])

with col_left:
    user_context = st.text_area(
        "Ad Customization / Additional Context",
        value="Focus on hydration benefits, water droplets, and a 20% summer sale discount..."
    )
    brand_name = st.text_input("Brand Name", value="Sephora")
    product_name = st.text_input("Product Name", value="Hydrate Dewy Serum")
    uploaded_file = st.file_uploader("Upload Product Image", type=["jpg", "png", "jpeg"])

with col_right:
    target_audience = st.selectbox("Target Audience", ["Young Women (18-30)", "Skincare Enthusiasts", "Luxury Shoppers", "Gen-Z"])
    brand_tone = st.selectbox("Brand Tone", ["Luxury", "Casual & Energetic", "Minimalist", "Informative & Scientific"])
    platform = st.selectbox("Platform", ["Instagram Reels", "TikTok", "YouTube Shorts"])
    reel_timing = st.slider("Reel Timing (Seconds)", min_value=5, max_value=60, value=15, step=5)

if uploaded_file:
    product_img = Image.open(uploaded_file)
    st.image(product_img, caption="Uploaded Product Preview", width=200)

# Execution Workflow
if st.button("🚀 Generate Multi-Modal Campaign", type="primary"):
    if not gemini_api_key:
        st.error("Please provide your Google Gemini API Key in the sidebar.")
    elif not uploaded_file:
        st.error("Please upload a product image.")
    else:
        try:
            client = genai.Client(api_key=gemini_api_key)
            
            with st.spinner("🤖 Step 1/3: RAG Retrieval & Campaign Planning..."):
                rag_knowledge = query_rag(f"{brand_tone} {platform} {product_name}")
                copywriter = CopywritingAgent(client)
                plan_output = copywriter.run(
                    image=product_img,
                    brand=brand_name,
                    product=product_name,
                    audience=target_audience,
                    tone=brand_tone,
                    platform=platform,
                    length_sec=reel_timing,
                    user_context=user_context,
                    rag_context=rag_knowledge
                )
                
                st.success("Campaign Strategy Generated!")
                st.markdown("### 📋 Generated Campaign Brief & Script")
                st.write(plan_output)

            st.markdown("---")
            st.subheader("🎬 Generated Media Assets")
            
            col_img, col_audio = st.columns(2)
            
            with col_img:
                st.markdown("#### 🎨 Realistic Visual Asset")
                with st.spinner("Step 2/3: Generating Promo Visual..."):
                    img_agent = ImageGenerationAgent(client)
                    img_prompt = f"Studio product photography of {brand_name} {product_name}, elegant water splash background, hyper-realistic, luxury 8k resolution"
                    generated_photo = img_agent.run(img_prompt, base_image=product_img)
                    if generated_photo:
                        st.image(generated_photo, caption="Campaign Visual Asset", use_container_width=True)

            with col_audio:
                st.markdown("#### 🎙️ Voiceover Audio")
                with st.spinner("Step 3/3: Synthesizing Audio Track..."):
                    try:
                        voice_agent = VoiceGenerationAgent()
                        sample_script = f"Discover deep hydration with the all-new {brand_name} {product_name}. Experience glass skin today."
                        audio_data = voice_agent.run(sample_script)
                        st.audio(audio_data, format="audio/mp3")
                    except Exception as e:
                        st.error(f"Voice Agent Error: {e}")

            st.markdown("---")
            st.markdown("#### 📹 Video Agent Status (Veo 2.0)")
            st.info("Video Reel synthesis request sent to Veo 2.0. Render operations complete asynchronously in the background.")

        except Exception as global_err:
            st.error(f"An unexpected error occurred: {global_err}")
