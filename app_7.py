import os
import time
import io
import streamlit as st
from PIL import Image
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
# 3. ROBUST AGENT DEFINITIONS
# -------------------------------------------------------------------

class CopywritingAgent:
    """Agent for analyzing product images + RAG rules to generate scripts."""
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
        
        # Convert image safely to RGB JPEG bytes
        img_converted = image.convert('RGB')
        img_byte_arr = io.BytesIO()
        img_converted.save(img_byte_arr, format='JPEG')
        
        response = self.client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=[
                types.Part.from_bytes(data=img_byte_arr.getvalue(), mime_type='image/jpeg'),
                prompt
            ]
        )
        return response.text

class ImageGenerationAgent:
    """Agent for generating product promo visuals via Imagen 3."""
    def __init__(self, client):
        self.client = client
        
    def run(self, prompt: str):
        candidate_models = ['imagen-3.0-fast-generate-001', 'imagen-3.0-generate-002']
        
        for model_name in candidate_models:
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
                if result.generated_images:
                    image_bytes = result.generated_images[0].image.image_bytes
                    return Image.open(io.BytesIO(image_bytes))
            except Exception:
                continue
                
        raise Exception("Unable to generate image with available Imagen endpoints.")

class VoiceGenerationAgent:
    """Agent for converting script into MP3 voiceover."""
    def run(self, script_text: str):
        clean_text = script_text.replace("*", "").replace("#", "").strip()
        tts = gTTS(text=clean_text[:500], lang='en', slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp

class VideoGenerationAgent:
    """Agent for generating 15-second multi-scene video reels via Google Veo."""
    def __init__(self, client):
        self.client = client

    def run(self, brand: str, product: str, audience: str, tone: str, visual_prompt: str, duration: int = 15):
        detailed_veo_prompt = f"""
        A high-end 8k commercial video reel for {brand} - {product}. Tone: {tone}. Target Audience: {audience}.
        
        Video Structure ({duration} seconds total):
        - 0-3 Seconds (Hook): Close-up dynamic movement featuring {visual_prompt}. High-contrast lighting, rapid camera zoom.
        - 3-10 Seconds (Product Showcase): Smooth 360-degree panning around {product} surrounded by cinematic atmospheric elements. Ultra-realistic texture detail and fluid motion.
        - 10-{duration} Seconds (Call to Action): Cinematic pull-back showing the full product packaging in studio lighting with a glowing, soft focus background.
        
        Style: Photorealistic, 9:16 vertical ratio, cinematic lighting, ultra-smooth motion blur, professional studio production quality.
        """
        
        try:
            operation = self.client.models.generate_videos(
                model="veo-2.0-generate-001",
                prompt=detailed_veo_prompt.strip(),
                config=types.GenerateVideosConfig(
                    aspect_ratio="9:16",
                    duration_seconds=duration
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
    st.markdown("- **Planner Agent**: Gemini 3.5 Flash-Lite")
    st.markdown("- **Visual Agent**: Imagen 3")
    st.markdown("- **Audio Agent**: gTTS Engine")
    st.markdown("- **Video Agent**: Google Veo 2.0 (15-sec Reel Generation)")

st.title("✨ AI Brand Voice & Ad Generator")
st.caption("Multi-modal Agentic Pipeline with Gemini 3.5 Flash-Lite, Imagen 3, and Veo")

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
            
            with st.spinner("🤖 Step 1/3: RAG Retrieval & Campaign Planning (Gemini 3.5 Flash-Lite)..."):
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
                with st.spinner("Step 2/3: Generating Promo Image (Imagen 3)..."):
                    try:
                        img_agent = ImageGenerationAgent(client)
                        img_prompt = f"Studio product photography of {brand_name} {product_name}, elegant water splash background, hyper-realistic, luxury 8k resolution"
                        generated_photo = img_agent.run(img_prompt)
                        if generated_photo:
                            st.image(generated_photo, caption="Generated Visual", use_container_width=True)
                        else:
                            st.info("Image generation completed with no visual payload returned.")
                    except Exception as e:
                        st.error(f"Image Agent Error: {e}")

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
            st.markdown("#### 📹 Video Agent Status (Veo 2.0 - 15s Reel Generator)")
            with st.spinner("Generating 15-second high-definition video reel with Veo 2.0..."):
                try:
                    video_agent = VideoGenerationAgent(client)
                    img_prompt_context = f"Studio lighting of {brand_name} {product_name} with premium visual effects"
                    
                    video_operation = video_agent.run(
                        brand=brand_name,
                        product=product_name,
                        audience=target_audience,
                        tone=brand_tone,
                        visual_prompt=img_prompt_context,
                        duration=15
                    )
                    
                    if video_operation:
                        st.success("15-Second Video Reel request submitted successfully!")
                        st.info("Veo 2.0 video generation is processing asynchronously. Check your Google Cloud/GenAI dashboard for video task completions.")
                except Exception as veo_err:
                    st.error(f"Video Generation Error: {veo_err}")

        except Exception as global_err:
            st.error(f"An unexpected error occurred: {global_err}")
