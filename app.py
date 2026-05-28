import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration
from gtts import gTTS

# Load processor
processor = AutoProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Load model
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Function for image captioning
def caption_image(input_image: np.ndarray):

    # Convert NumPy array to PIL image
    raw_image = Image.fromarray(input_image).convert("RGB")

    # Process image
    inputs = processor(
        images=raw_image,
        return_tensors="pt"
    )

    # Generate caption
    out = model.generate(
        **inputs,
        max_new_tokens=50
    )

    # Decode caption
    caption = processor.decode(
        out[0],
        skip_special_tokens=True
    )

    # Convert caption to voice
    tts = gTTS(
        text=caption,
        lang='en'
    )

    # Save audio file
    audio_path = "caption.mp3"
    tts.save(audio_path)

    # Return caption + audio
    return caption, audio_path


# Create Gradio interface
iface = gr.Interface(

    fn=caption_image,

    inputs=gr.Image(),

    outputs=[
        gr.Textbox(label="Generated Caption"),
        gr.Audio(label="Voice Output")
    ],

    title="AI Image Captioning System",

    description="""
    Upload any image and AI will generate:
    
    * Smart Caption\n
    * Voice Description\n
    * Deep Image Understanding\n
    * Accessibility Features
    """,

    theme="soft"
)

# Launch application
iface.launch(
    server_name="127.0.0.1",
    server_port=7860
)
