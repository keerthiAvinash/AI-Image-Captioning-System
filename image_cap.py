from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load processor
processor = AutoProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Load model
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Image path
img_path = "images/image2.png"

# Open image
image = Image.open(img_path).convert("RGB")

# Convert image into tensors
inputs = processor(
    images=image,
    text="the image of",
    return_tensors="pt"
)

# Generate caption
outputs = model.generate(
    **inputs,
    max_new_tokens=50
)

# Decode generated tokens
caption = processor.decode(
    outputs[0],
    skip_special_tokens=True
)

# Print final caption
print("\nGenerated Caption:")
print(caption)
