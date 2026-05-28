import requests
from PIL import Image
from io import BytesIO
from bs4 import BeautifulSoup
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load BLIP processor
processor = AutoProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Load BLIP model
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Website URL
url = "https://en.wikipedia.org/wiki/IBM"

# Browser headers
headers = {
    "User-Agent": "Mozilla/5.0"
}

# Download webpage
response = requests.get(
    url,
    headers=headers
)

# Parse HTML
soup = BeautifulSoup(
    response.text,
    "html.parser"
)

# Find all images
img_elements = soup.find_all("img")

# Open output file
caption_file = open(
    "captions.txt",
    "w",
    encoding="utf-8"
)

print("\nGenerating captions...\n")

# Process images
for img_element in img_elements:

    try:
        # Get image URL
        img_url = img_element.get("src")

        # Skip empty URLs
        if not img_url:
            continue

        # Fix relative URLs
        if img_url.startswith("//"):
            img_url = "https:" + img_url

        elif img_url.startswith("/"):
            img_url = (
                "https://en.wikipedia.org" + img_url
            )

        # Skip SVG files
        if ".svg" in img_url:
            continue

        # Download image
        r = requests.get(
            img_url,
            headers=headers,
            timeout=10
        )

        # Check if content is actually an image
        content_type = r.headers.get(
            "Content-Type",
            ""
        )

        if "image" not in content_type:
            continue

        # Open image
        raw_image = Image.open(
            BytesIO(r.content)
        ).convert("RGB")

        # Skip tiny images/icons
        width, height = raw_image.size

        if width < 100 or height < 100:
            continue

        # Process image
        inputs = processor(
            images=raw_image,
            text="the image of",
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

        # Final result
        result = f"{img_url} --> {caption}"

        print(result)

        # Save to file
        caption_file.write(result + "\n")

    except Exception as e:
        print(f"Skipped image: {e}")

# Close file
caption_file.close()

print("\nAll captions saved successfully.")