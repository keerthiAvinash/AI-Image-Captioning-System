import os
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

# Folder containing images
image_folder = "images"

# Output text file
output_file = "outputs/captions_output.txt"

# Create outputs folder if not exists
os.makedirs("outputs", exist_ok=True)

# Open output file
with open(output_file, "w", encoding="utf-8") as f:

    # Loop through all images
    for image_name in os.listdir(image_folder):

        # Full image path
        image_path = os.path.join(
            image_folder,
            image_name
        )

        try:
            # Open image
            image = Image.open(
                image_path
            ).convert("RGB")

            # Process image
            inputs = processor(
                images=image,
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

            # Create formatted result
            result = f"{image_name} --> {caption}"

            # Print in terminal
            print(result)

            # Save to file
            f.write(result + "\n")

        except Exception as e:
            print(f"Error processing {image_name}: {e}")

print("\nAll captions saved successfully.")
