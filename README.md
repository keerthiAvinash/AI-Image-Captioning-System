 AI Image Captioning System using BLIP

An advanced AI-powered Image Captioning project built using:

- Python
- Hugging Face Transformers
- BLIP Model
- Gradio
- BeautifulSoup
- PyTorch


1. Features

a. AI Image Captioning
Generate intelligent captions from uploaded images using the BLIP transformer model.

b. Voice Output
Convert generated captions into speech using Google Text-to-Speech.

c. Batch Image Processing
Automatically process multiple images from a folder.

d. Website Image Scraping
Scrape images from websites and generate AI captions automatically.

e. Modern Gradio Web App
Interactive drag-and-drop web interface.


2. Technologies Used

- Python
- Transformers
- BLIP
- Gradio
- Pillow
- BeautifulSoup
- Requests
- PyTorch
- NumPy


3. Project Structure

```plaintext
Image_Captioning_Project/
│
├── app.py
├── image_cap.py
├── batch_caption.py
├── automate_url_captioner.py
├── requirements.txt
├── README.md
├── captions.txt
│
├── images/
│
├── outputs/
│
└── venv/
```

4. Installation

a. Clone Repository

```bash
git clone YOUR_GITHUB_REPO_LINK
```

b. Move into Project Folder

```bash
cd Image_Captioning_Project
```

c. Create Virtual Environment

d. Windows

```bash
python -m venv venv
venv\Scripts\activate
```


e. Install Dependencies

```bash
pip install -r requirements.txt
```

f. Run Basic Captioning

```bash
python image_cap.py
```

g. Run Gradio Web App

```bash
python app.py
```

Open browser:

```plaintext
http://127.0.0.1:7860
```

h. Run Batch Processing

```bash
python batch_caption.py
```

i. Run Website Automation

```bash
python automate_url_captioner.py
```

j. Example Output

```plaintext
image1.jpg --> a dog running in the grass
```

5. Future Improvements

- Real-time webcam captioning
- Object detection with YOLO
- OCR text extraction
- AI story generation
- Multi-language captions
- Cloud deployment


6. Author

Keerthi Avinash


7. License

This project is open-source and free to use.
