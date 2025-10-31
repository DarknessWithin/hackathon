import os
import io
import tempfile
from pdf2image import convert_from_path
import easyocr
import cv2
from PIL import Image
import docx2txt

# Initialize easyocr reader once (English; add 'hi' if you want)
READER = easyocr.Reader(['en'], gpu=False)  # set gpu=True if you have GPU

def extract_text_from_resume(file_path):
    """
    Universal OCR-first extractor:
    - If DOCX, fallback to docx2txt (structured text)
    - If PDF or image, render to images and OCR every page
    Returns combined text string.
    """
    ext = os.path.splitext(file_path)[1].lower()
    text_blocks = []

    if ext in [".docx", ".doc"]:
        try:
            txt = docx2txt.process(file_path) or ""
            if txt.strip():
                return txt
        except Exception:
            # fallback to converting docx to pdf not implemented here
            pass

    if ext == ".pdf":
        # convert all pages to images and OCR
        with tempfile.TemporaryDirectory() as tmpdir:
            # convert_from_path will need poppler installed on system
            pages = convert_from_path(file_path, dpi=300, fmt='jpeg', output_folder=tmpdir)
            for page in pages:
                img_path = os.path.join(tmpdir, f"page_{pages.index(page)}.jpg")
                page.save(img_path, "JPEG")
                page_text = ocr_image(img_path)
                text_blocks.append(page_text)
    elif ext in [".jpg", ".jpeg", ".png", ".tiff", ".bmp"]:
        text_blocks.append(ocr_image(file_path))
    else:
        # Unknown extension - try to OCR as image
        try:
            text_blocks.append(ocr_image(file_path))
        except Exception:
            return "Unsupported file type. Please upload PDF, DOCX, or image."

    return "\n\n".join([t for t in text_blocks if t.strip()])

def ocr_image(image_path):
    """
    Preprocess image and run EasyOCR, returns paragraph joined lines.
    """
    # Read with PIL/OpenCV, preprocess to improve OCR results
    img = Image.open(image_path).convert("RGB")
    # Convert to numpy array for cv2
    import numpy as np
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # optional denoising / thresholding
    try:
        # use adaptive threshold for mixed lighting
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
        image_for_ocr = th
    except Exception:
        image_for_ocr = gray

    # EasyOCR can read directly from numpy array or PIL
    results = READER.readtext(image_for_ocr, detail=0, paragraph=True)
    # join with newline paragraphs
    extracted = "\n".join(results)
    return extracted
