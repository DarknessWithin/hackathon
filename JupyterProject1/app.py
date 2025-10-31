import os
from flask import Flask, render_template, request
from extract import extract_text_from_resume
from llm_extract import extract_and_feedback  # Updated to use new dual-session extractor

# --- Folder setup ---
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Flask initialization ---
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


@app.route("/", methods=["GET"])
def index():
    """Landing page where users upload resumes."""
    return render_template("index.html", extracted_data=None, raw_text=None, warning=None)


@app.route("/upload", methods=["POST"])
def upload_file():
    """Main endpoint — upload resume, extract text, and process with AI agent."""
    file = request.files.get("resume")
    if not file:
        return render_template("index.html", extracted_data=None, raw_text=None, warning="No file uploaded.")

    filename = file.filename
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # --- Step 1: OCR Layer (handles image/text PDFs, DOCX, etc.) ---
    raw_text = extract_text_from_resume(save_path)

    # --- Step 2: Dual LLM Agent (Extraction + Feedback in parallel) ---
    structured_data, suggestions = extract_and_feedback(raw_text)

    # --- Step 3: Validation Layer ---
    warning = None
    if not structured_data or "error" in structured_data:
        warning = "❌ Extraction failed — resume content unclear or model error."
        structured_data = {"error": structured_data.get("error", "No output")}
        suggestions = "⚠️ Unable to generate suggestions due to extraction failure."
    elif not structured_data.get("email") or not structured_data.get("phone"):
        warning = "⚠️ Some key fields (email/phone) missing — please verify manually."

    # --- Step 4: Show autofilled form and AI suggestions ---
    return render_template(
        "form.html",
        extracted_data=structured_data,
        raw_text=raw_text,
        warning=warning,
        suggestions=suggestions
    )


@app.route("/submit", methods=["POST"])
def submit_form():
    """Display final submission summary."""
    data = {k: request.form.get(k, "") for k in request.form.keys()}
    print("✅ Submitted form data:", data)  # Debug line
    return render_template("submit.html", data=data)


if __name__ == "__main__":
    # Ensure OPENAI_API_KEY is set
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  No OPENAI_API_KEY found. Set it using:")
        print("   export OPENAI_API_KEY='your-key-here'   (Linux/Mac)")
        print("   setx OPENAI_API_KEY 'your-key-here'     (Windows)")

    print("🚀 Running Fillora Agent (AI Resume + Feedback) — visit http://127.0.0.1:5000/")
    app.run(debug=True)
