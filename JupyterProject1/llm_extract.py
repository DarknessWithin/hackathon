import os
import json
import re
import threading
from openai import OpenAI

# --- Setup Clients ---
# client_extract = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or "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")
# client_feedback = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or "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")


# =========================
# 🔹 FUNCTION 1 — Extraction
# =========================
def extract_with_llm_if_available(resume_text: str):
    """Extract structured data from resume using OpenAI GPT model."""
    try:
        resume_text = re.sub(r"[^a-zA-Z0-9@.\n,()/%+ ]+", " ", resume_text)
        resume_text = re.sub(r"\s+", " ", resume_text)

        prompt = rf"""
        You are a helpful assistant that extracts structured data from resumes.
        Return **valid JSON only** with these fields:
        - name
        - email
        - phone
        - address
        - education: list of {{degree, institution, year, cgpa or percentage}}
        - experience: list of {{company, role, duration, description}}
        - projects: list of {{title, tech_stack, summary}}
        - skills: list of strings
        - achievements: list of strings

        Example JSON:
        {{
          "name": "Tanishq Sharma",
          "email": "tanishq_s@chiitrac.in",
          "phone": "9599246204",
          "address": "Faridabad, Haryana",
          "education": [
            {{"degree": "B.Tech Chemical Engineering", "institution": "IIT Roorkee", "year": "2026", "cgpa": "8.3"}}
          ],
          "skills": ["Python", "Flask", "TensorFlow"],
          "achievements": []
        }}

        Now extract data from this resume:
        \"\"\"{resume_text}\"\"\"
        """

        response = client_extract.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a JSON-only resume parser."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1200,
        )

        text_output = response.choices[0].message.content.strip()
        print("\n🔹 LLM Raw Extraction Output:\n", text_output)

        json_match = re.search(r"\{.*\}", text_output, re.S)
        if not json_match:
            return {"error": "No JSON found", "raw_output": text_output}

        return json.loads(json_match.group(0))

    except Exception as e:
        return {"error": f"LLM call failed: {e}"}


# =========================
# 🔹 FUNCTION 2 — Feedback
# =========================
def generate_resume_feedback(extracted_data: dict):
    """Provide AI-powered resume feedback and improvement suggestions."""
    try:
        data_str = json.dumps(extracted_data, indent=2)

        prompt = f"""
        You are an empathetic AI career mentor reviewing this resume data:
        {data_str}

        Provide constructive feedback in 4–6 short bullet points:
        - Suggest additional skills or technologies relevant to the candidate’s background.
        - Identify missing resume sections or weak parts.
        - Recommend ways to strengthen project descriptions (e.g., measurable outcomes).
        - Offer tone or presentation improvements for ATS compatibility.
        - Keep tone positive and encouraging.
        Output should be a concise, human-readable paragraph with bullet points.
        """

        response = client_feedback.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a supportive career advisor."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=600,
        )

        text_output = response.choices[0].message.content.strip()
        print("\n💬 LLM Feedback Output:\n", text_output)
        return text_output

    except Exception as e:
        return f"⚠️ Feedback generation failed: {e}"


# =========================
# 🔹 WRAPPER FUNCTION (Parallel)
# =========================
def extract_and_feedback(resume_text: str):
    """Run extraction and feedback in parallel threads."""
    extracted_data = {}
    suggestions = ""

    def run_extraction():
        nonlocal extracted_data
        extracted_data = extract_with_llm_if_available(resume_text)

    def run_feedback():
        nonlocal suggestions
        # Wait until extraction is done for better context
        run_extraction()
        suggestions = generate_resume_feedback(extracted_data)

    # Start both threads
    t1 = threading.Thread(target=run_extraction)
    t2 = threading.Thread(target=run_feedback)

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    return extracted_data, suggestions
