import os
import spacy
import requests
from flask import Flask, request, render_template, jsonify
from transformers import pipeline
import google.generativeai as genai

app = Flask(__name__)

# --------------------------
# Hugging Face Setup
# --------------------------
summarizer = pipeline("summarization", model="t5-base")
sentiment_analyzer = pipeline("sentiment-analysis")
nlp = spacy.load("en_core_web_sm")

def chunk_text(text, max_words=250):
    words = text.split()
    chunks = []
    current_chunk = []
    for word in words:
        current_chunk.append(word)
        if len(current_chunk) >= max_words and word[-1] in ".!?":
            chunks.append(" ".join(current_chunk))
            current_chunk = []
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def clean_summary(summary):
    summary = summary.strip()
    if not summary.endswith("."):
        summary += "."
    return summary[0].upper() + summary[1:]

def summarize_text(text, mode="medium"):
    length_options = {
        "short": {"min_new_tokens": 20, "max_new_tokens": 50},
        "medium": {"min_new_tokens": 60, "max_new_tokens": 120},
        "detailed": {"min_new_tokens": 120, "max_new_tokens": 250},
    }
    params = length_options.get(mode, length_options["medium"])
    chunks = chunk_text(text) if len(text.split()) > 250 else [text]

    summaries = []
    for chunk in chunks:
        result = summarizer(
            chunk,
            min_new_tokens=params["min_new_tokens"],
            max_new_tokens=params["max_new_tokens"],
            do_sample=False,
            num_beams=4
        )[0]["summary_text"]
        summaries.append(clean_summary(result))

    final_summary = " ".join(summaries)
    if len(summaries) > 1:
        result = summarizer(
            final_summary,
            min_new_tokens=params["min_new_tokens"],
            max_new_tokens=params["max_new_tokens"],
            do_sample=False,
            num_beams=4
        )[0]["summary_text"]
        final_summary = clean_summary(result)
    return final_summary

# --------------------------
# Gemini Setup
# --------------------------
def gemini_summarize_manual(text):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Error: GEMINI_API_KEY not set in environment."

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"Summarize this text concisely:\n{text}"}
                ]
            }
        ]
    }

    response = requests.post(url, json=payload, headers=headers)
    try:
        data = response.json()
    except Exception as e:
        return f"Error parsing Gemini response: {e}"

    if "error" in data:
        return f"Gemini API error: {data['error'].get('message', 'Unknown error')}"

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return "Error: Could not get summary from Gemini API"

# --------------------------
# Flask Routes
# --------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        data = request.json
        text = data.get("text", "")
        mode = data.get("mode", "medium")
        engine = data.get("engine", "huggingface")

        if not text.strip():
            return jsonify({"error": "No text provided."}), 400

        if engine == "gemini":
            summary = gemini_summarize_manual(text)
        else:
            summary = summarize_text(text, mode)

        doc = nlp(text)
        keywords = list({chunk.text.lower() for chunk in doc.noun_chunks})[:15]
        sentiment = sentiment_analyzer(text[:512])[0]

        return jsonify({
            "summary": summary,
            "keywords": keywords,
            "sentiment": sentiment,
            "engine": engine
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
