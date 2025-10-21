# Section 1: Setup
# !pip install faster-whisper transformers datasets accelerate torch google-generativeai python-dotenv

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from faster_whisper import WhisperModel
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables and configure Gemini
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ==========================================
# Section 2: Audio → Text (Faster-Whisper)
# ==========================================

# Load model
whisper_model = WhisperModel("base", device="cpu")  # Use CPU to avoid cuDNN issues

# Transcribe your meeting/lecture audio file
AUDIO_FILE = "audio.mp3"  # replace with your own file
segments, info = whisper_model.transcribe(AUDIO_FILE)

transcript = " ".join([segment.text for segment in segments])
with open("transcript1.txt", "w") as f:
    f.write(transcript)
print("🔊 TRANSCRIPT SAMPLE:\n", transcript[:500])

# ==========================================
# Section 3: Load Fine-Tuned BERT (NER)
# ==========================================

# Either load your fine-tuned model or a pretrained checkpoint
# If you don't have your model yet, use DistilBERT as a placeholder
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = AutoModelForTokenClassification.from_pretrained("distilbert-base-uncased")

labels = ["O", "B-ACTION", "I-ACTION", "B-CONCEPT", "I-CONCEPT"]
id2label = {i: label for i, label in enumerate(labels)}

# Create a pipeline for NER
ner_pipeline = pipeline(
    "token-classification",
    model=bert_model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

# Run BERT entity extraction on transcript
entities = ner_pipeline(transcript[:1000])  # limit for demo
print("\n🧠 ENTITY EXTRACTION SAMPLE:")
for e in entities:
    print(f"{e['word']} → {e['entity_group']} (score={e['score']:.2f})")

# ==========================================
# Section 4: Context Construction
# ==========================================

# Build structured context for LLM
actions = [e["word"] for e in entities if "ACTION" in e["entity_group"]]
concepts = [e["word"] for e in entities if "CONCEPT" in e["entity_group"]]

context_text = f"""
Meeting Summary Context:
- Actions: {', '.join(actions) if actions else 'None detected'}
- Concepts: {', '.join(concepts) if concepts else 'None detected'}

Full transcript excerpt:
{transcript[:1000]}
"""
with open("transcript1_label.txt", "w") as f:
    f.write(context_text)
print("\n🧩 LLM Context:\n", context_text[:700])

# Section 5: LLM Summarization
prompt = f"""
You are an AI note assistant.
Using the extracted context below, generate a clear, structured meeting/lecture/video summary.

{context_text}
"""

model = genai.GenerativeModel("gemini-2.5-pro")
response = model.generate_content(prompt)
summary = response.text
print("\n📝 FINAL LLM SUMMARY:\n", summary)

# Section 6: Combine Everything into a Function
def generate_meeting_notes(audio_path):
    segments, info = whisper_model.transcribe(audio_path)
    text = " ".join([seg.text for seg in segments])
    entities = ner_pipeline(text)
    actions = [e["word"] for e in entities if "ACTION" in e["entity_group"]]
    concepts = [e["word"] for e in entities if "CONCEPT" in e["entity_group"]]

    context = f"""
    Meeting Context:
    Actions: {', '.join(actions)}
    Concepts: {', '.join(concepts)}

    Transcript:
    {text[:1200]}
    """

    prompt = f"Summarize this meeting context with clear notes:\n{context}"

    model = genai.GenerativeModel("gemini-1.5-pro")
    response = model.generate_content(prompt)
    summary = response.text

    return summary
