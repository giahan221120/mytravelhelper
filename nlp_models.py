"""Loads the three Hugging Face pipelines used by MyTravelHelper, all CPU, all local."""
import os
import re
from pathlib import Path

# Keep the downloaded model weights inside the project, in a clearly separate,
# easy-to-exclude folder (see .gitignore) instead of the user's global cache.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "hf_cache"))

import streamlit as st
from transformers import pipeline

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
NER_MODEL = "dslim/bert-base-NER"

ASPECT_KEYWORDS = {
    "price": ["price", "cost", "expensive", "cheap", "value", "rate", "fee", "overpriced"],
    "service": ["service", "staff", "reception", "waiter", "employee", "helpful", "rude"],
    "rooms": ["room", "bed", "bathroom", "clean", "dirty", "spacious", "noisy", "view"],
    "food": ["food", "breakfast", "restaurant", "meal", "buffet", "taste", "dinner"],
}

TOPIC_LABELS = ["price", "service", "rooms", "food", "location", "cleanliness", "staff", "amenities"]
INTENT_LABELS = [
    "book a flight", "book a hotel", "cancel a booking", "ask about the weather",
    "ask for a recommendation", "complain about a service", "general question",
]


@st.cache_resource(show_spinner="Loading sentiment model…")
def sentiment_pipeline():
    return pipeline("sentiment-analysis", model=SENTIMENT_MODEL)


@st.cache_resource(show_spinner="Loading zero-shot classification model…")
def zero_shot_pipeline():
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)


@st.cache_resource(show_spinner="Loading entity recognition model…")
def ner_pipeline():
    return pipeline("ner", model=NER_MODEL, aggregation_strategy="simple")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def analyze_overall_sentiment(text: str) -> dict:
    result = sentiment_pipeline()(text[:512])[0]   # pipeline input length is capped by the model
    return {"label": result["label"], "score": round(result["score"], 3)}


def analyze_aspect_sentiment(text: str) -> dict:
    """For each aspect, find mentioning sentences and run sentiment on them."""
    sentences = split_sentences(text)
    results = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        hits = [s for s in sentences if any(k in s.lower() for k in keywords)]
        if not hits:
            results[aspect] = {"mentioned": False}
            continue
        preds = sentiment_pipeline()(hits)
        pos = sum(1 for p in preds if p["label"] == "POSITIVE")
        label = "POSITIVE" if pos >= len(preds) / 2 else "NEGATIVE"
        avg_score = round(sum(p["score"] for p in preds) / len(preds), 3)
        results[aspect] = {"mentioned": True, "label": label, "score": avg_score, "sentences": hits}
    return results


def detect_topics(text: str, threshold: float = 0.5) -> list[dict]:
    out = zero_shot_pipeline()(text, candidate_labels=TOPIC_LABELS, multi_label=True)
    return [{"topic": l, "score": round(s, 3)} for l, s in zip(out["labels"], out["scores"]) if s >= threshold]


def classify_intent(text: str) -> dict:
    out = zero_shot_pipeline()(text, candidate_labels=INTENT_LABELS, multi_label=False)
    return {"intent": out["labels"][0], "score": round(out["scores"][0], 3)}


def extract_entities(text: str) -> list[dict]:
    ents = ner_pipeline()(text)
    return [{"text": e["word"], "type": e["entity_group"], "score": round(float(e["score"]), 3)} for e in ents]