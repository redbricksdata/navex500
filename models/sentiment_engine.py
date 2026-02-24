"""
Nexus SP500 – Sentiment Engine
Uses FinBERT (ProsusAI/finbert) to score financial headlines on a
-1 (bearish) to +1 (bullish) scale.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

# Lazy imports – torch/transformers are large; we gracefully degrade if missing
try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    logger.warning(
        "torch/transformers not installed. "
        "Sentiment engine will return neutral scores. "
        "Install with: pip install torch transformers"
    )

# FinBERT label mapping → numeric score
_LABEL_SCORE = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}

# Singleton holders (lazy-loaded)
_tokenizer = None
_model = None


def _load_model():
    """Load FinBERT model and tokenizer once (lazy singleton)."""
    global _tokenizer, _model
    if not _HAS_TORCH:
        return None, None
    if _tokenizer is None:
        logger.info("Loading FinBERT model (first call) …")
        model_name = "ProsusAI/finbert"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForSequenceClassification.from_pretrained(model_name)
        _model.eval()
        logger.info("FinBERT loaded successfully.")
    return _tokenizer, _model


def score_text(text: str) -> dict:
    """
    Score a single text string.

    Returns
    -------
    dict  {"label": "positive"|"negative"|"neutral",
           "score": float,        # softmax confidence for winning label
           "sentiment": float}    # mapped to -1 … +1
    """
    tokenizer, model = _load_model()

    if tokenizer is None or model is None:
        return {"label": "neutral", "score": 0.0, "sentiment": 0.0}

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    labels = ["positive", "negative", "neutral"]
    idx = probs.argmax().item()
    label = labels[idx]

    return {
        "label": label,
        "score": round(probs[idx].item(), 4),
        "sentiment": _LABEL_SCORE[label] * probs[idx].item(),
    }


def score_headlines(df: pd.DataFrame, text_col: str = "title") -> pd.DataFrame:
    """
    Score every headline in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame   Must contain `text_col` column.
    text_col : str       Column name holding the text to analyse.

    Returns
    -------
    pd.DataFrame – original df with added columns:
        sentiment_label, sentiment_confidence, sentiment_score
    """
    if df.empty:
        df["sentiment_label"] = []
        df["sentiment_confidence"] = []
        df["sentiment_score"] = []
        return df

    logger.info(f"Scoring {len(df)} headlines …")
    results = df[text_col].apply(lambda t: score_text(str(t)) if pd.notna(t) else {
        "label": "neutral", "score": 0.0, "sentiment": 0.0
    })

    df["sentiment_label"] = results.apply(lambda r: r["label"])
    df["sentiment_confidence"] = results.apply(lambda r: r["score"])
    df["sentiment_score"] = results.apply(lambda r: r["sentiment"])

    logger.info(
        f"Sentiment breakdown: "
        f"pos={sum(df['sentiment_label'] == 'positive')} "
        f"neg={sum(df['sentiment_label'] == 'negative')} "
        f"neu={sum(df['sentiment_label'] == 'neutral')}"
    )
    return df


def aggregate_sentiment(df: pd.DataFrame) -> float:
    """
    Compute the overall market sentiment from scored headlines.

    Returns a single float in [-1.0, +1.0] representing the
    confidence-weighted average sentiment.
    """
    if df.empty or "sentiment_score" not in df.columns:
        return 0.0

    scores = df["sentiment_score"].dropna()
    if scores.empty:
        return 0.0

    return round(scores.mean(), 4)


# ── CLI quick-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_headlines = [
        "S&P 500 surges to record high amid strong earnings",
        "Fed signals aggressive rate hikes, markets tumble",
        "Unemployment claims remain steady at expected levels",
        "Tech stocks rally on AI optimism",
        "Recession fears grow as yield curve inverts",
    ]
    test_df = pd.DataFrame({"title": test_headlines})
    scored = score_headlines(test_df)
    print(scored[["title", "sentiment_label", "sentiment_score"]].to_string())
    print(f"\nAggregate sentiment: {aggregate_sentiment(scored)}")
