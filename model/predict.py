from .preprocess import clean_text,prepare_input
import torch
from rouge_score import rouge_scorer
import spacy
from datasets import Dataset
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

MAX_LENGTH_INPUT=1000
MAX_LENGTH_LABEL=128
MODEL_DIR="MarwannTamer/t5-small-article-summarizer"


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)



def summarize_article(article: str):

    article = clean_text(article)
    article_prefixed = "summarize: " + article
    article_tokenized = tokenizer(
        article_prefixed,
        max_length=MAX_LENGTH_INPUT,
        truncation=True,
        return_tensors="pt"
        )

    with torch.no_grad():
        output = model.generate(
            **article_tokenized,
            max_new_tokens=MAX_LENGTH_LABEL,
            num_beams=3
        )

    summary = tokenizer.decode(output[0], skip_special_tokens=True)

    return summary
