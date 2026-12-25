from .preprocess import clean_text

MAX_LENGTH_INPUT = 1000
MAX_LENGTH_LABEL = 128
MODEL_DIR = "MarwannTamer/t5-small-article-summarizer"

_tokenizer = None
_model = None


def _load_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    return _tokenizer


def _load_model():
    global _model
    tokenizer = _load_tokenizer()
    if _model is None:
        from transformers import AutoModelForSeq2SeqLM

        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
        _model.eval()
    return tokenizer, _model


def summarize_article(article: str):
    import torch

    tokenizer, model = _load_model()
    article = clean_text(article)
    article_prefixed = "summarize: " + article
    article_tokenized = tokenizer(
        article_prefixed,
        max_length=MAX_LENGTH_INPUT,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model.generate(
            **article_tokenized,
            max_new_tokens=MAX_LENGTH_LABEL,
            num_beams=3,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)
