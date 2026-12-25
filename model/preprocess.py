import re

MAX_TOKENS = 512


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def prepare_input(article, max_tokens=MAX_TOKENS, tokenizer=None):
    text = clean_text(article)
    if tokenizer is None:
        from .predict import _load_tokenizer

        tokenizer = _load_tokenizer()
    ids = tokenizer.encode(text, max_length=max_tokens, truncation=True)
    return tokenizer.decode(ids, skip_special_tokens=True)