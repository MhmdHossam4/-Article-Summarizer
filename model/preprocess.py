import re
from transformers import AutoTokenizer

_tokenizer = AutoTokenizer.from_pretrained("t5-small")
MAX_TOKENS = 512


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def prepare_input(article, max_tokens=MAX_TOKENS):
    text = clean_text(article)
    ids = _tokenizer.encode(text, max_length=max_tokens, truncation=True)
    return _tokenizer.decode(ids, skip_special_tokens=True)