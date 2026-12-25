import nltk
import streamlit as st
from nltk.tokenize import sent_tokenize
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.text_rank import TextRankSummarizer

from model import summarize_article

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

st.set_page_config(page_title='Article Summarizer', layout='centered')
st.title('Article Summarizer')
st.caption('Compare extractive baselines (Lead-3 and TextRank) with a fine-tuned T5-small model.')

text = st.text_area('Paste an article', height=300)
method = st.selectbox('Method', ['Lead-3', 'TextRank', 'T5-small'])

if method == 'T5-small':
    st.caption(
        'T5-small generates an abstractive summary (up to 128 tokens) from the '
        'first 1,000 tokens. The first run loads the model from Hugging Face.'
    )
else:
    n = st.slider('Sentences', 1, 5, 3)
    st.caption('Extractive summary returning the selected number of sentences.')

if st.button('Summarize'):
    if not text.strip():
        st.warning('Paste some text first.')
    elif method == 'Lead-3':
        st.subheader('Summary')
        st.write(' '.join(sent_tokenize(text)[:n]))
    elif method == 'T5-small':
        if len(text) < 200:
            st.error('Article is too short to summarize (try a longer one).')
        else:
            with st.spinner('Summarizing...'):
                summary = summarize_article(text)
            st.subheader('Summary')
            st.write(summary)
    else:
        parser = PlaintextParser.from_string(text, Tokenizer('english'))
        summary = ' '.join(str(s) for s in TextRankSummarizer()(parser.document, n))
        st.subheader('Summary')
        st.write(summary)