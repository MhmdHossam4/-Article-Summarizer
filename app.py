import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
import streamlit as st
from nltk.tokenize import sent_tokenize
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from model import summarize_article



st.set_page_config(page_title='Article Summarizer', layout='centered')
st.title('Article Summarizer')
st.caption('Compare a lead-3 baseline with TextRank')


text = st.text_area('Paste an article', height=300)
method = st.selectbox('Method', ['Lead-3', 'TextRank','T5-small'])
n = st.slider('Sentences', 1, 5, 3)

if st.button('Summarize'):
    if not text.strip():
        st.warning('Paste some text first.')
        
    elif method == 'Lead-3':
        st.subheader('Summary')
        st.write(' '.join(sent_tokenize(text)[:n]))

    elif method == 'T5-small':
        if len(text) < 200:
            st.error("Article is too short to summarize(Try a Longer one)")
        else: 
            with st.spinner("Summarizing..."):
                summary = summarize_article(text)
            st.subheader('Summary')
            st.write(summary)
            
    else:
        parser = PlaintextParser.from_string(text, Tokenizer('english'))
        summary = ' '.join(str(s) for s in TextRankSummarizer()(parser.document, n))
        st.subheader('Summary')
        st.write(summary)