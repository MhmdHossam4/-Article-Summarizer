## Results

| Method | Evaluated on | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Lead-3 (first 3 sentences) | 100 validation articles | 0.4234 | 0.1897 | 0.2613 |
| TextRank | 100 validation articles | 0.3094 | 0.1090 | 0.1952 |
| T5-small, pretrained (no fine-tuning) | 500 validation articles | 0.3613 | 0.1518 | 0.2548 |
| **T5-small, fine-tuned (ours)** | 500 test articles | **0.4120** | **0.1902** | **0.2936** |

The methods were scored on different article samples, so compare them with care. ROUGE-L here is the plain `rougeL` variant.

## Team contributions

**Member 1: Mohamed Hossam ([@MhmdHossam4](https://github.com/MhmdHossam4))**
- Loaded the CNN/DailyMail dataset and did the exploratory analysis
- Wrote the text cleaning and preprocessing
- Built the Lead-3 and TextRank baselines
- Wrote the ROUGE evaluation function
- Built the Streamlit app (method choice and sentence slider)

**Member 2: Marwan ([@MarwannTamer](https://github.com/MarwannTamer))**
- Fine-tuned T5-small on CNN/DailyMail in a Kaggle notebook (GPU T4 x2): a 5,000-article experimental run (5 epochs) to test the pipeline, then a 50,000-article run (3 epochs, learning rate 3e-4, up to 1,000 input tokens and 128 summary tokens)
- Evaluated with ROUGE every 500 steps and kept the best checkpoint (step 3500) by ROUGE-L
- Scored the pretrained T5-small as a comparison, and the final model on 500 test articles
- Exported the model and uploaded it to the Hugging Face Hub: [MarwannTamer/t5-small-article-summarizer](https://huggingface.co/MarwannTamer/t5-small-article-summarizer)
- Wrote `model/predict.py` (loads the model from the Hub and generates summaries) and added the T5-small option to the Streamlit app

## How to use this repo

### Run the app

1. Clone the repo into a folder with a clean name:
   ```
   git clone https://github.com/MhmdHossam4/-Article-Summarizer.git article-summarizer
   cd article-summarizer
   ```
2. Create and activate an environment (Python 3.11):
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```
5. Paste an article, choose a method (Lead-3, TextRank or T5-small) and click **Summarize**.

The first T5-small run downloads the model (about 240 MB) from the Hugging Face Hub and caches it, so later runs start faster. On a CPU, one summary takes roughly 10 to 30 seconds.

### Use the model in your own code

```python
from model import summarize_article

print(summarize_article("Paste a news article here..."))
```

### How to retrain the model

1. Open the `notebook` on Kaggle and add the dataset "CNN-DailyMail News Text Summarization" as input.
2. In the session settings, choose the GPU T4 x2 accelerator and turn Internet on.
3. Run the cells in order. The 50,000-article run takes about 2.5 hours. Lower `N_TRAIN` for a quick test.
4. The notebook ends by saving the model and tokenizer. Upload that folder to your own Hugging Face repo, then change the model name in `model/predict.py`.

## Limitations

- The model was trained on news, so it tends to summarize the opening of an article and can miss later topics.
- It reads only the first 1,000 tokens (roughly 700 words) of an article.