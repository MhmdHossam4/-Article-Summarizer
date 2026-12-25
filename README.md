<div align="center">
 
# Article Summarizer
 
**Fine-tuned T5-small vs. extractive baselines on CNN/DailyMail**
 
<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-T5--small-FFD21E" alt="Hugging Face Transformers">
  <img src="https://img.shields.io/badge/ROUGE--1-0.411-2EA44F" alt="ROUGE-1 0.411">
</p>
 
[Live demo](https://7yk9qrrqfurff3zzfdxxmx.streamlit.app/) · [Model on Hugging Face](https://huggingface.co/MarwannTamer/t5-small-article-summarizer) · [Results](#results) · [Getting started](#getting-started)
 
</div>
 
![Article Summarizer app running T5-small](Screenshots/exp1_T5-small.png)
 
## Overview
 
This project turns a news article into a short summary. We compare two extractive baselines (**Lead-3** and **TextRank**) with an abstractive **T5-small** model that we fine-tuned on CNN/DailyMail, and we wrap all three methods in a Streamlit app. It was built as a team project for the Route AI & Machine Learning course (assignment 3.10, Article Summarization Tool).
 
| | |
|---|---|
| **Dataset** | [CNN/DailyMail](https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail) (Kaggle) |
| **Model** | [T5-small](https://huggingface.co/google-t5/t5-small) (about 60M parameters), fine-tuned on 50,000 articles |
| **Input / output** | Up to 1,000 input tokens, up to 128 summary tokens |
| **Training** | 3 epochs, 4,680 steps, about 2.5 hours on a Kaggle GPU T4 x2 |
| **Tuning** | 3 experimental runs with learning rates 1e-4, 3e-4 and 5e-4 |
| **Best scores** | ROUGE-1 **0.411**, ROUGE-2 **0.190**, ROUGE-L **0.293** (500 test articles) |
 
## Live demo
 
Try it here: **https://7yk9qrrqfurff3zzfdxxmx.streamlit.app/**
 
Paste an article, choose a method (Lead-3, TextRank or T5-small) and click **Summarize**. The first T5-small request can take longer while the model loads.
 
## Screenshots
 
### Example 1
 
| Lead-3 | TextRank | T5-small |
|---|---|---|
| ![Example 1 Lead-3](Screenshots/exp1_Lead3.png) | ![Example 1 TextRank](Screenshots/exp1_TextRank.png) | ![Example 1 T5-small](Screenshots/exp1_T5-small.png) |
 
### Example 2
 
| Lead-3 | TextRank | T5-small |
|---|---|---|
| ![Example 2 Lead-3](Screenshots/exp2_Lead3.png) | ![Example 2 TextRank](Screenshots/exp2_TextRank.png) | ![Example 2 T5-small](Screenshots/exp2_T5-small.png) |
 
## How it works
 
```mermaid
flowchart LR
    A[News article] --> B[Clean text]
    B --> C[Add prefix and tokenize]
    C --> D[Fine-tuned T5-small]
    D --> E[Decode summary]
```
 
- **Lead-3:** returns the first three sentences of the article. A very strong baseline on news.
- **TextRank:** extractive summary that ranks sentences with a graph algorithm (`sumy`).
- **T5-small (fine-tuned):** an abstractive model that writes new sentences. The weights are hosted on the Hugging Face Hub and are downloaded automatically the first time T5-small is selected.
 
## Results
 
All scores are average ROUGE F-measures.
 
| Method | Evaluated on | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Lead-3 (first 3 sentences) | 500 test articles | 0.4003 | 0.1746 | 0.2510 |
| TextRank | 500 test articles | 0.2856 | 0.0945 | 0.1761 |
| T5-small, pretrained (no fine-tuning) | 500 test articles | 0.3594 | 0.1514 | 0.2543 |
| **T5-small, fine-tuned (ours)** | 500 test articles | **0.4108** | **0.1896** | **0.2928** |
 
> ROUGE-L here is the plain `rougeL` variant, which gives lower values than the `rougeLsum` numbers reported in papers.
 
**Key findings**
 
- Fine-tuning improved every score over the pretrained model: **+0.051 ROUGE-1, +0.038 ROUGE-2, +0.039 ROUGE-L**. Summaries also became closer to the reference length (47.6 words on average, against 41.8).
- Lead-3 is hard to beat on news, but on the same 500 test articles our model is ahead of it on all three scores: **+0.0105 ROUGE-1, +0.0150 ROUGE-2, +0.0418 ROUGE-L**.
- Across the three 5,000-article experiments ROUGE stayed nearly flat from epoch to epoch, and the final run on 10 times more data scored at the same level (see below). This suggests T5-small reaches its limit on this dataset quickly.
 
### Hyperparameter tuning
 
We trained three experimental runs that differ only in the learning rate (5,000 training articles, 500 validation articles, 5 epochs, about 27 minutes each on a Kaggle GPU T4 x2). Scores are validation ROUGE after the last epoch.
 
| Learning rate | ROUGE-1 | ROUGE-2 | ROUGE-L | Best epoch by ROUGE-L |
|---|---|---|---|---|
| 1e-4 | 0.4115 | 0.1911 | 0.2906 | 3 (0.2914) |
| 3e-4 | 0.4082 | 0.1875 | 0.2885 | 4 (0.2891) |
| 5e-4 | 0.4076 | 0.1862 | 0.2868 | 2 (0.2882) |
 
The three learning rates ended within about 0.004 ROUGE-1 of each other, which is within the noise of a 500-article validation set, so the learning rate had little effect. We used 3e-4 for the final run on 50,000 articles. Its best checkpoint (step 3500) reached 0.4135 / 0.1906 / 0.2922 on validation.
 
<details>
<summary><b>Example summaries from the test set</b></summary>
 
**Reference:** Experts question if packed out planes are putting passengers at risk. U.S consumer advisory group says minimum space must be stipulated. Safety tests conducted on planes with more leg room than airlines offer.
 
**Pretrained T5-small:** some experts are questioning if shrinking space on planes is putting our health and safety in danger. some experts say that shrinking space on planes is not only uncomfortable - it's putting our health and safety in danger. the government is happy to set standards for animals flying on planes, but it doesn't stipulate a minimum amount of space for humans.
 
**Fine-tuned T5-small:** A U.S consumer advisory group set up by the Department of Transportation said that while the government is happy to set standards for animals flying on planes, it doesn't stipulate a minimum amount of space for humans. Tests are conducted using planes with a 31 inch pitch, a standard which on some airlines has decreased.
 
</details>
 
## Team contributions
 
<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/MhmdHossam4"><img src="https://github.com/MhmdHossam4.png?size=100" width="80" alt="Mohamed Hossam"></a><br>
      <b>Mohamed Hossam</b><br>
      <a href="https://github.com/MhmdHossam4">@MhmdHossam4</a><br>
      <sub>Data, baselines and app</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/MarwannTamer"><img src="https://github.com/MarwannTamer.png?size=100" width="80" alt="Marwan"></a><br>
      <b>Marwan</b><br>
      <a href="https://github.com/MarwannTamer">@MarwannTamer</a><br>
      <sub>Fine-tuning, evaluation and deployment</sub>
    </td>
  </tr>
</table>
 
**Mohamed Hossam**
- Loaded the CNN/DailyMail dataset and did the exploratory analysis
- Wrote the text cleaning and preprocessing
- Built the Lead-3 and TextRank baselines
- Wrote the ROUGE evaluation function
- Built the Streamlit app (method choice and sentence slider)
 
**Marwan**
- Fine-tuned T5-small on Kaggle (GPU T4 x2): three 5,000-article experimental runs (5 epochs each) comparing learning rates 1e-4, 3e-4 and 5e-4, then a 50,000-article run (3 epochs, learning rate 3e-4, batch size 16 per GPU, 1,000 input tokens, 128 summary tokens)
- Evaluated with ROUGE every 500 steps and kept the best checkpoint (step 3500) by ROUGE-L
- Exported the model and published it on the Hugging Face Hub: [MarwannTamer/t5-small-article-summarizer](https://huggingface.co/MarwannTamer/t5-small-article-summarizer)
- Wrote `model/predict.py` (loads the model and generates summaries) and added the T5-small option to the Streamlit app
 
## Repository structure
 
```
├── app.py                # Streamlit app (Lead-3, TextRank, T5-small)
├── model/
│   ├── __init__.py
│   ├── predict.py        # loads the fine-tuned model from the Hub and summarizes
│   └── preprocess.py     # text cleaning and tokenization helpers
├── Screenshots/          # screenshots of the app
├── notebook.ipynb        # experiments, training and evaluation (see below)
├── requirements.txt
└── README.md
 ```
 
**`notebook.ipynb`** covers the whole pipeline in order: imports, loading the data, exploratory analysis, preprocessing, baselines (Lead-3 and TextRank), T5-small fine-tuning (experimental and final run), evaluation (pretrained vs. fine-tuned on 500 test articles), and exporting the model.
 
## Getting started
 
### Run the app locally
 
1. Clone the repository into a folder with a simple name:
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
 
The first T5-small run downloads the model (about 240 MB) from the Hugging Face Hub and caches it, so later runs start faster. On a CPU, one summary takes roughly 10 to 30 seconds.
 
### Use the model in your own code
 
```python
from model import summarize_article
 
print(summarize_article("Paste a news article here..."))
```
 
### How to retrain the model
 
1. Open `notebook.ipynb` on Kaggle and add the dataset **CNN-DailyMail News Text Summarization** as input.
2. In the session settings, choose the **GPU T4 x2** accelerator and turn **Internet** on.
3. Run the cells in order. The 50,000-article run takes about 2.5 hours, so lower `N_TRAIN` for a quick test.
4. The notebook ends by saving the model and tokenizer. Upload that folder to your own Hugging Face repo, then change the model name in `model/predict.py`.
 
## Limitations
 
- The model was trained on news, so it tends to summarize the opening of an article and can miss topics that appear later, for example in multi-topic roundups or blog posts.
- It reads only the first 1,000 tokens (roughly 700 words) of an article.
- During training, the labels were padded with the pad token instead of -100, so the loss values include padding positions. We therefore rely on ROUGE, which is computed on the generated text, rather than on the loss.
 
## Credits
 
- Dataset: [CNN/DailyMail](https://www.kaggle.com/datasets/gowrishankarp/newspaper-text-summarization-cnn-dailymail) on Kaggle
- Base model: T5, [Raffel et al., 2020](https://arxiv.org/abs/1910.10683), through Hugging Face Transformers
- TextRank baseline: [`sumy`](https://github.com/miso-belica/sumy)
