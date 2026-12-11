# Introduction to Artificial Intelligence — Weekly Lab Portfolio

**Instructor:** Dr. Muhammad Awais  
**Student:** Muhammad Zaryab Attiq  

---

## 📁 Repository Overview

This repository contains the weekly laboratory work and deliverables for Introduction to Artificial Intelligence, structured cleanly with verified, working code.

| Laboratory | Date | Topic | Key Deliverables / Files |
|---|---|---|---|
| **Lab 02** | Oct 2026 | Web Scraping, NLP Feature Engineering & EDA | [`Lab_02_Web_Scraping_and_EDA.ipynb`](./Lab%2002%20-%20Web%20Scraping%20and%20EDA/Lab_02_Web_Scraping_and_EDA.ipynb), [`report.md`](./Lab%2002%20-%20Web%20Scraping%20and%20EDA/report.md), [`articles.csv`](./Lab%2002%20-%20Web%20Scraping%20and%20EDA/articles.csv), [`figures/`](./Lab%2002%20-%20Web%20Scraping%20and%20EDA/figures/) |
| **Lab 04** | Oct 2026 | Supervised Learning: Linear & Logistic Regression | [`Simple Linear Regression.ipynb`](./Lab4/Simple%20Linear%20Regression.ipynb), [`Multi Linear Regression.ipynb`](./Lab4/Multi%20Linear%20Regression.ipynb), [`diabetes-data-exploration-and-logistic-regressi.ipynb`](./Lab4/diabetes-data-exploration-and-logistic-regressi.ipynb) |
| **Lab 06** | Oct 2026 | Model Deployment: FastAPI Web App & UI | [`main.py`](./LAB06/main.py), [`index.html`](./LAB06/index.html), [`My_Model.pkl`](./LAB06/My_Model.pkl) |
| **Lab 08** | Oct 2026 | Deep Learning: Handwritten Digit Recognition (CNN) | [`Digits Recognition.ipynb`](./Lab08/Digits%20Recognition.ipynb), [`images.png`](./Lab08/images.png) |
| **Lab 09** | Nov 2026 | Sequence Models: Abstractive Text Summarisation (Seq2Seq + Attention) | [`summarization.ipynb`](./Lab09/summarization.ipynb), [`report.md`](./Lab09/report.md), [`generated_summaries.csv`](./Lab09/generated_summaries.csv), [`figures/`](./Lab09/figures/) |
| **Lab 10** | Nov 2026 | Agentic AI: Multi-Agent System with CrewAI & Research Web App | [`Lab10.ipynb`](./Lab10/Lab10.ipynb), [`report.md`](./Lab10/report.md), [`output/`](./Lab10/output/), [`filess/`](./Lab10/filess/) |

---

## 🛠️ Laboratory Summaries

### Lab 02: Web Scraping, NLP Feature Engineering & EDA
- **Pipeline:** HTTP GET via `requests` + `BeautifulSoup` HTML parsing $\rightarrow$ tabular structuring $\rightarrow$ `spaCy` & `TextBlob` feature extraction $\rightarrow$ EDA, TF–IDF & dual-source comparative analysis.
- **Deliverables:**
  - `articles.csv`: Scraped corpus with engineered linguistic metrics.
  - `figures/*.png`: 5 exported statistical graphics (distributions, feature pairplot, top-20 TF–IDF, and dual-source grouped bar chart).
  - `report.md`: Complete analytical report evaluating vectorised speedup (328×), scraping failure handling, EDA findings, TF–IDF interpretation, and small-sample statistical power considerations.

### Lab 04: Supervised Machine Learning
- **Simple Linear Regression:** Experience-to-salary modeling ($y = \beta_0 + \beta_1 x$), train/test splitting, and evaluation.
- **Multiple Linear Regression:** Multi-variable house price prediction ($R^2$, MAE, MSE, RMSE).
- **Logistic Regression:** Binary diabetes classification on clinical metrics, confusion matrix visualization, and serialization to `My_Model.pkl`.

### Lab 06: Model Deployment with FastAPI
- Production REST API exposing `/predict` and `/health` endpoints.
- Real-time HTML/JS client interface for interactive patient diagnosis.

### Lab 08: Deep Learning with CNNs
- Sequential Convolutional Neural Network (Conv2D $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D $\rightarrow$ Dropout $\rightarrow$ Softmax) implemented in TensorFlow/Keras.
- Trained on MNIST digits achieving **~98.9% validation accuracy**.

### Lab 09: Abstractive Text Summarisation (Seq2Seq LSTMs & Attention)
- PyTorch 3-layer stacked LSTM encoder + 1-layer LSTM decoder with Bahdanau global attention trained on Amazon Fine Food Reviews.
- Includes empirical length cutoffs, ablation studies (no-attention & 1-layer encoder), greedy vs. beam search (`k=3`, `k=5`) evaluation on 200 validation reviews, and BLEU failure inspection (`report.md`, `generated_summaries.csv`).

### Lab 10: Agentic AI with CrewAI & Research Web App
- Sequential multi-agent pipeline (`Senior Researcher` $\rightarrow$ `Senior Writer` $\rightarrow$ `Fact-Check Editor`) built with CrewAI and Gemini, covering temperature (`0.0` vs. `1.0`), no-tool hallucination tests, and automated fact-checking (`output/`, `report.md`).
- Companion Express.js web app (`filess/`) comparing Groq and Gemini summaries over live Serper Google Search results.
