# Lab 09 — Abstractive Text Summarisation (Seq2Seq LSTM & Attention)

This laboratory implements abstractive headline generation on the **Amazon Fine Food Reviews** dataset (`Reviews.csv`), comparing encoder–decoder RNN architectures with and without Bahdanau attention, plus greedy vs. beam-search decoding.

---

## 1. Project Files

- [`summarization.ipynb`](./summarization.ipynb): Complete, executed PyTorch notebook covering preprocessing, length analysis (Ex. 1), 3-layer LSTM + Bahdanau Attention, ablation models (Ex. 2 & 3), greedy vs. beam search width 3 & 5 (Home Assignment), and BLEU failure inspection (Ex. 4).
- [`report.md`](./report.md): Detailed experimental report with metrics tables, ablation analysis, and qualitative evaluation.
- [`model_weights.pt`](./model_weights.pt): Best checkpoint weights of the 3-layer LSTM + Bahdanau Attention model (`1,390,742` parameters).
- [`x_tokenizer.pkl`](./x_tokenizer.pkl) & [`y_tokenizer.pkl`](./y_tokenizer.pkl): Vocabulary mappings fitted strictly on the training split.
- [`generated_summaries.csv`](./generated_summaries.csv): 200 validation reviews with reference summaries and predictions from Greedy, Beam-3, and Beam-5 decoding.
- [`figures/`](./figures/): Exported `length_distributions.png`, `loss_curve.png`, and `ablation_comparison.png`.
- Exploratory Colab notebooks: [`Reviews_Try_one.ipynb`](./Reviews_Try_one.ipynb) (2-epoch Keras prototype) and [`Reviews_Try_two.ipynb`](./Reviews_Try_two.ipynb) (`t5-small` Transformer fine-tuning).
- Instructor reference manual: [`Home_Assignment_Abstractive_Text_Summarization_using_seq_2_seq_RNNs.ipynb`](./Home_Assignment_Abstractive_Text_Summarization_using_seq_2_seq_RNNs.ipynb).

> **Note:** `Reviews.csv` (~300 MB) is excluded via `.gitignore` due to GitHub file-size limits. Download the Amazon Fine Food Reviews dataset into `Lab09/Reviews.csv` before re-running `summarization.ipynb`.

---

## 2. Key Results Summary

- **Empirical Cutoffs:** `max_text_len = 35` (covers `63.07%` of reviews) and `max_summary_len = 8` (covers `94.37%` of summaries).
- **Ablations (8 epochs):** 1-layer LSTM + Attention converged fastest (`39.50 s/epoch`, Val Loss `3.4192`, BLEU-4 `0.0408`) compared to 3-layer + Attention (`79.76 s/epoch`, Val Loss `3.6918`) and 3-layer No-Attention (`77.85 s/epoch`, Val Loss `3.7545`).
- **Decoding (200 val reviews):** Beam Search (`k=3` / `k=5`) improved Corpus BLEU-4 over Greedy from `0.0031` to `0.0168` (`k=3`, `4.27s`) and `0.0171` (`k=5`, `8.05s`).
