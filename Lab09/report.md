# Laboratory 09 Report — Abstractive Text Summarisation with Seq2Seq LSTMs & Attention

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Instructor:** Dr. Muhammad Awais  
**Student Name:** Muhammad Zaryab Attiq  

---

## 1. Executive Summary

This laboratory implements an end-to-end abstractive text summarisation pipeline on the **Amazon Fine Food Reviews** dataset (`Reviews.csv`, first `30,000` rows; `28,652` unique cleaned records) in PyTorch (`summarization.ipynb`). The primary architecture pairs a **3-layer stacked LSTM encoder** with a **1-layer LSTM decoder** and **Bahdanau global attention**, trained with teacher forcing over `sostok` / `eostok`-wrapped target summaries.

All in-lab exercises and the home assignment were executed and verified:
- **Exercise 1:** Empirical length analysis justifying `max_text_len = 35` and `max_summary_len = 8`.
- **Exercise 2:** Ablation removing global attention (`3-Layer, No Attention`).
- **Exercise 3:** Ablation reducing the encoder from 3 stacked LSTM layers to 1 (`1-Layer + Attention`).
- **Exercise 4:** Qualitative audit surfacing high-BLEU but factually mismatched predictions.
- **Home Assignment:** Quantitative comparison of **Greedy (`k=1`)**, **Beam Search (`k=3`)**, and **Beam Search (`k=5`)** on 200 validation reviews (`generated_summaries.csv`).

Earlier Colab baseline experiments are also preserved for reference: [`Reviews_Try_one.ipynb`](./Reviews_Try_one.ipynb) (2-epoch Keras LSTM prototype showing early mode collapse) and [`Reviews_Try_two.ipynb`](./Reviews_Try_two.ipynb) (fine-tuned `t5-small` Transformer baseline on 30,000 filtered reviews).

---

## 2. Exercise 1 — Length Analysis & Sequence Cutoffs

Word-length distributions were plotted across the `28,652` cleaned review–summary pairs (`figures/length_distributions.png`):

| Metric | Review (`Cleaned_Text`) | Summary (`Cleaned_Summary`) |
|---|---|---|
| **Median Length** | `27` words | `3` words |
| **Chosen Cutoff** | `max_text_len = 35` | `max_summary_len = 8` |
| **Coverage (`<= cutoff`)** | **63.07%** | **94.37%** |
| **Excluded / Truncated Fraction** | **36.93%** | **5.63%** |

- **Justification:** Reviews have a long right tail (extending past 150+ words), whereas summaries are sharply concentrated between 1 and 8 words. Setting `max_text_len = 35` and `max_summary_len = 8` captures the core distribution (`17,537` pairs) while bounding LSTM sequence unrolling memory and CPU runtime.
- **Train-Only Tokenization & Degenerate Filtering:** After an 80/20 split and removal of rare words (`count < 4` for reviews: `64.67%` of vocabulary covering only `4.82%` of tokens; `count < 6` for summaries: `80.55%` of vocabulary covering `9.05%` of tokens) and degenerate `sostok eostok`-only rows, the final partition contained **`13,422` training** and **`3,355` validation** pairs (`X_voc = 5,147`, `y_voc = 962`).

---

## 3. Main Model & Exercises 2–3 — Architectural Ablations

All three architectures were trained for `8` epochs (`batch_size = 256`, `Adam lr = 0.004`, `embed_dim = 100`, `latent_dim = 128`, `dropout = 0.3`) and evaluated on the same `200` validation reviews (`figures/loss_curve.png`, `figures/ablation_comparison.png`):

| Variant | Trainable Params | Avg Epoch Time | Best Val Loss | Best Val Token Acc | Greedy BLEU-1 | Greedy BLEU-4 | Corpus BLEU-4 |
|---|---|---|---|---|---|---|---|
| **Main: 3-Layer + Attention** | `1,390,742` | `79.76 s` | `3.6918` | `0.3524` | `0.0788` | `0.0238` | `0.0031` |
| **Ex 2: 3-Layer (No Attention)** | `1,234,710` | `77.85 s` | `3.7545` | `0.3395` | `0.0788` | `0.0238` | `0.0031` |
| **Ex 3: 1-Layer + Attention** | `1,126,550` | `39.50 s` | **`3.4192`** | **`0.3756`** | **`0.1382`** | **`0.0408`** | **`0.0106`** |

### Key Analytical Observations
1. **Effect of Removing Attention (Exercise 2):** Removing Bahdanau attention drops `156,032` parameters and degrades validation cross-entropy (`3.7545` vs. `3.6918`) and token accuracy (`33.95%` vs. `35.24%`). Without attention, the decoder must reconstruct every headline solely from the fixed-size final `(h, c)` state; on sample `[4]` (a dog-allergy treat review), the attention model shifted away from `"great product"` toward `"great coffee"`, whereas the no-attention model collapsed uniformly to `"great product"` on all 5 inspected examples.
2. **Effect of 1-Layer vs. 3-Layer Encoder (Exercise 3):** Reducing the encoder from 3 stacked LSTM layers to 1 layer removes `264,192` parameters (~19.0% smaller) and cuts training time in half (`39.50 s/epoch` vs. `79.76 s/epoch`, **2.02× faster**). Crucially, within an 8-epoch budget on `13,422` short reviews, the 1-layer encoder converges substantially faster and achieves better validation loss (`3.4192`), higher token accuracy (`37.56%`), and higher BLEU-4 (`0.0408`) than the deeper 3-layer stack, which faces greater optimization inertia and inter-layer dropout overhead (`dropout = 0.3`).

---

## 4. Home Assignment — Greedy vs. Beam Search Decoding

Evaluated on the exact same `200` validation reviews using the trained 3-layer LSTM + Attention model (`generated_summaries.csv`):

| Decoding Strategy | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | Corpus BLEU-4 | Runtime (200 reviews) |
|---|---|---|---|---|---|---|
| **Greedy (`k = 1`)** | **`0.0788`** | `0.0428` | `0.0286` | `0.0238` | `0.0031` | **`2.8849 s`** (1.00×) |
| **Beam Search (`k = 3`)** | `0.0735` | **`0.0428`** | **`0.0302`** | **`0.0253`** | `0.0168` | `4.2702 s` (1.48×) |
| **Beam Search (`k = 5`)** | `0.0701` | `0.0410` | `0.0290` | `0.0244` | **`0.0171`** | `8.0533 s` (2.79×) |

### Runtime & Qualitative Impact
- **Corpus BLEU-4 Gain:** Beam search increased multi-gram Corpus BLEU-4 more than **5.4×** (`0.0031` $\rightarrow$ `0.0168` at `k=3`, `0.0171` at `k=5`), at `1.48×` and `2.79×` the inference runtime of greedy decoding.
- **Why Greedy Decoding Can Be Locally Optimal Yet Globally Poor:** At each decoding step $t$, greedy search commits irreversibly to the single highest-probability next token $\arg\max_w P(w \mid y_{<t}, x)$. In an imbalanced review corpus where `"great"` frequently begins generic headlines, greedy decoding repeatedly locks into `"great"` at step 1 and then follows the locally probable continuation (`"great coffee"` on sample `[4]`, a review about dog treats, scoring `BLEU-4 = 0.0`), missing higher-probability multi-word phrases whose first token is slightly less common. By maintaining the top-$k$ length-normalized hypotheses across steps, beam search (`k=3` and `k=5`) recovered **`"my dog loves these"`** on sample `[4]` (reference: `"my dog loves these healthy treats"`, jumping to `BLEU-4 = 0.6065`).

---

## 5. Exercise 4 — Qualitative Inspection & BLEU Metric Failure Cases

Automated inspection of `generated_summaries.csv` confirms that surface n-gram overlap scores can reward factually contradictory outputs:
- **Row 164 (Sentiment Reversal):** Review complains about a product packaging change (*"reason talking rain got changed bottle short version tall version falls used buy would brought back old bottle"*; reference: `"great product terrible"`). The model emitted `"great product"` and received **BLEU-1 = `0.607`**, despite dropping the negative anchor `"terrible"` and inverting the review's verdict.
- **Row 84 (Entity Hallucination):** Review praises **dog treats** (*"dog loves treats actually less stiff hard day playing..."*; reference: `"works great"`). The model emitted `"great coffee"` and still earned **BLEU-1 = `0.500`** solely from sharing the single unigram `"great"`, demonstrating that BLEU measures lexical token overlap without semantic or factual verification.

---

## 6. Deliverables Checklist

| Deliverable | Location | Status |
|---|---|---|
| **Executed Notebook** | `Lab09/summarization.ipynb` | Complete (24 cells, all outputs & plots embedded) |
| **Model Weights** | `Lab09/model_weights.pt` | Complete (5.31 MB PyTorch state dict) |
| **Fitted Tokenizers** | `Lab09/x_tokenizer.pkl`, `Lab09/y_tokenizer.pkl` | Complete (fitted on training split only) |
| **Evaluation Predictions** | `Lab09/generated_summaries.csv` | Complete (200 validation triples across Greedy, Beam-3, Beam-5) |
| **Exported Figures** | `Lab09/figures/*.png` | Complete (3 figures at 200 DPI) |
| **Written Report** | `Lab09/report.md` | Complete |
