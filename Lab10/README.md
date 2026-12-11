# Lab 10 — Agentic AI with CrewAI & Multi-Provider Research App

This laboratory explores **Agentic AI** using a sequential **CrewAI** multi-agent pipeline (`Lab10.ipynb`) and a lightweight **Node.js / Express** topic research web application (`filess/`).

---

## 1. Project Files

- [`Lab10.ipynb`](./Lab10.ipynb): Executed Google Colab notebook implementing a 2-agent (`Senior Researcher` $\rightarrow$ `Senior Writer`) and 3-agent (`+ Fact-Check Editor`) CrewAI pipeline using `gemini/gemini-3.1-flash-lite-preview` and `SerperDevTool`.
- [`output/`](./output/): Generated markdown articles from the CrewAI runs:
  - `machine_learning_vs_deep_learning.md`: Main 2-agent Crew run.
  - `manus_ai_vs_v0_app_temp0.md`: Temperature `0.0` run.
  - `manus_ai_vs_v0_app_temp1.md`: Temperature `1.0` run.
  - `manus_ai_vs_v0_app_edited.md`: 3-agent run with `Fact-Check Editor` audit and corrected article.
- [`report.md`](./report.md): Complete answers and analysis for Assignments 1–5 and Exercises 1–4.
- [`filess/`](./filess/): Express.js web app comparing **Groq** and **Google Gemini** responses grounded in **Serper** Google Search results (`server.js`, `public/index.html`, `.env.example`, `package.json`).

---

## 2. Running the Companion Web App (`filess/`)

```bash
cd Lab10/filess
npm install
cp .env.example .env   # Add your SERPER_API_KEY, GROQ_API_KEY, GEMINI_API_KEY
npm start
```

Open [http://localhost:3000](http://localhost:3000) in your browser, enter a research topic, and compare parallel Groq and Gemini summaries alongside live Serper web sources.

---

## 3. Running `Lab10.ipynb` (Colab)

1. Open `Lab10.ipynb` in Google Colab.
2. Add `Google_API`, `Serper_API`, and (optionally) `GROQ_API_KEY` under **Colab Secrets**.
3. Run cells top-to-bottom to probe available Flash models and execute the sequential CrewAI workflows.
