# Laboratory 10 Report — Agentic AI: Multi-Agent System with CrewAI

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Instructor:** Dr. Muhammad Awais  
**Student Name:** Muhammad Zaryab Attiq  

---

## 1. Executive Summary

This laboratory implements a sequential multi-agent AI pipeline using **CrewAI** (`Lab10.ipynb`) alongside a companion Node.js/Express web comparison app (`filess/`). Using `gemini/gemini-3.1-flash-lite-preview` as the reasoning LLM, specialized agents collaborate in sequence—passing structured outputs from research to drafting to fact-checking—to produce verified markdown articles saved in `output/`.

---

## 2. Assignment 1 — CrewAI Agent vs. a Single LLM Call

A single LLM call generates text in one isolated pass from a single prompt, relying solely on static training weights and offering no built-in role separation or verification loop. In contrast, a **CrewAI agent** is an autonomous entity configured with a dedicated `role`, `goal`, `backstory`, external `tools` (such as web search), and execution limits (`max_iter`, `max_execution_time`). Instead of forcing one prompt to research, outline, draft, and proofread simultaneously, CrewAI splits responsibilities across multiple specialized agents in a `Process.sequential` pipeline. Each task's output automatically becomes structured `context` for the next agent, improving factual grounding, modularity, and auditability.

---

## 3. Assignment 2 — Crew Architecture Diagram

```
  User Topic ("Machine learning vs Deep learning" / "manus ai vs v0.app")
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  Agent 1: Senior Researcher                               │
│  Role: Trend discovery, audience analysis, SEO & outline  │
│  Tool: SerperDevTool (when SERPER_OK=True)                │
└───────────────────────────┬───────────────────────────────┘
                            │  Task 1 Output (3-paragraph research report)
                            ▼
┌───────────────────────────────────────────────────────────┐
│  Agent 2: Senior Writer                                   │
│  Role: Markdown article drafting from research outline    │
│  Tools: None (grounded strictly in Task 1 output)         │
└───────────────────────────┬───────────────────────────────┘
                            │  Task 2 Output (4-paragraph markdown draft)
                            ▼
┌───────────────────────────────────────────────────────────┐
│  Agent 3 (Extra): Fact-Check Editor                       │
│  Role: Audit Task 2 claims against Task 1 report          │
│  Context: [Task 1, Task 2] -> Corrected markdown article  │
└───────────────────────────────────────────────────────────┘
```

---

## 4. Assignment 3 — API Key Security

- **Colab Environment (`Lab10.ipynb`):** Keys (`Google_API`, `Serper_API`, `GROQ_API_KEY`) are retrieved at runtime via `google.colab.userdata.get()` (Colab Secrets) with an `os.environ` fallback—never hardcoded in notebook cells.
- **Local Node App (`filess/`):** Secrets (`SERPER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`) are stored in a local `.env` file loaded via `dotenv`. Both `.env` and `node_modules/` are excluded in the repository `.gitignore`, while `.env.example` documents required variable names safely without exposing credentials.

---

## 5. Exercise 1 — Verbose Trace & Web Search Count

- **Observed Trace Behavior:** In Step 3, `SERPER_API_KEY` validated with HTTP `200` (`✅ Serper key is valid`). However, in Step 6 of the recorded Colab run, `TOOLS` evaluated to empty (`Researcher's tools: none (risk of hallucination)`).
- **Search Count & Redundancy:** During Step 8 (`TOPIC = "Machine learning vs Deep learning"`), the `verbose=True` trace logged **0 `Using Tool` web search calls** (0 redundant searches, 0 external queries), because `TOOLS` was empty when `build_agents` was defined.
- **Key Lesson:** Even though the Senior Researcher still produced a well-formatted report and the Senior Writer generated `output/machine_learning_vs_deep_learning.md`, stats such as *"20-30% increase in operational efficiency"* attributed to Gartner/McKinsey were drawn purely from LLM parametric memory rather than live Serper search results. Enabling `SerperDevTool` in `TOOLS` is critical whenever factual recency and verifiable URLs are required.

---

## 6. Exercise 2 — Temperature `0.0` vs. `1.0` Comparison

Both settings were executed sequentially on `EX_TOPIC = "manus ai vs v0.app"` (`output/manus_ai_vs_v0_app_temp0.md` and `output/manus_ai_vs_v0_app_temp1.md`):

| Dimension | `temperature = 0.0` (Deterministic) | `temperature = 1.0` (Creative) |
|---|---|---|
| **Title Style** | Direct, structured (`The Dawn of Generative Frontend Engineering: Beyond the Blank Canvas`) | Dramatic, metaphorical (`From UI Mockups to Autonomous Architects`) |
| **Tone & Vocabulary** | Conservative, consistent phrasing; measured claims (*"bridges the gap"*, *"indispensable tool"*) | Expressive metaphors (*"tectonic shift"*, *"intent-to-deployment"*); slightly bolder phrasing |
| **Structure & Focus** | Uniform 4-section progression with crisp subheadings | Broader framing covering hallucination handling and codebase context-awareness |
| **Best Use Case** | Technical documentation, factual reporting, reproducible evaluations | Brainstorming, creative marketing copy, varied editorial angles |

---

## 7. Exercise 3 — No-Tool Hallucination Test

Running the Researcher alone with `with_tools=False` on `"manus ai vs v0.app"` (Cell 24) produced fluent prose containing **three clearly unverified/fabricated claims** that the model could not know without live web search:

1. **False Product Category Equivalence:** Framed **Manus AI** as a direct *Generative UI / frontend React & Shadcn/UI* competitor to Vercel's `v0.app`, whereas Manus AI is a general-purpose autonomous cloud AI agent rather than a specialized UI component generator.
2. **Invented Technical Capabilities:** Claimed Manus AI focuses on *"full-stack orchestration, managing state, API integrations, and deployment pipelines"* as an alternative to Tailwind CSS/Shadcn configuration—synthesized by mirroring `v0.app`'s domain onto Manus AI.
3. **Fabricated Market Trend & Metric Claims:** Asserted without any retrieved source that *"as we look toward the next quarter, the key metric for success will be 'Time-to-Production,' rather than just 'Time-to-Prototype'"* and that *"the winner of this race will likely be the tool that offers the most robust integration with existing enterprise-grade CI/CD pipelines."*

---

## 8. Exercise 4 — Third Agent: Fact-Check Editor

Adding a third `Fact-Check Editor` agent (`context=[t1, t2]`) to audit the Writer's draft against the Researcher's report (`output/manus_ai_vs_v0_app_edited.md`) demonstrated automated self-critique:

- **Flagged Unsupported Claims (4 items caught by the Editor):**
  1. *"In my opinion, v0.app remains the superior choice for teams prioritizing stability and architectural consistency."* (Subjective superiority judgment absent from the report.)
  2. *"My view is that the current market is bifurcating... effectively lowering the barrier to entry for non-technical founders."* (Specific inference beyond the report's scope.)
  3. *"The impact of these rapid prototyping tools on the future of software engineering roles cannot be overstated."* (Unsupported hyperbolic assessment.)
  4. *"The value of a developer will shift from writing boilerplate to orchestrating AI-driven systems."* (Speculative prediction absent from the research context.)
- **Corrected Output:** The Editor rewrote the final 4-section markdown article stripping first-person opinion markers (*"In my opinion"*, *"My view"*) and unverified extrapolations while preserving the verified architectural comparison.

---

## 9. Deliverables Checklist

| Deliverable | Location | Status |
|---|---|---|
| **Multi-Agent Notebook** | `Lab10/Lab10.ipynb` | Complete (Colab execution outputs preserved; Cell 17 topic synced) |
| **Generated Articles** | `Lab10/output/*.md` | Complete (4 markdown artifacts exported) |
| **Companion Web App** | `Lab10/filess/` | Complete (`server.js`, `public/index.html`, `.env.example`, `README.md`) |
| **Analytical Report** | `Lab10/report.md` | Complete |
