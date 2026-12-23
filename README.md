# Payment Policy RAG Assistant

I built this project to answer questions about payment refunds, disputes, and buyer protection using only real, public policy pages — without making things up.

Instead of letting an LLM guess from memory, the app searches a small local collection of saved policy documents in `docs/`, grabs the top matching passages, and asks the LLM to answer **only** from those passages. Every answer cites the passage number it used along with a short quote and the original source link. If the documents don't cover what you're asking, it replies `not found`.

---

## How it works

```mermaid
flowchart TD
    subgraph Ingestion["1. Indexing (runs once per chunk setting)"]
        A["Saved policy text files (docs/)"] --> B["Split into overlapping chunks\n(default: 600 chars, 120 overlap)"]
        B --> C["Create embeddings\n(all-MiniLM-L6-v2)"]
        C --> D["Store in FAISS index\n(cosine similarity)"]
    end

    subgraph Query["2. Answering a question (app.py)"]
        E["Your question"] --> F["Embed the question"]
        F --> G["FAISS returns top-3 passages"]
        G --> H{"Best score >= min_score?"}
        H -- "No" --> I["Reply: not found"]
        H -- "Yes" --> J["Send passages + question to Groq LLM"]
        J --> K{"Covered by passages?"}
        K -- "No" --> I
        K -- "Yes" --> L["Answer with [Passage N] citations\n+ quote + source URL"]
    end

    subgraph Eval["3. Evaluation (evaluate.py)"]
        M["questions.csv"] --> N["Compare 2 chunk sizes\n(400 vs 1000 chars)"]
        N --> O["Measure hit@3, not-found rate,\nlatency, and token usage"]
        O --> P["Save summary & answers\nin results/ for grading"]
    end

    D --> G
```

---

## Tech stack

- **Python** (`venv` + standard library)
- **Embeddings:** Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally)
- **Vector search:** `faiss-cpu` (`IndexFlatIP` on normalized vectors = cosine similarity)
- **LLM API:** Groq free tier (`openai/gpt-oss-120b` by default, configurable in `.env`)
- **UI:** Streamlit
- **Evaluation:** `pandas` + `evaluate.py`

---

## Policy documents in `docs/`

These are public refund, dispute, and buyer protection pages fetched on **2026-12-23** and cleaned into plain text. Each file starts with its title, `Source URL`, and fetched date.

| File | What it covers | Source |
|---|---|---|
| `stripe_refunds.txt` | Issuing refunds, timelines, cancellations, fees | https://docs.stripe.com/refunds |
| `stripe_disputes_responding.txt` | Reviewing disputes and submitting evidence | https://docs.stripe.com/disputes/responding |
| `stripe_disputes_categories.txt` | Card network dispute reason code categories | https://docs.stripe.com/disputes/categories |
| `ebay_buyer_protection.txt` | eBay Money Back Guarantee (item not received, returns, eligibility) | https://www.ebay.com/help/policies/ebay-money-back-guarantee-policy/ebay-money-back-guarantee-policy?id=4210 |
| `paddle_buyer_terms.txt` | Buyer terms for digital purchases, subscriptions, taxes | https://www.paddle.com/legal/buyer-terms |

*(I tried fetching PayPal Buyer Protection and Shopify Chargebacks first, but both returned HTTP 403 to automated requests, so I stuck with the publicly readable pages above.)*

---

## Setup (Windows PowerShell)

1. **Clone the repo and enter the folder:**
   ```powershell
   git clone https://github.com/Mohith-Bitra09/Payment-Policy-RAG-Assistant.git
   cd Payment-Policy-RAG-Assistant
   ```

2. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Add your free Groq API key:**
   - Sign in at <https://console.groq.com/keys> and click **Create API Key**.
   - Copy `.env.example` to `.env`:
     ```powershell
     Copy-Item .env.example .env
     ```
   - Open `.env` and replace `paste_your_groq_api_key_here` with your key (no quotes or extra spaces):
     ```env
     GROQ_API_KEY=gsk_your_real_key_here
     GROQ_MODEL=openai/gpt-oss-120b
     EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
     ```
   - `.env` is in `.gitignore`, so it won't be committed to Git.

4. **Run the app:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   The first run downloads `all-MiniLM-L6-v2` (~90 MB) once and caches it locally. Even before adding an API key, you can click **Retrieve passages only** in the UI to test document search.

---

## Running the evaluation

`questions.csv` comes pre-filled with **20 test questions** (16 answerable across all 5 policy files + 4 unanswerable questions to test `"not found"` behavior). You can edit it or add your own rows using these columns:

```csv
question,expected_source_file,expected_phrase,answerable
```

Example rows:

```csv
question,expected_source_file,expected_phrase,answerable
How long do Stripe refunds take to show on a statement?,stripe_refunds.txt,5-10 business days,yes
What is the refund policy for payments made on Mars?,,,no
```

Run the full comparison (400 vs 1000 character chunks):

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

By default, the script waits `6.5` seconds between LLM calls (`--delay 6.5`) and retries on HTTP 429 so it plays nicely with Groq's free-tier rate limits. If you just want to test retrieval speed and `hit@3` without calling the API:

```powershell
.\.venv\Scripts\python.exe evaluate.py --retrieval-only
```

Outputs are saved in `results/`:
- `eval_summary.csv` — side-by-side comparison of both chunk sizes
- `eval_summary.json` — run details and metrics
- `eval_answers_for_grading.csv` — every question, retrieved chunks, model answer, latency, token counts, and blank `human_grade` / `notes` columns for manual review

---

## Evaluation results

> **Pending real run.** Run `evaluate.py` with your Groq API key and copy the real numbers from `results/eval_summary.csv` into this table.

| Chunk setup | Hit@3 | Source Hit@3 | Correct "not found" rate | Avg latency (s) | Total tokens |
|---|---:|---:|---:|---:|---:|
| Small (400 chars / 80 overlap) | Pending | Pending | Pending | Pending | Pending |
| Large (1000 chars / 200 overlap) | Pending | Pending | Pending | Pending | Pending |

---

## Project structure

- `app.py` — Streamlit web interface (ask questions, inspect passages, tweak chunk size/overlap/top-k/score cutoff)
- `rag_pipeline.py` — Loads docs, chunks text, creates embeddings, searches FAISS, and calls Groq with strict citation rules
- `evaluate.py` — Compares two chunk sizes on `questions.csv` and saves outputs for grading
- `questions.csv` — 20 evaluation questions (16 answerable, 4 unanswerable)
- `docs/` — Saved public payment policy text files with source URLs
- `.env.example` — Safe template showing required environment variables
- `.gitignore` — Excludes `.env`, `.venv/`, caches, and `results/`
- `requirements.txt` — Python dependencies

---

## Known limitations

- **Static policy snapshots:** Files in `docs/` were saved on 2026-12-23 and don't auto-update if a provider changes its rules.
- **Character-based chunking:** Even with paragraph/word boundary snapping, splitting by character count can cut across tables or long multi-step policy clauses.
- **Dense search only (no BM25 / reranker):** Exact terms like dispute reason codes (e.g., `fraudulent`, `product_not_received`) can miss out compared to hybrid dense + keyword search with a reranker.
- **Prompt-based citations only:** The model is instructed to cite `[Passage N]` and quote exact text, but there is no automatic verifier checking that every quote actually matches verbatim.
- **No default similarity cutoff (`min_score=0.0`):** Unless you raise `min_score` in the sidebar, refusing off-topic questions depends on the LLM obeying the system prompt.
- **Fixed `top_k=3` and single-turn Q&A:** Multi-part questions comparing policies across providers may need more passages, and there's no conversation memory yet.
- **Free-tier limits & privacy:** Groq's free tier has strict RPM/RPD/TPM limits and shouldn't be used with sensitive customer or payment data.
