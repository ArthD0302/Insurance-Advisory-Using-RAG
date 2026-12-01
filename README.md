# 🛡️ Agentic InsurTech Advisory System

A modular, production-ready **Health Insurance Advisory** application combining **deterministic underwriting rules**, **grounded Retrieval-Augmented Generation (RAG)** with **ChromaDB & Google Gemini**, and an automated **CRM quotation & lead booking workflow** in **Streamlit**.

---

## ✨ Key Features

- **1. Deterministic Plan Underwriting (`src/core/rules_engine.py`)**
  - Evaluates applicant profiles against structured insurer catalogs (`data/plans_master.json`) with zero LLM hallucination.
  - Enforces hard eligibility checks: entry age band, maximum Sum Insured capacity, Pre-Existing Disease (PED) waiting period threshold, mandatory 0% co-payment, room rent sub-limits, and annual budget caps.
  - Computes age-, Sum-Insured-, and PED-adjusted annual premiums, ranks qualified plans by suitability match score, generates a side-by-side comparison matrix, and transparently explains why disqualified plans were filtered out.

- **2. Policy Jargon & Clause Q&A (`src/core/rag_engine.py`)**
  - Parses policy wordings (`data/raw_policies/policy_clauses.txt` and optional `.pdf` files) into section-aware chunks preserving insurer, policy name, and clause section metadata.
  - Indexes embeddings into a persistent local **ChromaDB** vector store using `GoogleGenerativeAIEmbeddings` (`gemini-embedding-2-preview` with automatic fallback to `text-embedding-004`).
  - Synthesizes plain-English explanations of insurance jargon (e.g., *proportionate deductions*, *PED waiting periods*, *2X Secure Benefit*) using `ChatGoogleGenerativeAI` (`gemini-2.5-flash` with resilient model fallback) grounded strictly in retrieved source citations `[1]`, `[2]`.

- **3. Automated Quotation & CRM Lead Dispatch (`src/tools/crm_tool.py`)**
  - Validates callback booking submissions with **Pydantic v2** (`LeadContact`), including email and 10–15 digit phone format validation.
  - Generates itemized provisional quotations (Net Annual Premium + 18% GST) with unique Lead (`LD-XXXXXX`) and Quote (`QT-YYYYMM-XXXXXX`) tracking IDs.

- **4. Strictly Decoupled Frontend (`app.py`)**
  - Clean 3-tab Streamlit interface (*Intake & Recommendations*, *Policy Jargon & Clause Q&A*, *Schedule Call*) where all business logic, validation, and RAG retrieval live cleanly inside `src/`.

---

## 🏗️ System Architecture

```text
User (Streamlit Frontend: app.py)
 ├── Tab 1: Intake & Recommendations ──► src/core/rules_engine.py ──► data/plans_master.json
 ├── Tab 2: Policy Clause Q&A (RAG)  ──► src/core/rag_engine.py   ──► ChromaDB + Google Gemini
 └── Tab 3: Schedule Call & Quotes   ──► src/tools/crm_tool.py    ──► Provisional Quote + CRM Lead Log
                     ▲
                     └── Data Contracts & Validation via Pydantic v2 (src/schemas.py)
```

---

## 📂 Project Structure

```text
Insurance-Advisory-Using-RAG/
├── app.py                              # Decoupled 3-tab Streamlit UI
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes .env, venv/, chroma_db/, caches
├── GEMINI.md                           # Architecture blueprint & engineering rules
├── data/
│   ├── plans_master.json               # Master health insurance plan catalog
│   └── raw_policies/
│       └── policy_clauses.txt          # Policy clauses & sections for RAG indexing
└── src/
    ├── schemas.py                      # Pydantic models: UserProfile, PlanRecommendation, LeadContact
    ├── core/
    │   ├── rules_engine.py             # Deterministic filtering, scoring & comparison matrix
    │   └── rag_engine.py               # ChromaDB vector store & Gemini grounded Q&A pipeline
    └── tools/
        └── crm_tool.py                 # Quotation calculator & CRM lead booking dispatcher
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone the Repository
```bash
git clone https://github.com/ArthD0302/Insurance-Advisory-Using-RAG.git
cd Insurance-Advisory-Using-RAG
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root directory and add your Gemini API key:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 4. Launch the Application
```bash
streamlit run app.py
```
Open the local URL displayed in your terminal (default: `http://localhost:8501`).

---

## 🛡️ Defensive Engineering & Edge-Case Handling

- **Input Validation**: Strict Pydantic v2 field bounds on user demographics and custom validators for email and phone numbers.
- **Empty & Missing File Safety**: Gracefully handles empty RAG queries, missing `plans_master.json`, or missing `data/raw_policies/` directories with clear UI alerts rather than tracebacks.
- **Zero-Match Transparency**: When strict filters exclude all plans, displays an actionable warning and expands the exact disqualification reasons per plan.
- **API Resilience**: Automatic failover across Gemini embedding and chat model variants with in-memory client caching.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Streamlit |
| **LLM & Embeddings** | Google Gemini (`langchain-google-genai`) |
| **Vector Database** | ChromaDB |
| **Orchestration** | LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`) |
| **Data Validation** | Pydantic v2 |
| **Configuration** | `python-dotenv` |

---

## 📄 License

This project is open-source and available under the [MIT License](https://opensource.org/licenses/MIT).
