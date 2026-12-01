# Agentic InsurTech Advisory System

## Architecture Blueprint
Build a modular, production-ready Insurance Advisory application using LangChain, Google Gemini, ChromaDB, and Streamlit.

### Directory Structure to Create
- `src/schemas.py`: Pydantic models for `UserProfile`, `PlanRecommendation`, and `LeadContact`.
- `src/core/rag_engine.py`: ChromaDB indexing and retrieval using `GoogleGenerativeAIEmbeddings` (model: "gemini-embedding-2-preview" or "text-embedding-004") and `ChatGoogleGenerativeAI` (model: "gemini-2.5-flash").
- `src/core/rules_engine.py`: Deterministic filter comparing `UserProfile` against `data/plans_master.json`.
- `src/tools/crm_tool.py`: Lead booking dispatcher simulating quotation generation and lead capture.
- `app.py`: Clean Streamlit UI with tabs:
  1. **Intake & Recommendations**: Dynamic user input form, qualified plan cards, and side-by-side comparison matrix.
  2. **Policy Jargon & Clause Q&A**: RAG-powered clause lookup with grounded source citations.
  3. **Schedule Call**: Lead booking form triggering `crm_tool.py`.

### Engineering Rules
- Read `GEMINI_API_KEY` from `.env` using `python-dotenv`.
- Decouple all business logic and RAG calls into `src/`. `app.py` must only call functions from `src/`.
- Handle missing files or empty queries gracefully with proper error messages in the UI.