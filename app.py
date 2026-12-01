"""Streamlit frontend for the Agentic InsurTech Advisory System."""

from datetime import date, timedelta
from typing import Any, Dict, List

from pydantic import ValidationError
import streamlit as st

from src.core.rag_engine import (
    build_or_load_vectorstore,
    get_rag_status,
    query_policy_clauses,
)
from src.core.rules_engine import (
    build_comparison_matrix,
    evaluate_plans,
    load_plans_master,
)
from src.schemas import LeadContact, PlanRecommendation, UserProfile
from src.tools.crm_tool import dispatch_lead_and_generate_quote, get_captured_leads

st.set_page_config(
    page_title="Agentic InsurTech Advisory System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean cards and badges
st.markdown(
    """
    <style>
    .plan-card {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        background-color: rgba(248, 250, 252, 0.04);
    }
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .citation-box {
        border-left: 4px solid #3b82f6;
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
        background-color: rgba(59, 130, 246, 0.06);
        border-radius: 0 8px 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "user_profile" not in st.session_state:
        st.session_state.user_profile = UserProfile(
            age=32,
            desired_sum_insured_lakhs=10,
            has_ped=False,
            max_ped_waiting_years=3,
            zero_copay_required=False,
            no_room_rent_cap_required=False,
            max_annual_budget=None,
        )
    if "selected_plan_for_call" not in st.session_state:
        st.session_state.selected_plan_for_call = "care_supreme"
    if "rag_question_input" not in st.session_state:
        st.session_state.rag_question_input = ""
    if "last_rag_result" not in st.session_state:
        st.session_state.last_rag_result = None
    if "last_crm_booking" not in st.session_state:
        st.session_state.last_crm_booking = None


def render_sidebar() -> None:
    """Render sidebar with system diagnostics and quick architecture status."""
    with st.sidebar:
        st.header("🛡️ Advisory Control Panel")
        st.caption(
            "Hybrid InsurTech Advisory powered by Deterministic Rules, "
            "ChromaDB Vector Search, and Google Gemini 2.5 Flash."
        )
        st.divider()

        rag_status = get_rag_status()
        st.subheader("📚 Knowledge Base Status")
        if rag_status["ready"]:
            st.success(
                f"Ready ({rag_status['clause_count']} policy clauses parsed)"
            )
            st.caption(f"LLM: `{rag_status['chat_model']}`")
            st.caption(
                f"Embeddings: `{rag_status['embedding_models'][0]}`"
            )
        else:
            st.error(rag_status["error"] or "Policy clauses unavailable.")

        if st.button("🔄 Rebuild ChromaDB Index", use_container_width=True):
            with st.spinner("Indexing policy clauses into ChromaDB..."):
                try:
                    vs = build_or_load_vectorstore(force_rebuild=True)
                    count = vs._collection.count()
                    st.success(f"ChromaDB re-indexed ({count} chunks).")
                except Exception as exc:
                    st.error(f"Index rebuild failed: {exc}")

        st.divider()
        st.subheader("👤 Active Profile Summary")
        profile: UserProfile = st.session_state.user_profile
        st.markdown(
            f"- **Applicant Age:** {profile.age} yrs\n"
            f"- **Desired Cover:** ₹{profile.desired_sum_insured_lakhs} Lakhs\n"
            f"- **Pre-Existing Disease:** {'Yes (≤' + str(profile.max_ped_waiting_years) + ' yr wait)' if profile.has_ped else 'No'}\n"
            f"- **Strict 0% Co-pay:** {'Yes' if profile.zero_copay_required else 'No'}\n"
            f"- **No Room Rent Cap:** {'Yes' if profile.no_room_rent_cap_required else 'No'}\n"
            f"- **Budget Cap:** {'₹' + format(profile.max_annual_budget, ',') + '/yr' if profile.max_annual_budget else 'No Cap'}"
        )


def render_tab_intake_and_recommendations() -> None:
    """Render Tab 1: Dynamic User Intake Form, Qualified Plan Cards, and Comparison Matrix."""
    st.subheader("1️⃣ Policyholder Intake & Deterministic Plan Filtering")
    st.markdown(
        "Configure your demographic and coverage preferences below. "
        "Our deterministic rules engine filters `data/plans_master.json` in real time."
    )

    current_profile: UserProfile = st.session_state.user_profile

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input(
                "Eldest Member Age (Years)",
                min_value=18,
                max_value=99,
                value=current_profile.age,
                step=1,
                help="Entry age eligibility is checked strictly against each plan's min/max age band.",
            )
            sum_insured_options = [5, 10, 15, 20, 25, 50, 100, 150, 200]
            default_si_idx = (
                sum_insured_options.index(current_profile.desired_sum_insured_lakhs)
                if current_profile.desired_sum_insured_lakhs in sum_insured_options
                else 1
            )
            desired_si = st.selectbox(
                "Desired Sum Insured (₹ Lakhs)",
                options=sum_insured_options,
                index=default_si_idx,
                format_func=lambda x: f"₹{x} Lakhs",
            )

        with col2:
            has_ped = st.toggle(
                "Has Pre-Existing Diseases (PED)?",
                value=current_profile.has_ped,
                help="Enable if any insured member has diabetes, hypertension, or prior medical conditions.",
            )
            max_ped_wait = st.select_slider(
                "Max Acceptable PED Waiting Period (Years)",
                options=[1, 2, 3, 4],
                value=current_profile.max_ped_waiting_years,
                disabled=not has_ped,
                help="Plans with a longer PED waiting period than selected will be filtered out when PED is enabled.",
            )
            enable_budget_cap = st.toggle(
                "Apply Maximum Annual Budget Cap?",
                value=current_profile.max_annual_budget is not None,
            )

        with col3:
            zero_copay = st.checkbox(
                "Require 0% Mandatory Co-Payment",
                value=current_profile.zero_copay_required,
                help="Excludes plans that impose a mandatory percentage co-pay on claims.",
            )
            no_room_cap = st.checkbox(
                "Require No Room Rent Sub-limit",
                value=current_profile.no_room_rent_cap_required,
                help="Excludes plans with daily room rent percentage caps (e.g., 1% of Sum Insured).",
            )
            max_budget_val = None
            if enable_budget_cap:
                max_budget_val = st.slider(
                    "Max Annual Premium Budget (₹)",
                    min_value=5000,
                    max_value=100000,
                    value=current_profile.max_annual_budget or 20000,
                    step=1000,
                    format="₹%d",
                )

    try:
        updated_profile = UserProfile(
            age=int(age),
            desired_sum_insured_lakhs=int(desired_si),
            has_ped=bool(has_ped),
            max_ped_waiting_years=int(max_ped_wait),
            zero_copay_required=bool(zero_copay),
            no_room_rent_cap_required=bool(no_room_cap),
            max_annual_budget=int(max_budget_val) if max_budget_val is not None else None,
        )
        st.session_state.user_profile = updated_profile
    except ValidationError as val_err:
        st.error(f"Invalid profile parameters: {val_err}")
        return

    try:
        qualified_plans, rejected_plans = evaluate_plans(updated_profile)
    except FileNotFoundError as fnf_err:
        st.error(f"🚨 Missing Master Data File: {fnf_err}")
        return
    except ValueError as val_err:
        st.error(f"🚨 Data Format Error: {val_err}")
        return
    except Exception as exc:
        st.error(f"🚨 Unexpected Rules Engine Error: {exc}")
        return

    st.divider()
    st.subheader(
        f"✅ Qualified Insurance Plans ({len(qualified_plans)} Matched)"
    )

    if not qualified_plans:
        st.warning(
            "No insurance plans matched all of your strict filter criteria. "
            "Try relaxing the PED waiting period, budget cap, or co-pay/room-rent constraints below."
        )
    else:
        cols = st.columns(len(qualified_plans))
        for idx, plan in enumerate(qualified_plans):
            with cols[idx]:
                _render_plan_card(plan)

        st.divider()
        st.subheader("📊 Side-by-Side Comparison Matrix")
        matrix_rows = build_comparison_matrix(qualified_plans)
        st.dataframe(
            matrix_rows,
            use_container_width=True,
            hide_index=True,
        )

    if rejected_plans:
        with st.expander(
            f"🔍 View Disqualified Plans ({len(rejected_plans)} filtered out by Rules Engine)",
            expanded=not bool(qualified_plans),
        ):
            for rej in rejected_plans:
                st.markdown(
                    f"**❌ {rej['plan_name']} ({rej['insurer']})** — "
                    f"*Est. Premium: ₹{rej['estimated_annual_premium']:,}/yr*"
                )
                for reason in rej["reasons"]:
                    st.markdown(f"  - {reason}")


def _render_plan_card(plan: PlanRecommendation) -> None:
    """Render an individual qualified plan card."""
    with st.container(border=True):
        st.markdown(
            f"<span class='score-badge'>Match Score: {plan.match_score:.0f}%</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"### {plan.plan_name}")
        st.caption(f"🏢 **{plan.insurer}**  |  Plan ID: `{plan.plan_id}`")

        m1, m2 = st.columns(2)
        m1.metric(
            "Est. Annual Premium",
            f"₹{plan.estimated_annual_premium:,}",
            help="Tailored estimate for your age, sum insured, and PED profile (excl. GST).",
        )
        m2.metric(
            "Max Cover Limit",
            f"₹{plan.max_sum_insured_lakhs}L",
            help=f"Base 30yo ₹10L benchmark: ₹{plan.base_premium_30yo_10lakh:,}/yr",
        )

        st.markdown("**Why it qualifies:**")
        for reason in plan.match_reasons:
            st.markdown(f"- ✅ {reason}")

        if plan.warnings:
            st.markdown("**Key Caveats:**")
            for warn in plan.warnings:
                st.markdown(f"- ⚠️ {warn}")

        if st.button(
            f"Select {plan.plan_name} for Quote",
            key=f"select_btn_{plan.plan_id}",
            use_container_width=True,
            type="primary",
        ):
            st.session_state.selected_plan_for_call = plan.plan_id
            st.toast(
                f"Selected '{plan.plan_name}'! Switch to the 'Schedule Call' tab to book your quote.",
                icon="📞",
            )


def render_tab_clause_qa() -> None:
    """Render Tab 2: Policy Jargon & Clause Q&A powered by ChromaDB and Gemini 2.5 Flash."""
    st.subheader("2️⃣ Policy Jargon & Clause Q&A (Grounded RAG)")
    st.markdown(
        "Ask detailed questions about room rent sub-limits, proportionate deductions, "
        "PED waiting periods, co-payments, or restoration benefits. "
        "Answers are grounded strictly in `data/raw_policies/policy_clauses.txt` with exact section citations."
    )

    sample_questions = [
        "Select a sample policy question...",
        "Compare the room rent sub-limits and proportionate deduction clauses across Care Supreme, Optima Secure, and Star Assure.",
        "Which policy offers the shortest waiting period for Pre-Existing Diseases (PED) and what are the conditions?",
        "How does the 2X Secure Benefit work in HDFC ERGO Optima Secure?",
        "When does a mandatory co-payment apply in Star Assure vs Care Supreme?",
    ]

    col_q, col_f = st.columns([3, 1])
    with col_q:
        preset = st.selectbox(
            "💡 Quick Sample Questions",
            options=sample_questions,
            index=0,
        )
    with col_f:
        insurer_filter = st.selectbox(
            "Filter by Policy",
            options=[
                "All Policies",
                "CARE SUPREME",
                "OPTIMA SECURE",
                "STAR ASSURE",
            ],
            index=0,
        )

    default_query = (
        preset
        if preset != sample_questions[0]
        else st.session_state.rag_question_input
    )

    query_text = st.text_input(
        "Ask a Question about Policy Clauses or Insurance Jargon",
        value=default_query,
        placeholder="e.g., Does selecting a higher room category reduce my claim payout?",
    )

    ask_col, clear_col = st.columns([1, 5])
    with ask_col:
        submit_rag = st.button(
            "🔍 Search Clauses", type="primary", use_container_width=True
        )
    with clear_col:
        if st.button("Clear Output"):
            st.session_state.last_rag_result = None
            st.session_state.rag_question_input = ""
            st.rerun()

    if submit_rag:
        st.session_state.rag_question_input = query_text
        if not query_text or not query_text.strip():
            st.warning(
                "⚠️ Please enter a question before searching the policy knowledge base."
            )
        else:
            with st.spinner(
                "Retrieving clauses from ChromaDB and synthesizing grounded answer with Gemini 2.5 Flash..."
            ):
                result = query_policy_clauses(
                    query=query_text,
                    top_k=4,
                    insurer_filter=insurer_filter,
                )
                st.session_state.last_rag_result = result

    rag_result = st.session_state.last_rag_result
    if rag_result:
        if rag_result.get("error"):
            st.error(f"🚨 {rag_result['error']}")
        else:
            st.markdown("### 🧠 Grounded Advisory Answer")
            with st.container(border=True):
                st.markdown(rag_result.get("answer", ""))

            citations: List[Dict[str, Any]] = rag_result.get("citations", [])
            if citations:
                st.markdown(
                    f"### 📌 Grounded Source Citations ({len(citations)} Clauses Retrieved)"
                )
                for cite in citations:
                    st.markdown(
                        f"""
                        <div class="citation-box">
                            <strong>{cite['citation_id']} {cite['policy']} — {cite['section']}</strong><br/>
                            <small>Source: <code>{cite['source']}</code> | Relevance Score: <code>{cite['relevance_score']}</code></small>
                            <p style="margin-top: 0.4rem; margin-bottom: 0;">{cite['excerpt']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


def render_tab_schedule_call() -> None:
    """Render Tab 3: Lead Booking Form & Quotation Generator triggering crm_tool.py."""
    st.subheader("3️⃣ Schedule Advisory Call & Generate Instant Quote")
    st.markdown(
        "Book a consultation with an IRDAI-certified advisor and generate an itemized "
        "provisional quotation tailored to your intake profile."
    )

    try:
        raw_plans = load_plans_master()
        plan_options: Dict[str, str] = {
            p["plan_id"]: f"{p['plan_name']} ({p['insurer']})"
            for p in raw_plans
        }
    except Exception as exc:
        st.warning(
            f"Could not load master plan list ({exc}). Using default plan identifier."
        )
        plan_options = {
            "care_supreme": "Care Supreme (Care Health Insurance)",
            "hdfc_optima_secure": "Optima Secure (HDFC ERGO)",
            "star_assure": "Star Health Assure (Star Health)",
        }

    plan_ids = list(plan_options.keys())
    default_plan_idx = (
        plan_ids.index(st.session_state.selected_plan_for_call)
        if st.session_state.selected_plan_for_call in plan_ids
        else 0
    )

    with st.form("crm_lead_booking_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            full_name = st.text_input(
                "Full Name *", placeholder="e.g., Aarav Sharma"
            )
            phone = st.text_input(
                "Phone Number *", placeholder="e.g., +91 9876543210"
            )
            email = st.text_input(
                "Email Address *", placeholder="e.g., aarav.sharma@example.com"
            )

        with c2:
            selected_plan_id = st.selectbox(
                "Select Plan for Quotation *",
                options=plan_ids,
                index=default_plan_idx,
                format_func=lambda pid: plan_options.get(pid, pid),
            )
            preferred_date = st.date_input(
                "Preferred Callback Date *",
                value=date.today() + timedelta(days=1),
                min_value=date.today(),
            )
            preferred_time_slot = st.selectbox(
                "Preferred Time Window *",
                options=[
                    "10:00 AM – 12:00 PM IST",
                    "12:00 PM – 02:00 PM IST",
                    "03:00 PM – 05:00 PM IST",
                    "06:00 PM – 08:00 PM IST",
                ],
            )

        notes = st.text_area(
            "Specific Health Declarations or Coverage Questions (Optional)",
            placeholder="e.g., Looking for cashless hospital network coverage in Bengaluru and maternity rider details.",
        )

        submitted = st.form_submit_button(
            "🚀 Generate Official Quotation & Book Call",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not full_name.strip() or not phone.strip() or not email.strip():
            st.error(
                "Please fill in all required contact fields (Full Name, Phone Number, and Email Address)."
            )
        else:
            try:
                active_profile: UserProfile = st.session_state.user_profile
                lead_contact = LeadContact(
                    full_name=full_name.strip(),
                    phone=phone.strip(),
                    email=email.strip(),
                    selected_plan_id=selected_plan_id,
                    preferred_date=preferred_date.isoformat(),
                    preferred_time_slot=preferred_time_slot,
                    notes=notes.strip(),
                    user_profile_snapshot=active_profile.model_dump(),
                )
                booking_result = dispatch_lead_and_generate_quote(
                    lead=lead_contact,
                    user_profile=active_profile,
                )
                st.session_state.last_crm_booking = booking_result
            except ValidationError as val_err:
                for err in val_err.errors():
                    field_name = " -> ".join(str(loc) for loc in err.get("loc", []))
                    st.error(f"Validation Error ({field_name}): {err.get('msg')}")
            except Exception as exc:
                st.error(f"Failed to dispatch lead booking: {exc}")

    booking = st.session_state.last_crm_booking
    if booking:
        st.success(f"✅ {booking['message']}")
        quote = booking["quotation"]
        contact = booking["contact"]

        with st.container(border=True):
            st.markdown(
                f"### 🧾 Provisional Quotation `{quote['quote_id']}`  |  Lead Ref `{booking['lead_id']}`"
            )
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Selected Plan", quote["plan_name"])
            q2.metric("Sum Insured", f"₹{quote['sum_insured_lakhs']} Lakhs")
            q3.metric(
                "Net Annual Premium", f"₹{quote['net_annual_premium_inr']:,}"
            )
            q4.metric(
                "Total Payable (incl. 18% GST)",
                f"₹{quote['total_payable_inr']:,}",
            )

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**📋 Policy Highlights Included:**")
                highlights = quote["key_highlights"]
                st.markdown(
                    f"- **Insurer:** {quote['insurer']}\n"
                    f"- **Room Rent Rule:** {highlights['room_rent_capping']}\n"
                    f"- **PED Waiting Period:** {highlights['ped_waiting_period_years']} Years\n"
                    f"- **Mandatory Co-Payment:** {highlights['copay_percentage']}%\n"
                    f"- **Restoration Benefit:** {highlights['restoration_benefit']}"
                )
            with d2:
                st.markdown("**📅 Scheduled Callback Details:**")
                st.markdown(
                    f"- **Proposer Name:** {contact['full_name']}\n"
                    f"- **Phone / Email:** {contact['phone']} | {contact['email']}\n"
                    f"- **Callback Slot:** {contact['preferred_date']} ({contact['preferred_time_slot']})\n"
                    f"- **Assigned Advisor:** {booking['assigned_advisor']}"
                )
                if contact.get("notes"):
                    st.caption(f"**Notes:** {contact['notes']}")

    captured_leads = get_captured_leads()
    if captured_leads:
        with st.expander(
            f"🗂️ View Captured CRM Leads Log ({len(captured_leads)} total)"
        ):
            st.json(captured_leads)


def main() -> None:
    """Main entry point for the Streamlit Insurance Advisory UI."""
    _init_session_state()
    render_sidebar()

    st.title("🛡️ Agentic InsurTech Advisory System")
    st.caption(
        "Personalized Health Insurance Discovery • Grounded Policy Clause RAG • Automated Quotation & CRM Dispatch"
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📋 1. Intake & Recommendations",
            "📖 2. Policy Jargon & Clause Q&A",
            "📞 3. Schedule Call",
        ]
    )

    with tab1:
        render_tab_intake_and_recommendations()
    with tab2:
        render_tab_clause_qa()
    with tab3:
        render_tab_schedule_call()


if __name__ == "__main__":
    main()

