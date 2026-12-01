"""CRM lead booking dispatcher and quotation generator."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from src.core.rules_engine import calculate_estimated_premium, load_plans_master
from src.schemas import LeadContact, UserProfile

LEADS_STORAGE_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "leads_captured.json"
)


def _find_plan_details(
    selected_plan_id: str, plans_path: Optional[Path | str] = None
) -> Dict[str, Any]:
    """Retrieve plan metadata from plans_master.json matching plan_id or plan_name."""
    try:
        plans = load_plans_master(file_path=plans_path)
    except (FileNotFoundError, ValueError):
        plans = []

    for plan in plans:
        if (
            plan.get("plan_id") == selected_plan_id
            or plan.get("plan_name") == selected_plan_id
        ):
            return plan

    return {
        "plan_id": selected_plan_id,
        "insurer": "Advisory Partner Insurer",
        "plan_name": selected_plan_id,
        "base_premium_30yo_10lakh": 10000,
        "room_rent_capping": "As per policy wordings",
        "ped_waiting_period_years": 3,
        "copay_percentage": 0,
        "restoration_benefit": "Standard Restoration",
    }


def dispatch_lead_and_generate_quote(
    lead: LeadContact,
    user_profile: Optional[UserProfile] = None,
    plans_path: Optional[Path | str] = None,
    persist_to_disk: bool = True,
) -> Dict[str, Any]:
    """Simulate CRM lead capture and generate an itemized insurance quotation.

    Args:
        lead: Validated LeadContact instance.
        user_profile: Optional UserProfile for personalized premium calculation.
        plans_path: Optional custom path to plans_master.json.
        persist_to_disk: Whether to append the captured lead to data/leads_captured.json.

    Returns:
        Dictionary containing lead confirmation, quotation breakdown, and CRM metadata.
    """
    plan_info = _find_plan_details(lead.selected_plan_id, plans_path=plans_path)

    effective_profile = user_profile
    if effective_profile is None and lead.user_profile_snapshot:
        try:
            effective_profile = UserProfile(**lead.user_profile_snapshot)
        except Exception:
            effective_profile = None

    if effective_profile is not None:
        base_annual = calculate_estimated_premium(
            int(plan_info.get("base_premium_30yo_10lakh", 10000)),
            effective_profile,
        )
        sum_insured_lakhs = effective_profile.desired_sum_insured_lakhs
        applicant_age = effective_profile.age
        has_ped = effective_profile.has_ped
    else:
        base_annual = int(plan_info.get("base_premium_30yo_10lakh", 10000))
        sum_insured_lakhs = 10
        applicant_age = 30
        has_ped = False

    gst_amount = int(round(base_annual * 0.18))
    total_payable = base_annual + gst_amount

    short_uid = uuid.uuid4().hex[:6].upper()
    timestamp_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lead_id = f"LD-{short_uid}"
    quote_id = f"QT-{datetime.now().strftime('%Y%m')}-{short_uid}"

    quotation_summary = {
        "quote_id": quote_id,
        "insurer": plan_info.get("insurer"),
        "plan_id": plan_info.get("plan_id"),
        "plan_name": plan_info.get("plan_name"),
        "sum_insured_lakhs": sum_insured_lakhs,
        "applicant_age": applicant_age,
        "ped_declared": has_ped,
        "net_annual_premium_inr": base_annual,
        "gst_18_percent_inr": gst_amount,
        "total_payable_inr": total_payable,
        "key_highlights": {
            "room_rent_capping": plan_info.get("room_rent_capping"),
            "ped_waiting_period_years": plan_info.get("ped_waiting_period_years"),
            "copay_percentage": plan_info.get("copay_percentage"),
            "restoration_benefit": plan_info.get("restoration_benefit"),
        },
    }

    crm_payload: Dict[str, Any] = {
        "status": "CONFIRMED",
        "lead_id": lead_id,
        "created_at_utc": timestamp_iso,
        "assigned_advisor": "IRDAI Certified Senior Health Advisor",
        "contact": {
            "full_name": lead.full_name,
            "phone": lead.phone,
            "email": lead.email,
            "preferred_date": lead.preferred_date,
            "preferred_time_slot": lead.preferred_time_slot,
            "notes": lead.notes or "",
        },
        "quotation": quotation_summary,
        "message": (
            f"Lead {lead_id} booked for {lead.full_name}. "
            f"Provisional Quote {quote_id} for {plan_info.get('plan_name')} "
            f"(₹{total_payable:,}/yr incl. GST) has been generated."
        ),
    }

    if persist_to_disk:
        _append_lead_record(crm_payload)

    return crm_payload


def _append_lead_record(record: Dict[str, Any]) -> None:
    """Append a captured CRM record to local JSON storage."""
    try:
        LEADS_STORAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        if LEADS_STORAGE_PATH.exists():
            raw = LEADS_STORAGE_PATH.read_text(encoding="utf-8").strip()
            if raw:
                loaded = json.loads(raw)
                if isinstance(loaded, list):
                    existing = loaded
        existing.append(record)
        LEADS_STORAGE_PATH.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        # Non-blocking if filesystem is read-only
        pass


def get_captured_leads() -> List[Dict[str, Any]]:
    """Return previously captured CRM leads from local storage."""
    if not LEADS_STORAGE_PATH.exists():
        return []
    try:
        raw = LEADS_STORAGE_PATH.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        return []

