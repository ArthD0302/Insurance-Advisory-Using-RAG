"""Deterministic rules engine for filtering and ranking insurance plans."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.schemas import PlanRecommendation, UserProfile

DEFAULT_PLANS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "plans_master.json"
)


def load_plans_master(file_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Load the master insurance plans JSON catalog from disk.

    Args:
        file_path: Optional custom path to plans_master.json.

    Returns:
        List of raw plan dictionaries.

    Raises:
        FileNotFoundError: If the master plans JSON file does not exist.
        ValueError: If the file is empty or contains invalid JSON.
    """
    target_path = Path(file_path) if file_path else DEFAULT_PLANS_PATH
    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(
            f"Plans master catalog not found at '{target_path}'. "
            "Please ensure 'data/plans_master.json' exists."
        )

    try:
        raw_text = target_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"Plans catalog file '{target_path}' is empty.")
        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(
                "Invalid plans catalog structure: expected a JSON array of plan objects."
            )
        return data
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to parse JSON in '{target_path}': {exc.msg}"
        ) from exc


def calculate_estimated_premium(
    base_premium_30yo_10lakh: int, profile: UserProfile
) -> int:
    """Calculate a deterministic estimated annual premium based on user profile.

    At age=30, desired_sum_insured_lakhs=10, and has_ped=False, returns the exact
    base_premium_30yo_10lakh.
    """
    if profile.age >= 30:
        age_multiplier = 1.0 + (profile.age - 30) * 0.035
    else:
        age_multiplier = max(0.82, 1.0 - (30 - profile.age) * 0.015)

    si_multiplier = (profile.desired_sum_insured_lakhs / 10.0) ** 0.55
    ped_multiplier = 1.15 if profile.has_ped else 1.0

    estimated = base_premium_30yo_10lakh * age_multiplier * si_multiplier * ped_multiplier
    return int(round(estimated / 10.0) * 10)


def _has_no_room_rent_sublimit(room_rent_capping: str) -> bool:
    """Return True if the room rent policy imposes no financial sub-limit."""
    normalized = room_rent_capping.lower()
    return "no sub-limit" in normalized or "no cap" in normalized


def evaluate_plans(
    profile: UserProfile,
    file_path: Optional[Path | str] = None,
) -> Tuple[List[PlanRecommendation], List[Dict[str, Any]]]:
    """Deterministically filter and score plans against a UserProfile.

    Args:
        profile: Validated UserProfile input.
        file_path: Optional custom path to plans_master.json.

    Returns:
        A tuple of:
          - qualified_plans: List of PlanRecommendation objects sorted by match_score.
          - rejected_plans: List of dicts describing disqualified plans and rejection reasons.
    """
    raw_plans = load_plans_master(file_path=file_path)
    qualified_plans: List[PlanRecommendation] = []
    rejected_plans: List[Dict[str, Any]] = []

    for raw in raw_plans:
        plan = PlanRecommendation(**raw)
        rejection_reasons: List[str] = []
        match_reasons: List[str] = []
        warnings: List[str] = []
        score = 100.0

        # 1. Entry Age Check
        if not (plan.min_entry_age <= profile.age <= plan.max_entry_age):
            rejection_reasons.append(
                f"Applicant age ({profile.age} yrs) is outside eligible entry band "
                f"({plan.min_entry_age}–{plan.max_entry_age} yrs)."
            )
        else:
            match_reasons.append(
                f"Eligible entry age ({plan.min_entry_age}–{plan.max_entry_age} yrs)"
            )

        # 2. Sum Insured Capacity Check
        if profile.desired_sum_insured_lakhs > plan.max_sum_insured_lakhs:
            rejection_reasons.append(
                f"Desired cover (₹{profile.desired_sum_insured_lakhs}L) exceeds plan maximum "
                f"(₹{plan.max_sum_insured_lakhs}L)."
            )
        else:
            match_reasons.append(
                f"Supports ₹{profile.desired_sum_insured_lakhs}L cover "
                f"(up to ₹{plan.max_sum_insured_lakhs}L max)"
            )

        # 3. Pre-Existing Disease (PED) Waiting Period Check
        if profile.has_ped:
            if plan.ped_waiting_period_years > profile.max_ped_waiting_years:
                rejection_reasons.append(
                    f"PED waiting period ({plan.ped_waiting_period_years} yrs) exceeds your "
                    f"maximum threshold ({profile.max_ped_waiting_years} yrs)."
                )
            else:
                match_reasons.append(
                    f"PED waiting period of {plan.ped_waiting_period_years} yrs meets your "
                    f"≤{profile.max_ped_waiting_years} yr requirement"
                )
                if plan.ped_waiting_period_years == 2:
                    score += 5.0
                elif plan.ped_waiting_period_years >= 3:
                    score -= 4.0
        else:
            match_reasons.append(
                f"Standard {plan.ped_waiting_period_years}-year PED waiting period"
            )

        # 4. Co-Payment Check
        if profile.zero_copay_required and plan.copay_percentage > 0:
            rejection_reasons.append(
                f"Has mandatory {plan.copay_percentage}% co-payment (0% co-pay required)."
            )
        elif plan.copay_percentage == 0:
            match_reasons.append("0% mandatory co-payment on eligible claims")
        else:
            warnings.append(
                f"Mandatory {plan.copay_percentage}% co-payment applies unless waiver rider is bought."
            )
            score -= float(plan.copay_percentage) * 1.2

        # 5. Room Rent Capping Check
        no_sublimit = _has_no_room_rent_sublimit(plan.room_rent_capping)
        if profile.no_room_rent_cap_required and not no_sublimit:
            rejection_reasons.append(
                f"Room rent has a sub-limit ({plan.room_rent_capping}), whereas 'No Room Rent Cap' was requested."
            )
        elif no_sublimit:
            match_reasons.append(f"Room rent: {plan.room_rent_capping}")
        else:
            warnings.append(
                f"Room rent sub-limit applies ({plan.room_rent_capping}); upgrading rooms triggers proportionate deductions."
            )
            score -= 8.0

        # 6. Estimated Premium & Optional Budget Check
        estimated_premium = calculate_estimated_premium(
            plan.base_premium_30yo_10lakh, profile
        )
        plan.estimated_annual_premium = estimated_premium

        if (
            profile.max_annual_budget is not None
            and estimated_premium > profile.max_annual_budget
        ):
            rejection_reasons.append(
                f"Estimated annual premium (₹{estimated_premium:,}) exceeds budget cap "
                f"(₹{profile.max_annual_budget:,})."
            )

        # 7. Restoration Benefit Bonus
        match_reasons.append(f"Restoration: {plan.restoration_benefit}")

        plan.match_score = round(max(0.0, min(100.0, score)), 1)
        plan.match_reasons = match_reasons
        plan.warnings = warnings

        if rejection_reasons:
            rejected_plans.append(
                {
                    "plan_id": plan.plan_id,
                    "insurer": plan.insurer,
                    "plan_name": plan.plan_name,
                    "estimated_annual_premium": estimated_premium,
                    "reasons": rejection_reasons,
                }
            )
        else:
            qualified_plans.append(plan)

    qualified_plans.sort(
        key=lambda p: (-p.match_score, p.estimated_annual_premium)
    )
    return qualified_plans, rejected_plans


def filter_plans(
    profile: UserProfile,
    file_path: Optional[Path | str] = None,
) -> List[PlanRecommendation]:
    """Return only qualified PlanRecommendation objects for the given UserProfile."""
    qualified, _ = evaluate_plans(profile=profile, file_path=file_path)
    return qualified


def build_comparison_matrix(
    plans: List[PlanRecommendation],
) -> List[Dict[str, Any]]:
    """Build a side-by-side comparison matrix across qualified plans.

    Args:
        plans: List of qualified PlanRecommendation instances.

    Returns:
        List of feature rows suitable for rendering in a tabular matrix.
    """
    if not plans:
        return []

    rows: List[Dict[str, Any]] = [
        {"Feature": "Insurer"},
        {"Feature": "Suitability Match Score"},
        {"Feature": "Estimated Annual Premium"},
        {"Feature": "Base Premium (30yo, ₹10L Cover)"},
        {"Feature": "Entry Age Band"},
        {"Feature": "Max Sum Insured Available"},
        {"Feature": "PED Waiting Period"},
        {"Feature": "Room Rent Capping"},
        {"Feature": "Mandatory Co-Payment"},
        {"Feature": "Restoration Benefit"},
    ]

    for plan in plans:
        col = f"{plan.plan_name} ({plan.insurer})"
        rows[0][col] = plan.insurer
        rows[1][col] = f"{plan.match_score:.0f}%"
        rows[2][col] = f"₹{plan.estimated_annual_premium:,} / yr"
        rows[3][col] = f"₹{plan.base_premium_30yo_10lakh:,} / yr"
        rows[4][col] = f"{plan.min_entry_age} – {plan.max_entry_age} yrs"
        rows[5][col] = f"₹{plan.max_sum_insured_lakhs} Lakhs"
        rows[6][col] = f"{plan.ped_waiting_period_years} Years"
        rows[7][col] = plan.room_rent_capping
        rows[8][col] = f"{plan.copay_percentage}%"
        rows[9][col] = plan.restoration_benefit

    return rows

