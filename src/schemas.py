"""Pydantic data models for the Agentic InsurTech Advisory System."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class UserProfile(BaseModel):
    """Represents a user's demographic, health, and coverage preferences."""

    age: int = Field(
        ...,
        ge=18,
        le=99,
        description="Age of the eldest insured member in years (18-99).",
    )
    desired_sum_insured_lakhs: int = Field(
        default=10,
        ge=5,
        le=200,
        description="Desired health cover Sum Insured in Lakhs (INR).",
    )
    has_ped: bool = Field(
        default=False,
        description="Whether any insured member has a Pre-Existing Disease (PED).",
    )
    max_ped_waiting_years: int = Field(
        default=3,
        ge=1,
        le=4,
        description="Maximum acceptable PED waiting period in years.",
    )
    zero_copay_required: bool = Field(
        default=False,
        description="Whether the user strictly requires 0% co-payment.",
    )
    no_room_rent_cap_required: bool = Field(
        default=False,
        description="Whether the user requires no sub-limit on hospital room rent.",
    )
    max_annual_budget: Optional[int] = Field(
        default=None,
        ge=3000,
        le=200000,
        description="Optional maximum annual premium budget in INR.",
    )


class PlanRecommendation(BaseModel):
    """Represents a qualified insurance plan along with personalized advisory metrics."""

    plan_id: str = Field(..., description="Unique identifier of the insurance plan.")
    insurer: str = Field(..., description="Name of the insurance company.")
    plan_name: str = Field(..., description="Commercial name of the policy.")
    min_entry_age: int = Field(..., description="Minimum entry age in years.")
    max_entry_age: int = Field(..., description="Maximum entry age in years.")
    max_sum_insured_lakhs: int = Field(
        ..., description="Maximum available Sum Insured in Lakhs."
    )
    ped_waiting_period_years: int = Field(
        ..., description="Waiting period for Pre-Existing Diseases in years."
    )
    room_rent_capping: str = Field(
        ..., description="Room rent limit or category rules."
    )
    copay_percentage: int = Field(
        ..., ge=0, le=100, description="Mandatory co-payment percentage."
    )
    restoration_benefit: str = Field(
        ..., description="Details of sum insured restoration/recharge benefit."
    )
    base_premium_30yo_10lakh: int = Field(
        ..., description="Benchmark annual premium in INR for a 30yo with 10L cover."
    )

    # Computed recommendation attributes
    estimated_annual_premium: int = Field(
        default=0,
        description="Estimated annual premium in INR adjusted for age, SI, and PED.",
    )
    match_score: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Overall suitability score (0-100) for the UserProfile.",
    )
    match_reasons: List[str] = Field(
        default_factory=list,
        description="Key reasons why this plan fits the user's requirements.",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Important policy caveats or trade-offs to review.",
    )


class LeadContact(BaseModel):
    """Represents a prospective customer's lead capture and callback request."""

    full_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Full name of the customer.",
    )
    phone: str = Field(
        ...,
        min_length=10,
        max_length=15,
        description="Contact phone number.",
    )
    email: str = Field(
        ...,
        description="Email address for receiving the quotation.",
    )
    selected_plan_id: str = Field(
        ...,
        description="Plan ID or name chosen for quotation and advisory call.",
    )
    preferred_date: str = Field(
        ...,
        description="Preferred date for the advisory call (YYYY-MM-DD).",
    )
    preferred_time_slot: str = Field(
        ...,
        description="Preferred time slot for the callback.",
    )
    notes: Optional[str] = Field(
        default="",
        description="Any specific medical declarations or questions for the advisor.",
    )
    user_profile_snapshot: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional snapshot of the user's intake profile.",
    )

    @field_validator("email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        cleaned = value.strip()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")
        return cleaned

    @field_validator("phone")
    @classmethod
    def validate_phone_format(cls, value: str) -> str:
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) < 10 or len(digits) > 15:
            raise ValueError("Phone number must contain between 10 and 15 digits.")
        return value.strip()

