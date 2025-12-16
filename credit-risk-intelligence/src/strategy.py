from typing import Dict, List


def bucket_from_score(score: float) -> str:
    if score < 0.25:
        return "low"
    if score < 0.55:
        return "medium"
    return "high"


def recommend_strategy(score: float, top_factors: List[Dict[str, float]]) -> Dict[str, str]:
    bucket = bucket_from_score(score)
    factors = [f["feature"] for f in top_factors[:2]] if top_factors else []
    reason = ", ".join(factors) if factors else "risk drivers identified"
    if bucket == "low":
        return {
            "risk_bucket": bucket,
            "action": "gentle_reminder",
            "channel": "email",
            "cadence": "monthly",
            "notes": f"Monitor account; drivers: {reason}",
        }
    if bucket == "medium":
        return {
            "risk_bucket": bucket,
            "action": "payment_plan_offer",
            "channel": "sms",
            "cadence": "biweekly",
            "notes": f"Offer short plan; drivers: {reason}",
        }
    return {
        "risk_bucket": bucket,
        "action": "agent_call_and_settlement",
        "channel": "phone",
        "cadence": "weekly",
        "notes": f"Urgent outreach; drivers: {reason}",
    }

