"""
AdSync CPC (Cost Per Click / Interest) Pricing Module (pricing.py)
==================================================================
Estimates advertiser charges and total app revenue per advertisement using
the CPC (Cost Per Click) model enhanced with webcam gaze attention:

  1. Base CPC Rate (₹)      - Determined by product category (Electronics, Beauty, etc.)
  2. Verified Clicks        - Count of users who marked Interested = Yes (1)
  3. Attention Multiplier   - Bonus up to 1.5x based on average gaze duration (gaze_time)
  4. Effective CPC (₹)      - Base CPC * Attention Multiplier
  5. Estimated Revenue (₹)  - Verified Clicks * Effective CPC
"""

from sqlalchemy import func

CATEGORY_BASE_CPC = {
    "electronics": 15.0,
    "beauty": 12.0,
    "sports": 10.0,
    "fitness": 10.0,
    "clothing": 9.0,
    "dress": 9.0,
    "fashion": 9.0,
    "home goods": 8.0,
    "home": 8.0,
}
DEFAULT_BASE_CPC = 8.0


def get_base_cpc(category: str) -> float:
    """Return base Cost-Per-Click rate (₹) for an advertisement category."""
    return CATEGORY_BASE_CPC.get((category or "").strip().lower(), DEFAULT_BASE_CPC)


def calculate_ad_pricing(db, Ad, Gaze, Feedback) -> dict:
    """Compute per-ad CPC pricing, CTR, gaze attention bonus, and total app revenue."""
    ads = db.query(Ad).order_by(Ad.id.desc()).all()

    gaze_stats = {}
    for row in (
        db.query(
            Gaze.ad_id,
            func.coalesce(func.sum(Gaze.gaze_count), 0),
            func.coalesce(func.sum(Gaze.gaze_seconds), 0.0),
            func.count(Gaze.id),
        )
        .group_by(Gaze.ad_id)
        .all()
    ):
        gaze_stats[row[0]] = {
            "impressions": int(row[1] or 0),
            "gaze_seconds": float(row[2] or 0.0),
            "events": int(row[3] or 0),
        }

    fb_stats = {}
    for row in (
        db.query(
            Feedback.ad_id,
            func.coalesce(func.sum(Feedback.interested), 0),
            func.count(Feedback.id),
        )
        .group_by(Feedback.ad_id)
        .all()
    ):
        fb_stats[row[0]] = {
            "clicks": int(row[1] or 0),
            "total": int(row[2] or 0),
        }

    items = []
    total_revenue = 0.0
    total_clicks = 0
    total_impressions = 0

    for ad in ads:
        g = gaze_stats.get(ad.ad_id, {"impressions": 0, "gaze_seconds": 0.0, "events": 0})
        f = fb_stats.get(ad.ad_id, {"clicks": 0, "total": 0})

        impressions = g["impressions"]
        clicks = f["clicks"]
        avg_gaze = round(g["gaze_seconds"] / g["events"], 2) if g["events"] > 0 else 0.0
        denom = f["total"] if f["total"] > 0 else impressions
        ctr_pct = round((clicks / denom) * 100.0, 1) if denom > 0 else 0.0

        base_cpc = get_base_cpc(ad.category)
        attention_mult = round(1.0 + min(avg_gaze / 20.0, 0.5), 2)
        effective_cpc = round(base_cpc * attention_mult, 2)
        revenue = round(clicks * effective_cpc, 2)

        total_revenue += revenue
        total_clicks += clicks
        total_impressions += impressions

        items.append(
            {
                "ad_id": ad.ad_id,
                "product_name": ad.title,
                "product_category": ad.category or "General",
                "impressions": impressions,
                "avg_gaze_seconds": avg_gaze,
                "clicks": clicks,
                "ctr_pct": ctr_pct,
                "base_cpc": base_cpc,
                "attention_multiplier": attention_mult,
                "effective_cpc": effective_cpc,
                "estimated_revenue": revenue,
            }
        )

    items.sort(key=lambda r: (r["estimated_revenue"], r["clicks"], r["impressions"]), reverse=True)
    avg_cpc = (
        round(sum(r["effective_cpc"] for r in items) / len(items), 2) if items else 0.0
    )

    return {
        "pricing_model": "CPC (Cost Per Click / Interest)",
        "currency": "INR",
        "total_revenue": round(total_revenue, 2),
        "total_clicks": total_clicks,
        "total_impressions": total_impressions,
        "avg_cpc": avg_cpc,
        "ads": items,
    }
