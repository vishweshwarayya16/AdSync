"""
AdSync Pure CPC (Cost Per Click) Pricing Module (pricing.py)
============================================================
Estimates advertiser charges and total app revenue per advertisement using
pure Cost Per Click (CPC):

  1. CPC Rate (₹)          - Rate per click based on product category
  2. Verified Clicks       - Count of users who clicked/marked Interested = Yes (1)
  3. Estimated Revenue (₹) - Verified Clicks * CPC Rate
"""

from sqlalchemy import func

CATEGORY_CPC = {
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
DEFAULT_CPC = 8.0


def get_cpc_rate(category: str) -> float:
    """Return Cost-Per-Click rate (₹) for an advertisement category."""
    return CATEGORY_CPC.get((category or "").strip().lower(), DEFAULT_CPC)


def calculate_ad_pricing(db, Ad, Gaze, Feedback) -> dict:
    """Compute per-ad pure CPC pricing, CTR, clicks, and total app revenue."""
    ads = db.query(Ad).order_by(Ad.id.desc()).all()

    gaze_stats = {}
    for row in (
        db.query(
            Gaze.ad_id,
            func.coalesce(func.sum(Gaze.gaze_count), 0),
        )
        .group_by(Gaze.ad_id)
        .all()
    ):
        gaze_stats[row[0]] = int(row[1] or 0)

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
        impressions = gaze_stats.get(ad.ad_id, 0)
        f = fb_stats.get(ad.ad_id, {"clicks": 0, "total": 0})
        clicks = f["clicks"]

        denom = f["total"] if f["total"] > 0 else impressions
        ctr_pct = round((clicks / denom) * 100.0, 1) if denom > 0 else 0.0

        cpc = get_cpc_rate(ad.category)
        revenue = round(clicks * cpc, 2)

        total_revenue += revenue
        total_clicks += clicks
        total_impressions += impressions

        items.append(
            {
                "ad_id": ad.ad_id,
                "product_name": ad.title,
                "product_category": ad.category or "General",
                "impressions": impressions,
                "clicks": clicks,
                "ctr_pct": ctr_pct,
                "cpc": cpc,
                "estimated_revenue": revenue,
            }
        )

    items.sort(key=lambda r: (r["estimated_revenue"], r["clicks"], r["impressions"]), reverse=True)
    avg_cpc = round(sum(r["cpc"] for r in items) / len(items), 2) if items else 0.0

    return {
        "pricing_model": "CPC (Cost Per Click)",
        "currency": "INR",
        "total_revenue": round(total_revenue, 2),
        "total_clicks": total_clicks,
        "total_impressions": total_impressions,
        "avg_cpc": avg_cpc,
        "ads": items,
    }
