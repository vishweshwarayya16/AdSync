"""
AdSync Machine Learning Module (ml.py)
======================================
Uses a Decision Tree classifier to predict whether a user is interested (Yes = 1, No = 0)
in an advertisement category based on:

  Input Features (X):
    1. age              (numeric, passthrough)  - User's age in years (from Date of Birth)
    2. gaze_time        (numeric, passthrough)  - Viewing duration in seconds
    3. gender           (categorical, One-Hot)  - User's gender (Male, Female, Other, ...)
    4. product_category (categorical, One-Hot)  - Advertisement category (Fitness, Dress, ...)

  Target Label (y):
    - interested        (1 = Yes, 0 = No)

Because Decision Trees learn combinations (such as Age + Gender + Category -> Yes/No)
without needing feature scaling, they can immediately predict interests for a brand-new
user the moment they register (cold-start prediction).
"""

from datetime import datetime, timezone
import random

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sqlalchemy import func

MIN_TRAINING_ROWS = 4
DEFAULT_AGE = 25.0


def calculate_age(dob_str: str) -> int | None:
    """Calculate age in whole years from a YYYY-MM-DD date of birth string."""
    if not dob_str:
        return None
    try:
        birth = datetime.strptime(dob_str.strip(), "%Y-%m-%d").date()
        today = datetime.now(timezone.utc).date()
        return today.year - birth.year - (
            (today.month, today.day) < (birth.month, birth.day)
        )
    except Exception:
        return None


def _get_user_demographics(db, username: str, UserAccount) -> tuple[float, str]:
    """Return (age, gender) for a username, falling back to neutral defaults if unknown."""
    user = (
        db.query(UserAccount)
        .filter(func.lower(UserAccount.username) == (username or "").strip().lower())
        .first()
    )
    if not user:
        return DEFAULT_AGE, "unknown"
    age = calculate_age(user.dob)
    gender = (user.gender or "unknown").strip().lower() or "unknown"
    return float(age if age is not None else DEFAULT_AGE), gender


def _average_category_gaze_time(db, category: str, Ad, Gaze, username: str | None = None) -> float:
    """Return average gaze duration (seconds) for a product category.
    If username is given and has gaze history for that category, uses the user's average;
    otherwise falls back to existing users' average gaze time for that category.
    """
    cat_lower = (category or "").strip().lower()
    if username:
        user_avg = (
            db.query(func.avg(Gaze.gaze_seconds))
            .join(Ad, Ad.ad_id == Gaze.ad_id)
            .filter(
                func.lower(Gaze.user_id) == username.strip().lower(),
                func.lower(Ad.category) == cat_lower,
            )
            .scalar()
        )
        if user_avg is not None:
            return float(user_avg)

    global_avg = (
        db.query(func.avg(Gaze.gaze_seconds))
        .join(Ad, Ad.ad_id == Gaze.ad_id)
        .filter(func.lower(Ad.category) == cat_lower)
        .scalar()
    )
    return float(global_avg or 0.0)


def build_training_data(db, UserAccount, Ad, Gaze, Feedback):
    """Collect training dataset (X, y) from all existing users' feedback & gaze logs.

    Each row in X is: [age, gaze_time, gender, product_category]
    Each value in y is: interested (1 = Yes, 0 = No)
    """
    feedback_rows = db.query(Feedback).all()
    ad_map = {a.ad_id: a for a in db.query(Ad).all()}
    user_cache: dict[str, tuple[float, str]] = {}

    X, y = [], []
    for f in feedback_rows:
        ad_obj = ad_map.get(f.ad_id)
        if not ad_obj:
            continue

        uname = (f.user_id or "").strip()
        if uname not in user_cache:
            user_cache[uname] = _get_user_demographics(db, uname, UserAccount)
        age, gender = user_cache[uname]

        gaze_q = db.query(func.coalesce(func.sum(Gaze.gaze_seconds), 0.0)).filter(
            Gaze.user_id == f.user_id, Gaze.ad_id == f.ad_id
        )
        if (f.session_id or "").strip():
            gaze_q = gaze_q.filter(Gaze.session_id == f.session_id)
        gaze_time = float(gaze_q.scalar() or 0.0)

        category = (ad_obj.category or "General").strip().lower()
        X.append([age, gaze_time, gender, category])
        y.append(int(f.interested))

    return X, y


def train_model(db, UserAccount, Ad, Gaze, Feedback):
    """Train a Decision Tree on [age, gaze_time, gender, product_category] -> interested.

    Returns (model, X_array, y) or (None, X, y) if fewer than MIN_TRAINING_ROWS
    mixed Yes/No feedback rows exist.
    """
    X, y = build_training_data(db, UserAccount, Ad, Gaze, Feedback)
    if len(y) < MIN_TRAINING_ROWS or len(set(y)) < 2:
        return None, X, y

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", [0, 1]),                           # age, gaze_time
            ("cat", OneHotEncoder(handle_unknown="ignore"), [2, 3]),  # gender, product_category
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=1,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    X_arr = np.array(X, dtype=object)
    model.fit(X_arr, y)
    return model, X_arr, y


def predict_categories_for_user(db, age: float, gender: str, UserAccount, Ad, Gaze, Feedback):
    """Predict interest probability for every active product category given (age, gender).
    Uses existing users' average gaze_time per category so it works for brand-new users.

    Returns list of dicts sorted by highest predicted probability:
      [{"category": "Fitness", "probability": 0.87}, ...]
    """
    model, _, _ = train_model(db, UserAccount, Ad, Gaze, Feedback)
    active_ads = db.query(Ad).filter_by(is_active=True).all()

    # Unique categories preserving display casing
    categories: dict[str, str] = {}
    for a in active_ads:
        cat = (a.category or "").strip()
        if cat and cat.lower() not in categories:
            categories[cat.lower()] = cat

    if not categories:
        return []

    norm_gender = (gender or "unknown").strip().lower() or "unknown"
    age_val = float(age if age is not None else DEFAULT_AGE)

    predictions = []
    for cat_lower, cat_display in categories.items():
        avg_gaze = _average_category_gaze_time(db, cat_display, Ad, Gaze, username=None)
        if model is not None:
            row = np.array([[age_val, avg_gaze, norm_gender, cat_lower]], dtype=object)
            prob = float(model.predict_proba(row)[0][1])
        else:
            # Cold fallback before enough labelled data: prefer categories with higher Yes rate / gaze
            yes_rows = (
                db.query(Feedback.interested)
                .join(Ad, Ad.ad_id == Feedback.ad_id)
                .filter(func.lower(Ad.category) == cat_lower)
                .all()
            )
            yes_rate = (
                sum(r[0] for r in yes_rows) / len(yes_rows) if yes_rows else 0.5
            )
            prob = 0.6 * yes_rate + 0.4 * min(avg_gaze / 15.0, 1.0)
        predictions.append({"category": cat_display, "probability": round(prob, 4)})

    predictions.sort(key=lambda item: item["probability"], reverse=True)
    return predictions


def predict_top_category_for_new_user(db, dob_str: str, gender: str, UserAccount, Ad, Gaze, Feedback) -> str:
    """Predict the most likely interested category when a new user registers."""
    age = calculate_age(dob_str)
    preds = predict_categories_for_user(
        db,
        age if age is not None else DEFAULT_AGE,
        gender,
        UserAccount,
        Ad,
        Gaze,
        Feedback,
    )
    if not preds:
        return ""
    top = preds[0]
    return f"{top['category']} (Predicted)"


def _get_user_interested_categories(db, username: str, UserAccount) -> list[str]:
    """Return lowercase interested categories stored on the user (predicted or confirmed)."""
    user = (
        db.query(UserAccount)
        .filter(func.lower(UserAccount.username) == (username or "").strip().lower())
        .first()
    )
    if not user or not user.interested_category:
        return []
    cats = []
    for raw in user.interested_category.split(","):
        cleaned = raw.replace("(Predicted)", "").replace("(predicted)", "").strip().lower()
        if cleaned and cleaned not in cats:
            cats.append(cleaned)
    return cats


def rank_ads(
    db,
    username: str,
    exclude: list[str] | set[str],
    count: int,
    trigger_category: str | None,
    UserAccount,
    Ad,
    Gaze,
    Feedback,
):
    """Select active candidate ads for a user.

    On login / initial 4-ad recommendation (trigger_category is None):
      - If the user has a predicted or confirmed interested category, pick up to 2 ads
        from their interested category and fill the remaining slots randomly from other
        active ads (if fewer than 2 ads exist in that category, fill the shortage randomly).
    On mid-session adaptive swaps (trigger_category is set):
      - Rank remaining unseen/unrejected ads with the Decision Tree + category boost.
    """
    excluded = set(exclude or [])
    ads = [a for a in db.query(Ad).filter_by(is_active=True).all() if a.ad_id not in excluded]
    if not ads:
        return []

    # Login / initial recommendation rule: 2 of 4 from user's interested category + random fill
    interested_cats = _get_user_interested_categories(db, username, UserAccount)
    if trigger_category is None and count >= 2 and interested_cats:
        preferred = [
            a for a in ads if (a.category or "").strip().lower() in interested_cats
        ]
        others = [
            a for a in ads if (a.category or "").strip().lower() not in interested_cats
        ]
        random.shuffle(preferred)
        random.shuffle(others)

        # Pick up to 2 ads from interested category
        target_preferred = min(2, count, len(preferred))
        selected = preferred[:target_preferred]

        # Fill remaining slots randomly from other categories first
        remaining = count - len(selected)
        if remaining > 0:
            selected.extend(others[:remaining])

        # If still short (e.g. very few other-category ads), use any leftover preferred ads
        remaining = count - len(selected)
        if remaining > 0:
            leftover = [a for a in preferred[target_preferred:] if a not in selected]
            selected.extend(leftover[:remaining])

        random.shuffle(selected)
        return selected

    # Fallback / adaptive swap ranking with Decision Tree
    age, gender = _get_user_demographics(db, username, UserAccount)
    model, _, _ = train_model(db, UserAccount, Ad, Gaze, Feedback)

    scored = []
    for ad in ads:
        cat_lower = (ad.category or "General").strip().lower()
        gaze_time = _average_category_gaze_time(db, ad.category, Ad, Gaze, username=username)

        fallback = min(gaze_time / 15.0, 1.0) * 0.65 + (
            0.35 if trigger_category and cat_lower == trigger_category.strip().lower() else 0.0
        )

        if model is not None:
            row = np.array([[age, gaze_time, gender, cat_lower]], dtype=object)
            prob = float(model.predict_proba(row)[0][1])
            score = 0.75 * prob + 0.25 * fallback
        else:
            score = fallback

        scored.append((score, ad))

    scored.sort(key=lambda item: item[0], reverse=True)

    # Prefer distinct categories first so slots stay diverse
    selected = []
    seen_cats = set()
    for _, ad in scored:
        c = (ad.category or "").lower()
        if c not in seen_cats:
            selected.append(ad)
            seen_cats.add(c)
        if len(selected) >= count:
            return selected
    for _, ad in scored:
        if ad not in selected:
            selected.append(ad)
        if len(selected) >= count:
            break
    return selected


def evaluate_model(db, UserAccount, Ad, Gaze, Feedback) -> dict:
    """Return ML metadata, learned Decision Tree rules, and training diagnostics."""
    info = {
        "ml_model": "DecisionTreeClassifier",
        "ml_features": ["age", "gaze_time", "gender", "product_category"],
        "ml_target": "interested",
        "ml_status": (
            f"Need at least {MIN_TRAINING_ROWS} labelled feedback rows with both Yes and No for Decision Tree."
        ),
    }
    model, X_arr, y = train_model(db, UserAccount, Ad, Gaze, Feedback)
    if model is not None:
        pre = model.named_steps["preprocess"]
        clf = model.named_steps["clf"]
        cat_names = list(
            pre.named_transformers_["cat"].get_feature_names_out(["gender", "category"])
        )
        feature_names = ["age", "gaze_time"] + cat_names

        info["ml_status"] = "Active (OneHotEncoder[gender, product_category] + DecisionTreeClassifier)"
        info["training_accuracy_diagnostic"] = float(accuracy_score(y, model.predict(X_arr)))
        info["training_roc_auc_diagnostic"] = float(
            roc_auc_score(y, model.predict_proba(X_arr)[:, 1])
        )
        info["decision_tree_rules"] = export_text(clf, feature_names=feature_names)
        info["metric_warning"] = (
            "Training diagnostics only. Use held-out users/sessions for research evaluation."
        )
    return info
