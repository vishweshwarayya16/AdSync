"""
AdSync Machine Learning Module (ml.py)
======================================
Two-stage Decision Tree architecture (honest separation of Cold-Start vs Live Gaze):

  Stage 1 — Cold-Start Category Model (Kaggle Customer Shopping Trends, ~3,900 rows):
    - Input Features (X): age, gender
    - Target Label (y):   Category (Clothing, Accessories, Footwear, Outerwear)
    - Used when a brand-new user registers (0 webcam history) to predict their
      initial interested category from real shopping demographics.

  Stage 2 — Live Gaze Interest Model (gazead.db):
    - Input Features (X): age, gaze_time (seconds), gender, product_category
    - Target Label (y):   interested (1 = Yes, 0 = No)
    - Trained on real webcam gaze duration + user Yes/No feedback so live
      eye-tracking drives ongoing ad ranking and adaptive swaps.
"""

from datetime import datetime, timezone
import csv
from pathlib import Path
import random

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sqlalchemy import func

MIN_TRAINING_ROWS = 4
DEFAULT_AGE = 25.0
SHOPPING_DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "shopping_trends.csv"
_SHOPPING_CACHE: tuple[list, list] | None = None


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


def _load_shopping_dataset() -> tuple[list, list]:
    """Load and cache (X=[age, gender], y=Category) from Kaggle shopping_trends.csv."""
    global _SHOPPING_CACHE
    if _SHOPPING_CACHE is not None:
        return _SHOPPING_CACHE
    if not SHOPPING_DATASET_PATH.exists():
        _SHOPPING_CACHE = ([], [])
        return _SHOPPING_CACHE

    X, y = [], []
    with SHOPPING_DATASET_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                age = float(r["Age"])
                gender = (r.get("Gender") or "").strip().lower()
                category = (r.get("Category") or "").strip()
            except (KeyError, TypeError, ValueError):
                continue
            if not gender or not category:
                continue
            X.append([age, gender])
            y.append(category)
    _SHOPPING_CACHE = (X, y)
    return _SHOPPING_CACHE


def _build_cold_start_pipeline(clf=None, scale_age: bool = False) -> Pipeline:
    num_trans = StandardScaler() if scale_age else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_trans, [0]),                           # age
            ("cat", OneHotEncoder(handle_unknown="ignore"), [1]),  # gender
        ]
    )
    if clf is None:
        clf = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
        )
    return Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])


def train_cold_start_model():
    """Train Decision Tree on [age, gender] -> Category from Kaggle shopping_trends.csv."""
    X, y = _load_shopping_dataset()
    if len(y) < MIN_TRAINING_ROWS or len(set(y)) < 2:
        return None, X, y
    model = _build_cold_start_pipeline()
    X_arr = np.array(X, dtype=object)
    model.fit(X_arr, y)
    return model, X_arr, y


def build_training_data(db, UserAccount, Ad, Gaze, Feedback):
    """Collect live gaze & feedback dataset (X, y) from gazead.db.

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


def _build_gaze_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", [0, 1]),                           # age, gaze_time
            ("cat", OneHotEncoder(handle_unknown="ignore"), [2, 3]),  # gender, product_category
        ]
    )
    return Pipeline(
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


def train_model(db, UserAccount, Ad, Gaze, Feedback):
    """Train Stage 2 Decision Tree on live [age, gaze_time, gender, product_category] -> interested."""
    X, y = build_training_data(db, UserAccount, Ad, Gaze, Feedback)
    if len(y) < MIN_TRAINING_ROWS or len(set(y)) < 2:
        return None, X, y

    model = _build_gaze_pipeline()
    X_arr = np.array(X, dtype=object)
    model.fit(X_arr, y)
    return model, X_arr, y


def predict_categories_for_user(db, age: float, gender: str, UserAccount, Ad, Gaze, Feedback):
    """Predict interest probability for active categories given (age, gender).

    Uses Stage 1 Cold-Start Decision Tree (Kaggle shopping_trends.csv: age + gender -> Category)
    and blends with Stage 2 Live Gaze Decision Tree when live feedback exists in gazead.db.
    """
    cold_model, _, _ = train_cold_start_model()
    gaze_model, _, _ = train_model(db, UserAccount, Ad, Gaze, Feedback)
    active_ads = db.query(Ad).filter_by(is_active=True).all()

    categories: dict[str, str] = {}
    for a in active_ads:
        cat = (a.category or "").strip()
        if cat and cat.lower() not in categories:
            categories[cat.lower()] = cat

    norm_gender = (gender or "unknown").strip().lower() or "unknown"
    age_val = float(age if age is not None else DEFAULT_AGE)

    # Get Stage 1 Cold-Start class probabilities from Kaggle shopping_trends.csv
    cold_probs: dict[str, float] = {}
    if cold_model is not None:
        probs = cold_model.predict_proba(np.array([[age_val, norm_gender]], dtype=object))[0]
        for cls_name, p in zip(cold_model.named_steps["clf"].classes_, probs):
            cold_probs[cls_name.strip().lower()] = float(p)

    # If no active ads in DB yet, still return Stage 1 predictions
    if not categories:
        preds = [
            {"category": k.title(), "probability": round(v, 4)}
            for k, v in cold_probs.items()
        ]
        preds.sort(key=lambda item: item["probability"], reverse=True)
        return preds

    predictions = []
    for cat_lower, cat_display in categories.items():
        avg_gaze = _average_category_gaze_time(db, cat_display, Ad, Gaze, username=None)
        cold_p = cold_probs.get(cat_lower)

        if gaze_model is not None:
            row = np.array([[age_val, avg_gaze, norm_gender, cat_lower]], dtype=object)
            gaze_p = float(gaze_model.predict_proba(row)[0][1])
            prob = 0.7 * gaze_p + 0.3 * cold_p if cold_p is not None else gaze_p
        elif cold_p is not None:
            prob = cold_p
        else:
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

    # Fallback / adaptive swap ranking with Stage 2 Live Gaze Decision Tree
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
    """Return two-stage ML metadata, 80/20 test metrics, feature importance, and rules."""
    cold_model, X_cold, y_cold = train_cold_start_model()
    gaze_model, X_live, y_live = train_model(db, UserAccount, Ad, Gaze, Feedback)

    info = {
        "ml_model": "Two-Stage DecisionTreeClassifier",
        "ml_features": ["age", "gender", "gaze_time", "product_category"],
        "ml_target": "Category (Cold-Start) / interested (Live Gaze)",
        "dataset_source": (
            "Kaggle Customer Shopping Trends (shopping_trends.csv) + Live GazeAd DB"
            if SHOPPING_DATASET_PATH.exists()
            else "Live GazeAd DB only"
        ),
        "kaggle_rows": len(y_cold),
        "live_feedback_rows": len(y_live),
        "total_training_rows": len(y_cold) + len(y_live),
        "ml_status": "Cold-Start Active (Kaggle Shopping Trends)"
        if cold_model is not None
        else f"Need at least {MIN_TRAINING_ROWS} mixed rows.",
    }

    # Evaluate Stage 1 Cold-Start Model (Age + Gender -> Category on shopping_trends.csv)
    if cold_model is not None:
        pre = cold_model.named_steps["preprocess"]
        clf = cold_model.named_steps["clf"]
        cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(["gender"]))
        feature_names = ["age"] + cat_names

        raw_imp = clf.feature_importances_
        age_imp = float(raw_imp[0]) if len(raw_imp) > 0 else 0.0
        gender_imp = float(sum(raw_imp[1:])) if len(raw_imp) > 1 else 0.0
        info["feature_importance"] = [
            {"feature": k, "importance": round(v * 100.0, 1)}
            for k, v in sorted(
                {"age": age_imp, "gender": gender_imp}.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        ]
        info["decision_tree_rules"] = export_text(clf, feature_names=feature_names)

        if len(y_cold) >= 20:
            X_train, X_test, y_train, y_test = train_test_split(
                X_cold, y_cold, test_size=0.2, random_state=42, stratify=y_cold
            )
            candidates = [
                ("Decision Tree (Cold-Start)", _build_cold_start_pipeline(), X_train, X_test),
                (
                    "Random Forest",
                    _build_cold_start_pipeline(
                        RandomForestClassifier(
                            n_estimators=100,
                            max_depth=6,
                            random_state=42,
                        )
                    ),
                    X_train,
                    X_test,
                ),
                (
                    "Logistic Regression",
                    _build_cold_start_pipeline(
                        LogisticRegression(
                            max_iter=500,
                            random_state=42,
                        ),
                        scale_age=True,
                    ),
                    X_train,
                    X_test,
                ),
            ]
            comparison = []
            for label, pipe, xtr, xte in candidates:
                pipe.fit(xtr, y_train)
                pred = pipe.predict(xte)
                prob = pipe.predict_proba(xte)
                acc = float(accuracy_score(y_test, pred))
                prec = float(precision_score(y_test, pred, average="weighted", zero_division=0))
                rec = float(recall_score(y_test, pred, average="weighted", zero_division=0))
                f1 = float(f1_score(y_test, pred, average="weighted", zero_division=0))
                auc = float(roc_auc_score(y_test, prob, multi_class="ovr", average="weighted"))
                comparison.append(
                    {
                        "model": label,
                        "accuracy": round(acc * 100, 1),
                        "precision": round(prec * 100, 1),
                        "recall": round(rec * 100, 1),
                        "f1": round(f1 * 100, 1),
                        "roc_auc": round(auc * 100, 1),
                    }
                )
            info["test_split"] = f"80/20 stratified ({len(y_train)} train / {len(y_test)} test)"
            info["test_accuracy"] = round(comparison[0]["accuracy"] / 100.0, 4)
            info["test_precision"] = round(comparison[0]["precision"] / 100.0, 4)
            info["test_recall"] = round(comparison[0]["recall"] / 100.0, 4)
            info["test_f1"] = round(comparison[0]["f1"] / 100.0, 4)
            info["test_roc_auc"] = round(comparison[0]["roc_auc"] / 100.0, 4)
            info["model_comparison"] = comparison

    # If Stage 2 Live Gaze Model is also trained, include its status & live feature importance
    if gaze_model is not None:
        info["ml_status"] = "Active (Cold-Start Shopping Trends + Live Gaze Decision Tree)"
        info["live_training_accuracy"] = round(
            float(accuracy_score(y_live, gaze_model.predict(X_live))), 4
        )
        g_pre = gaze_model.named_steps["preprocess"]
        g_clf = gaze_model.named_steps["clf"]
        g_cat_names = list(
            g_pre.named_transformers_["cat"].get_feature_names_out(["gender", "category"])
        )
        g_raw = g_clf.feature_importances_
        grouped = {
            "age": float(g_raw[0]) if len(g_raw) > 0 else 0.0,
            "gaze_time": float(g_raw[1]) if len(g_raw) > 1 else 0.0,
            "gender": 0.0,
            "product_category": 0.0,
        }
        for idx, name in enumerate(g_cat_names, start=2):
            if idx >= len(g_raw):
                break
            if name.startswith("gender_"):
                grouped["gender"] += float(g_raw[idx])
            elif name.startswith("category_"):
                grouped["product_category"] += float(g_raw[idx])
        info["feature_importance"] = [
            {"feature": k, "importance": round(v * 100.0, 1)}
            for k, v in sorted(grouped.items(), key=lambda x: x[1], reverse=True)
        ]

    return info
