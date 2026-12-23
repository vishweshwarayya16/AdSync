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
import csv
import hashlib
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
KAGGLE_DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "advertising.csv"
DEFAULT_CATEGORIES = ["fitness", "dress", "electronics", "fashion", "home"]
_KAGGLE_RAW_CACHE: list[dict] | None = None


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


def _load_kaggle_raw_rows() -> list[dict]:
    """Load and cache raw rows from the Kaggle Ad Click Prediction dataset (advertising.csv)."""
    global _KAGGLE_RAW_CACHE
    if _KAGGLE_RAW_CACHE is not None:
        return _KAGGLE_RAW_CACHE
    if not KAGGLE_DATASET_PATH.exists():
        _KAGGLE_RAW_CACHE = []
        return _KAGGLE_RAW_CACHE

    rows = []
    with KAGGLE_DATASET_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                age = float(r["Age"])
                time_on_site = float(r["Daily Time Spent on Site"])
                male_flag = int(float(r["Male"]))
                clicked = int(float(r["Clicked on Ad"]))
                topic = (r.get("Ad Topic Line") or "").strip()
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(
                {
                    "age": age,
                    "gaze_time": round((time_on_site / 95.0) * 20.0, 2),
                    "gender": "male" if male_flag == 1 else "female",
                    "topic": topic,
                    "interested": 1 if clicked == 1 else 0,
                }
            )
    _KAGGLE_RAW_CACHE = rows
    return _KAGGLE_RAW_CACHE


def _map_topic_to_category(topic: str, categories: list[str]) -> str:
    """Deterministically map a Kaggle Ad Topic Line into one of the active AdSync categories."""
    if not categories:
        categories = DEFAULT_CATEGORIES
    digest = hashlib.md5((topic or "general").encode("utf-8")).hexdigest()
    idx = int(digest, 16) % len(categories)
    return categories[idx]


def build_training_data(db, UserAccount, Ad, Gaze, Feedback):
    """Collect training dataset (X, y, sample_weights, counts) from Kaggle pre-training + live DB.

    Each row in X is: [age, gaze_time, gender, product_category]
    Each value in y is: interested (1 = Yes, 0 = No)
    """
    ad_objs = db.query(Ad).all()
    ad_map = {a.ad_id: a for a in ad_objs}
    active_cats = sorted(
        {
            (a.category or "").strip().lower()
            for a in ad_objs
            if getattr(a, "is_active", True) and (a.category or "").strip()
        }
    )
    if not active_cats:
        active_cats = list(DEFAULT_CATEGORIES)

    X, y, weights = [], [], []

    # 1. Pre-training rows from Kaggle advertising.csv (weight 1.0 each)
    kaggle_rows = _load_kaggle_raw_rows()
    for r in kaggle_rows:
        cat = _map_topic_to_category(r["topic"], active_cats)
        X.append([r["age"], r["gaze_time"], r["gender"], cat])
        y.append(r["interested"])
        weights.append(1.0)

    # 2. Live user gaze + feedback rows from gazead.db (higher weight 5.0 so live users steer personalization)
    feedback_rows = db.query(Feedback).all()
    user_cache: dict[str, tuple[float, str]] = {}
    live_count = 0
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
        weights.append(5.0)
        live_count += 1

    meta = {"kaggle_rows": len(kaggle_rows), "live_feedback_rows": live_count}
    return X, y, weights, meta


def _build_pipeline() -> Pipeline:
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
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train_model(db, UserAccount, Ad, Gaze, Feedback):
    """Train a Decision Tree on [age, gaze_time, gender, product_category] -> interested.

    Returns (model, X_array, y, weights, meta) or (None, X, y, weights, meta) if insufficient data.
    """
    X, y, weights, meta = build_training_data(db, UserAccount, Ad, Gaze, Feedback)
    if len(y) < MIN_TRAINING_ROWS or len(set(y)) < 2:
        return None, X, y, weights, meta

    model = _build_pipeline()
    X_arr = np.array(X, dtype=object)
    w_arr = np.array(weights, dtype=float)
    model.fit(X_arr, y, clf__sample_weight=w_arr)
    return model, X_arr, y, w_arr, meta


def predict_categories_for_user(db, age: float, gender: str, UserAccount, Ad, Gaze, Feedback):
    """Predict interest probability for every active product category given (age, gender).
    Uses existing users' average gaze_time per category so it works for brand-new users.

    Returns list of dicts sorted by highest predicted probability:
      [{"category": "Fitness", "probability": 0.87}, ...]
    """
    model, _, _, _, _ = train_model(db, UserAccount, Ad, Gaze, Feedback)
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
    model, _, _, _, _ = train_model(db, UserAccount, Ad, Gaze, Feedback)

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
    """Return ML metadata, learned Decision Tree rules, and 80/20 held-out test metrics."""
    info = {
        "ml_model": "DecisionTreeClassifier",
        "ml_features": ["age", "gaze_time", "gender", "product_category"],
        "ml_target": "interested",
        "dataset_source": (
            "Kaggle Ad Click Prediction (advertising.csv) + Live GazeAd DB"
            if KAGGLE_DATASET_PATH.exists()
            else "Live GazeAd DB only"
        ),
        "ml_status": (
            f"Need at least {MIN_TRAINING_ROWS} labelled feedback rows with both Yes and No for Decision Tree."
        ),
    }
    model, X_arr, y, w_arr, meta = train_model(db, UserAccount, Ad, Gaze, Feedback)
    info.update(meta)
    info["total_training_rows"] = len(y)

    if model is not None:
        pre = model.named_steps["preprocess"]
        clf = model.named_steps["clf"]
        cat_names = list(
            pre.named_transformers_["cat"].get_feature_names_out(["gender", "category"])
        )
        feature_names = ["age", "gaze_time"] + cat_names

        info["ml_status"] = "Active (OneHotEncoder[gender, product_category] + DecisionTreeClassifier)"
        info["training_accuracy_diagnostic"] = round(float(accuracy_score(y, model.predict(X_arr))), 4)
        info["training_roc_auc_diagnostic"] = round(
            float(roc_auc_score(y, model.predict_proba(X_arr)[:, 1])), 4
        )
        info["decision_tree_rules"] = export_text(clf, feature_names=feature_names)

        # Feature importance grouped by the 4 human-readable features
        raw_imp = clf.feature_importances_
        grouped_imp = {
            "age": float(raw_imp[0]) if len(raw_imp) > 0 else 0.0,
            "gaze_time": float(raw_imp[1]) if len(raw_imp) > 1 else 0.0,
            "gender": 0.0,
            "product_category": 0.0,
        }
        for idx, name in enumerate(cat_names, start=2):
            if idx >= len(raw_imp):
                break
            if name.startswith("gender_"):
                grouped_imp["gender"] += float(raw_imp[idx])
            elif name.startswith("category_"):
                grouped_imp["product_category"] += float(raw_imp[idx])
        info["feature_importance"] = [
            {"feature": k, "importance": round(v * 100.0, 1)}
            for k, v in sorted(grouped_imp.items(), key=lambda x: x[1], reverse=True)
        ]

        # Real 80/20 stratified train-test evaluation + 3-model comparison
        if len(y) >= 20:
            X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
                X_arr, y, w_arr, test_size=0.2, random_state=42, stratify=y
            )
            eval_pipe = _build_pipeline()
            eval_pipe.fit(X_train, y_train, clf__sample_weight=w_train)
            y_pred = eval_pipe.predict(X_test)
            y_prob = eval_pipe.predict_proba(X_test)[:, 1]
            info["test_split"] = f"80/20 stratified ({len(y_train)} train / {len(y_test)} test)"
            info["test_accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
            info["test_precision"] = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
            info["test_recall"] = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
            info["test_f1"] = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
            info["test_roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)

            candidates = [
                ("Decision Tree (Active)", eval_pipe, True),
                (
                    "Random Forest",
                    Pipeline(
                        steps=[
                            (
                                "preprocess",
                                ColumnTransformer(
                                    transformers=[
                                        ("num", "passthrough", [0, 1]),
                                        ("cat", OneHotEncoder(handle_unknown="ignore"), [2, 3]),
                                    ]
                                ),
                            ),
                            (
                                "clf",
                                RandomForestClassifier(
                                    n_estimators=100,
                                    max_depth=6,
                                    class_weight="balanced",
                                    random_state=42,
                                ),
                            ),
                        ]
                    ),
                    False,
                ),
                (
                    "Logistic Regression",
                    Pipeline(
                        steps=[
                            (
                                "preprocess",
                                ColumnTransformer(
                                    transformers=[
                                        ("num", StandardScaler(), [0, 1]),
                                        ("cat", OneHotEncoder(handle_unknown="ignore"), [2, 3]),
                                    ]
                                ),
                            ),
                            (
                                "clf",
                                LogisticRegression(
                                    max_iter=500,
                                    class_weight="balanced",
                                    random_state=42,
                                ),
                            ),
                        ]
                    ),
                    False,
                ),
            ]
            comparison = []
            for label, pipe, already_fit in candidates:
                if not already_fit:
                    pipe.fit(X_train, y_train, clf__sample_weight=w_train)
                pred = pipe.predict(X_test)
                prob = pipe.predict_proba(X_test)[:, 1]
                comparison.append(
                    {
                        "model": label,
                        "accuracy": round(float(accuracy_score(y_test, pred)) * 100, 1),
                        "precision": round(float(precision_score(y_test, pred, zero_division=0)) * 100, 1),
                        "recall": round(float(recall_score(y_test, pred, zero_division=0)) * 100, 1),
                        "f1": round(float(f1_score(y_test, pred, zero_division=0)) * 100, 1),
                        "roc_auc": round(float(roc_auc_score(y_test, prob)) * 100, 1),
                    }
                )
            info["model_comparison"] = comparison

    return info
