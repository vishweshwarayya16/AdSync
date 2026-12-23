import csv
import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from auth_utils import generate_otp, hash_password, send_otp_email, verify_password
from gaze_tracker import OpenCVMediaPipeTracker
from ml import (
    calculate_age,
    evaluate_model,
    predict_top_category_for_new_user,
    rank_ads,
)
from pricing import calculate_ad_pricing

engine = create_engine("sqlite:///./gazead.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Ad(Base):
    __tablename__ = "ads"
    id = Column(Integer, primary_key=True)
    ad_id = Column(String, unique=True, index=True)
    title = Column(String)
    description = Column(Text, default="")
    category = Column(String, index=True)
    image_url = Column(String, default="")
    target_url = Column(String, default="")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Gaze(Base):
    __tablename__ = "gaze_logs"
    id = Column(Integer, primary_key=True)
    user_id = Column(String, index=True)
    ad_id = Column(String, index=True)
    session_id = Column(String)
    gaze_seconds = Column(Float, default=0)
    gaze_count = Column(Integer, default=1)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True)
    user_id = Column(String, index=True)
    ad_id = Column(String, index=True)
    session_id = Column(String, index=True, default="")
    interested = Column(Integer)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Swap(Base):
    __tablename__ = "swaps"
    id = Column(Integer, primary_key=True)
    user_id = Column(String)
    session_id = Column(String)
    trigger_ad_id = Column(String)
    replacement_ids = Column(Text)


class LandmarkSample(Base):
    __tablename__ = "landmark_samples"
    id = Column(Integer, primary_key=True)
    user_id = Column(String, index=True)
    session_id = Column(String, index=True)
    quadrant = Column(String, index=True, default="")
    ad_id = Column(String, index=True, default="")
    screen_x = Column(Float)
    screen_y = Column(Float)
    norm_x = Column(Float)
    norm_y = Column(Float)
    screen_width = Column(Integer)
    screen_height = Column(Integer)
    left_iris_x = Column(Float)
    left_iris_y = Column(Float)
    right_iris_x = Column(Float)
    right_iris_y = Column(Float)
    nose_x = Column(Float)
    nose_y = Column(Float)
    head_yaw = Column(Float)
    head_pitch = Column(Float)
    landmarks_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class UserAccount(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    password_hash = Column(String)
    role = Column(String, default="user")
    gender = Column(String, default="")
    dob = Column(String, default="")
    interested_category = Column(String, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class OtpCode(Base):
    __tablename__ = "otp_codes"
    id = Column(Integer, primary_key=True)
    email = Column(String, index=True)
    purpose = Column(String, index=True)  # "register" or "reset"
    code = Column(String)
    verified = Column(Boolean, default=False)
    expires_at = Column(DateTime)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


Base.metadata.create_all(engine)

# Safely add new columns if migrating an existing SQLite DB
with engine.begin() as conn:
    cols = {
        row[1]
        for row in conn.execute(text("PRAGMA table_info(landmark_samples)")).fetchall()
    }
    if "quadrant" not in cols:
        conn.execute(text("ALTER TABLE landmark_samples ADD COLUMN quadrant TEXT DEFAULT ''"))
    if "ad_id" not in cols:
        conn.execute(text("ALTER TABLE landmark_samples ADD COLUMN ad_id TEXT DEFAULT ''"))

    fb_cols = {
        row[1]
        for row in conn.execute(text("PRAGMA table_info(feedback)")).fetchall()
    }
    if "session_id" not in fb_cols:
        conn.execute(text("ALTER TABLE feedback ADD COLUMN session_id TEXT DEFAULT ''"))

    gaze_cols = {
        row[1]
        for row in conn.execute(text("PRAGMA table_info(gaze_logs)")).fetchall()
    }
    if "gaze_count" not in gaze_cols:
        conn.execute(text("ALTER TABLE gaze_logs ADD COLUMN gaze_count INTEGER DEFAULT 1"))

    user_cols = {
        row[1]
        for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()
    }
    if "interested_category" not in user_cols:
        conn.execute(text("ALTER TABLE users ADD COLUMN interested_category TEXT DEFAULT ''"))


def seed_default_admin():
    db = SessionLocal()
    try:
        if not db.query(UserAccount).filter_by(role="admin").first():
            db.add(
                UserAccount(
                    username="admin",
                    email="admin@gazead.local",
                    password_hash=hash_password("admin123"),
                    role="admin",
                    gender="",
                    dob="",
                )
            )
            db.commit()
    finally:
        db.close()


seed_default_admin()


def save_landmark_sample(data: dict):
    db = SessionLocal()
    try:
        db.add(LandmarkSample(**data))
        db.commit()
    finally:
        db.close()


tracker = OpenCVMediaPipeTracker(on_sample=save_landmark_sample)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    tracker.stop()


UPLOADS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

app = FastAPI(title="AdSync API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


def dbdep():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class AdIn(BaseModel):
    ad_id: str
    title: str
    description: str = ""
    category: str
    image_url: str = ""
    target_url: str = ""
    is_active: bool = True


class GazeIn(BaseModel):
    user_id: str
    ad_id: str
    session_id: str
    gaze_seconds: float = Field(ge=0, le=3600)
    gaze_count: int = Field(default=1, ge=1, le=10000)


class FeedbackIn(BaseModel):
    user_id: str
    ad_id: str
    session_id: str = ""
    interested: int = Field(ge=0, le=1)


class RecommendIn(BaseModel):
    user_id: str
    exclude_ad_ids: list[str] = []
    count: int = 4
    trigger_category: str | None = None


class SwapIn(BaseModel):
    user_id: str
    session_id: str
    trigger_ad_id: str
    current_ad_ids: list[str]


class TrackerStartIn(BaseModel):
    user_id: str = "user-1"
    session_id: str = ""
    screen_width: int | None = None
    screen_height: int | None = None
    slot_ad_ids: list[str | None] | None = None


class TrackerSlotsIn(BaseModel):
    slot_ad_ids: list[str | None]


class LoginIn(BaseModel):
    username: str
    password: str


class SendOtpIn(BaseModel):
    email: str
    purpose: str  # "register" or "reset"


class VerifyOtpIn(BaseModel):
    email: str
    purpose: str
    otp: str


class RegisterIn(BaseModel):
    username: str
    email: str
    otp: str
    gender: str = ""
    dob: str = ""
    password: str
    confirm_password: str


class ResetPasswordIn(BaseModel):
    email: str
    otp: str
    new_password: str
    confirm_password: str


def addict(a):
    return {
        k: getattr(a, k)
        for k in ["ad_id", "title", "description", "category", "image_url", "target_url", "is_active"]
    }


def landmark_dict(s: LandmarkSample):
    return {
        "id": s.id,
        "user_id": s.user_id,
        "session_id": s.session_id,
        "quadrant": s.quadrant or "",
        "ad_id": s.ad_id or "",
        "screen_x": s.screen_x,
        "screen_y": s.screen_y,
        "norm_x": s.norm_x,
        "norm_y": s.norm_y,
        "screen_width": s.screen_width,
        "screen_height": s.screen_height,
        "left_iris": [s.left_iris_x, s.left_iris_y],
        "right_iris": [s.right_iris_x, s.right_iris_y],
        "nose": [s.nose_x, s.nose_y],
        "head_yaw": s.head_yaw,
        "head_pitch": s.head_pitch,
        "landmarks": json.loads(s.landmarks_json or "{}"),
        "created_at": s.created_at.isoformat() if s.created_at else None,
    }


def rank(db, user, exclude, count=4, category=None):
    return rank_ads(
        db, user, exclude, count, category, UserAccount, Ad, Gaze, Feedback
    )


@app.get("/")
def home():
    return {"status": "AdSync API running (OpenCV + MediaPipe enabled)"}


def _get_valid_otp(db: Session, email: str, purpose: str, otp: str):
    row = (
        db.query(OtpCode)
        .filter_by(email=email, purpose=purpose)
        .order_by(OtpCode.id.desc())
        .first()
    )
    if not row:
        return None
    exp = row.expires_at
    if exp and exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp and datetime.now(timezone.utc) > exp:
        return None
    if row.code != otp.strip():
        return None
    return row


@app.post("/auth/send-otp")
def auth_send_otp(x: SendOtpIn, db: Session = Depends(dbdep)):
    email = x.email.strip().lower()
    purpose = x.purpose.strip().lower()
    if not email or "@" not in email:
        raise HTTPException(400, "Please enter a valid email address.")
    if purpose not in {"register", "reset"}:
        raise HTTPException(400, "Invalid OTP purpose.")

    existing = db.query(UserAccount).filter(func.lower(UserAccount.email) == email).first()
    if purpose == "reset" and not existing:
        raise HTTPException(404, "Email is not registered.")
    if purpose == "register" and existing:
        raise HTTPException(409, "Email is already registered.")

    # Clear older OTPs for this email & purpose and create a fresh 6-digit code
    db.query(OtpCode).filter_by(email=email, purpose=purpose).delete()
    code = generate_otp()
    db.add(
        OtpCode(
            email=email,
            purpose=purpose,
            code=code,
            verified=False,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
        )
    )
    db.commit()

    try:
        sent_via_smtp, info = send_otp_email(email, code, purpose)
    except Exception as exc:
        raise HTTPException(500, f"Failed to send OTP email: {exc}")

    if sent_via_smtp:
        return {"sent": True, "message": f"OTP sent to {email}."}
    return {
        "sent": True,
        "dev_mode": True,
        "dev_otp": code,
        "message": f"SMTP not configured — Demo OTP for {email}: {code} (configure backend/.env for real email)",
    }


@app.post("/auth/verify-otp")
def auth_verify_otp(x: VerifyOtpIn, db: Session = Depends(dbdep)):
    email = x.email.strip().lower()
    purpose = x.purpose.strip().lower()
    row = _get_valid_otp(db, email, purpose, x.otp)
    if not row:
        raise HTTPException(400, "Invalid or expired OTP.")
    row.verified = True
    db.commit()
    return {"verified": True, "message": "OTP verified."}


@app.post("/auth/register")
def auth_register(x: RegisterIn, db: Session = Depends(dbdep)):
    username = x.username.strip()
    email = x.email.strip().lower()
    if not username or not email:
        raise HTTPException(400, "Username and email are required.")
    if len(x.password) < 4:
        raise HTTPException(400, "Password must be at least 4 characters.")
    if x.password != x.confirm_password:
        raise HTTPException(400, "Password and Confirm Password do not match.")

    if db.query(UserAccount).filter(func.lower(UserAccount.email) == email).first():
        raise HTTPException(409, "Email is already registered.")
    if db.query(UserAccount).filter(func.lower(UserAccount.username) == username.lower()).first():
        raise HTTPException(409, "Username is already taken.")

    otp_row = _get_valid_otp(db, email, "register", x.otp)
    if not otp_row:
        raise HTTPException(400, "Invalid or expired OTP. Please verify your email OTP first.")

    predicted_cat = predict_top_category_for_new_user(
        db, x.dob.strip(), x.gender.strip(), UserAccount, Ad, Gaze, Feedback
    )
    user = UserAccount(
        username=username,
        email=email,
        password_hash=hash_password(x.password),
        role="user",
        gender=x.gender.strip(),
        dob=x.dob.strip(),
        interested_category=predicted_cat,
    )
    db.add(user)
    db.query(OtpCode).filter_by(email=email, purpose="register").delete()
    db.commit()
    return {
        "registered": True,
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "predicted_interested_category": predicted_cat,
    }


@app.post("/auth/login")
def auth_login(x: LoginIn, db: Session = Depends(dbdep)):
    uname = x.username.strip()
    if not uname or not x.password:
        raise HTTPException(400, "Username and password are required.")
    user = (
        db.query(UserAccount)
        .filter(
            (func.lower(UserAccount.username) == uname.lower())
            | (func.lower(UserAccount.email) == uname.lower())
        )
        .first()
    )
    if not user or not verify_password(x.password, user.password_hash):
        raise HTTPException(401, "Invalid username or password.")
    return {
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "gender": user.gender,
        "dob": user.dob,
    }


@app.post("/auth/reset-password")
def auth_reset_password(x: ResetPasswordIn, db: Session = Depends(dbdep)):
    email = x.email.strip().lower()
    if len(x.new_password) < 4:
        raise HTTPException(400, "New password must be at least 4 characters.")
    if x.new_password != x.confirm_password:
        raise HTTPException(400, "New password and confirm password do not match.")

    user = db.query(UserAccount).filter(func.lower(UserAccount.email) == email).first()
    if not user:
        raise HTTPException(404, "Email is not registered.")

    otp_row = _get_valid_otp(db, email, "reset", x.otp)
    if not otp_row:
        raise HTTPException(400, "Invalid or expired OTP.")

    user.password_hash = hash_password(x.new_password)
    db.query(OtpCode).filter_by(email=email, purpose="reset").delete()
    db.commit()
    return {"reset": True, "message": "Password reset successful. Please log in."}


_last_session_num = 0


def next_session_id(db: Session) -> str:
    global _last_session_num
    max_num = _last_session_num
    for model in (Gaze, Feedback, Swap, LandmarkSample):
        for (sid,) in db.query(model.session_id).distinct().all():
            if sid and str(sid).strip().isdigit():
                val = int(str(sid).strip())
                if val > max_num:
                    max_num = val
    _last_session_num = max_num + 1
    return str(_last_session_num)


@app.post("/tracker/start")
def start_tracker(x: TrackerStartIn, db: Session = Depends(dbdep)):
    sid = (x.session_id or "").strip() or next_session_id(db)
    return tracker.start(
        x.user_id, sid, x.screen_width, x.screen_height, x.slot_ad_ids
    )


@app.post("/tracker/slots")
def update_tracker_slots(x: TrackerSlotsIn):
    return {"slot_ad_ids": tracker.set_slots(x.slot_ad_ids)}


@app.post("/tracker/stop")
def stop_tracker():
    return tracker.stop()


@app.post("/tracker/recenter")
def recenter_tracker():
    return tracker.recenter()


@app.get("/tracker/status")
def tracker_status():
    return tracker.get_status()


@app.get("/tracker/video")
def tracker_video():
    def frame_generator():
        while True:
            status = tracker.get_status()
            if not status["running"]:
                break
            jpg = tracker.get_latest_jpeg()
            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            time.sleep(0.05)

    return StreamingResponse(
        frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/landmarks")
def get_landmarks(user_id: str | None = None, limit: int = 50, db: Session = Depends(dbdep)):
    q = db.query(LandmarkSample)
    if user_id:
        q = q.filter_by(user_id=user_id)
    rows = q.order_by(LandmarkSample.id.desc()).limit(min(limit, 500)).all()
    total = q.count()
    return {"total": total, "samples": [landmark_dict(r) for r in rows]}


@app.get("/landmarks/export")
def export_landmarks(user_id: str | None = None, db: Session = Depends(dbdep)):
    q = db.query(LandmarkSample)
    if user_id:
        q = q.filter_by(user_id=user_id)
    rows = q.order_by(LandmarkSample.id.asc()).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "timestamp",
            "user_id",
            "session_id",
            "quadrant",
            "ad_id",
            "screen_x",
            "screen_y",
            "norm_x",
            "norm_y",
            "screen_width",
            "screen_height",
            "left_iris_x",
            "left_iris_y",
            "right_iris_x",
            "right_iris_y",
            "nose_x",
            "nose_y",
            "head_yaw",
            "head_pitch",
            "landmarks_json",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.created_at.isoformat() if r.created_at else "",
                r.user_id,
                r.session_id,
                r.quadrant or "",
                r.ad_id or "",
                r.screen_x,
                r.screen_y,
                r.norm_x,
                r.norm_y,
                r.screen_width,
                r.screen_height,
                r.left_iris_x,
                r.left_iris_y,
                r.right_iris_x,
                r.right_iris_y,
                r.nose_x,
                r.nose_y,
                r.head_yaw,
                r.head_pitch,
                r.landmarks_json,
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=user_landmarks_screen.csv"},
    )


@app.get("/ads")
def get_ads(active_only: bool = False, db: Session = Depends(dbdep)):
    q = db.query(Ad)
    if active_only:
        q = q.filter_by(is_active=True)
    return [addict(a) for a in q.order_by(Ad.id.desc()).all()]


@app.post("/ads")
def add_ad(x: AdIn, db: Session = Depends(dbdep)):
    if db.query(Ad).filter_by(ad_id=x.ad_id).first():
        raise HTTPException(409, "ad_id already exists")
    a = Ad(**x.model_dump())
    db.add(a)
    db.commit()
    return addict(a)


@app.post("/ads/upload")
async def upload_ad(
    title: str = Form(...),
    category: str = Form(...),
    image: UploadFile | None = File(None),
    db: Session = Depends(dbdep),
):
    title = title.strip()
    category = category.strip()
    if not title or not category:
        raise HTTPException(400, "Product name and category are required")

    # Auto-generate a clean sequential ad_id (ad-1, ad-2, ...)
    existing = {r[0] for r in db.query(Ad.ad_id).all()}
    n = len(existing) + 1
    while f"ad-{n}" in existing:
        n += 1
    ad_id = f"ad-{n}"

    image_url = ""
    if image and image.filename:
        ext = os.path.splitext(image.filename)[1].lower()
        if ext not in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
            ext = ".png"
        fname = f"{ad_id}_{uuid.uuid4().hex[:8]}{ext}"
        fpath = os.path.join(UPLOADS_DIR, fname)
        content = await image.read()
        with open(fpath, "wb") as out_file:
            out_file.write(content)
        image_url = f"http://127.0.0.1:8000/uploads/{fname}"

    a = Ad(
        ad_id=ad_id,
        title=title,
        description="",
        category=category,
        image_url=image_url,
        target_url="",
        is_active=True,
    )
    db.add(a)
    db.commit()
    return addict(a)


@app.put("/ads/{aid}")
def update_ad(aid: str, x: AdIn, db: Session = Depends(dbdep)):
    a = db.query(Ad).filter_by(ad_id=aid).first()
    if not a:
        raise HTTPException(404, "Ad not found")
    for k, v in x.model_dump().items():
        setattr(a, k, v)
    db.commit()
    return addict(a)


@app.delete("/ads/{aid}")
def delete_ad(aid: str, db: Session = Depends(dbdep)):
    a = db.query(Ad).filter_by(ad_id=aid).first()
    if not a:
        raise HTTPException(404, "Ad not found")
    db.delete(a)
    db.commit()
    return {"deleted": aid}


@app.post("/ads/bulk")
async def bulk(file: UploadFile = File(...), db: Session = Depends(dbdep)):
    reader = csv.DictReader(io.StringIO((await file.read()).decode("utf-8-sig")))
    added = skipped = 0
    for r in reader:
        aid = (r.get("ad_id") or "").strip()
        if not aid or db.query(Ad).filter_by(ad_id=aid).first():
            skipped += 1
            continue
        db.add(
            Ad(
                ad_id=aid,
                title=r.get("title", ""),
                description=r.get("description", ""),
                category=r.get("category", "General"),
                image_url=r.get("image_url", ""),
                target_url=r.get("target_url", ""),
                is_active=(r.get("is_active", "true").lower() not in ["false", "0", "no"]),
            )
        )
        added += 1
    db.commit()
    return {"added": added, "skipped": skipped}


@app.post("/gaze")
def gaze(x: GazeIn, db: Session = Depends(dbdep)):
    if not db.query(Ad).filter_by(ad_id=x.ad_id).first():
        raise HTTPException(404, "Unknown ad")
    db.add(Gaze(**x.model_dump()))
    db.commit()
    return {"saved": True}


def record_user_interested_category(db: Session, username: str, category: str):
    cat = (category or "").strip()
    if not cat or not username:
        return
    user = (
        db.query(UserAccount)
        .filter(func.lower(UserAccount.username) == username.strip().lower())
        .first()
    )
    if not user:
        return
    # Replace initial "(Predicted)" label with confirmed real interests once user clicks Yes
    existing = [
        c.strip()
        for c in (user.interested_category or "").split(",")
        if c.strip() and "(predicted)" not in c.lower()
    ]
    if cat.lower() not in {c.lower() for c in existing}:
        existing.append(cat)
        user.interested_category = ", ".join(existing)


@app.get("/admin/users")
def admin_users(db: Session = Depends(dbdep)):
    users = (
        db.query(UserAccount)
        .filter(UserAccount.role != "admin")
        .order_by(UserAccount.id.desc())
        .all()
    )
    return [
        {
            "username": u.username,
            "age": calculate_age(u.dob),
            "gender": u.gender or "—",
            "interested_category": u.interested_category or "—",
        }
        for u in users
    ]


@app.get("/admin/pricing")
def admin_pricing(db: Session = Depends(dbdep)):
    return calculate_ad_pricing(db, Ad, Gaze, Feedback)


@app.post("/feedback")
def feedback(x: FeedbackIn, db: Session = Depends(dbdep)):
    db.add(Feedback(**x.model_dump()))
    if x.interested == 1:
        ad_obj = db.query(Ad).filter_by(ad_id=x.ad_id).first()
        if ad_obj and ad_obj.category:
            record_user_interested_category(db, x.user_id, ad_obj.category)
    db.commit()
    return {"saved": True}


@app.post("/recommend")
def recommend(x: RecommendIn, db: Session = Depends(dbdep)):
    return {
        "ads": [
            addict(a)
            for a in rank(db, x.user_id, x.exclude_ad_ids, x.count, x.trigger_category)
        ]
    }


@app.post("/swap")
def swap(x: SwapIn, db: Session = Depends(dbdep)):
    trigger = db.query(Ad).filter_by(ad_id=x.trigger_ad_id).first()
    if not trigger:
        raise HTTPException(404, "Trigger ad missing")
    seen = {r.ad_id for r in db.query(Gaze).filter_by(user_id=x.user_id).all()}
    rejected = {
        r.ad_id for r in db.query(Feedback).filter_by(user_id=x.user_id, interested=0).all()
    }
    exclude = set(x.current_ad_ids) | seen | rejected | {x.trigger_ad_id}
    replacements = rank(db, x.user_id, exclude, 3, trigger.category)
    ids = [a.ad_id for a in replacements]
    db.add(
        Swap(
            user_id=x.user_id,
            session_id=x.session_id,
            trigger_ad_id=x.trigger_ad_id,
            replacement_ids=json.dumps(ids),
        )
    )
    db.commit()
    return {"replacements": [addict(a) for a in replacements]}


@app.get("/session/{session_id}/top-ad")
def session_top_ad(session_id: str, db: Session = Depends(dbdep)):
    rows = (
        db.query(Gaze.ad_id, func.sum(Gaze.gaze_seconds).label("total_secs"))
        .filter(Gaze.session_id == session_id)
        .group_by(Gaze.ad_id)
        .order_by(func.sum(Gaze.gaze_seconds).desc())
        .all()
    )
    for aid, total_secs in rows:
        ad_obj = db.query(Ad).filter_by(ad_id=aid).first()
        if ad_obj:
            return {"ad": addict(ad_obj), "gaze_time": round(float(total_secs or 0), 2)}
    return {"ad": None, "gaze_time": 0.0}


@app.get("/history/{user}")
def history(user: str, db: Session = Depends(dbdep)):
    gs = db.query(Gaze).filter_by(user_id=user).all()
    fs = db.query(Feedback).filter_by(user_id=user).all()
    lm_count = db.query(LandmarkSample).filter_by(user_id=user).count()
    return {
        "gaze_events": len(gs),
        "total_gaze_seconds": sum(g.gaze_seconds for g in gs),
        "feedback_count": len(fs),
        "yes_rate": sum(f.interested for f in fs) / len(fs) if fs else None,
        "landmark_samples": lm_count,
    }


@app.get("/evaluation")
def evaluation(db: Session = Depends(dbdep)):
    gs = db.query(Gaze).all()
    fs = db.query(Feedback).all()
    lm_count = db.query(LandmarkSample).count()
    result = {
        "gaze_events": len(gs),
        "feedback_rows": len(fs),
        "landmark_screen_samples": lm_count,
        "average_gaze_seconds": sum(g.gaze_seconds for g in gs) / len(gs) if gs else 0,
        "interested_yes_rate": sum(f.interested for f in fs) / len(fs) if fs else None,
    }
    result.update(evaluate_model(db, UserAccount, Ad, Gaze, Feedback))
    ad_map = {a.ad_id: a for a in db.query(Ad).all()}
    cat_gaze = {}
    total_gaze_all = 0.0
    for g in gs:
        ad_obj = ad_map.get(g.ad_id)
        cat_name = ad_obj.category if ad_obj and ad_obj.category else "General"
        secs = float(g.gaze_seconds or 0.0)
        cat_gaze[cat_name] = cat_gaze.get(cat_name, 0.0) + secs
        total_gaze_all += secs
    result["category_attention"] = [
        {
            "category": cat,
            "gaze_seconds": round(secs, 2),
            "share_pct": round((secs / total_gaze_all) * 100.0, 1) if total_gaze_all > 0 else 0.0,
        }
        for cat, secs in sorted(cat_gaze.items(), key=lambda x: x[1], reverse=True)
    ]
    fb_map = {}
    for f in fs:
        fb_sid = (f.session_id or "").strip()
        fb_map[(fb_sid, f.user_id, f.ad_id)] = "Yes" if f.interested == 1 else "No"

    summary = {}
    seen_keys = set()
    for g in gs:
        sid = (g.session_id or "").strip() or "—"
        key = (sid, g.user_id, g.ad_id)
        seen_keys.add(key)
        ad_obj = ad_map.get(g.ad_id)
        rec = summary.setdefault(
            key,
            {
                "session_id": sid,
                "user_id": g.user_id,
                "ad_id": g.ad_id,
                "product_name": ad_obj.title if ad_obj else g.ad_id,
                "product_category": ad_obj.category if ad_obj else "—",
                "gaze_time": 0.0,
                "gaze_count": 0,
                "interested": fb_map.get((sid, g.user_id, g.ad_id), "Not given"),
                "_order": 0,
            },
        )
        rec["gaze_time"] = round(rec["gaze_time"] + float(g.gaze_seconds or 0), 2)
        rec["gaze_count"] += int(g.gaze_count or 1)
        if g.id > rec["_order"]:
            rec["_order"] = g.id

    # Keep only the single most-viewed ad record per session
    best_per_session = {}
    for rec in summary.values():
        sid = rec["session_id"]
        prev = best_per_session.get(sid)
        if prev is None or (rec["gaze_time"], rec["gaze_count"]) > (
            prev["gaze_time"],
            prev["gaze_count"],
        ):
            best_per_session[sid] = rec

    records = sorted(
        best_per_session.values(),
        key=lambda r: (
            -(int(r["session_id"]) if r["session_id"].isdigit() else 0),
            -r["_order"],
            -r["gaze_time"],
            r["product_name"],
        ),
    )
    for r in records:
        r.pop("_order", None)
    result["records"] = records
    return result
