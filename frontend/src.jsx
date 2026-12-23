import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const API = 'http://127.0.0.1:8000';
const DWELL_TARGET_SECONDS = 4;

const req = async (p, o = {}) => {
  const r = await fetch(API + p, o);
  if (!r.ok) {
    const text = await r.text();
    try {
      const j = JSON.parse(text);
      throw Error(j.detail || text);
    } catch (err) {
      if (err instanceof SyntaxError) throw Error(text);
      throw err;
    }
  }
  return r.json();
};

const post = (x) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(x),
});

function App() {
  const [page, setPage] = useState('Login');
  const [authUser, setAuthUser] = useState(null);

  // Login form state
  const [loginUsername, setLoginUsername] = useState('');
  const [loginPassword, setLoginPassword] = useState('');

  // Forgot Password form state
  const [fpEmail, setFpEmail] = useState('');
  const [fpOtp, setFpOtp] = useState('');
  const [fpOtpSent, setFpOtpSent] = useState(false);
  const [fpOtpVerified, setFpOtpVerified] = useState(false);
  const [fpNewPass, setFpNewPass] = useState('');
  const [fpConfirmPass, setFpConfirmPass] = useState('');

  // Register form state
  const [regUsername, setRegUsername] = useState('');
  const [regEmail, setRegEmail] = useState('');
  const [regOtp, setRegOtp] = useState('');
  const [regOtpSent, setRegOtpSent] = useState(false);
  const [regOtpVerified, setRegOtpVerified] = useState(false);
  const [regGender, setRegGender] = useState('');
  const [regDob, setRegDob] = useState('');
  const [regPass, setRegPass] = useState('');
  const [regConfirmPass, setRegConfirmPass] = useState('');

  // AdSync app state
  const [ads, setAds] = useState([]);
  const [slots, setSlots] = useState([null, null, null, null]);
  const [uid, setUid] = useState('user-1');
  const [msg, setMsg] = useState('');
  const [feedback, setFeedback] = useState(null);
  const [evalRows, setEvalRows] = useState([]);
  const [evalMeta, setEvalMeta] = useState(null);
  const [adminUsers, setAdminUsers] = useState([]);
  const [pricingData, setPricingData] = useState(null);
  const [tracking, setTracking] = useState(false);
  const [activeQuad, setActiveQuad] = useState(null);

  const session = useRef('');
  const slotsRef = useRef(slots);
  slotsRef.current = slots;
  const g = useRef({ quad: null, ad: null, adObj: null, secs: 0, last: 0, swap: 0 });
  const sessionStats = useRef({});

  async function load() {
    setAds(await req('/ads'));
  }

  async function syncSlotsToTracker(slotList) {
    const ids = [0, 1, 2, 3].map((i) => slotList[i]?.ad_id || null);
    try {
      await req('/tracker/slots', post({ slot_ad_ids: ids }));
    } catch {}
  }

  async function initial(currentUid = uid) {
    const x = await req('/recommend', post({ user_id: currentUid, count: 4 }));
    const filled = [0, 1, 2, 3].map((i) => x.ads[i] || null);
    setSlots(filled);
    syncSlotsToTracker(filled);
  }

  useEffect(() => {
    load().catch((e) => setMsg(e.message));
  }, []);

  useEffect(() => {
    if (page === 'User' && ads.length) {
      initial(uid).catch((e) => setMsg(e.message));
    }
  }, [page, uid, ads.length]);

  useEffect(() => {
    return () => {
      fetch(API + '/tracker/stop', { method: 'POST' }).catch(() => {});
    };
  }, []);

  function recordGlanceInMemory(adId, adObj, secs) {
    if (!adId || secs < 0.2) return;
    const prev = sessionStats.current[adId] || {
      ad: adObj,
      gaze_time: 0,
      gaze_count: 0,
    };
    prev.ad = adObj || prev.ad;
    prev.gaze_time = Math.round((prev.gaze_time + Math.min(secs, 60)) * 100) / 100;
    prev.gaze_count += 1;
    sessionStats.current[adId] = prev;
  }

  async function stopTrackerQuietly() {
    const v = g.current;
    if (v.ad && v.secs >= 0.2) {
      recordGlanceInMemory(v.ad, v.adObj, v.secs);
    }

    let topEntry = null;
    for (const [adId, stats] of Object.entries(sessionStats.current)) {
      if (!topEntry || stats.gaze_time > topEntry.gaze_time) {
        topEntry = { ad_id: adId, ...stats };
      }
    }

    if (topEntry && session.current) {
      try {
        await req(
          '/gaze',
          post({
            user_id: uid,
            ad_id: topEntry.ad_id,
            session_id: session.current,
            gaze_seconds: topEntry.gaze_time,
            gaze_count: topEntry.gaze_count,
          })
        );
      } catch {}
    }

    setTracking(false);
    setActiveQuad(null);
    g.current = { quad: null, ad: null, adObj: null, secs: 0, last: 0, swap: 0 };
    sessionStats.current = {};
    try {
      await req('/tracker/stop', { method: 'POST' });
    } catch {}
    return topEntry;
  }

  async function swap(adId, quadIdx) {
    const currentIds = slotsRef.current.filter(Boolean).map((a) => a.ad_id);
    const x = await req(
      '/swap',
      post({
        user_id: uid,
        session_id: session.current,
        trigger_ad_id: adId,
        current_ad_ids: currentIds,
      })
    );
    let n = 0;
    const nextSlots = slotsRef.current.map((a, i) =>
      i === quadIdx ? a : x.replacements[n++] || a
    );
    setSlots(nextSlots);
    syncSlotsToTracker(nextSlots);
    setMsg('Ads adapted based on your attention.');
  }

  // Poll backend 4-quadrant gaze classification and count dwell time for that corner's ad
  useEffect(() => {
    if (!tracking || page !== 'User') return;
    let active = true;

    const timer = setInterval(async () => {
      if (!active || document.visibilityState !== 'visible') return;
      try {
        const d = await req('/tracker/status');
        if (!active) return;

        if (d.error) {
          setMsg('Camera error: ' + d.error);
          setTracking(false);
          return;
        }
        if (!d.running) {
          setTracking(false);
          return;
        }
        if (
          !d.face_detected ||
          d.quadrant_index === null ||
          d.quadrant_index === undefined
        ) {
          setActiveQuad(null);
          return;
        }

        const qIdx = d.quadrant_index;
        setActiveQuad(qIdx);
        const adObj = slotsRef.current[qIdx];
        const adId = adObj?.ad_id || null;

        const now = Date.now();
        const v = g.current;
        if (qIdx === v.quad && adId && adId === v.ad) {
          v.secs += Math.min((now - v.last) / 1000, 0.35);
        } else {
          if (v.ad && v.secs >= 0.2) {
            recordGlanceInMemory(v.ad, v.adObj, v.secs);
          }
          v.quad = qIdx;
          v.ad = adId;
          v.adObj = adObj;
          v.secs = 0;
        }
        v.last = now;

        if (adId && v.secs >= DWELL_TARGET_SECONDS && now - v.swap >= 6000) {
          v.swap = now;
          recordGlanceInMemory(adId, adObj, v.secs);
          swap(adId, qIdx).catch((e) => setMsg(e.message));
          v.secs = 0;
        }
      } catch (e) {
        setMsg(e.message);
      }
    }, 120);

    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [tracking, page, uid]);

  // --- Auth handlers ---

  function goToLogin(notice = '') {
    setPage('Login');
    setMsg(notice);
    setLoginPassword('');
  }

  function goToForgotPassword() {
    setMsg('');
    setFpEmail('');
    setFpOtp('');
    setFpOtpSent(false);
    setFpOtpVerified(false);
    setFpNewPass('');
    setFpConfirmPass('');
    setPage('ForgotPassword');
  }

  function goToRegister() {
    setMsg('');
    setRegUsername('');
    setRegEmail('');
    setRegOtp('');
    setRegOtpSent(false);
    setRegOtpVerified(false);
    setRegGender('');
    setRegDob('');
    setRegPass('');
    setRegConfirmPass('');
    setPage('Register');
  }

  async function handleLogin(e) {
    e.preventDefault();
    setMsg('');
    try {
      const user = await req(
        '/auth/login',
        post({ username: loginUsername, password: loginPassword })
      );
      setAuthUser(user);
      setLoginPassword('');
      if (user.role === 'admin') {
        setPage('Admin');
        load().catch((err) => setMsg(err.message));
      } else {
        setUid(user.username);
        setPage('User');
        load().catch((err) => setMsg(err.message));
      }
    } catch (err) {
      setMsg(err.message);
    }
  }

  async function handleLogout() {
    if (tracking) await stopTrackerQuietly();
    setAuthUser(null);
    setFeedback(null);
    setLoginUsername('');
    setLoginPassword('');
    setPage('Login');
    setMsg('Logged out.');
  }

  async function handleSendResetOtp() {
    if (!fpEmail.trim()) {
      setMsg('Please enter your registered email address.');
      return;
    }
    try {
      const res = await req(
        '/auth/send-otp',
        post({ email: fpEmail, purpose: 'reset' })
      );
      setFpOtpSent(true);
      setFpOtpVerified(false);
      setMsg(res.message);
    } catch (err) {
      setMsg(err.message);
    }
  }

  async function handleVerifyResetOtp() {
    if (!fpEmail.trim() || !fpOtp.trim()) {
      setMsg('Please enter both email and OTP.');
      return;
    }
    try {
      await req(
        '/auth/verify-otp',
        post({ email: fpEmail, purpose: 'reset', otp: fpOtp })
      );
      setFpOtpVerified(true);
      setMsg('OTP matched! You can now set your new password.');
    } catch (err) {
      setFpOtpVerified(false);
      setMsg(err.message);
    }
  }

  async function handleResetPassword(e) {
    e.preventDefault();
    if (fpNewPass !== fpConfirmPass) {
      setMsg('New password and Confirm password do not match.');
      return;
    }
    try {
      const res = await req(
        '/auth/reset-password',
        post({
          email: fpEmail,
          otp: fpOtp,
          new_password: fpNewPass,
          confirm_password: fpConfirmPass,
        })
      );
      goToLogin(res.message || 'Password reset successful. Please log in.');
    } catch (err) {
      setMsg(err.message);
    }
  }

  async function handleSendRegisterOtp() {
    if (!regEmail.trim()) {
      setMsg('Please enter your email address first.');
      return;
    }
    try {
      const res = await req(
        '/auth/send-otp',
        post({ email: regEmail, purpose: 'register' })
      );
      setRegOtpSent(true);
      setRegOtpVerified(false);
      setMsg(res.message);
    } catch (err) {
      setMsg(err.message);
    }
  }

  async function handleVerifyRegisterOtp() {
    if (!regEmail.trim() || !regOtp.trim()) {
      setMsg('Please enter your email and OTP.');
      return;
    }
    try {
      await req(
        '/auth/verify-otp',
        post({ email: regEmail, purpose: 'register', otp: regOtp })
      );
      setRegOtpVerified(true);
      setMsg('Email OTP verified!');
    } catch (err) {
      setRegOtpVerified(false);
      setMsg(err.message);
    }
  }

  async function handleRegister(e) {
    e.preventDefault();
    if (!regOtpVerified) {
      setMsg('Please verify your email OTP before registering.');
      return;
    }
    if (regPass !== regConfirmPass) {
      setMsg('Password and Confirm Password do not match.');
      return;
    }
    try {
      await req(
        '/auth/register',
        post({
          username: regUsername,
          email: regEmail,
          otp: regOtp,
          gender: regGender,
          dob: regDob,
          password: regPass,
          confirm_password: regConfirmPass,
        })
      );
      setLoginUsername(regUsername);
      goToLogin('Registration successful! Please log in with your username and password.');
    } catch (err) {
      setMsg(err.message);
    }
  }

  // --- Tracker & Ad handlers ---

  async function start() {
    try {
      g.current = { quad: null, ad: null, adObj: null, secs: 0, last: 0, swap: 0 };
      sessionStats.current = {};

      const slotIds = [0, 1, 2, 3].map((i) => slotsRef.current[i]?.ad_id || null);
      const res = await req(
        '/tracker/start',
        post({
          user_id: uid,
          session_id: '',
          screen_width: window.innerWidth,
          screen_height: window.innerHeight,
          slot_ad_ids: slotIds,
        })
      );
      if (res.error) {
        setMsg('Camera error: ' + res.error);
        return;
      }
      session.current = res.session_id;
      setTracking(true);
      setMsg(`Session ${res.session_id} started.`);
    } catch (e) {
      setMsg(e.message);
    }
  }

  async function stop() {
    const endedId = session.current;
    const topEntry = await stopTrackerQuietly();
    setMsg(endedId ? `Session ${endedId} ended.` : 'Tracking stopped.');
    if (endedId && topEntry?.ad) {
      setFeedback({
        ...topEntry.ad,
        gaze_time: topEntry.gaze_time,
        session_id: endedId,
      });
    }
  }

  async function recenter() {
    try {
      await req('/tracker/recenter', { method: 'POST' });
      setMsg('Gaze recentered.');
    } catch (e) {
      setMsg(e.message);
    }
  }

  async function submit(v) {
    await req(
      '/feedback',
      post({
        user_id: uid,
        ad_id: feedback.ad_id,
        session_id: feedback.session_id || session.current || '',
        interested: v,
      })
    );
    setFeedback(null);
    setMsg(
      'Feedback saved for session ' + (feedback.session_id || session.current || '')
    );
  }

  function openFeedback() {
    const activeAd =
      g.current.quad !== null ? slots[g.current.quad] : slots.find(Boolean);
    if (activeAd) setFeedback({ ...activeAd, session_id: session.current || '' });
  }

  function openAdmin() {
    if (tracking) stopTrackerQuietly();
    setMsg('');
    setPage('Admin');
    load().catch((e) => setMsg(e.message));
  }

  function openEvaluation() {
    if (tracking) stopTrackerQuietly();
    setMsg('');
    setPage('Evaluation');
    req('/evaluation')
      .then((res) => {
        setEvalRows(res.records || []);
        setEvalMeta(res);
      })
      .catch((e) => setMsg(e.message));
  }

  function openAdminUsers() {
    if (tracking) stopTrackerQuietly();
    setMsg('');
    setPage('AdminUsers');
    req('/admin/users')
      .then(setAdminUsers)
      .catch((e) => setMsg(e.message));
  }

  function openAdminPricing() {
    if (tracking) stopTrackerQuietly();
    setMsg('');
    setPage('AdminPricing');
    req('/admin/pricing')
      .then(setPricingData)
      .catch((e) => setMsg(e.message));
  }

  async function add(e) {
    e.preventDefault();
    const f = e.target;
    const fd = new FormData(f);
    try {
      await req('/ads/upload', {
        method: 'POST',
        body: fd,
      });
      f.reset();
      load();
      setMsg('Ad added');
    } catch (x) {
      setMsg(x.message);
    }
  }

  async function bulk(e) {
    if (!e.target.files?.[0]) return;
    const fd = new FormData();
    fd.append('file', e.target.files[0]);
    try {
      const x = await req('/ads/bulk', { method: 'POST', body: fd });
      setMsg(`${x.added} added; ${x.skipped} skipped`);
      load();
    } catch (err) {
      setMsg(err.message);
    }
  }

  return (
    <>
      <header>
        <div className="brand">
          <h1>AdSync</h1>
          {page === 'User' && authUser && (
            <span className="badge">User: {authUser.username}</span>
          )}
          {(page === 'Admin' ||
            page === 'Evaluation' ||
            page === 'AdminUsers' ||
            page === 'AdminPricing') &&
            authUser && (
            <span className="badge">Admin: {authUser.username}</span>
          )}
        </div>
        <nav>
          {page === 'User' && (
            <>
              {tracking && activeQuad !== null && (
                <span className="quad-ref" title="Active quadrant">
                  {activeQuad + 1}
                </span>
              )}
              <button className="secondary" onClick={handleLogout}>
                Logout
              </button>
            </>
          )}
          {(page === 'Admin' ||
            page === 'Evaluation' ||
            page === 'AdminUsers' ||
            page === 'AdminPricing') && (
            <>
              <button
                className={page === 'Admin' ? 'active' : ''}
                onClick={openAdmin}
              >
                Manage Ads
              </button>
              <button
                className={page === 'AdminUsers' ? 'active' : ''}
                onClick={openAdminUsers}
              >
                Users
              </button>
              <button
                className={page === 'AdminPricing' ? 'active' : ''}
                onClick={openAdminPricing}
              >
                Ad Pricing
              </button>
              <button
                className={page === 'Evaluation' ? 'active' : ''}
                onClick={openEvaluation}
              >
                Evaluation
              </button>
              <button className="secondary" onClick={handleLogout}>
                Logout
              </button>
            </>
          )}
        </nav>
      </header>

      {msg && (
        <aside onClick={() => setMsg('')}>
          {msg}　×
        </aside>
      )}

      {page === 'Login' && (
        <section className="auth-card">
          <h2>Login to AdSync</h2>
          <form onSubmit={handleLogin} className="auth-form">
            <label>
              Username
              <input
                type="text"
                value={loginUsername}
                onChange={(e) => setLoginUsername(e.target.value)}
                placeholder="Enter username"
                required
              />
            </label>
            <label>
              Password
              <input
                type="password"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                placeholder="Enter password"
                required
              />
            </label>
            <div className="forgot-row">
              <button
                type="button"
                className="link-btn"
                onClick={goToForgotPassword}
              >
                Forgot password?
              </button>
            </div>
            <button type="submit" className="auth-submit">
              Login
            </button>
          </form>
          <p className="auth-footer-text">
            Don&apos;t have an account?{' '}
            <button type="button" className="link-btn" onClick={goToRegister}>
              Register
            </button>
          </p>
        </section>
      )}

      {page === 'ForgotPassword' && (
        <section className="auth-card">
          <h2>Forgot Password</h2>
          <p className="auth-sub">
            Enter your registered email to receive an OTP and reset your password.
          </p>
          <form onSubmit={handleResetPassword} className="auth-form">
            <label>
              Email
              <input
                type="email"
                value={fpEmail}
                onChange={(e) => {
                  setFpEmail(e.target.value);
                  setFpOtpVerified(false);
                }}
                placeholder="Enter registered email"
                required
              />
            </label>

            <label>
              OTP
              <div className="otp-row">
                <input
                  type="text"
                  value={fpOtp}
                  onChange={(e) => {
                    setFpOtp(e.target.value);
                    setFpOtpVerified(false);
                  }}
                  placeholder="Enter 6-digit OTP"
                  required
                />
                <button
                  type="button"
                  className="otp-btn"
                  onClick={handleSendResetOtp}
                >
                  {fpOtpSent ? 'Resend OTP' : 'Send OTP'}
                </button>
              </div>
            </label>

            {fpOtpSent && !fpOtpVerified && (
              <button
                type="button"
                className="verify-btn"
                onClick={handleVerifyResetOtp}
              >
                Verify OTP
              </button>
            )}

            {fpOtpVerified && (
              <>
                <div className="otp-ok">✓ OTP verified</div>
                <label>
                  New Password
                  <input
                    type="password"
                    value={fpNewPass}
                    onChange={(e) => setFpNewPass(e.target.value)}
                    placeholder="Enter new password"
                    required
                  />
                </label>
                <label>
                  Confirm Password
                  <input
                    type="password"
                    value={fpConfirmPass}
                    onChange={(e) => setFpConfirmPass(e.target.value)}
                    placeholder="Confirm new password"
                    required
                  />
                </label>
                <button type="submit" className="auth-submit">
                  Reset Password
                </button>
              </>
            )}
          </form>
          <p className="auth-footer-text">
            Remember your password?{' '}
            <button
              type="button"
              className="link-btn"
              onClick={() => goToLogin('')}
            >
              Back to Login
            </button>
          </p>
        </section>
      )}

      {page === 'Register' && (
        <section className="auth-card">
          <h2>Create Account</h2>
          <form onSubmit={handleRegister} className="auth-form">
            <label>
              Username
              <input
                type="text"
                value={regUsername}
                onChange={(e) => setRegUsername(e.target.value)}
                placeholder="Choose a username"
                required
              />
            </label>

            <label>
              Email
              <input
                type="email"
                value={regEmail}
                onChange={(e) => {
                  setRegEmail(e.target.value);
                  setRegOtpVerified(false);
                }}
                placeholder="Enter your email"
                required
              />
            </label>

            <label>
              Email OTP Verification
              <div className="otp-row">
                <input
                  type="text"
                  value={regOtp}
                  onChange={(e) => {
                    setRegOtp(e.target.value);
                    setRegOtpVerified(false);
                  }}
                  placeholder="Enter 6-digit OTP"
                  required
                />
                <button
                  type="button"
                  className="otp-btn"
                  onClick={handleSendRegisterOtp}
                >
                  {regOtpSent ? 'Resend OTP' : 'Send OTP'}
                </button>
              </div>
            </label>

            {regOtpSent && !regOtpVerified && (
              <button
                type="button"
                className="verify-btn"
                onClick={handleVerifyRegisterOtp}
              >
                Verify OTP
              </button>
            )}
            {regOtpVerified && <div className="otp-ok">✓ Email OTP verified</div>}

            <label>
              Gender
              <select
                value={regGender}
                onChange={(e) => setRegGender(e.target.value)}
                required
              >
                <option value="">Select gender</option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
                <option value="Prefer not to say">Prefer not to say</option>
              </select>
            </label>

            <label>
              Date of Birth
              <input
                type="date"
                value={regDob}
                onChange={(e) => setRegDob(e.target.value)}
                required
              />
            </label>

            <label>
              Password
              <input
                type="password"
                value={regPass}
                onChange={(e) => setRegPass(e.target.value)}
                placeholder="Create password"
                required
              />
            </label>

            <label>
              Confirm Password
              <input
                type="password"
                value={regConfirmPass}
                onChange={(e) => setRegConfirmPass(e.target.value)}
                placeholder="Confirm password"
                required
              />
            </label>

            <button type="submit" className="auth-submit">
              Register
            </button>
          </form>
          <p className="auth-footer-text">
            Already have an account?{' '}
            <button
              type="button"
              className="link-btn"
              onClick={() => goToLogin('')}
            >
              Login
            </button>
          </p>
        </section>
      )}

      {page === 'User' && (
        <>
          <div className="quad-line-v" aria-hidden="true" />
          <div className="quad-line-h" aria-hidden="true" />
          <section className="toolbar">
            <span>
              User: <b>{uid}</b>
            </span>
            <button onClick={start} disabled={tracking}>
              {tracking ? 'Webcam Active' : 'Start webcam'}
            </button>
            <button className="secondary" onClick={stop} disabled={!tracking}>
              Stop
            </button>
            <button onClick={recenter} disabled={!tracking}>
              Recenter
            </button>
            <button onClick={openFeedback}>Give feedback</button>
          </section>

          <main>
            <h2>Welcome to the AdSync demonstration page</h2>
            <p>
              Read this sample page while the four advertisements remain visible
              in the corners. After looking toward one ad for about four
              seconds, the other slots may adapt automatically.
            </p>
            <p>
              Gaze is an implicit attention signal, not proof of interest.
              Please provide Yes/No feedback to help the system learn.
            </p>
            <h3>Sample website content</h3>
            <p>
              Adaptive advertising uses user interaction signals to select
              potentially relevant advertisements. This demo runs OpenCV and
              MediaPipe in the background to record gaze-derived dwell events
              and explicit feedback while you read normally.
            </p>
            <p>
              Modern web pages place editorial content in the center while
              supporting peripheral ad placements around the edges. By quietly
              associating regional visual attention with the active corner
              advertisements, the system can personalize recommendations without
              interrupting the reading experience.
            </p>
            {ads.length === 0 && (
              <p className="hint">
                No ads are currently available. Log in as <b>admin</b> to add
                advertisements.
              </p>
            )}
          </main>

          {slots.map((a, i) => (
            <article
              key={a?.ad_id || i}
              className={'ad ad' + i}
              data-ad={a?.ad_id || ''}
            >
              {a?.image_url ? (
                <img src={a.image_url} alt={a.title || 'Advertisement'} />
              ) : (
                <div className="ad-empty">Ad</div>
              )}
            </article>
          ))}

          {feedback && (
            <div className="overlay">
              <div className="dialog">
                <h2>Interested in {feedback.title}?</h2>
                {feedback.image_url && (
                  <img
                    src={feedback.image_url}
                    alt={feedback.title}
                    style={{
                      width: '100%',
                      maxHeight: '140px',
                      objectFit: 'cover',
                      borderRadius: '8px',
                      marginBottom: '10px',
                    }}
                  />
                )}
                {feedback.gaze_time > 0 && (
                  <p>
                    Most viewed ad in this session ({feedback.category} ·{' '}
                    {feedback.gaze_time}s)
                  </p>
                )}
                <button onClick={() => submit(1)}>Yes</button>
                <button onClick={() => submit(0)}>No</button>
                <button
                  className="secondary"
                  onClick={() => setFeedback(null)}
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </>
      )}

      {page === 'Admin' && (
        <section className="panel">
          <h2>Advertisement inventory</h2>
          <form onSubmit={add} className="simple-ad-form">
            <label>
              Product Name
              <input name="title" placeholder="e.g. Nike Running Shoes" required />
            </label>
            <label>
              Product Category
              <input name="category" placeholder="e.g. Fitness" required />
            </label>
            <label>
              Product Image (local file)
              <input type="file" name="image" accept="image/*" required />
            </label>
            <button>Add Ad</button>
          </form>
          <p className="csv-row">
            Bulk CSV upload <input type="file" accept=".csv" onChange={bulk} />
          </p>
          <table>
            <tbody>
              <tr>
                <th>ID</th>
                <th>Image</th>
                <th>Product Name</th>
                <th>Category</th>
                <th>Active</th>
                <th>Actions</th>
              </tr>
              {ads.map((a) => (
                <tr key={a.ad_id}>
                  <td>{a.ad_id}</td>
                  <td>
                    {a.image_url ? (
                      <img className="admin-thumb" src={a.image_url} alt={a.title} />
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>{a.title}</td>
                  <td>{a.category}</td>
                  <td>{String(a.is_active)}</td>
                  <td>
                    <button
                      onClick={async () => {
                        await req('/ads/' + a.ad_id, {
                          method: 'PUT',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ ...a, is_active: !a.is_active }),
                        });
                        load();
                      }}
                    >
                      Toggle
                    </button>
                    <button
                      onClick={async () => {
                        await req('/ads/' + a.ad_id, { method: 'DELETE' });
                        load();
                      }}
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {page === 'AdminUsers' && (
        <section className="panel">
          <h2>Users &amp; Interested Categories</h2>
          {adminUsers.length === 0 ? (
            <p>No registered users yet.</p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Username</th>
                  <th>Age</th>
                  <th>Gender</th>
                  <th>Interested Category</th>
                </tr>
                {adminUsers.map((u) => (
                  <tr key={u.username}>
                    <td>{u.username}</td>
                    <td>{u.age !== null && u.age !== undefined ? u.age : '—'}</td>
                    <td>{u.gender}</td>
                    <td>{u.interested_category}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      {page === 'AdminPricing' && (
        <section className="panel">
          <h2>Ad Pricing Estimator (CPC Model)</h2>
          <p className="muted-note" style={{ marginBottom: '14px' }}>
            Advertisers pay per verified interest click (CPC), scaled by how
            long users gaze at the ad (up to 1.5x attention bonus).
          </p>

          {pricingData && (
            <>
              <div className="ml-kpis" style={{ marginBottom: '18px' }}>
                <div className="kpi-card">
                  <span className="kpi-label">Total Est. Revenue</span>
                  <strong className="kpi-value">
                    ₹{pricingData.total_revenue.toFixed(2)}
                  </strong>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Verified Clicks (Yes)</span>
                  <strong className="kpi-value">{pricingData.total_clicks}</strong>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Gaze Impressions</span>
                  <strong className="kpi-value">
                    {pricingData.total_impressions}
                  </strong>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Avg. Effective CPC</span>
                  <strong className="kpi-value">
                    ₹{pricingData.avg_cpc.toFixed(2)}
                  </strong>
                </div>
              </div>

              {pricingData.ads.length === 0 ? (
                <p>No advertisements found yet.</p>
              ) : (
                <table>
                  <tbody>
                    <tr>
                      <th>Product Name</th>
                      <th>Category</th>
                      <th>Impressions</th>
                      <th>Avg Gaze (s)</th>
                      <th>Clicks (Yes)</th>
                      <th>CTR</th>
                      <th>Base CPC</th>
                      <th>Attention Bonus</th>
                      <th>Effective CPC</th>
                      <th>Est. Revenue</th>
                    </tr>
                    {pricingData.ads.map((r) => (
                      <tr key={r.ad_id}>
                        <td>
                          <b>{r.product_name}</b>
                        </td>
                        <td>{r.product_category}</td>
                        <td>{r.impressions}</td>
                        <td>{r.avg_gaze_seconds.toFixed(2)}s</td>
                        <td>{r.clicks}</td>
                        <td>{r.ctr_pct}%</td>
                        <td>₹{r.base_cpc.toFixed(2)}</td>
                        <td>{r.attention_multiplier}x</td>
                        <td>₹{r.effective_cpc.toFixed(2)}</td>
                        <td>
                          <b>₹{r.estimated_revenue.toFixed(2)}</b>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </>
          )}
        </section>
      )}

      {page === 'Evaluation' && (
        <section className="panel">
          <h2>Evaluation &amp; ML Insights</h2>

          {evalMeta && (
            <div className="ml-dashboard">
              <div className="ml-kpis">
                <div className="kpi-card">
                  <span className="kpi-label">Model ({evalMeta.ml_model})</span>
                  <strong className="kpi-value">
                    {evalMeta.test_accuracy != null
                      ? `${(evalMeta.test_accuracy * 100).toFixed(1)}%`
                      : 'N/A'}
                  </strong>
                  <small className="kpi-sub">80/20 Test Accuracy</small>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Precision / Recall</span>
                  <strong className="kpi-value">
                    {evalMeta.test_precision != null
                      ? `${(evalMeta.test_precision * 100).toFixed(1)}%`
                      : 'N/A'}
                  </strong>
                  <small className="kpi-sub">
                    Recall:{' '}
                    {evalMeta.test_recall != null
                      ? `${(evalMeta.test_recall * 100).toFixed(1)}%`
                      : 'N/A'}{' '}
                    · F1:{' '}
                    {evalMeta.test_f1 != null
                      ? `${(evalMeta.test_f1 * 100).toFixed(1)}%`
                      : 'N/A'}
                  </small>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Test ROC-AUC</span>
                  <strong className="kpi-value">
                    {evalMeta.test_roc_auc != null
                      ? `${(evalMeta.test_roc_auc * 100).toFixed(1)}%`
                      : 'N/A'}
                  </strong>
                  <small className="kpi-sub">
                    {evalMeta.test_split || 'Held-out split'}
                  </small>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Training Samples</span>
                  <strong className="kpi-value">
                    {evalMeta.total_training_rows ?? 0}
                  </strong>
                  <small className="kpi-sub">
                    {evalMeta.kaggle_rows ?? 0} Kaggle +{' '}
                    {evalMeta.live_feedback_rows ?? 0} Live
                  </small>
                </div>
              </div>

              <div className="ml-grid">
                <div className="ml-box">
                  <h3>Feature Importance</h3>
                  {(evalMeta.feature_importance || []).map((f) => (
                    <div className="bar-row" key={f.feature}>
                      <span className="bar-label">{f.feature}</span>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{ width: `${Math.max(f.importance, 2)}%` }}
                        />
                      </div>
                      <span className="bar-pct">{f.importance}%</span>
                    </div>
                  ))}
                </div>

                <div className="ml-box">
                  <h3>Gaze Attention by Category</h3>
                  {(!evalMeta.category_attention ||
                    evalMeta.category_attention.length === 0) ? (
                    <p className="muted-note">
                      No gaze sessions recorded yet.
                    </p>
                  ) : (
                    evalMeta.category_attention.map((c) => (
                      <div className="bar-row" key={c.category}>
                        <span className="bar-label">{c.category}</span>
                        <div className="bar-track">
                          <div
                            className="bar-fill bar-fill-teal"
                            style={{ width: `${Math.max(c.share_pct, 2)}%` }}
                          />
                        </div>
                        <span className="bar-pct">
                          {c.share_pct}% ({c.gaze_seconds}s)
                        </span>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {evalMeta.decision_tree_rules && (
                <details className="tree-details">
                  <summary>View Sample Random Forest Tree Rules</summary>
                  <pre>{evalMeta.decision_tree_rules}</pre>
                </details>
              )}
            </div>
          )}

          <h3>Session Gaze Records</h3>
          {evalRows.length === 0 ? (
            <p>
              No session gaze data recorded yet. Log in as a user, click{' '}
              <b>Start webcam</b>, view ads, and click <b>Stop</b> to record a
              session.
            </p>
          ) : (
            <table>
              <tbody>
                <tr>
                  <th>Session ID</th>
                  <th>User ID</th>
                  <th>Product Name</th>
                  <th>Product Category</th>
                  <th>Gaze Time (s)</th>
                  <th>Gaze Count</th>
                  <th>Interested</th>
                </tr>
                {evalRows.map((r) => (
                  <tr key={`${r.session_id}-${r.user_id}-${r.ad_id}`}>
                    <td>{r.session_id}</td>
                    <td>{r.user_id}</td>
                    <td>{r.product_name}</td>
                    <td>{r.product_category}</td>
                    <td>{r.gaze_time.toFixed(2)}</td>
                    <td>{r.gaze_count}</td>
                    <td>{r.interested}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      <footer>AdSync academic prototype · Camera access is opt-in</footer>
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
