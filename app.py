import os
import time
import traceback
from threading import Lock

import av
import cv2
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.inference_10class import (
    SlidingWindowSignPredictor,
    get_fast_predict_fn,
    load_10class_assets,
)
from src.preprocessing_10class import SEQUENCE_LENGTH

# Improve WebRTC video clarity by increasing encoder bitrate
try:
    from aiortc.codecs import vpx, h264

    for codec in (vpx, h264):
        codec.DEFAULT_BITRATE = 4_000_000
        codec.MIN_BITRATE = 2_000_000
        codec.MAX_BITRATE = 8_000_000

except Exception as e:
    print(f"Encoder bitrate configuration skipped: {e}")

# ---------------------------------------------------------------------------
# Browser -> server (uplink) quality.
# The frames that reach recv() are encoded by the BROWSER first. By default
# Chrome starts its sender at ~300 kbps and ramps up slowly, shrinking
# resolution / raising quantization meanwhile (blurry, blocky frames).
# 1) Tell Chrome, via standard SDP fmtp hints, to start/stay at a high bitrate.
# 2) Never let aiortc's REMB feedback cap the browser below a floor.
# Both patches are idempotent (Streamlit re-runs this file on every rerun).
# ---------------------------------------------------------------------------
UPLINK_START_KBPS = 2000
UPLINK_MIN_KBPS = 800
UPLINK_MAX_KBPS = 4000

# Set ISL_UPLINK_TUNING=0 to switch the two uplink patches below off
# (useful to A/B test whether they matter on your machine).
UPLINK_TUNING = os.environ.get("ISL_UPLINK_TUNING", "1") == "1"

try:
    from aiortc.codecs import CODECS as _AIORTC_CODECS

    for _codec in _AIORTC_CODECS.get("video", []):
        if UPLINK_TUNING and _codec.mimeType.lower() == "video/vp8":
            _codec.parameters["x-google-start-bitrate"] = UPLINK_START_KBPS
            _codec.parameters["x-google-min-bitrate"] = UPLINK_MIN_KBPS
            _codec.parameters["x-google-max-bitrate"] = UPLINK_MAX_KBPS
except Exception as e:
    print(f"Uplink SDP bitrate hints skipped: {e}")

try:
    from aiortc import rate as _aiortc_rate

    _remb_cls = _aiortc_rate.RemoteBitrateEstimator
    if UPLINK_TUNING and not getattr(_remb_cls.add, "_isl_floor_patched", False):
        _orig_remb_add = _remb_cls.add

        def _remb_add_with_floor(self, *args, **kwargs):
            result = _orig_remb_add(self, *args, **kwargs)
            if result is None:
                return None
            bitrate, ssrcs = result
            return max(bitrate, UPLINK_START_KBPS * 1000), ssrcs

        _remb_add_with_floor._isl_floor_patched = True
        _remb_cls.add = _remb_add_with_floor
except Exception as e:
    print(f"REMB floor patch skipped: {e}")

# Set ISL_VIDEO_DEBUG=1 to log incoming frame size/sharpness and save one
# lossless snapshot of what the server really receives.
VIDEO_DEBUG = os.environ.get("ISL_VIDEO_DEBUG", "0") == "1"
WEBRTC_DEBUG = os.environ.get("ISL_WEBRTC_DEBUG", "0") == "1"

# ---------------------------------------------------------------------------
# WebRTC connection settings.
# On localhost the browser and Python run on the same machine, so no STUN
# server is needed. A configured-but-unreachable STUN server makes aiortc wait
# up to 5 s per peer while gathering candidates (measured: 0.13 s without STUN
# vs ~10 s with a STUN server that never answers). Set ISL_USE_STUN=1 only if
# you open the app from ANOTHER device / over the internet.
# ---------------------------------------------------------------------------
USE_STUN = os.environ.get("ISL_USE_STUN", "0") == "1"
RTC_CONFIGURATION = {
    "iceServers": (
        [{"urls": "stun:stun.l.google.com:19302"}] if USE_STUN else []
    )
}

# Set ISL_WEBRTC_DEBUG=1 to print the WebRTC/ICE timeline in the terminal.
if os.environ.get("ISL_WEBRTC_DEBUG", "0") == "1":
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for _name in ("streamlit_webrtc", "aioice.ice", "aiortc.rtcpeerconnection"):
        logging.getLogger(_name).setLevel(logging.DEBUG)

SUPPORTED_SIGNS = [
    "Hello",
    "Thank you",
    "Okay",
    "Hospital",
    "School",
    "Sit",
    "Friend",
    "Market",
    "Yes",
    "Help",
]


class ISLProcessor(VideoProcessorBase):
    def __init__(self, model, class_names):
        self.model = model
        self.class_names = class_names
        self.predictor = SlidingWindowSignPredictor(
            self.model,
            self.class_names,
            window_size=SEQUENCE_LENGTH,
            min_predict_frames=28,
            prediction_stride=5,
            min_detected_frames=20,
            max_consecutive_missing=10,
            no_hand_streak_threshold=6,
            history_size=2,
            confidence_threshold=0.62,
            async_inference=True,
        )
        self.collecting = False
        self.mirror = False
        self.result = self.predictor.empty_result()
        self.lock = Lock()

        # Connection / frame health (read by the Prediction panel)
        self.created_at = time.time()
        self.frames_received = 0
        self.last_frame_time = 0.0
        self.last_error = None
        self._error_count = 0
        self._ended = False

        mp_hands = mp.solutions.hands
        self.mp_hands = mp_hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )

    def set_collecting(self, collecting):
        with self.lock:
            changed = self.collecting != collecting
            self.collecting = collecting
            if changed:
                self.predictor.reset(status="waiting")
                self.result = self.predictor.empty_result(status="waiting")

    def set_mirror(self, mirror):
        with self.lock:
            changed = self.mirror != mirror
            self.mirror = mirror
            if changed:
                self.predictor.reset(status="waiting")
                self.result = self.predictor.empty_result(status="waiting")

    def get_result(self):
        with self.lock:
            return dict(self.result)

    def get_stats(self):
        return {
            "frames_received": self.frames_received,
            "seconds_since_last_frame": (
                time.time() - self.last_frame_time
                if self.last_frame_time
                else None
            ),
            "seconds_since_created": time.time() - self.created_at,
            "last_error": self.last_error,
        }

    def _debug_incoming(self, img):
        now = time.time()
        if now - getattr(self, "_dbg_last", 0) < 2.0:
            return
        self._dbg_last = now
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        print(
            f"[video-debug] incoming frame {img.shape[1]}x{img.shape[0]} "
            f"sharpness(var-laplacian)={sharp:.1f}",
            flush=True,
        )
        if not getattr(self, "_dbg_saved", False) and now - getattr(
            self, "_dbg_start", now
        ) > 20:
            cv2.imwrite("debug_incoming_frame.png", img)
            self._dbg_saved = True
            print("[video-debug] saved debug_incoming_frame.png", flush=True)
        self._dbg_start = getattr(self, "_dbg_start", now)

    def recv(self, frame):
        # Safety wrapper: an exception here would kill streamlit-webrtc's
        # worker thread and silently freeze the stream / prediction state.
        self.frames_received += 1
        self.last_frame_time = time.time()
        if self.frames_received == 1 and (VIDEO_DEBUG or WEBRTC_DEBUG):
            print(
                f"[webrtc] first frame reached recv() "
                f"{time.time() - self.created_at:.1f}s after the processor was "
                "created (= time spent connecting)",
                flush=True,
            )
        try:
            return self._process_frame(frame)
        except Exception as exc:
            self._error_count += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            if self._error_count <= 3 or self._error_count % 100 == 0:
                print(
                    f"[recv] frame processing failed (#{self._error_count}):\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            return frame

    def _process_frame(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if VIDEO_DEBUG:
            self._debug_incoming(img)

        with self.lock:
            collecting = self.collecting
            mirror = self.mirror

        if mirror:
            img = cv2.flip(img, 1)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                )

        if collecting:
            with self.lock:
                res = self.predictor.process_mediapipe_results(results)
                self.result = res

            status = res["status"]
            if status == "no_hand":
                cv2.putText(
                    img,
                    "No hand detected",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                )
            elif status == "collecting":
                cv2.putText(
                    img,
                    f"Window: {res['frame_count']}/{SEQUENCE_LENGTH}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 200, 0),
                    2,
                )
            elif status == "uncertain":
                cv2.putText(
                    img,
                    f"Uncertain gesture ({res['confidence'] * 100:.1f}%)",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 165, 255),
                    2,
                )
            elif status == "predicted":
                cv2.putText(
                    img,
                    f"{res['word']} ({res['confidence'] * 100:.1f}%)",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 220, 0),
                    2,
                )

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    async def recv_queued(self, frames):
        return [self.recv(frames[-1])]

    def on_ended(self):
        # streamlit-webrtc can call this more than once; MediaPipe raises
        # ValueError if Hands.close() is called twice.
        if self._ended:
            return
        self._ended = True
        try:
            self.predictor.stop()
        except Exception as exc:
            print(f"[on_ended] predictor.stop() failed: {exc}", flush=True)
        try:
            self.hands.close()
        except Exception as exc:
            print(f"[on_ended] hands.close() failed: {exc}", flush=True)


def configure_page():
    st.set_page_config(
        page_title="Indian Sign Language Interpreter",
        page_icon="🤟",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"] {
            background: #EEF4F8;
            color: #172B4D;
        }
        [data-testid="stHeader"] {
            background: rgba(238, 244, 248, 0.9);
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #D8E3EC;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: #172B4D !important;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }
        .main-title {
            font-size: 2.55rem;
            font-weight: 750;
            line-height: 1.15;
            color: #123B66;
            margin-bottom: 0.35rem;
        }
        .subtitle {
            font-size: 1.2rem;
            color: #4A6075;
            margin-bottom: 1.4rem;
        }
        .section-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #123B66;
            margin-bottom: 0.35rem;
        }
        .section-description {
            color: #40566B;
            font-size: 1.02rem;
            margin-bottom: 1.2rem;
        }
        .hero-card,
        .content-card,
        .prediction-card,
        .camera-card {
            background: #FFFFFF;
            border: 1px solid #D8E4ED;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(18, 59, 102, 0.07);
            padding: 1.6rem;
            margin-bottom: 1.2rem;
        }
        .hero-card {
            padding: 2rem;
            border-left: 5px solid #2474D2;
        }
        .hero-card p,
        .content-card p,
        .camera-card p {
            color: #263A4D;
        }
        .prediction-card {
            min-height: 420px;
        }
        .result-word {
            font-size: 2.35rem;
            font-weight: 750;
            color: #0F6B4D;
            margin: 0.35rem 0 1rem;
        }
        .uncertain-word {
            font-size: 1.75rem;
            font-weight: 700;
            color: #B45309;
            margin: 0.35rem 0 1rem;
        }
        .prediction-label {
            color: #52677B;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .sign-card {
            background: #FFFFFF;
            border: 1px solid #D8E4ED;
            border-radius: 12px;
            box-shadow: 0 4px 14px rgba(18, 59, 102, 0.05);
            min-height: 82px;
            padding: 1rem;
            margin-bottom: 0.7rem;
            color: #172B4D;
        }
        .sign-card span {
            color: #2474D2;
            font-weight: 700;
            margin-right: 0.45rem;
        }
        .sign-card strong {
            color: #172B4D;
            font-size: 1.05rem;
        }
        .about-card h3 {
            color: #123B66;
            margin-top: 0;
        }
        .about-card p,
        .about-card li {
            color: #263A4D;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF !important;
            border: 1px solid #D8E4ED;
            border-radius: 14px;
            box-shadow: 0 5px 16px rgba(18, 59, 102, 0.05);
            padding: 1.15rem;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricValue"] {
            color: #172B4D !important;
        }
        div[data-testid="stMetricValue"] {
            font-weight: 750;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-color: #D8E4ED !important;
            border-radius: 14px;
        }
        div[data-testid="stButton"] button {
            border-radius: 9px;
            min-height: 2.75rem;
            font-weight: 650;
        }
        div[data-testid="stButton"] button[kind="primary"] {
            background: #2474D2;
            border-color: #2474D2;
            color: #FFFFFF;
        }
        div[data-testid="stButton"] button[kind="secondary"] {
            background: #FFFFFF;
            border-color: #91A7BA;
            color: #123B66;
        }
        div[data-testid="stButton"] button:disabled {
            opacity: 0.45 !important;
            cursor: not-allowed;
        }
        div[data-testid="stCheckbox"] label,
        div[data-testid="stCheckbox"] p,
        div[data-testid="stCheckbox"] span {
            color: #172B4D !important;
        }
        iframe {
            border-radius: 14px;
            background: #E5EDF4;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_webcam_processor(webcam_context):
    if webcam_context is None:
        return None
    return getattr(webcam_context, "video_processor", None)


@st.cache_resource
def load_cached_inference_assets():
    model, class_names = load_10class_assets()
    get_fast_predict_fn(model)
    return model, class_names


def show_home():
    st.markdown(
        """
        <div class="hero-card">
            <div class="main-title">INDIAN SIGN LANGUAGE INTERPRETER</div>
            <div class="subtitle">
                Real-Time 10-Sign Recognition Using Deep Learning
            </div>
            <p>
                This system recognizes 10 isolated Indian Sign Language gestures
                from live webcam video using MediaPipe hand landmarks, invariant
                kinematic preprocessing, and a Conv1D + Bidirectional GRU model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">How it works</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="content-card">'
        'MediaPipe detects up to two hands and tracks 21 landmarks per hand. '
        'A 48-frame sliding window stabilizes left/right hand slots, trims idle '
        'frames, interpolates brief dropouts, and computes camera-invariant shape, '
        'trajectory, velocity, and inter-hand features matching training. '
        'Predictions update continuously every 6 frames.'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Supported signs", "10")
    col2.metric("Sliding window frames", "48")
    col3.metric("Model test accuracy", "88.10%")

    st.info(
        "The 10-class model achieved 88.10% accuracy on the 42-sample offline test "
        "set (Sit had lower test recall at 33.3%). Live accuracy depends on lighting, "
        "framing, and keeping active hands clearly inside the camera view."
    )


def _start_capture():
    st.session_state.collecting = True


def _stop_capture():
    st.session_state.collecting = False


def sync_processor_state(processor):
    if processor is not None:
        processor.set_mirror(bool(st.session_state.get("mirror_webcam", False)))
        processor.set_collecting(bool(st.session_state.get("collecting", False)))


def render_prediction_body(processor):
    """Render the Prediction panel for the given processor (or None)."""
    if processor is None:
        st.info("Start the webcam component to begin.")
        return

    result = processor.get_result()
    stats = processor.get_stats()

    if stats["frames_received"] == 0:
        st.info(
            "Connecting to the camera... "
            f"({stats['seconds_since_created']:.0f}s). "
            "Predictions start once the first frame arrives."
        )
        return

    if stats["last_error"]:
        st.error(
            "Frame processing error: " + stats["last_error"]
            + " (see the terminal for details)"
        )

    stalled_for = stats["seconds_since_last_frame"]
    if stalled_for is not None and stalled_for > 3:
        st.warning(
            f"No camera frames for {stalled_for:.0f}s. "
            "The stream may have stopped - press STOP then START."
        )
        return

    if not bool(st.session_state.get("collecting", False)):
        st.info("Camera is ready. Click Start capture.")
        return

    status = result["status"]

    if status == "waiting":
        st.info("Capture started. Waiting for hand frames...")
        return

    if status == "no_hand":
        st.warning(
            "No hand detected. Position one or both hands clearly "
            "inside the camera view."
        )
        return

    if status == "collecting":
        st.info(
            f"Filling 48-frame sliding window "
            f"({result['frame_count']}/{SEQUENCE_LENGTH})..."
        )
        st.progress(
            min(result["frame_count"] / SEQUENCE_LENGTH, 1.0)
        )
        return

    if status == "uncertain":
        st.markdown(
            '<div class="prediction-label">Status</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="uncertain-word">Uncertain gesture</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="prediction-label">Recognized sign</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="result-word">{result["word"] or "—"}</div>',
            unsafe_allow_html=True,
        )

    st.metric(
        "Confidence",
        f"{result['confidence'] * 100:.1f}%",
    )

    st.markdown("#### Top three predictions")
    for rank, prediction in enumerate(
        result["top_predictions"],
        start=1,
    ):
        st.write(
            f"{rank}. **{prediction['word']}** — "
            f"{prediction['confidence'] * 100:.1f}%"
        )


def render_prediction_panel(placeholder, webcam_context):
    """Draw the Prediction panel into `placeholder` (safe to call repeatedly)."""
    processor = get_webcam_processor(webcam_context)
    sync_processor_state(processor)
    with placeholder.container(border=True):
        st.markdown(
            '<div class="section-title">Prediction</div>',
            unsafe_allow_html=True,
        )
        render_prediction_body(processor)


def show_live_recognition():
    st.markdown(
        '<div class="section-title">Live Recognition</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        "Click START in the webcam component, allow camera access, then click "
        "Start capture. Perform a sign naturally — predictions appear after the "
        "sliding window fills and update smoothly in real time."
        '</div>',
        unsafe_allow_html=True,
    )

    if "collecting" not in st.session_state:
        st.session_state.collecting = False
    if "mirror_webcam" not in st.session_state:
        st.session_state.mirror_webcam = False

    camera_column, prediction_column = st.columns([2, 1], gap="large")
    model, class_names = load_cached_inference_assets()

    def processor_factory():
        proc = ISLProcessor(model, class_names)
        sync_processor_state(proc)
        return proc

    with camera_column:
        with st.container(border=True):
            control_col1, control_col2, control_col3 = st.columns([1, 1, 1.3])

            control_col1.button(
                "Start capture",
                key="btn_start_capture",
                type="primary",
                on_click=_start_capture,
                disabled=bool(st.session_state.collecting),
            )
            control_col2.button(
                "Stop capture",
                key="btn_stop_capture",
                on_click=_stop_capture,
                disabled=not bool(st.session_state.collecting),
            )
            control_col3.checkbox(
                "Mirror webcam",
                key="mirror_webcam",
                help="Enable if your webcam preview is mirrored.",
            )

            ctx = webrtc_streamer(
                key="isl-live-10class",
                video_processor_factory=processor_factory,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 640},
                        "height": {"ideal": 480},
                        "frameRate": {"ideal": 30, "max": 30},
                    },
                    "audio": False,
                },
                video_html_attrs={
                    "autoPlay": True,
                    "controls": False,
                    "style": {
                        "width": "100%",
                        "maxWidth": "640px",
                        "aspectRatio": "4 / 3",
                        "objectFit": "contain",
                        "background": "#E5EDF4",
                        "borderRadius": "12px",
                    },
                },
                async_processing=True,
            )

            st.caption(
                "Tip: For two-hand signs (especially Sit, School, Friend, Hospital, Help), "
                "keep both hands clearly visible in frame during the full movement."
            )

        processor = get_webcam_processor(ctx)
        sync_processor_state(processor)

    with prediction_column:
        prediction_placeholder = st.empty()
        render_prediction_panel(prediction_placeholder, ctx)
        # Live updates: keep this single script run alive while the stream is
        # playing instead of re-running a fragment 3x/second.
        while ctx.state.playing:
            time.sleep(0.3)
            render_prediction_panel(prediction_placeholder, ctx)


def show_supported_signs():
    st.markdown(
        '<div class="section-title">Supported Signs</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        "The 10-class model recognizes the following English words."
        '</div>',
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(SUPPORTED_SIGNS), 4):
        columns = st.columns(4, gap="medium")

        for column, index in zip(
            columns,
            range(row_start, row_start + 4),
        ):
            if index >= len(SUPPORTED_SIGNS):
                continue

            sign = SUPPORTED_SIGNS[index]
            column.markdown(
                '<div class="sign-card">'
                f'<span>{index + 1:02d}</span>'
                f'<strong>{sign}</strong>'
                '</div>',
                unsafe_allow_html=True,
            )


def show_about():
    st.markdown(
        '<div class="section-title">About the Project</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(
            '<div class="content-card about-card">'
            '<h3>Core technologies</h3>'
            '<ul>'
            '<li><strong>MediaPipe:</strong> detects up to two hands and extracts '
            '21 three-dimensional landmarks per hand.</li>'
            '<li><strong>Invariant preprocessing:</strong> stabilizes hand slots, '
            'trims active motion windows, interpolates brief dropouts, and computes '
            '168 scale/position-invariant features per frame.</li>'
            '<li><strong>Conv1D + BiGRU:</strong> processes 48-frame sequences and '
            'classifies 10 isolated ISL gestures.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<div class="content-card about-card">'
            '<h3>Application technologies</h3>'
            '<ul>'
            '<li><strong>TensorFlow/Keras:</strong> loads and runs '
            '<code>models/isl_10class_best.keras</code>.</li>'
            '<li><strong>OpenCV:</strong> converts and annotates webcam frames.</li>'
            '<li><strong>Streamlit + WebRTC:</strong> provides the browser UI and '
            'sliding-window live recognition.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="content-card about-card">'
        '<h3>Data flow</h3>'
        '<p>Browser webcam → WebRTC → OpenCV frame → MediaPipe hands → '
        'temporal slot stabilization → active trimming &amp; short-gap interpolation → '
        '48×168 invariant features → Conv1D + BiGRU → smoothed top-3 predictions.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="content-card about-card">'
        '<h3>Verified offline benchmark</h3>'
        '<p>Evaluated on 42 untouched test videos across 10 classes: 88.10% test '
        'accuracy, 85.75% macro F1, and 87.43% weighted F1. Live webcam '
        'performance must be verified separately across lighting and camera angles.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def main():
    configure_page()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Live Recognition",
            "Supported Signs",
            "About Project",
        ],
    )

    if page == "Home":
        show_home()
    elif page == "Live Recognition":
        show_live_recognition()
    elif page == "Supported Signs":
        show_supported_signs()
    else:
        show_about()


if __name__ == "__main__":
    main()