import os
import time
import threading
from datetime import datetime
from collections import deque
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from streamlit_webrtc import webrtc_streamer
import av
import mediapipe as mp
from scipy import signal
from deepface import DeepFace

st.set_page_config(page_title="生体・感情リアルタイムモニター", layout="wide")
st.title("生体・感情モニター")

# app.py と同じフォルダ（課題フォルダ）内に logs フォルダを作成
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

@st.cache_resource
def load_emotion_model():
    dummy = np.zeros((48, 48, 3), dtype=np.uint8)
    DeepFace.analyze(dummy, actions=["emotion"], enforce_detection=False, silent=True)
    return True

with st.spinner("AIモデルを初期化しています..."):
    load_emotion_model()

mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EMOTION_JP = {
    "happy": "喜び 😄",
    "angry": "怒り 😠",
    "sad": "哀しみ 😢",
    "surprise": "驚き 😲",
    "neutral": "平常 😐",
    "fear": "恐れ 😨",
    "disgust": "嫌悪 😒",
}

def calc_ear(landmarks, indices, w, h):
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * horiz + 1e-6)

def calc_mar(landmarks, w, h):
    top = np.array([landmarks[13].x * w, landmarks[13].y * h])
    bottom = np.array([landmarks[14].x * w, landmarks[14].y * h])
    left = np.array([landmarks[61].x * w, landmarks[61].y * h])
    right = np.array([landmarks[291].x * w, landmarks[291].y * h])
    return np.linalg.norm(top - bottom) / (np.linalg.norm(left - right) + 1e-6)

def calc_smile(landmarks, w, h):
    left_mouth = np.array([landmarks[61].x * w, landmarks[61].y * h])
    right_mouth = np.array([landmarks[291].x * w, landmarks[291].y * h])
    upper_lip = np.array([landmarks[13].x * w, landmarks[13].y * h])
    lower_lip = np.array([landmarks[14].x * w, landmarks[14].y * h])
    left_cheek = np.array([landmarks[234].x * w, landmarks[234].y * h])
    right_cheek = np.array([landmarks[454].x * w, landmarks[454].y * h])

    mouth_width = np.linalg.norm(left_mouth - right_mouth)
    face_width = np.linalg.norm(left_cheek - right_cheek) + 1e-6
    width_ratio = mouth_width / face_width

    mouth_center_y = (upper_lip[1] + lower_lip[1]) / 2.0
    corners_y = (left_mouth[1] + right_mouth[1]) / 2.0
    lift = (mouth_center_y - corners_y) / (mouth_width + 1e-6)

    score = ((width_ratio - 0.36) * 280.0) + (lift * 250.0)
    return float(np.clip(score, 0, 100))

def calc_static_fatigue(ear, mar):
    eye_fatigue = np.clip((0.28 - ear) / 0.11 * 100.0, 0, 100)
    yawn_fatigue = np.clip((mar - 0.35) / 0.25 * 100.0, 0, 100)
    return float(np.clip(max(eye_fatigue, yawn_fatigue * 0.9), 0, 100))

def analyze_single_image(img_bgr):
    """アップロードまたは撮影された静止画1枚を解析する関数"""
    h, w, _ = img_bgr.shape
    rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    annotated_img = img_bgr.copy()

    smile_score = None
    fatigue_score = None
    face_detected = False

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(rgb_img)
        if results.multi_face_landmarks:
            face_detected = True
            landmarks = results.multi_face_landmarks[0].landmark
            smile_score = calc_smile(landmarks, w, h)
            ear = (calc_ear(landmarks, LEFT_EYE, w, h) + calc_ear(landmarks, RIGHT_EYE, w, h)) / 2.0
            mar = calc_mar(landmarks, w, h)
            fatigue_score = calc_static_fatigue(ear, mar)

            for idx in LEFT_EYE + RIGHT_EYE + [61, 291, 13, 14]:
                px = int(landmarks[idx].x * w)
                py = int(landmarks[idx].y * h)
                cv2.circle(annotated_img, (px, py), 2, (0, 255, 120), -1)

    dom_jp = "検出不可"
    probs_jp = {"喜び": 0.0, "怒り": 0.0, "哀しみ": 0.0, "驚き": 0.0, "平常": 0.0}
    try:
        res = DeepFace.analyze(
            img_bgr, actions=["emotion"], enforce_detection=False, silent=True
        )
        raw_emotions = res[0]["emotion"]
        dominant = res[0]["dominant_emotion"]
        dom_jp = EMOTION_JP.get(dominant, dominant)
        probs_jp = {
            "喜び": float(raw_emotions.get("happy", 0.0)),
            "怒り": float(raw_emotions.get("angry", 0.0)),
            "哀しみ": float(raw_emotions.get("sad", 0.0)),
            "驚き": float(raw_emotions.get("surprise", 0.0)),
            "平常": float(raw_emotions.get("neutral", 0.0)),
        }
    except Exception:
        pass

    return {
        "face_detected": face_detected,
        "annotated_img": annotated_img,
        "smile_score": smile_score if smile_score is not None else 0.0,
        "fatigue_score": fatigue_score if fatigue_score is not None else 0.0,
        "dominant_emotion": dom_jp,
        "emotion_probs": probs_jp,
    }

class VitalEmotionProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.green_buffer = deque(maxlen=250)
        self.time_buffer = deque(maxlen=250)

        self.bpm = 0.0
        self.fatigue_score = 10.0
        self.smile_score = 0.0
        self.dominant_emotion = "計測待機中"
        self.emotion_probs = {"喜び": 0.0, "怒り": 0.0, "哀しみ": 0.0, "驚き": 0.0, "平常": 100.0}
        self.chart_history = deque(maxlen=50)
        self.full_logs = []
        self.frame_count = 0
        self.last_log_time = 0.0

    def estimate_bpm(self):
        if len(self.green_buffer) < 90:
            return 0.0
        times = np.array(self.time_buffer)
        vals = np.array(self.green_buffer)
        duration = times[-1] - times[0]
        if duration <= 2.0:
            return 0.0

        fps = len(times) / duration
        uniform_times = np.linspace(times[0], times[-1], len(times))
        uniform_vals = np.interp(uniform_times, times, vals)

        detrended = signal.detrend(uniform_vals)
        nyquist = 0.5 * fps
        low = 0.75 / nyquist
        high = min(3.0 / nyquist, 0.99)
        if low >= high:
            return self.bpm

        b, a = signal.butter(3, [low, high], btype="band")
        filtered = signal.filtfilt(b, a, detrended)

        fft_vals = np.abs(np.fft.rfft(filtered * np.hanning(len(filtered))))
        freqs = np.fft.rfftfreq(len(filtered), d=1.0 / fps)

        valid_mask = (freqs >= 0.75) & (freqs <= 3.0)
        if not np.any(valid_mask):
            return self.bpm

        peak_freq = freqs[valid_mask][np.argmax(fft_vals[valid_mask])]
        estimated = float(peak_freq * 60.0)
        return estimated if self.bpm == 0.0 else (self.bpm * 0.7 + estimated * 0.3)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape
        self.frame_count += 1

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_img)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            smile = calc_smile(landmarks, w, h)

            ear = (calc_ear(landmarks, LEFT_EYE, w, h) + calc_ear(landmarks, RIGHT_EYE, w, h)) / 2.0
            mar = calc_mar(landmarks, w, h)

            with self.lock:
                fatigue = self.fatigue_score
            if ear < 0.20:
                fatigue = min(100.0, fatigue + 1.5)
            elif mar > 0.55:
                fatigue = min(100.0, fatigue + 2.5)
            else:
                fatigue = max(0.0, fatigue - 0.15)

            fx = int(landmarks[151].x * w)
            fy = int(landmarks[151].y * h)
            box_w, box_h = max(10, int(w * 0.06)), max(8, int(h * 0.04))
            x1, y1 = max(0, fx - box_w), max(0, fy - box_h)
            x2, y2 = min(w, fx + box_w), min(h, fy + box_h)

            if x2 > x1 and y2 > y1:
                roi = img[y1:y2, x1:x2]
                self.green_buffer.append(float(np.mean(roi[:, :, 1])))
                self.time_buffer.append(time.time())
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 120), 2)

            bpm_val = self.bpm
            if self.frame_count % 15 == 0:
                bpm_val = self.estimate_bpm()

            dom_jp = None
            probs_jp = None
            if self.frame_count % 20 == 0:
                try:
                    small_img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
                    res = DeepFace.analyze(
                        small_img, actions=["emotion"], enforce_detection=False, silent=True
                    )
                    raw_emotions = res[0]["emotion"]
                    dominant = res[0]["dominant_emotion"]
                    dom_jp = EMOTION_JP.get(dominant, dominant)
                    probs_jp = {
                        "喜び": float(raw_emotions.get("happy", 0.0)),
                        "怒り": float(raw_emotions.get("angry", 0.0)),
                        "哀しみ": float(raw_emotions.get("sad", 0.0)),
                        "驚き": float(raw_emotions.get("surprise", 0.0)),
                        "平常": float(raw_emotions.get("neutral", 0.0)),
                    }
                except Exception:
                    pass

            with self.lock:
                self.bpm = bpm_val
                self.fatigue_score = fatigue
                self.smile_score = smile
                if dom_jp is not None:
                    self.dominant_emotion = dom_jp
                    self.emotion_probs = probs_jp

                now = time.time()
                if now - self.last_log_time >= 1.0:
                    self.last_log_time = now
                    ts = datetime.now().strftime("%H:%M:%S")
                    bpm_round = round(self.bpm, 1) if self.bpm > 0 else None
                    self.chart_history.append({
                        "時刻": ts,
                        "心拍数(BPM)": bpm_round,
                        "疲労度(%)": round(self.fatigue_score, 1),
                        "笑顔度(%)": round(self.smile_score, 1),
                    })
                    self.full_logs.append({
                        "日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "モード": "リアルタイム動画",
                        "心拍数(BPM)": bpm_round,
                        "疲労度(%)": round(self.fatigue_score, 1),
                        "笑顔度(%)": round(self.smile_score, 1),
                        "感情": self.dominant_emotion,
                    })

        return av.VideoFrame.from_ndarray(img, format="bgr24")

if "save_msg" not in st.session_state:
    st.session_state["save_msg"] = ""

# タブで「リアルタイム動画」と「写真判定」を切り替え
tab_live, tab_photo = st.tabs(["📹 リアルタイム解析（動画）", "📸 写真で判定（アップロード・撮影）"])

# ==========================================
# タブ1：リアルタイム動画解析
# ==========================================
with tab_live:
    col_cam, col_dash = st.columns([1, 1.3], gap="large")

    with col_cam:
        st.subheader("カメラ映像")
        ctx = webrtc_streamer(
            key="drive-vital-dashboard",
            video_processor_factory=VitalEmotionProcessor,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
        )
        st.caption(f"保存先: `{LOG_DIR}`")

    with col_dash:
        st.subheader("リアルタイム解析ダッシュボード")

        @st.fragment(run_every=0.5)
        def render_dashboard():
            if ctx.video_processor is None or not ctx.state.playing:
                st.info("左側の「START」ボタンを押してカメラを有効にしてください。")
                return

            with ctx.video_processor.lock:
                bpm = ctx.video_processor.bpm
                fatigue = ctx.video_processor.fatigue_score
                smile = ctx.video_processor.smile_score
                emotion = ctx.video_processor.dominant_emotion
                probs = dict(ctx.video_processor.emotion_probs)
                chart_list = list(ctx.video_processor.chart_history)
                logs_copy = list(ctx.video_processor.full_logs)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("心拍数 (推定)", f"{int(bpm)} BPM" if bpm > 0 else "計測中...")
            m2.metric("疲労度", f"{int(fatigue)} %")
            m3.metric("笑顔度", f"{int(smile)} %")
            m4.metric("現在の感情", emotion)

            st.divider()

            st.markdown("**喜怒哀楽バランス**")
            for label, val in probs.items():
                c_label, c_bar, c_val = st.columns([1.2, 4, 1])
                c_label.write(label)
                c_bar.progress(int(np.clip(val, 0, 100)))
                c_val.write(f"{int(val)}%")

            st.divider()

            st.markdown("**時系列推移グラフ**")
            if len(chart_list) >= 2:
                df = pd.DataFrame(chart_list).set_index("時刻")
                st.line_chart(df, height=200)
            else:
                st.caption("グラフデータを収集中です...")

            if st.button("計測ログをGoogleドライブにCSV保存", key="save_live_btn", use_container_width=True):
                if logs_copy:
                    filename = f"vital_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    filepath = os.path.join(LOG_DIR, filename)
                    pd.DataFrame(logs_copy).to_csv(filepath, index=False, encoding="utf-8-sig")
                    st.session_state["save_msg"] = f"保存完了: {filename}（全{len(logs_copy)}件）"
                else:
                    st.session_state["save_msg"] = "保存するデータがまだありません。"

            if st.session_state["save_msg"]:
                st.success(st.session_state["save_msg"])

        render_dashboard()

# ==========================================
# タブ2：写真で判定（アップロード・カメラ撮影）
# ==========================================
with tab_photo:
    col_in, col_res = st.columns([1, 1.3], gap="large")

    with col_in:
        st.subheader("画像の入力")
        input_method = st.radio(
            "入力方法を選択してください",
            ["📁 写真をアップロード", "📷 その場でカメラ撮影"],
            horizontal=True,
        )

        pil_img = None
        if input_method == "📁 写真をアップロード":
            uploaded_file = st.file_uploader(
                "顔が写っている画像を選択 (JPG / PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded_file is not None:
                # スマホ写真の向き(EXIF)を自動補正してプレビュー表示
                pil_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
                st.image(pil_img, caption="アップロード画像のプレビュー", use_container_width=True)
        else:
            st.caption("※「リアルタイム解析」がSTART中の場合は、一度STOPしてから撮影してください。")
            camera_photo = st.camera_input("カメラで撮影する")
            if camera_photo is not None:
                pil_img = ImageOps.exif_transpose(Image.open(camera_photo)).convert("RGB")

    with col_res:
        st.subheader("写真の解析結果")

        if pil_img is None:
            st.info("左側から写真をアップロードするか、カメラで撮影するとここに結果が表示されます。")
        else:
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            with st.spinner("写真を解析中..."):
                result = analyze_single_image(img_bgr)

            if not result["face_detected"]:
                st.warning("顔の特徴点がはっきり検出できませんでした。正面を向いた明るい写真でお試しください。")

            # 解析結果のメトリクス表示
            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("心拍数 (推定)", "計測不可", help="心拍数は動画の連続した皮膚色の変化から計算するため、静止画では計測できません。")
            pm2.metric("疲労度", f"{int(result['fatigue_score'])} %")
            pm3.metric("笑顔度", f"{int(result['smile_score'])} %")
            pm4.metric("判定された感情", result["dominant_emotion"])

            st.divider()

            # 喜怒哀楽バランス
            st.markdown("**喜怒哀楽バランス**")
            for label, val in result["emotion_probs"].items():
                c_label, c_bar, c_val = st.columns([1.2, 4, 1])
                c_label.write(label)
                c_bar.progress(int(np.clip(val, 0, 100)))
                c_val.write(f"{int(val)}%")

            st.divider()

            # ランドマーク描画済みの画像とCSV保存
            col_prev, col_save = st.columns([1, 1])
            with col_prev:
                st.image(
                    cv2.cvtColor(result["annotated_img"], cv2.COLOR_BGR2RGB),
                    caption="検出された顔の目・口ポイント",
                    use_container_width=True,
                )
            with col_save:
                st.markdown("**結果の保存**")
                st.caption("この写真の判定結果をGoogleドライブの `logs` フォルダにCSV保存できます。")
                if st.button("写真判定結果をCSV保存", key="save_photo_btn", use_container_width=True):
                    photo_log = [{
                        "日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "モード": "写真判定",
                        "心拍数(BPM)": None,
                        "疲労度(%)": round(result["fatigue_score"], 1),
                        "笑顔度(%)": round(result["smile_score"], 1),
                        "感情": result["dominant_emotion"],
                    }]
                    filename = f"photo_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    filepath = os.path.join(LOG_DIR, filename)
                    pd.DataFrame(photo_log).to_csv(filepath, index=False, encoding="utf-8-sig")
                    st.success(f"保存完了: {filename}")