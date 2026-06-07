import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import os
from datetime import datetime

# Import local modules
from detector import ParkingDetector
from analytics import ParkingAnalytics
from predictor import ParkingPredictor
from rag_bot import ParkingRAGBot

# Page Configuration
st.set_page_config(
    page_title="Smart Parking Monitor & Assistant",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
            color: white;
            text-align: center;
        }
        
        .metric-value {
            font-size: 2.2rem;
            font-weight: 700;
            color: #38bdf8;
            margin-bottom: 5px;
        }
        
        .metric-label {
            font-size: 0.9rem;
            font-weight: 400;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        .slot-free {
            background-color: #065f46;
            color: #34d399;
            padding: 4px 10px;
            border-radius: 8px;
            font-weight: 600;
            display: inline-block;
        }
        
        .slot-occupied {
            background-color: #7f1d1d;
            color: #f87171;
            padding: 4px 10px;
            border-radius: 8px;
            font-weight: 600;
            display: inline-block;
        }
        
        .title-container {
            margin-bottom: 30px;
            border-bottom: 2px solid #334155;
            padding-bottom: 15px;
        }
    </style>
""", unsafe_allow_html=True)

# Project Paths
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(project_dir, "data", "parking_feed.mp4")

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "running" not in st.session_state:
    st.session_state.running = False
if "slot_status" not in st.session_state:
    st.session_state.slot_status = {f"Slot_{i}": False for i in range(1, 9)}

# Define pre-configured parking slots (bounding boxes in format [x1, y1, x2, y2])
# Optimized coordinates for 768x432 video (typical resolution for sample video)
PARKING_SLOTS = {
    "Slot_1": [40, 100, 160, 160],
    "Slot_2": [40, 240, 160, 300],
    "Slot_3": [200, 100, 320, 160],
    "Slot_4": [200, 240, 320, 300],
    "Slot_5": [440, 100, 560, 160],
    "Slot_6": [440, 240, 560, 300],
    "Slot_7": [600, 100, 720, 160],
    "Slot_8": [600, 240, 720, 300],
}

# Sidebar - Settings & Configuration
st.sidebar.title("🛠️ Configuration")
gemini_key = st.sidebar.text_input("Gemini API Key", type="password", value=os.environ.get("GEMINI_API_KEY", ""))
use_pytorch = st.sidebar.checkbox("Use PyTorch CNN Detector", value=True, help="Uncheck to run in high-speed Simulation mode (useful for slower CPUs)")
fps_limit = st.sidebar.slider("Frame Processing Interval", min_value=1, max_value=30, value=10, help="Analyze every N-th frame to boost performance")

# Initialize Modules
@st.cache_resource
def get_detector():
    return ParkingDetector()

@st.cache_resource
def get_analytics():
    return ParkingAnalytics()

@st.cache_resource
def get_predictor():
    p = ParkingPredictor()
    p.train()
    return p

analytics = get_analytics()
predictor = get_predictor()

if use_pytorch:
    try:
        detector = get_detector()
    except Exception as e:
        st.sidebar.warning(f"Failed to load PyTorch model. Falling back to Simulation mode. Error: {e}")
        use_pytorch = False

# Sidebar - Control Panel
st.sidebar.markdown("---")
st.sidebar.subheader("🕹️ Control Panel")
start_col, stop_col = st.sidebar.columns(2)
if start_col.button("▶️ Start Feed", use_container_width=True):
    st.session_state.running = True
if stop_col.button("⏸️ Pause Feed", use_container_width=True):
    st.session_state.running = False

if st.sidebar.button("🧹 Reset Data Logs", use_container_width=True):
    analytics.generate_historical_data()
    predictor.train()
    st.success("Data logs reset and model retrained!")

# Layout
st.markdown("""
    <div class="title-container">
        <h1 style='margin:0; color:#38bdf8;'>🚗 Smart Parking Monitor & Assistant</h1>
        <p style='margin:5px 0 0 0; color:#94a3b8; font-size:1.1rem;'>AI-Powered Camera Feed Analytics, Predictive Forecasting & RAG Assistant</p>
    </div>
""", unsafe_allow_html=True)

# Metrics Dashboard
occupancy_rate, live_status = analytics.get_occupancy_stats()
if not live_status:
    # Use current session state if file reload is in progress
    live_status = st.session_state.slot_status
    occupied_count = sum(live_status.values())
    occupancy_rate = (occupied_count / 8) * 100
else:
    st.session_state.slot_status = live_status
    occupied_count = sum(live_status.values())

free_spots = 8 - occupied_count

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{occupancy_rate:.1f}%</div>
            <div class="metric-label">Occupancy Rate</div>
        </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{free_spots} / 8</div>
            <div class="metric-label">Available Slots</div>
        </div>
    """, unsafe_allow_html=True)
with col3:
    avg_dur = analytics.get_average_duration()
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_dur:.1f} hrs</div>
            <div class="metric-label">Avg Session Duration</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Grid Layout: Video Feed + Live Slot status
main_col, side_col = st.columns([2, 1])

with main_col:
    st.subheader("📹 Live Camera Feed & Vision Overlay")
    video_placeholder = st.empty()
    
    if st.session_state.running:
        if not os.path.exists(video_path):
            st.error(f"Sample video file not found at: {video_path}. Please run download_video.py.")
        else:
            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            
            # Loop playback
            while cap.isOpened() and st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    # Reset video to loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                
                frame_idx += 1
                
                # Dynamic detection (PyTorch or Simulated)
                if frame_idx % fps_limit == 0:
                    if use_pytorch:
                        # PyTorch detection
                        new_status, vehicles = detector.process_slots(frame, PARKING_SLOTS)
                        st.session_state.slot_status = new_status
                        analytics.log_current_status(new_status)
                    else:
                        # Simulated occupancy logic (randomly toggle based on frame time to show interactivity)
                        simulated_status = {}
                        sec = time.time()
                        for i, (slot_id, _) in enumerate(PARKING_SLOTS.items()):
                            # Use sin wave based on current time to make slots alternate states organically
                            simulated_status[slot_id] = np.sin(sec / 15.0 + i) > 0.0
                        st.session_state.slot_status = simulated_status
                        analytics.log_current_status(simulated_status)
                
                # Visual Drawing (OpenCV)
                annotated_frame = frame.copy()
                for slot_id, box in PARKING_SLOTS.items():
                    x1, y1, x2, y2 = box
                    is_occupied = st.session_state.slot_status.get(slot_id, False)
                    color = (0, 0, 255) if is_occupied else (0, 255, 0) # BGR
                    thickness = 3
                    
                    # Draw parking box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                    # Label slot
                    cv2.putText(annotated_frame, slot_id, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    # Draw occupancy label
                    status_text = "OCCUPIED" if is_occupied else "FREE"
                    cv2.putText(annotated_frame, status_text, (x1 + 5, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # Show annotated frame in streamlit
                video_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                time.sleep(0.03) # Match original ~30fps playback rate
                
            cap.release()
    else:
        # Show placeholder image
        placeholder_img = np.zeros((432, 768, 3), dtype=np.uint8)
        # Add text
        cv2.putText(placeholder_img, "Feed Paused. Click 'Start Feed' to begin.", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
        # Draw bounding boxes in grey
        for slot_id, box in PARKING_SLOTS.items():
            x1, y1, x2, y2 = box
            cv2.rectangle(placeholder_img, (x1, y1), (x2, y2), (71, 85, 105), 1)
            cv2.putText(placeholder_img, slot_id, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (71, 85, 105), 1)
        video_placeholder.image(placeholder_img, use_container_width=True)

with side_col:
    st.subheader("⚡ Live Slot Status")
    for slot_id, is_occupied in st.session_state.slot_status.items():
        status_label = "OCCUPIED" if is_occupied else "FREE"
        style_class = "slot-occupied" if is_occupied else "slot-free"
        
        # Determine extra properties (EV charging slots are 7 & 8)
        is_ev = "⚡ EV Capable" if slot_id in ["Slot_7", "Slot_8"] else ""
        
        st.markdown(f"""
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 10px; border-bottom: 1px solid #334155;">
                <span style="font-weight: 600;">{slot_id} <span style="font-size:0.8rem; color:#f59e0b;">{is_ev}</span></span>
                <span class="{style_class}">{status_label}</span>
            </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# Row 2: Analytics graphs & Predictive forecasting
graph_col, bot_col = st.columns([1, 1])

with graph_col:
    st.subheader("📊 Occupancy Trends & ML Forecasting")
    tab1, tab2 = st.tabs(["🕒 24-Hour Availability Forecast", "📈 Peak Hour Rates"])
    
    with tab1:
        # Get machine learning forecast from model
        forecast_df = predictor.get_forecast_profile_today()
        st.line_chart(forecast_df.set_index("time"), y="expected_occupied", color="#38bdf8")
        st.caption("Forecasting modeled using a Scikit-Learn RandomForestRegressor trained on historical logs.")
        
    with tab2:
        # Load hourly trends using Pandas
        peak_hours = analytics.get_peak_hours()
        peak_df = pd.DataFrame(list(peak_hours.items()), columns=["Hour of Day", "Avg Occupancy (%)"])
        st.bar_chart(peak_df.set_index("Hour of Day"), y="Avg Occupancy (%)", color="#34d399")

with bot_col:
    st.subheader("🤖 Parking Lot Q&A Assistant (RAG)")
    
    # Initialize RAG Bot
    rag_bot = ParkingRAGBot(api_key=gemini_key)
    
    # Formulate current live stats string for RAG injector
    occupied_slots_str = ", ".join([k for k, v in st.session_state.slot_status.items() if v])
    free_slots_str = ", ".join([k for k, v in st.session_state.slot_status.items() if not v])
    live_stats_str = f"""
    - Total Spots: 8
    - Current Occupancy Rate: {occupancy_rate:.1f}%
    - Occupied Spots: {occupied_count} ({occupied_slots_str if occupied_slots_str else 'None'})
    - Free Spots: {free_spots} ({free_slots_str if free_slots_str else 'None'})
    - Average Parking Duration: {avg_dur:.1f} hours
    - EV slots 7 and 8 occupancy: Slot 7 is {'occupied' if st.session_state.slot_status.get('Slot_7') else 'free'}, Slot 8 is {'occupied' if st.session_state.slot_status.get('Slot_8') else 'free'}
    """
    
    # Chat display container
    chat_container = st.container(height=300)
    with chat_container:
        for role, text in st.session_state.chat_history:
            with st.chat_message(role):
                st.write(text)
                
    # Chat input
    if user_msg := st.chat_input("Ask about parking rules, EV charging, rates, or current status..."):
        # Append user message
        st.session_state.chat_history.append(("user", user_msg))
        with chat_container:
            with st.chat_message("user"):
                st.write(user_msg)
                
        # Generate and append bot response
        with st.spinner("Retrieving parking rules & generating response..."):
            bot_reply = rag_bot.get_response(user_msg, live_stats_str)
            
        st.session_state.chat_history.append(("assistant", bot_reply))
        with chat_container:
            with st.chat_message("assistant"):
                st.write(bot_reply)
