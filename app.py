import streamlit as st
import cv2
import numpy as np
import pandas as pd
from detector_module import TrafficDetector
from traffic_logic import TrafficController # Updated Import
import time

st.set_page_config(page_title="AI Smart Traffic System", layout="wide")

def draw_signal_ui(lane_name, mode):
    # mode: "GREEN", "YELLOW", "RED"
    colors = {"RED": "#ff4b4b", "YELLOW": "#ffeb3b", "GREEN": "#00c853", "Off": "#333"}
    active_color = colors.get(mode, "#333")
    
    st.markdown(f"""
        <div style="background-color: #222; padding: 15px; border-radius: 15px; width: 140px; text-align: center; border: 3px solid {active_color};">
            <p style="color: white; margin-bottom: 5px; font-weight: bold;">{lane_name}</p>
            <div style="background-color: {colors['RED'] if mode == 'RED' else '#333'}; width: 40px; height: 40px; border-radius: 50%; margin: 8px auto; box-shadow: {'0 0 15px #ff4b4b' if mode == 'RED' else 'none'};"></div>
            <div style="background-color: {colors['YELLOW'] if mode == 'YELLOW' else '#333'}; width: 40px; height: 40px; border-radius: 50%; margin: 8px auto; box-shadow: {'0 0 15px #ffeb3b' if mode == 'YELLOW' else 'none'};"></div>
            <div style="background-color: {colors['GREEN'] if mode == 'GREEN' else '#333'}; width: 40px; height: 40px; border-radius: 50%; margin: 8px auto; box-shadow: {'0 0 15px #00c853' if mode == 'GREEN' else 'none'};"></div>
            <p style="color: {active_color}; font-size: 12px; font-weight: bold; margin-top: 5px;">{mode}</p>
        </div>
    """, unsafe_allow_html=True)

st.title("🚦 AI-Based Smart Traffic Management System")
st.divider()

# Sidebar
video_file = st.sidebar.file_uploader("Upload Traffic Video", type=['mp4', 'avi'])
conf_slider = st.sidebar.slider("YOLO Confidence", 0.1, 1.0, 0.5)

if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=["Lane 1", "Lane 2"])

# Initialize the Brain
if 'controller' not in st.session_state:
    st.session_state.controller = TrafficController()

col_vid, col_stats = st.columns([2, 1])

if video_file:
    with open("temp_vid.mp4", "wb") as f:
        f.write(video_file.read())

    detector = TrafficDetector("temp_vid.mp4")
    
    with col_vid:
        video_placeholder = st.empty()
        
    with col_stats:
        metrics_placeholder = st.empty()
        st.markdown("### 🚦 Current Signal State")
        signal_placeholder = st.empty()
        chart_placeholder = st.empty()

    while True:
        frame, counts = detector.process_frame()
        if frame is None: break

        # 1. Update Traffic State via Controller
        m1, m2, s1_color, s2_color = st.session_state.controller.update_state(counts["Lane 1"], counts["Lane 2"])

        # 2. Update Feed
        video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

        # 3. Update Metrics
        with metrics_placeholder.container():
            c1, c2 = st.columns(2)
            c1.metric("Lane 1 Vehicles", counts["Lane 1"], f"Mode: {m1}")
            c2.metric("Lane 2 Vehicles", counts["Lane 2"], f"Mode: {m2}")

        # 4. Update UI Signals
        with signal_placeholder.container():
            sig_col1, sig_col2 = st.columns(2)
            with sig_col1: draw_signal_ui("LANE 1", s1_color)
            with sig_col2: draw_signal_ui("LANE 2", s2_color)

        # 5. History Chart
        new_row = pd.DataFrame([[counts["Lane 1"], counts["Lane 2"]]], columns=["Lane 1", "Lane 2"])
        st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True)
        chart_placeholder.line_chart(st.session_state.history.tail(100))
        
        time.sleep(0.01)

    detector.release()