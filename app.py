import streamlit as st
import numpy as np
import pickle
import os
import plotly.graph_objects as go

# Set page config for a premium wide layout
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ingesting Custom CSS for premium styling (Outfit font, gradient header, glassmorphism cards)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');

/* Apply modern Outfit font across the app */
html, body, [class*="css"], .stMarkdown {
    font-family: 'Outfit', sans-serif;
}

/* Gradient Header */
.main-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.main-subtitle {
    font-size: 1.15rem;
    color: #475569;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* Premium Card Panels */
.glass-card {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(226, 232, 240, 0.8);
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
}

/* Recommendation Item Cards */
.rec-box {
    border-left: 4px solid #4F46E5;
    background-color: #F8FAFC;
    padding: 1rem;
    border-radius: 4px 12px 12px 4px;
    margin-bottom: 0.8rem;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
}

.rec-title {
    font-weight: 700;
    color: #1E293B;
    font-size: 0.95rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.rec-desc {
    color: #475569;
    font-size: 0.88rem;
    margin-top: 0.25rem;
    line-height: 1.4;
}

/* Custom indicator dots for model type */
.indicator-tag {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 1rem;
}
.indicator-mock {
    background-color: #FEF3C7;
    color: #D97706;
}
.indicator-real {
    background-color: #D1FAE5;
    color: #059669;
}
</style>
""", unsafe_allow_html=True)

# 1. System Architecture & Model Loader
MODEL_PATH = "student_model.pkl"

@st.cache_resource
def load_prediction_model(path):
    """
    Attempts to load a trained model from a pickle file.
    Uses @st.cache_resource to load and cache the model structure in memory once.
    """
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                model = pickle.load(f)
            return model, False  # Return model and is_mock=False
        except Exception as e:
            # Silently catch loading exceptions (e.g. library mismatches)
            pass
    return None, True  # Fallback to mock

# Load model
model, is_mock = load_prediction_model(MODEL_PATH)

# 2. Fallback Mock Prediction Function
def mock_predict(study_hours, attendance, prev_marks, sleep_hours, assignment_rate):
    """
    Calculates a structured prediction score (0% - 100%) using a weighted formula.
    Simulates general ML model behavior for testing.
    """
    # Normalize inputs
    norm_study = study_hours / 12.0
    norm_attendance = attendance / 100.0
    norm_prev_marks = prev_marks / 100.0
    
    # Peak optimal sleep performance around 7.5 - 8.5 hours
    norm_sleep_opt = 1.0 - (abs(sleep_hours - 8.0) / 5.0)
    norm_sleep_opt = max(0.0, min(1.0, norm_sleep_opt))
    
    norm_assignments = assignment_rate / 100.0
    
    # Feature weights based on domain importance
    # Attendance: 30%, Previous Marks: 25%, Study Hours: 25%, Assignments: 12%, Sleep: 8%
    raw_score = (
        (norm_attendance * 0.30) +
        (norm_prev_marks * 0.25) +
        (norm_study * 0.25) +
        (norm_assignments * 0.12) +
        (norm_sleep_opt * 0.08)
    ) * 100.0
    
    # Introduce small non-linear modifier (e.g., compounding penalty for very low attendance)
    if attendance < 60:
        raw_score *= (0.5 + (attendance / 120.0))
        
    return float(np.clip(raw_score, 0.0, 100.0))

# 3. Interactive Gauge Chart
def draw_gauge(score, hex_color):
    """
    Generates a premium interactive gauge chart using Plotly Indicator.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={
            'suffix': "%", 
            'font': {'size': 50, 'family': 'Outfit, sans-serif', 'weight': 'bold', 'color': hex_color},
            'valueformat': '.1f'
        },
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1.5, 'tickcolor': "#94A3B8"},
            'bar': {'color': hex_color, 'thickness': 0.25},
            'bgcolor': "#F1F5F9",
            'borderwidth': 1,
            'bordercolor': "#CBD5E1",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.1)'},    # Light Red
                {'range': [50, 79.9], 'color': 'rgba(245, 158, 11, 0.1)'}, # Light Orange
                {'range': [80, 100], 'color': 'rgba(16, 185, 129, 0.1)'}  # Light Green
            ],
            'threshold': {
                'line': {'color': "#1E293B", 'width': 3},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=10, b=10),
        height=220
    )
    return fig

# Title Block
st.markdown('<div class="main-title">Student Performance Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Predict academic performance and receive early intervention insights based on study habits and grades.</div>', unsafe_allow_html=True)

# Main Grid Layout
col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.markdown('<h3 style="margin-top:0px;color:#1E293B;">📊 Input Parameters</h3>', unsafe_allow_html=True)
    
    # We group inputs into a nice card layout
    with st.container():
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        
        # Study Hours
        study_hours = st.slider(
            "📖 Study Hours per Day", 
            min_value=0.0, 
            max_value=12.0, 
            value=6.0, 
            step=0.5,
            help="Average hours spent studying outside classroom lectures."
        )
        
        st.markdown("<div style='margin-bottom:1.2rem;'></div>", unsafe_allow_html=True)
        
        # Attendance
        attendance = st.slider(
            "🏫 Attendance Rate (%)", 
            min_value=0, 
            max_value=100, 
            value=85, 
            step=1,
            help="Overall attendance rate of the student during the current term."
        )
        
        st.markdown("<div style='margin-bottom:1.2rem;'></div>", unsafe_allow_html=True)
        
        # Previous Marks
        prev_marks = st.slider(
            "📝 Previous Marks / Grade (%)", 
            min_value=0, 
            max_value=100, 
            value=75, 
            step=1,
            help="Average grade achieved in prior examinations or coursework."
        )
        
        st.markdown("<div style='margin-bottom:1.2rem;'></div>", unsafe_allow_html=True)
        
        # Sleep Hours
        sleep_hours = st.slider(
            "💤 Sleep Hours per Night", 
            min_value=3.0, 
            max_value=10.0, 
            value=7.5, 
            step=0.5,
            help="Average hours of sleep per night."
        )
        
        st.markdown("<div style='margin-bottom:1.2rem;'></div>", unsafe_allow_html=True)
        
        # Assignment Completion
        assignment_rate = st.slider(
            "✍️ Assignment Completion Rate (%)", 
            min_value=0, 
            max_value=100, 
            value=90, 
            step=1,
            help="Percentage of classroom assignments completed and submitted on time."
        )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main action button
    predict_btn = st.button("🔮 Predict Academic Performance", use_container_width=True, type="primary")

with col2:
    st.markdown('<h3 style="margin-top:0px;color:#1E293B;">🎯 Prediction & Analytics</h3>', unsafe_allow_html=True)
    
    # Model Status indicator
    if is_mock:
        st.markdown('<span class="indicator-tag indicator-mock">⚠️ Running Fallback Mock Model</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="indicator-tag indicator-real">🛡️ Active ML Model Loaded (.pkl)</span>', unsafe_allow_html=True)
        
    # Use session state to persist and display prediction when button is clicked
    if "predicted" not in st.session_state:
        st.session_state.predicted = False
        st.session_state.score = 0.0

    if predict_btn:
        st.session_state.predicted = True
        if not is_mock and model is not None:
            # Predict using loaded model (assumes model has a predict/predict_proba interface)
            try:
                features = np.array([[study_hours, attendance, prev_marks, sleep_hours, assignment_rate]])
                pred_score = model.predict(features)[0]
                # Clamp score
                st.session_state.score = float(np.clip(pred_score, 0.0, 100.0))
            except Exception as e:
                # If prediction fails, fall back to mock
                st.session_state.score = mock_predict(study_hours, attendance, prev_marks, sleep_hours, assignment_rate)
        else:
            # Predict using mock logic
            st.session_state.score = mock_predict(study_hours, attendance, prev_marks, sleep_hours, assignment_rate)

    if st.session_state.predicted:
        score = st.session_state.score
        
        # Risk thresholds mapping
        if score >= 80.0:
            risk_label = "Excellent / Low Risk"
            risk_color = "#10B981" # Green
            risk_func = st.success
            risk_icon = "🟢"
        elif score >= 50.0:
            risk_label = "Average / Moderate Risk"
            risk_color = "#F59E0B" # Orange/Amber
            risk_func = st.warning
            risk_icon = "🟡"
        else:
            risk_label = "At-Risk / High Risk (Needs immediate intervention)"
            risk_color = "#EF4444" # Red
            risk_func = st.error
            risk_icon = "🔴"
            
        # Display Metric using beautiful Plotly gauge
        st.plotly_chart(draw_gauge(score, risk_color), use_container_width=True)
        
        # Risk alert banner
        risk_func(f"**Classification:** {risk_icon} {risk_label}")
        
        # 4. Early Intervention Insights
        st.markdown('<h4 style="margin-top:1.5rem;color:#1E293B;">💡 Smart Recommendations</h4>', unsafe_allow_html=True)
        
        recommendations = []
        
        if attendance < 75:
            recommendations.append({
                "title": "🏫 Low Attendance Alert",
                "desc": f"The student's attendance ({attendance}%) is below the recommended 75% threshold. Attendance is highly correlated with academic continuity. We advise reaching out to the student to identify barriers and encourage attendance in upcoming classes."
            })
            
        if sleep_hours < 6.0:
            recommendations.append({
                "title": "💤 Sleep Hygiene Warning",
                "desc": f"Averaging {sleep_hours} hours of sleep compromises cognitive function, memory recall, and focus. Advise the student to establish a consistent sleep cycle aiming for at least 7-8 hours per night."
            })
            
        if study_hours < 3.0:
            recommendations.append({
                "title": "📚 Insufficient Independent Study",
                "desc": f"Currently studying {study_hours} hours per day. Recommend introducing structured self-study blocks of at least 3 hours daily, emphasizing active recall and practice problems."
            })
            
        if assignment_rate < 70:
            recommendations.append({
                "title": "📝 Assignment Completion Gap",
                "desc": f"The assignment completion rate ({assignment_rate}%) indicates outstanding workload issues. Setting intermediate deadlines or providing tutoring support could help the student submit tasks on time."
            })
            
        if not recommendations:
            st.markdown("""
            <div class="rec-box" style="border-left-color: #10B981;">
                <div class="rec-title">✨ All Behaviors On Track!</div>
                <div class="rec-desc">The student maintains solid study hours, sufficient sleep, high attendance, and consistent assignment completion. Keep supporting these positive habits to sustain academic success.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for rec in recommendations:
                st.markdown(f"""
                <div class="rec-box">
                    <div class="rec-title">{rec['title']}</div>
                    <div class="rec-desc">{rec['desc']}</div>
                </div>
                """, unsafe_allow_html=True)
                
    else:
        # Default empty state
        st.info("👈 Enter the student parameters on the left and click 'Predict Academic Performance' to view results.")
