import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# 1. การตั้งค่าหน้าเว็บ (UI/UX Configuration)
st.set_page_config(
    page_title="CKD Risk Prediction",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS เพื่อความสวยงาม
st.markdown("""
    <style>
    div.stButton > button:first-child {
        background-color: #0066cc;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
    }
    div.stButton > button:first-child:hover {
        background-color: #0052a3;
        color: white;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# 2. ฟังก์ชันเตรียมข้อมูลและสร้างโมเดล
@st.cache_resource # Cache โมเดลไว้จะได้ไม่ต้อง Train ใหม่ทุกครั้งที่ขยับ UI
def load_and_train_model():
    # โหลด Dataset
    df = pd.read_csv('kidney_disease_dataset.csv')
    
    # กำหนดตัวแปรต้น (Predictor) และตัวแปรตาม (Target)
    features = ['Age', 'Creatinine_Level', 'BUN', 'Diabetes', 'Hypertension', 'GFR', 'Urine_Output']
    X = df[features]
    y = df['CKD_Status']
    
    # สร้างและเทรนโมเดล Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y)
    
    return rf_model, features

# โหลดโมเดล
try:
    model, feature_cols = load_and_train_model()
except FileNotFoundError:
    st.error("⚠️ ไม่พบไฟล์ 'kidney_disease_dataset.csv' กรุณาอัปโหลดไฟล์ไว้ในโฟลเดอร์เดียวกัน")
    st.stop()

# 3. ส่วนแสดงผล UI (Header & Description)
st.title("🩺 AI ทำนายความเสี่ยงโรคไตเรื้อรัง (CKD)")
st.markdown("แอปพลิเคชันนี้ใช้โมเดล **Random Forest** ในการวิเคราะห์ข้อมูลสุขภาพเบื้องต้นและผลตรวจทางห้องปฏิบัติการ เพื่อประเมินความเสี่ยงในการเป็นโรคไตเรื้อรัง")
st.divider()

# 4. ส่วนรับข้อมูลจากผู้ใช้งาน (Input Form)
st.subheader("📋 กรอกข้อมูลสุขภาพของผู้ป่วย")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 👤 ข้อมูลทั่วไปและประวัติโรค")
    age = st.number_input("อายุ (Age - ปี)", min_value=1, max_value=120, value=50, step=1)
    
    # ใช้ Radio button เพื่อ UX ที่ดีกว่าในการเลือก Yes/No
    diabetes_input = st.radio("โรคเบาหวาน (Diabetes)", ["ไม่มี", "มี"])
    diabetes = 1 if diabetes_input == "มี" else 0
    
    hyper_input = st.radio("ความดันโลหิตสูง (Hypertension)", ["ไม่มี", "มี"])
    hypertension = 1 if hyper_input == "มี" else 0

with col2:
    st.markdown("#### 🔬 ผลตรวจทางห้องปฏิบัติการ")
    creatinine = st.number_input("Creatinine Level (mg/dL)", min_value=0.0, max_value=15.0, value=1.0, step=0.1)
    bun = st.number_input("BUN - Blood Urea Nitrogen (mg/dL)", min_value=0.0, max_value=200.0, value=20.0, step=1.0)
    gfr = st.number_input("GFR - Glomerular Filtration Rate", min_value=0.0, max_value=150.0, value=90.0, step=1.0)
    urine_out = st.number_input("Urine Output (ml/day)", min_value=0.0, max_value=5000.0, value=1500.0, step=50.0)

st.divider()

# 5. ส่วนประมวลผลและแสดงผลลัพธ์
if st.button("🔍 ประเมินความเสี่ยง (Predict)"):
    # สร้าง DataFrame จากข้อมูลที่ผู้ใช้กรอก
    input_data = pd.DataFrame([[age, creatinine, bun, diabetes, hypertension, gfr, urine_out]], columns=feature_cols)
    
    # ทำนายผล
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    st.subheader("📊 ผลการประเมิน")
    
    if prediction == 1:
        st.error("#### 🚨 มีความเสี่ยงเป็นโรคไตเรื้อรัง (CKD Positive)")
        st.markdown(f"**ความมั่นใจของโมเดล (Probability):** {prediction_proba[1]:.2%}")
        st.info("💡 คำแนะนำ: ควรปรึกษาแพทย์เพื่อทำการตรวจวินิจฉัยอย่างละเอียดเพิ่มเติม")
    else:
        st.success("#### ✅ ไม่พบความเสี่ยงสูงของโรคไตเรื้อรัง (CKD Negative)")
        st.markdown(f"**ความมั่นใจของโมเดล (Probability):** {prediction_proba[0]:.2%}")
        st.info("💡 คำแนะนำ: ควรรักษาสุขภาพให้แข็งแรง ดื่มน้ำให้เพียงพอ และตรวจสุขภาพประจำปี")

# ส่วนแสดงข้อมูลอ้างอิงใน Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004451.png", width=100) # รูปตกแต่ง
    st.header("เกี่ยวกับแอปพลิเคชัน")
    st.markdown("""
    แอปนี้ใช้เทคนิค Machine Learning (**Random Forest**) 
    ประมวลผลจาก 7 ตัวแปรหลัก:
    - Age
    - Creatinine Level
    - BUN
    - Diabetes
    - Hypertension
    - GFR
    - Urine Output
    """)
    st.caption("พัฒนาโดยผู้เชี่ยวชาญ Data Science & Web UI/UX")