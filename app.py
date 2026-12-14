












































































































import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
#إعدادات صفحة الويب
st.set_page_config(page_title="Weather Prediction App", layout="centered")
st.title("☀️ Weather Prediction Using Machine Learning") 
st.write("Enter the weather conditions below to predict the weather type instantly using Random Forest.")
#تحميل البيانات وتدريب النموذج في الخلفية تلقائياً
@st.cache_resource 
def load_and_train_model(): 
    df = pd.read_csv("seattle-weather.csv", sep=None, engine='python') 
    weather_col = [col for col in df.columns if 'weather' in col.lower()][0]
    le = LabelEncoder()
    df['weather_encoded'] = le.fit_transform(df[weather_col])

    X = df[['precipitation', 'temp_max', 'temp_min', 'wind']]
    Y = df['weather_encoded']

    X_train, X_test, Y_train, _ = train_test_split(X, Y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, Y_train)

    return model, le
model, le = load_and_train_model()
#تصميم خانات إدخال البيانات في الواجهة
st.sidebar.header("Input Weather Features") 
precipitation = st.sidebar.number_input("Precipitation", value=0.0) 
temp_max = st.sidebar.number_input("Temp Max (°C)", value=22.5) 
temp_min = st.sidebar.number_input("Temp Min (°C)", value=10.1) 
wind = st.sidebar.number_input("Wind Speed", value=3.5)
#زر التنبؤ
if st.button("Predict Weather"): 
    sample_weather = [[precipitation, temp_max, temp_min, wind]] 
    prediction_encoded = model.predict(sample_weather) 
    predicted_weather_name = le.inverse_transform(prediction_encoded)
# عرض النتيجة بشكل بارز وجميل
    st.success(f"### Predicted Weather Condition: {predicted_weather_name[0].upper()}")
st.write("---") 
st.info("Built with Python, Scikit-Learn, and Streamlit | Developed by Nada alzwi")
