import streamlit as st
import pandas as pd
import requests
from geopy.distance import geodesic
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
import time
import os

import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from lime import lime_tabular
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF
from io import BytesIO
from googletrans import Translator
import asyncio
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Access variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = os.getenv("GROQ_API_URL")
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# Function to get dynamic explanation from GROQ API
def get_groq_explanation(prompt):
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 500
    }
    
    response = requests.post(GROQ_API_URL, json=data, headers=headers)
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return "Could not generate explanation. Please try again."

# Function to translate explanation based on user language (Asynchronous version)
from deep_translator import GoogleTranslator

async def translate_explanation_async(explanation, target_lang):
    try:
        translated = await asyncio.to_thread(
            GoogleTranslator(source='auto', target=target_lang).translate,
            explanation
        )
        return translated
    except Exception as e:
        st.warning(f"Translation failed: {e}")
        return explanation


# Streamlit setup
st.set_page_config(page_title="Smart Agri App", layout="centered")


user_lang = st.sidebar.selectbox("Choose Language", ["en", "hi", "ta", "te", "kn"])
title_text = asyncio.run(translate_explanation_async("Smart Agri Assistant", user_lang))
st.title("🌾 "+title_text)
service_options = {
    "📈 Market Price Finder": "📈 Market Price Finder",
    "🧪 Fertilizer Recommendation": "🧪 Fertilizer Recommendation",
    "🌿 Crop Recommendation": "🌿 Crop Recommendation"
}

# Translate the display labels
translated_labels = {key: asyncio.run(translate_explanation_async(label, user_lang)) for key, label in service_options.items()}

# Show radio with translated labels, but keep internal values in English
option = st.sidebar.radio(
    label=asyncio.run(translate_explanation_async("Choose a Service", user_lang)),
    options=list(service_options.keys()),
    format_func=lambda key: translated_labels[key]
)



# Load Market Data
@st.cache_data
def load_market_data():
    df = pd.read_csv(r"C:\Users\user\Downloads\9ef84268-d588-465a-a308-a864a43d0070.csv")
    df['Arrival_Date'] = pd.to_datetime(df['Arrival_Date'], dayfirst=True)
    df['Modal_x0020_Price'] = pd.to_numeric(df['Modal_x0020_Price'], errors='coerce')
    return df.dropna(subset=['Modal_x0020_Price'])

def load_cache():
    try:
        with open('location_cache.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return {}

def save_cache(cache):
    with open('location_cache.pkl', 'wb') as f:
        pickle.dump(cache, f)

def get_location(place, geolocator, cache):
    if place in cache:
        return cache[place]
    try:
        location = geolocator.geocode(f"{place}, India")
        if location:
            coords = (location.latitude, location.longitude)
            cache[place] = coords
            save_cache(cache)
            return coords
    except (GeocoderTimedOut, GeocoderServiceError):
        time.sleep(1)
        return get_location(place, geolocator, cache)
    except Exception as e:
        st.warning(f"Geocoding failed for {place}: {e}")
        return None

# ----------- Market Price Finder -----------
if option == "📈 Market Price Finder":
    subheader_text = asyncio.run(translate_explanation_async("Market Recommendation System", user_lang))
    st.subheader("📍"+subheader_text)

    df = load_market_data()
    crop = st.selectbox(
    asyncio.run(translate_explanation_async("Choose Crop", user_lang)),
    sorted(df['Commodity'].dropna().unique()))

    state = st.text_input(
    asyncio.run(translate_explanation_async("State", user_lang)),
    "Assam")

    district = st.text_input(
    asyncio.run(translate_explanation_async("District", user_lang)),
    "Dhubri")


    if st.button(asyncio.run(translate_explanation_async("Find Best Market",user_lang))):
        with st.spinner("Finding best market..."):
            geolocator = Nominatim(user_agent="market_locator", timeout=10)
            cache = load_cache()
            user_location = get_location(f"{district}, {state}", geolocator, cache)

            if not user_location:
                st.error("Could not find your location.")
                st.stop()

            crop_data = df[df['Commodity'].str.lower() == crop.lower()]
            if crop_data.empty:
                st.warning("No data found for this crop.")
                st.stop()

            latest_date = crop_data['Arrival_Date'].max()
            latest_data = crop_data[crop_data['Arrival_Date'] == latest_date]

            results = []
            for _, row in latest_data.iterrows():
                market_place = f"{row['Market']}, {row['District']}, {row['State']}"
                market_location = get_location(market_place, geolocator, cache)
                if not market_location:
                    continue

                distance = geodesic(user_location, market_location).kilometers
                price = row['Modal_x0020_Price']
                score = (price / 100) - (distance / 50)

                results.append({
                    'Market': row['Market'],
                    'District': row['District'],
                    'State': row['State'],
                    'Price (Rs)': price,
                    'Distance (km)': round(distance, 2),
                    'Score': round(score, 2)
                })

            if results:
                results_df = pd.DataFrame(results).sort_values(by='Score', ascending=False)
                st.success(f"✅ Best Market for {crop}")
                st.table(results_df.head(1))
                st.write("This market has the highest profit potential based on price and proximity.")

                # Get dynamic explanation from GROQ API
                explanation_prompt = f"Given that the price of {crop} is {results_df['Price (Rs)'].iloc[0]} Rs at the top-ranked market, explain the significance of the distance from the user's location and why this market is the most optimal choice."
                explanation = get_groq_explanation(explanation_prompt)

                # Translate explanation to user-selected language
                translated_explanation = asyncio.run(translate_explanation_async(explanation, user_lang))
                st.write(translated_explanation)

                with st.expander("📊 All Markets"):
                    st.dataframe(results_df, use_container_width=True)
                import plotly.express as px

                # Prepare coordinates for top 10 markets
                top_10_df = results_df.head(10).copy()
                latitudes = []
                longitudes = []

                for _, row in top_10_df.iterrows():
                    loc = get_location(f"{row['Market']}, {row['District']}, {row['State']}", geolocator, cache)
                    if loc:
                        latitudes.append(loc[0])
                        longitudes.append(loc[1])
                    else:
                        latitudes.append(None)
                        longitudes.append(None)

                top_10_df['Latitude'] = latitudes
                top_10_df['Longitude'] = longitudes
                top_10_df = top_10_df.dropna(subset=['Latitude', 'Longitude'])

                # Add user location
                user_df = pd.DataFrame([{
                    'Market': 'You',
                    'District': district,
                    'State': state,
                    'Latitude': user_location[0],
                    'Longitude': user_location[1],
                    'Price (Rs)': 0,
                    'Distance (km)': 0,
                    'Score': 0
                }])

                map_df = pd.concat([user_df, top_10_df], ignore_index=True)

                # Plot with Plotly
                fig = px.scatter_mapbox(
                    map_df,
                    lat="Latitude",
                    lon="Longitude",
                    hover_name="Market",
                    hover_data=["State", "District", "Price (Rs)", "Distance (km)", "Score"],
                    color="Market",
                    zoom=4,
                    height=600
                )

                fig.update_layout(
                    mapbox_style="open-street-map",
                    title="Top 10 Marketplaces and Your Location",
                    margin={"r":0,"t":30,"l":0,"b":0}
                )
                

                fig.update_traces(marker=dict(size=12))
                st.subheader("🗺️ Market Locations Map")
                st.plotly_chart(fig, use_container_width=True)

            else:
                st.warning("No market data available.")

# ----------- Fertilizer Recommendation -----------
elif option == "🧪 Fertilizer Recommendation":
    import os
    import pickle
    import random
   
    from sklearn.metrics import accuracy_score

    subheader_text = asyncio.run(translate_explanation_async("🧪 Fertilizer Recommender", user_lang))
    st.subheader(subheader_text)

    fert_df = pd.read_csv(r"C:\Users\user\Downloads\Fertilizer%20Prediction.csv")

    # Encode soil and crop types
    label_encoders = {}
    for col in ['Soil Type', 'Crop Type']:
        le = LabelEncoder()
        fert_df[col] = le.fit_transform(fert_df[col])
        label_encoders[col] = le

    # Encode target
    fert_target_encoder = LabelEncoder()
    fert_df['Fertilizer Name'] = fert_target_encoder.fit_transform(fert_df['Fertilizer Name'])

    X = fert_df.drop('Fertilizer Name', axis=1)
    y = fert_df['Fertilizer Name']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    # Define models
    models = {
        "Random Forest": RandomForestClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVC": SVC(probability=True),
        "KNN": KNeighborsClassifier(),
        "Gradient Boosting": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier()
    }

    # Display accuracy for all models
    #st.subheader("🔍 Model Accuracy Comparison")
    model_accuracies = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        model_accuracies[name] = acc
        

    # Select best model
    best_model_name = max(model_accuracies, key=model_accuracies.get)
    best_model = models[best_model_name]
    best_model.fit(X, y)  # Retrain on full data

    # --- Q-learning Helper Functions ---
    def get_state_key(temp, humidity, moisture, soil, crop, nitrogen, potassium, phosphorous):
        return (round(temp), round(humidity), round(moisture), soil, crop,
                round(nitrogen), round(potassium), round(phosphorous))

    def select_action(state_key, fertilizers, epsilon=0.1):
        if state_key not in q_table or random.random() < epsilon:
            return random.choice(fertilizers)
        return max(q_table[state_key], key=q_table[state_key].get)

    def update_q_table(state_key, action, reward, alpha=0.1):
        if state_key not in q_table:
            q_table[state_key] = {a: 0.0 for a in fert_target_encoder.classes_}
        current_q = q_table[state_key][action]
        q_table[state_key][action] = current_q + alpha * (reward - current_q)

    # Load or initialize Q-table
    q_table_path = "fertilizer_q_table.pkl"
    if os.path.exists(q_table_path):
        with open(q_table_path, "rb") as f:
            q_table = pickle.load(f)
    else:
        q_table = {}

    # --- Input Form ---
    with st.form("Fertilizer Form"):
        cols = st.columns(4)
        temp = cols[0].number_input(asyncio.run(translate_explanation_async("Temperature", user_lang)), 0.0, 100.0, 28.0)
        humidity = cols[1].number_input(asyncio.run(translate_explanation_async("Humidity", user_lang)), 0.0, 100.0, 50.0)
        moisture = cols[2].number_input(asyncio.run(translate_explanation_async("Moisture", user_lang)), 0.0, 100.0, 40.0)
        soil = cols[3].selectbox(asyncio.run(translate_explanation_async("Soil Type", user_lang)), label_encoders['Soil Type'].classes_)

        crop = st.selectbox(asyncio.run(translate_explanation_async("Crop Type", user_lang)), label_encoders['Crop Type'].classes_)

        col2 = st.columns(3)
        nitrogen = col2[0].number_input(asyncio.run(translate_explanation_async("Nitrogen", user_lang)), 0, 100, 35)
        potassium = col2[1].number_input(asyncio.run(translate_explanation_async("Potassium", user_lang)), 0, 100, 0)
        phosphorous = col2[2].number_input(asyncio.run(translate_explanation_async("Phosphorous", user_lang)), 0, 100, 0)

        submit_fertilizer = st.form_submit_button(asyncio.run(translate_explanation_async("Recommend Fertilizer", user_lang)))

    # --- On Submit ---
    if submit_fertilizer:
        input_df = pd.DataFrame([[temp, humidity, moisture,
                                  label_encoders['Soil Type'].transform([soil])[0],
                                  label_encoders['Crop Type'].transform([crop])[0],
                                  nitrogen, potassium, phosphorous]], columns=X.columns)

        state_key = get_state_key(temp, humidity, moisture,
                                  label_encoders['Soil Type'].transform([soil])[0],
                                  label_encoders['Crop Type'].transform([crop])[0],
                                  nitrogen, potassium, phosphorous)

        supervised_pred = best_model.predict(input_df)[0]
        supervised_name = fert_target_encoder.inverse_transform([supervised_pred])[0]

        rl_action = select_action(state_key, fert_target_encoder.classes_, epsilon=0.1)

        # RL Accuracy tracking
        if 'rl_correct' not in st.session_state:
            st.session_state['rl_correct'] = 0
            st.session_state['rl_total'] = 0

        if rl_action == supervised_name:
            st.session_state['rl_correct'] += 1
        st.session_state['rl_total'] += 1
        rl_accuracy = st.session_state['rl_correct'] / st.session_state['rl_total']

        #st.write(f"✅ RL Accuracy (agreement with supervised): {rl_accuracy:.2f}")
        #st.info(f"🧠 Supervised Model Suggestion: **{supervised_name}**")
        st.success(f"🤖 RL Agent Suggestion: **{rl_action}**")

        # Explanation using LLM
        explanation_prompt = f"""Given the following conditions: Temperature: {temp}°C, Humidity: {humidity}%, Moisture: {moisture}%, 
Soil Type: {soil}, Crop Type: {crop}, Nitrogen: {nitrogen}, Potassium: {potassium}, Phosphorous: {phosphorous}, 
explain why the fertilizer **{rl_action}** is recommended."""
        explanation = get_groq_explanation(explanation_prompt)
        translated_explanation = asyncio.run(translate_explanation_async(explanation, user_lang))
        st.write(translated_explanation)

        # --- Feedback ---
        if "feedback_submitted" not in st.session_state:
            st.session_state["feedback_submitted"] = False

        if not st.session_state["feedback_submitted"]:
            with st.form("feedback_form"):
                feedback = st.radio("🧠 Was this recommendation helpful?", ["👍 Yes", "👎 No"], key="feedback_radio")
                rating = st.slider("⭐ Rate this recommendation (1-5)", 1, 5, 3, key="rating_slider")
                submit_feedback = st.form_submit_button("Submit Feedback")

                if submit_feedback:
                    reward = rating - 3
                    update_q_table(state_key, rl_action, reward)

                    with open(q_table_path, "wb") as f:
                        pickle.dump(q_table, f)

                    feedback_data = {
                        "temperature": temp,
                        "humidity": humidity,
                        "moisture": moisture,
                        "soil": soil,
                        "crop": crop,
                        "nitrogen": nitrogen,
                        "potassium": potassium,
                        "phosphorous": phosphorous,
                        "supervised_model": supervised_name,
                        "rl_action": rl_action,
                        "feedback": feedback,
                        "rating": rating
                    }

                    feedback_df = pd.DataFrame([feedback_data])
                    feedback_path = "fertilizer_feedback_log.csv"
                    if os.path.exists(feedback_path):
                        feedback_df.to_csv(feedback_path, mode='a', index=False, header=False)
                    else:
                        feedback_df.to_csv(feedback_path, index=False)

                    st.session_state["feedback_submitted"] = True

                    try:
                        feedback_all = pd.read_csv("fertilizer_feedback_log.csv")
                        avg_rating_rl = feedback_all['rating'].mean()
                        st.write(f"⭐ Average RL Rating: {avg_rating_rl:.2f} / 5")
                    except:
                        st.warning("No feedback available yet to calculate average RL rating.")

                    st.experimental_rerun()
        else:
            st.success("✅ Feedback submitted! Thank you for helping improve the model.")


# ----------- Crop Recommendation -----------
elif option == "🌿 Crop Recommendation":
    st.subheader("🌿 "+asyncio.run(translate_explanation_async("Crop Recommender System", user_lang)))

    
    df_crop = pd.read_csv(r"C:\Users\user\Downloads\crop_recommendation.csv")
    X = df_crop.drop("label", axis=1)
    y = df_crop['label']

    models = [
        RandomForestClassifier(),
        GradientBoostingClassifier(),
        AdaBoostClassifier(),
        LogisticRegression(max_iter=1000),
        SVC(probability=True),
        KNeighborsClassifier()
    ]

    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    best_model = max(models, key=lambda m: accuracy_score(y_test, m.fit(X_train, y_train).predict(X_test)))
    best_model.fit(X, y)

   # main_app.py

    import streamlit as st
    import pandas as pd
    from www import setup_mqtt, get_iot_data

# Initialize MQTT once
    mqtt_client = setup_mqtt()



    input_mode_label = asyncio.run(translate_explanation_async("Select Input Mode", user_lang))
    manual_option = asyncio.run(translate_explanation_async("Manual", user_lang))
    iot_option = asyncio.run(translate_explanation_async("IoT Data", user_lang))

    # Mapping translated values to internal values
    input_mode_options = {
        manual_option: "Manual",
        iot_option: "IoT Data"
    }

    input_mode = st.radio(input_mode_label, list(input_mode_options.keys()))
    selected_input_mode = input_mode_options[input_mode]

    with st.form("Crop Form"):
        if selected_input_mode == "Manual":
            cols = st.columns(3)
            N = cols[0].number_input(asyncio.run(translate_explanation_async("Nitrogen", user_lang)), 0, 200, 90)
            P = cols[1].number_input(asyncio.run(translate_explanation_async("Phosphorous", user_lang)), 0, 200, 42)
            K = cols[2].number_input(asyncio.run(translate_explanation_async("Potassium", user_lang)), 0, 200, 43)
        
            cols2 = st.columns(3)
            temp = cols2[0].number_input(asyncio.run(translate_explanation_async("Temperature (°C)", user_lang)), 0.0, 50.0, 24.0)
            humidity = cols2[1].number_input(asyncio.run(translate_explanation_async("Humidity (%)", user_lang)), 0.0, 100.0, 80.0)
            ph = cols2[2].number_input(asyncio.run(translate_explanation_async("pH", user_lang)), 0.0, 14.0, 6.5)
        
            rainfall = st.number_input(asyncio.run(translate_explanation_async("Rainfall (mm)", user_lang)), 0.0, 500.0, 50.0)
            

        else:
            # Fetch IoT data
            data = get_iot_data()
            st.write("Using IoT Data:", data)

            N = data["Nitrogen"]
            P = data["Phosphorous"]
            K = data["Potassium"]
            temp = data["Temperature"]
            humidity = data["Humidity"]
            ph = data["pH"]
            rainfall = data["Rainfall"]

        submit_crop = st.form_submit_button(asyncio.run(translate_explanation_async("Recommend Crop", user_lang)))


    

    # Add your prediction logic here
    # prediction = best_model.predict(input_data)[0]
    # st.success(f"✅ Recommended Crop: **{prediction}**")


    if submit_crop:
        input_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], columns=X.columns)
        prediction = best_model.predict(input_data)[0]
        st.success(f"✅ Recommended Crop: **{prediction}**")

        explanation_prompt = f"Given the following conditions: Nitrogen: {N}, Phosphorous: {P}, Potassium: {K}, Temperature: {temp}°C, Humidity: {humidity}%, pH: {ph}, Rainfall: {rainfall}mm, explain why the recommended crop is **{prediction}**."
        explanation = get_groq_explanation(explanation_prompt)

        # Translate explanation to user-selected language
        translated_explanation = asyncio.run(translate_explanation_async(explanation, user_lang))
        st.write(translated_explanation)


        