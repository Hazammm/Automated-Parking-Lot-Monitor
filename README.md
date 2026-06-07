# 🚗 AI-Powered Smart Parking Monitor & Assistant

This is an end-to-end AI/ML application that combines **Computer Vision (OpenCV)**, **Deep Learning (PyTorch)**, **Data Analytics (NumPy & Pandas)**, **Predictive Machine Learning (Scikit-Learn)**, and a **RAG Chatbot (Gemini API)** to manage and query a parking lot's operations.

---

## Features

1. **Computer Vision & Deep Learning (OpenCV + PyTorch):**
   - Streamlit plays a video feed of the parking lot/road.
   - Pre-trained PyTorch MobileNetV3 SSD model processes frames to detect vehicles (cars, trucks, buses).
   - OpenCV calculates overlaps between vehicles and pre-configured parking slot bounding boxes to determine real-time occupancy.
   - Supports a high-speed simulated mode if your CPU does not have GPU acceleration.

2. **Data Logging & Statistics (NumPy & Pandas):**
   - Tracks when spots transition between free/occupied.
   - Logs timestamped state changes in `data/parking_log.csv`.
   - Pre-populates a 7-day realistic historical dataset on first run.
   - Calculates the average duration of parking sessions using NumPy vector difference operations.

3. **Machine Learning Forecasting (Scikit-Learn):**
   - Features engineered from timestamps: `hour`, `day_of_week`, `is_weekend`, and lag occupancy values.
   - Trains a `RandomForestRegressor` on historical log data to predict parking lot occupancy trends for the next 24 hours.

4. **Retrieval-Augmented Generation (RAG) Chatbot:**
   - Powered by **Google Gemini API**.
   - Indexes a text knowledge base (`docs/parking_rules.txt`) containing rates, EV charging coordinates, and security rules.
   - Injects real-time database stats (number of open slots, EV slot status) so the assistant answers questions with live data!

---

## Project Structure

```text
parking_monitor/
├── data/
│   └── parking_feed.mp4         # Sample video feed for camera overlay
├── docs/
│   └── parking_rules.txt        # Knowledge base document for RAG chatbot
├── src/
│   ├── __init__.py
│   ├── download_video.py        # Script to download a default testing video
│   ├── detector.py              # OpenCV + PyTorch vehicle detector
│   ├── analytics.py             # Pandas + NumPy logging and statistics
│   ├── predictor.py             # Scikit-Learn RandomForest forecaster
│   ├── rag_bot.py               # RAG chatbot using Gemini API
│   └── app.py                   # Streamlit web app interface
├── requirements.txt             # Project library list
└── README.md                    # Project documentation (this file)
```

---

## Quick Setup & Run Instructions

### 1. Install Dependencies
Open terminal/cmd inside the `parking_monitor` folder and run:
```bash
pip install -r requirements.txt
```

### 2. Run the Application
Start the Streamlit dashboard:
```bash
streamlit run src/app.py
```
This will automatically open the dashboard in your web browser.

*Note: On first launch, the script will automatically create a mock 7-day historical dataset and train the ML predictor model so that the charts show data immediately.*

---

## Using Custom Islamabad/Faisal Mosque Flyover Video

If you want to use the famous drone footage of Faisal Avenue / Faisal Mosque flyover:
1. Search YouTube for: `"Islamabad Faisal Avenue drone view"` or `"Faisal Mosque flyover traffic drone"`.
2. Copy the video link and use a utility like `yt-dlp` or an online video downloader to save the video as an `.mp4` file.
3. Rename the downloaded file to `parking_feed.mp4`.
4. Copy and replace the existing file at `C:\Users\Hazam\Desktop\parking_monitor\data\parking_feed.mp4`.
5. Open `src/app.py` and start the feed! The PyTorch vehicle detector will automatically detect cars on the road/flyover and toggle the overlays in real-time.
