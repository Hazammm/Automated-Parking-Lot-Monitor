import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class ParkingAnalytics:
    def __init__(self, log_filename="parking_log.csv"):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.log_path = os.path.join(self.project_dir, "data", log_filename)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        
        # If log doesn't exist, pre-populate it with simulated historical data
        if not os.path.exists(self.log_path):
            self.generate_historical_data()
        
        self.load_logs()

    def generate_historical_data(self):
        print("Generating historical parking logs for analysis & ML training...")
        # Generate 7 days of logs (hourly interval)
        end_time = datetime.now()
        start_time = end_time - timedelta(days=7)
        
        timestamps = pd.date_range(start=start_time, end=end_time, freq='h')
        slots = [f"Slot_{i}" for i in range(1, 9)] # 8 slots
        
        data = []
        # Custom probability of occupancy based on hour of the day (simulate rush hours)
        for ts in timestamps:
            hour = ts.hour
            # Higher probability during business hours (9 AM - 6 PM)
            if 9 <= hour <= 18:
                prob = 0.8
            elif 7 <= hour < 9 or 18 < hour <= 21:
                prob = 0.5
            else:
                prob = 0.15
                
            for slot in slots:
                # Randomize occupancy based on time-of-day probability
                status = np.random.choice([1, 0], p=[prob, 1 - prob])
                data.append({
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "slot_id": slot,
                    "status": status # 1 for occupied, 0 for empty
                })
                
        df = pd.DataFrame(data)
        df.to_csv(self.log_path, index=False)
        print(f"Historical logs successfully saved to {self.log_path}")

    def load_logs(self):
        self.df = pd.read_csv(self.log_path)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])

    def log_current_status(self, status_dict):
        # status_dict: {slot_id: is_occupied (bool)}
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_records = []
        for slot_id, is_occupied in status_dict.items():
            new_records.append({
                "timestamp": now,
                "slot_id": slot_id,
                "status": 1 if is_occupied else 0
            })
            
        new_df = pd.DataFrame(new_records)
        new_df.to_csv(self.log_path, mode='a', header=not os.path.exists(self.log_path), index=False)
        
        # Reload current DataFrame
        self.load_logs()

    def get_occupancy_stats(self):
        if self.df.empty:
            return 0.0, {}
            
        # Get latest status for each slot
        latest_idx = self.df.groupby('slot_id')['timestamp'].idxmax()
        latest_df = self.df.loc[latest_idx]
        
        total_slots = len(latest_df)
        occupied_slots = latest_df['status'].sum()
        occupancy_rate = (occupied_slots / total_slots) * 100 if total_slots > 0 else 0.0
        
        status_summary = latest_df.set_index('slot_id')['status'].to_dict()
        return occupancy_rate, status_summary

    def get_peak_hours(self):
        # Extract hour and compute average occupancy rate per hour
        df_copy = self.df.copy()
        df_copy['hour'] = df_copy['timestamp'].dt.hour
        
        # Group by hour and calculate average occupied slots
        hourly_occupancy = df_copy.groupby('hour')['status'].mean() * 100
        return hourly_occupancy.to_dict()

    def get_average_duration(self):
        # Calculate approximate continuous occupancy durations using numpy differences
        df_copy = self.df.sort_values(by=['slot_id', 'timestamp']).copy()
        df_copy['status_diff'] = df_copy.groupby('slot_id')['status'].diff()
        
        durations = []
        for slot in df_copy['slot_id'].unique():
            slot_df = df_copy[df_copy['slot_id'] == slot]
            
            # Find arrival (0 -> 1) and departure (1 -> 0) points
            arrivals = slot_df[slot_df['status_diff'] == 1]['timestamp'].values
            departures = slot_df[slot_df['status_diff'] == -1]['timestamp'].values
            
            # Match arrivals with corresponding departures
            min_len = min(len(arrivals), len(departures))
            if min_len > 0:
                diffs = (departures[:min_len] - arrivals[:min_len]) / np.timedelta64(1, 'h')
                durations.extend(diffs)
                
        return np.mean(durations) if durations else 2.5 # fallback to default 2.5 hours
