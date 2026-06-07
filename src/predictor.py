import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
import os

class ParkingPredictor:
    def __init__(self, log_path=None):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.log_path = log_path or os.path.join(self.project_dir, "data", "parking_log.csv")
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False

    def prepare_data(self):
        if not os.path.exists(self.log_path):
            return None
        
        df = pd.read_csv(self.log_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Aggregate hourly: total number of occupied slots at each timestamp
        hourly_df = df.groupby('timestamp')['status'].sum().reset_index()
        hourly_df.rename(columns={'status': 'occupied_count'}, inplace=True)
        
        # Engineer time-based features
        hourly_df['hour'] = hourly_df['timestamp'].dt.hour
        hourly_df['day_of_week'] = hourly_df['timestamp'].dt.dayofweek
        hourly_df['is_weekend'] = hourly_df['timestamp'].dt.dayofweek.isin([5, 6]).astype(int)
        
        # Add lag features (occupancy in previous 1 and 2 hours)
        hourly_df['occupied_lag_1'] = hourly_df['occupied_count'].shift(1)
        hourly_df['occupied_lag_2'] = hourly_df['occupied_count'].shift(2)
        
        # Drop rows with NaN due to shifting
        hourly_df.dropna(inplace=True)
        
        return hourly_df

    def train(self):
        df_feats = self.prepare_data()
        if df_feats is None or df_feats.empty:
            print("Insufficient data to train predictor model.")
            return False
        
        X = df_feats[['hour', 'day_of_week', 'is_weekend', 'occupied_lag_1', 'occupied_lag_2']]
        y = df_feats['occupied_count']
        
        self.model.fit(X, y)
        self.is_trained = True
        print("Scikit-Learn occupancy predictor model trained successfully!")
        return True

    def predict_next_hours(self, current_occupied_count, hours_ahead=3):
        if not self.is_trained:
            # Fallback to simple training if model hasn't been trained yet
            trained = self.train()
            if not trained:
                # Fallback to rule-based prediction if training fails
                return [current_occupied_count] * hours_ahead
                
        predictions = []
        last_val = current_occupied_count
        second_last_val = current_occupied_count # lag 2 fallback
        
        now = datetime.now()
        
        for i in range(1, hours_ahead + 1):
            future_time = now + timedelta(hours=i)
            hour = future_time.hour
            day_of_week = future_time.dayofweek
            is_weekend = 1 if day_of_week in [5, 6] else 0
            
            # Predict using model
            X_pred = pd.DataFrame([{
                'hour': hour,
                'day_of_week': day_of_week,
                'is_weekend': is_weekend,
                'occupied_lag_1': last_val,
                'occupied_lag_2': second_last_val
            }])
            
            pred_val = self.model.predict(X_pred)[0]
            # Clip between 0 and 8 slots
            pred_val = np.clip(pred_val, 0, 8)
            predictions.append(round(pred_val, 1))
            
            # Update lags for next iteration
            second_last_val = last_val
            last_val = pred_val
            
        return predictions

    def get_forecast_profile_today(self):
        # Generates hourly forecast for the next 24 hours starting now
        predictions = []
        now = datetime.now()
        
        # Start with historical average occupancy as mock lags for visual profile
        last_val = 4.0
        second_last_val = 4.0
        
        for hour_offset in range(24):
            future_time = now + timedelta(hours=hour_offset)
            hour = future_time.hour
            day_of_week = future_time.dayofweek
            is_weekend = 1 if day_of_week in [5, 6] else 0
            
            if self.is_trained:
                X_pred = pd.DataFrame([{
                    'hour': hour,
                    'day_of_week': day_of_week,
                    'is_weekend': is_weekend,
                    'occupied_lag_1': last_val,
                    'occupied_lag_2': second_last_val
                }])
                pred_val = self.model.predict(X_pred)[0]
            else:
                # Rule-based profile for display if not trained
                if 9 <= hour <= 18:
                    pred_val = 6.2 if not is_weekend else 3.5
                else:
                    pred_val = 1.5
                    
            pred_val = np.clip(pred_val, 0, 8)
            predictions.append({
                "time": future_time.strftime("%I:00 %p"),
                "expected_occupied": round(pred_val, 1)
            })
            
            second_last_val = last_val
            last_val = pred_val
            
        return pd.DataFrame(predictions)
