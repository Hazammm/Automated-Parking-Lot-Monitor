import os
import google.generativeai as genai

class ParkingRAGBot:
    def __init__(self, api_key=None):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.rules_path = os.path.join(self.project_dir, "docs", "parking_rules.txt")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel("gemini-1.5-flash")
        else:
            self.model = None

    def load_rules(self):
        if not os.path.exists(self.rules_path):
            return "No parking rules available."
        with open(self.rules_path, "r") as f:
            return f.read()

    def get_response(self, query, live_stats_str):
        if not self.api_key:
            return "Please provide a valid Gemini API Key in the sidebar to chat with the assistant."
        
        if not self.model:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
            except Exception as e:
                return f"Failed to initialize Gemini Model: {e}"

        rules_context = self.load_rules()
        
        prompt = f"""You are the Automated Parking Lot Assistant. You help drivers and facility managers with inquiries.
You have access to the official Parking Rules & Guidelines and the current Live Occupancy Statistics.

Official Parking Rules & Guidelines:
---
{rules_context}
---

Current Live Occupancy Statistics:
---
{live_stats_str}
---

User Query: "{query}"

Instructions:
1. Answer the query professionally, politely, and concisely based on the Parking Rules and the Live Statistics provided above.
2. If the user asks about availability, look at the live stats.
3. If the answer cannot be found in the rules or stats, say "I'm sorry, I don't have information about that. Please contact our 24/7 Security Hotline at (555) 019-2831."
4. Do not make up facts or pricing.
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error communicating with Gemini API: {e}"
