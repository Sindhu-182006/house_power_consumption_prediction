import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load API key from .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise EnvironmentError("GOOGLE_API_KEY not set in .env")

# Configure Gemini
genai.configure(api_key=api_key)

# Use the free tier model
model = genai.GenerativeModel(model_name='models/gemini-1.5-flash')

def generate_recommendation(summary_text):
    prompt = f"""
    You are an energy advisor. Based on the following electricity usage summary:

    {summary_text}

    Provide 3 personalized, practical, and energy-saving tips for the household.
    """
    response = model.generate_content(prompt)
    return response.text