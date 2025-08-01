# models/chatbot.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise EnvironmentError("GOOGLE_API_KEY not set in .env")

genai.configure(api_key=api_key)
model = genai.GenerativeModel('models/gemini-1.5-flash')

def handle_user_query(user_input):
    prompt = f"""
    A user reported the following energy-related issue:

    "{user_input}"

    As a helpful assistant, provide guidance, troubleshooting advice, or suggestions to resolve it.
    """
    response = model.generate_content(prompt)
    return response.text.strip()