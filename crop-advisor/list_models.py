import os
from dotenv import load_dotenv
load_dotenv(r"c:\Users\praji\OneDrive\Documents\AI Agent\project\crop-advisor\.env")
from google import genai

client = genai.Client()
try:
    models = client.models.list()
    for m in models:
        print(f"Name: {m.name}")
except Exception as e:
    print(f"FAILED: {e}")
