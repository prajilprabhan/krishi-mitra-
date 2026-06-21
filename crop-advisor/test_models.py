import os
from dotenv import load_dotenv

load_dotenv(r"c:\Users\praji\OneDrive\Documents\AI Agent\project\crop-advisor\.env")
from google import genai
from google.genai import types

client = genai.Client()
models = [
    'gemini-3.1-flash-lite',
    'gemini-3.1-flash-lite-preview',
    'gemini-2.5-flash-image',
    'gemini-3-flash-preview',
    'gemini-3-pro-preview',
    'gemini-2.5-pro',
    'gemini-3.1-pro-preview',
    'gemini-flash-lite-latest',
    'gemini-pro-latest'
]

img_path = r"c:\Users\praji\OneDrive\Documents\AI Agent\project\crop-advisor\diseased_tomato_leaf.png"
with open(img_path, "rb") as f:
    img_bytes = f.read()

image_part = types.Part.from_bytes(
    data=img_bytes,
    mime_type="image/png"
)

for m in models:
    try:
        res = client.models.generate_content(
            model=m,
            contents=[image_part, "Identify the disease in this plant leaf image. Just print one sentence."]
        )
        print(f"Model {m}: SUCCESS - {res.text.strip()}")
    except Exception as e:
        print(f"Model {m}: FAILED - {type(e).__name__}: {e}")
