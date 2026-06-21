from dotenv import load_dotenv

load_dotenv()
from google import genai

client = genai.Client()
models = [
    'gemini-2.0-flash',
    'gemini-2.0-flash-lite',
    'gemini-2.5-flash',
    'gemini-3.5-flash',
    'gemini-flash-latest'
]

for m in models:
    try:
        res = client.models.generate_content(model=m, contents="hello")
        print(f"Model {m}: SUCCESS - {res.text.strip()}")
    except Exception as e:
        print(f"Model {m}: FAILED - {type(e).__name__}: {e}")
