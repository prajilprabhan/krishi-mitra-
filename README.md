# Crop Advisor System

This repository contains the **Crop Advisor** system, an ADK-based multi-agent assistant designed to help smallholder farmers diagnose plant health issues and receive localized, timely advice on weather urgency and government schemes.

---

## 📂 Project Structure

```
project/
├── .agents-cli-spec.md        # Core product spec and safety rules
├── README.md                  # This file: Project procedures and developer documentation
└── crop-advisor/              # Core ADK agent project
    ├── app/                   # Agent code directory
    │   ├── agent.py           # Contains agents (diagnosis, advisory, orchestrator) & custom tools
    │   └── fast_api_app.py    # FastAPI web application entry point
    ├── pyproject.toml         # Python dependencies
    └── uv.lock                # Locked dependencies (managed by uv)
```

---

## 🤖 Agents & Orchestration

The system coordinates three specialized agents:

1. **Diagnosis Agent (`diagnosis_agent`)**:
   - Analyzes plant leaf symptoms using multimodal input.
   - Evaluates confidence ('High', 'Medium', or 'Low') and lists symptoms.
   - Recommends in-person expert advice if confidence is Low or the image is unclear.
2. **Advisory Agent (`advisory_agent`)**:
   - Uses `weather_lookup` to check local weather and evaluate treatment urgency.
   - Uses `scheme_lookup` to check for regional agricultural schemes/subsidies.
   - Strictly outputs verified schemes, avoiding any hallucination.
3. **Root Orchestrator (`root_agent`)**:
   - Persists location, crop type, and queries in `session.state` across turns.
   - Requests missing farmer details (image, location).
   - Sequentially invokes sub-agents and summarizes results.

---

## 🛠️ Custom Grounding Tools

To prevent Automatic Function Calling (AFC) conflicts with Vertex/Gemini's built-in tools, we implemented dedicated Python functions that call Gemini with Google Search grounding programmatically:
- **`weather_lookup(location: str)`**: Fetches weather forecasts and calculates urgency.
- **`scheme_lookup(location: str, crop: str, diagnosed_issue: str)`**: Grounded search for verified government schemes.
- **State persistence tools**: `update_farmer_location`, `update_farmer_crop`, `add_farmer_query`.

---

## ⚙️ Model Configuration

During testing, we encountered `429 RESOURCE_EXHAUSTED` (rate limits) on the free tier for `gemini-3.1-flash-lite`. To ensure uninterrupted testing, we configured the project to use **`gemini-2.5-flash`** which has a separate quota pool.

---

## 🚀 Running and Testing Procedures

Follow these procedures to test the project locally:

### 1. Install Dependencies
Make sure you have `uv` installed, then run the installer:
```bash
cd crop-advisor
agents-cli install
```

### 2. Configure Environment Variables
Create or verify the `crop-advisor/.env` file with your Gemini API key:
```env
GEMINI_API_KEY=your-api-key-here
GOOGLE_GENAI_USE_VERTEXAI=False
```

### 3. Start the Local Playground
To start the interactive web playground:
```bash
agents-cli playground --port 8080
```
This runs the local Uvicorn server on port `8080` (without agent auto-reload on Windows to prevent loop issues).

### 4. Open Developer UI
Navigate to the local developer playground:
👉 **[http://127.0.0.1:8080/dev-ui/?app=app](http://127.0.0.1:8080/dev-ui/?app=app)**

---

## 🔒 Safety Guardrails
- **No Pesticide Prescriptions:** Agents are strictly prohibited from prescribing specific chemical pesticides, brands, or dosages. They only diagnose and advise consulting extension officers.
- **Low Confidence Warning:** If an image is blurry or unclear, the agent recommends an in-person visit.
- **Grounding Veracity:** Grounding tools return only verified search results; schemes are never fabricated.
