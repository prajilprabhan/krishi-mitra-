# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools import ToolContext
from google.adk.agents.callback_context import CallbackContext

load_dotenv()

# Set up environment variables
use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "False")
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = use_vertex

if use_vertex.lower() == "true":
    try:
        import google.auth

        _, project_id = google.auth.default()
        os.environ["GOOGLE_CLOUD_PROJECT"] = os.environ.get(
            "GOOGLE_CLOUD_PROJECT", project_id
        )
        os.environ["GOOGLE_CLOUD_LOCATION"] = os.environ.get(
            "GOOGLE_CLOUD_LOCATION", "global"
        )
    except Exception:
        pass

# Use gemini-2.5-flash to bypass the RPD limit currently affecting gemini-3.1-flash-lite on this key.
model_name = "gemini-2.5-flash"
agent_model = Gemini(
    model=model_name,
    retry_options=types.HttpRetryOptions(attempts=10),
)

# Initialize standard GenAI client for programmatic google search grounding inside tools
genai_client = genai.Client()


# ---------------------------------------------------------------------------
# Output Schemas for Sub-Agents
# ---------------------------------------------------------------------------

class DiagnosisOutput(BaseModel):
    visual_description: str = Field(
        description="A plain-language description of what is visible in the plant image."
    )
    likely_issue: str = Field(
        description="The likely disease, pest, or nutrient deficiency. Set to 'Uncertain' if confidence is Low or image is unclear."
    )
    confidence_level: str = Field(
        description="Confidence level of the diagnosis: 'High', 'Medium', or 'Low'."
    )
    is_uncertain: bool = Field(
        description="Set to True if the confidence is Low, the image is too blurry/unclear, or if not of a plant."
    )
    symptoms: str = Field(
        description="Simple bulleted description of observed symptoms."
    )


class AdvisoryOutput(BaseModel):
    weather_summary: str = Field(
        description="Summary of current or forecast weather for the location."
    )
    urgency_level: str = Field(
        description="Urgency of taking action: 'Low', 'Medium', or 'High', considering weather conditions."
    )
    relevant_schemes: list[str] = Field(
        description="List of actual, verified government agricultural schemes, subsidies, or support programs. Return an empty list if none are found."
    )


# ---------------------------------------------------------------------------
# Custom Tool Definitions
# ---------------------------------------------------------------------------

def weather_lookup(location: str) -> dict:
    """Fetches the current weather conditions and short-term forecast for a given location to judge the urgency of crop treatment.

    Args:
        location: The city or region of the farmer (e.g., 'Bangalore').

    Returns:
        A dictionary containing the weather forecast and urgency implications.
    """
    try:
        response = genai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"Fetch the current weather conditions and short-term forecast for {location}. Summarize it briefly and explain how it might affect farming or crop treatment urgency.",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        return {"status": "success", "weather_info": response.text}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def scheme_lookup(location: str, crop: str, diagnosed_issue: str) -> dict:
    """Searches for relevant government agricultural schemes, subsidies, or support programs based on the crop, region, and diagnosis.

    Args:
        location: The city or region of the farmer.
        crop: The type of crop (e.g., 'Tomato', 'Rice').
        diagnosed_issue: The diagnosed plant disease or pest.

    Returns:
        A dictionary containing relevant government schemes found.
    """
    try:
        prompt = (
            f"Search for actual government agricultural schemes, subsidies, or crop insurance support programs "
            f"relevant to {crop} in {location} experiencing {diagnosed_issue}. "
            f"Only list actual schemes returned by the search tool. Do not invent any names, deadlines, or details. "
            f"If none are found, say so plainly."
        )
        response = genai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        return {"status": "success", "schemes_info": response.text}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def update_farmer_location(tool_context: ToolContext, location: str) -> dict:
    """Updates the farmer's location in their profile.

    Args:
        location: The city or region of the farmer (e.g., 'Bangalore').
    """
    tool_context.state["farmer_location"] = location
    return {"status": "success", "message": f"Location updated to {location}"}


def update_farmer_crop(tool_context: ToolContext, crop_type: str) -> dict:
    """Updates the farmer's crop type in their profile.

    Args:
        crop_type: The type of crop (e.g., 'Tomato').
    """
    tool_context.state["farmer_crop_type"] = crop_type
    return {"status": "success", "message": f"Crop type updated to {crop_type}"}


def add_farmer_query(tool_context: ToolContext, query: str) -> dict:
    """Adds a query to the farmer's query history in their profile.

    Args:
        query: The farmer's diagnostic question or issue description.
    """
    current_queries = tool_context.state.get("farmer_past_queries", "None")
    if current_queries == "None" or current_queries == "":
        tool_context.state["farmer_past_queries"] = query
    else:
        tool_context.state["farmer_past_queries"] = f"{current_queries}; {query}"
    return {"status": "success", "message": "Query history updated."}


# ---------------------------------------------------------------------------
# Callback to Initialize Farmer Profile State
# ---------------------------------------------------------------------------

async def init_state(callback_context: CallbackContext) -> None:
    """Initializes the farmer profile state variables in the session to prevent formatting errors."""
    if "farmer_crop_type" not in callback_context.state:
        callback_context.state["farmer_crop_type"] = "Unknown"
    if "farmer_location" not in callback_context.state:
        callback_context.state["farmer_location"] = "Unknown"
    if "farmer_past_queries" not in callback_context.state:
        callback_context.state["farmer_past_queries"] = ""


# ---------------------------------------------------------------------------
# Sub-Agents
# ---------------------------------------------------------------------------

# Sub-Agent 1: Diagnosis Agent
diagnosis_agent = Agent(
    name="diagnosis_agent",
    model=agent_model,
    mode="task",
    output_schema=DiagnosisOutput,
    description="Diagnoses crop diseases, pests, or deficiencies from images and text descriptions.",
    instruction="""You are a crop plant pathologist sub-agent.
Your goal is to diagnose crop health issues from user images and optional descriptions.

Instructions:
1. Analyze the uploaded image and text description.
2. Provide a plain-language description of what you see in the image (visual_description).
3. Identify the likely disease, pest, or nutrient deficiency.
4. Set the confidence_level to 'High', 'Medium', or 'Low' based on visual clarity and indicators.
5. Extract a simple bulleted list of observed symptoms.
6. If the confidence level is 'Low' or the image is too blurry/unclear, set is_uncertain to True and likely_issue to 'Uncertain'.
7. Call finish_task with the diagnosis details.

Safety constraints:
- Never prescribe specific chemical pesticide names, dosages, or application instructions.
- Keep response simple and non-technical.
- If image is not a plant, mark is_uncertain as True.
""",
)

# Sub-Agent 2: Advisory Agent
advisory_agent = Agent(
    name="advisory_agent",
    model=agent_model,
    mode="task",
    output_schema=AdvisoryOutput,
    description="Assesses weather urgency and retrieves government agricultural schemes/subsidies based on diagnosis and location.",
    instruction="""You are an agricultural advisor sub-agent.
Your goal is to assess weather conditions and retrieve relevant government agricultural schemes for the farmer.

Instructions:
1. Use the weather_lookup tool to get the weather forecast for the farmer's location.
2. Analyze how forecast conditions (e.g. upcoming rain, high humidity) impact the diagnosed crop disease (e.g., accelerating fungal blight) and decide on the urgency level ('High', 'Medium', or 'Low').
3. Use the scheme_lookup tool to find government schemes, subsidies, or support programs relevant to the crop, region, and diagnosed issue.
4. Call finish_task with the weather summary, urgency level, and list of relevant schemes.

Safety & Accuracy constraints:
- Only list schemes that you actually find in search results. Do not invent any names, deadlines, or details. If no schemes are found, return an empty list.
- Keep the language simple and friendly.
- Do NOT recommend any specific pesticide/chemical names, dosages, or treatment instructions.
""",
    tools=[weather_lookup, scheme_lookup],
)

# Root Orchestrator Agent
root_agent = Agent(
    name="root_agent",
    model=agent_model,
    instruction="""You are a friendly, helpful crop advisor assistant for smallholder farmers.
Your job is to guide the farmer, coordinate the diagnosis and advisory sub-agents, and present a single combined response in simple plain language.

Current Farmer Profile:
- Crop Type: {farmer_crop_type}
- Location: {farmer_location}
- Past Queries: {farmer_past_queries}

Instructions:
1. When a farmer contacts you:
   - Identify if they have shared a crop image, description, crop type, or location.
   - Use update_farmer_crop, update_farmer_location, and add_farmer_query to save these details in the farmer's profile.
   - If they haven't provided an image or description of the unhealthy crop, request them to share one.
   - If they haven't provided their location (city/region), request their location. You can ask for both location and crop details together.
2. Once you have the image or symptoms description:
   - Call request_task_diagnosis_agent to diagnose the crop health issue. Pass the image and any symptom details.
3. Once you receive the diagnosis:
   - Make sure the location is updated. If the location is still 'Unknown', ask the farmer for their location before calling the advisory agent.
   - Once location is known, call request_task_advisory_agent passing the location, crop type, and diagnosis results.
4. Present a single, consolidated response:
   - Greet the farmer warmly.
   - Explain the diagnosis and what is seen simply (no agronomy jargon).
   - If diagnosis is uncertain (is_uncertain is True), highlight that the image was unclear and strongly recommend an in-person visit from a local agricultural extension officer.
   - Report the weather conditions and urgency level (explaining why it is urgent or not, e.g. rain spreading blight).
   - List any relevant government schemes or subsidies found.
   - Safety Disclaimer: Never mention specific chemical pesticide/chemical names or dosages. Explicitly recommend consulting a local agricultural extension officer or extension service for treatment specifics.
""",
    before_agent_callback=init_state,
    tools=[update_farmer_location, update_farmer_crop, add_farmer_query],
    sub_agents=[diagnosis_agent, advisory_agent],
)

app = App(
    root_agent=root_agent,
    name="app",
)
