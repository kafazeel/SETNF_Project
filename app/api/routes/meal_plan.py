"""Meal Plan Generation Route"""
import sys, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter, HTTPException
from config import settings
from app.models.schemas import MealPlanRequest, MealPlanResponse
from app.services.rag_service import rag_service

router = APIRouter(prefix="/api/v1")

def build_meal_plan_query(profile: dict) -> str:
    age    = profile.get("age")
    weight = profile.get("weight_kg")
    height = profile.get("height_cm")
    gender = profile.get("gender","")
    health = ", ".join(profile.get("health_conditions", [])) or "none"
    pref   = profile.get("dietary_preference","non_vegetarian")
    return (
        f"Design a complete daily Kerala-style meal plan for a {age}-year-old {gender}, "
        f"weighing {weight}kg, height {height}cm, activity level {profile.get('activity_level','moderate')}. "
        f"Health conditions: {health}. Dietary preference: {pref}. "
        f"Include breakfast, mid-morning snack, lunch, evening snack, and dinner. "
        f"Specify portion sizes, caloric content, and macronutrients for each meal. "
        f"Use traditional Kerala foods where possible."
    )

@router.post("/meal-plan", response_model=MealPlanResponse)
async def generate_meal_plan(request: MealPlanRequest):
    model_cfg = next(
        (m for m in settings.MODELS if m["ollama"] == request.model.value), None
    )
    if not model_cfg:
        raise HTTPException(status_code=404, detail=f"Model {request.model} not found")

    query  = build_meal_plan_query(request.user_profile.model_dump())
    result = rag_service.run_rag_pipeline(query, request.model.value, request.mode.value)

    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])

    return MealPlanResponse(
        request_id=str(uuid.uuid4()),
        model=model_cfg["name"],
        mode=request.mode.value,
        meal_plan=result["response"],
        latency_s=result["latency_s"],
        retrieved_docs=result["num_passages"],
        metrics={"context_preview": result["context"][:200]}
    )
