"""SETNF Pydantic Schemas"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum

class ModelName(str, Enum):
    phi3_5    = "phi3.5"
    phi4_mini = "phi4-mini"
    qwen2_5   = "qwen2.5:3b"
    llama3_2  = "llama3.2:3b"

class Mode(str, Enum):
    zero_shot    = "zero_shot"
    rag          = "rag"
    rag_reranker = "rag_reranker"

# ── Meal Plan ─────────────────────────────────────────────────────
class UserProfile(BaseModel):
    age:            int   = Field(..., ge=1, le=120,  example=30)
    weight_kg:      float = Field(..., ge=10, le=300, example=65.0)
    height_cm:      float = Field(..., ge=50, le=250, example=165.0)
    gender:         str   = Field(...,                example="female")
    activity_level: str   = Field(default="moderate", example="moderate")
    health_conditions: List[str] = Field(default=[], example=["diabetes"])
    dietary_preference: str = Field(default="non_vegetarian", example="vegetarian")

class MealPlanRequest(BaseModel):
    user_profile: UserProfile
    model:        ModelName = ModelName.phi4_mini
    mode:         Mode      = Mode.rag_reranker
    num_days:     int       = Field(default=1, ge=1, le=7)

class MealPlanResponse(BaseModel):
    request_id:   str
    model:        str
    mode:         str
    meal_plan:    str
    latency_s:    float
    retrieved_docs: int
    metrics:      Dict[str, Any]

# ── Comparison ───────────────────────────────────────────────────
class CompareRequest(BaseModel):
    query:   str  = Field(..., example="High protein Kerala breakfast for diabetic patient")
    mode:    Mode = Mode.rag_reranker
    models:  List[ModelName] = Field(default=list(ModelName))
    top_k:   int = Field(default=5, ge=1, le=20)

class ModelResponse(BaseModel):
    model_name:  str
    response:    str
    latency_s:   float
    error:       Optional[str] = None

class CompareResponse(BaseModel):
    query:     str
    mode:      str
    responses: List[ModelResponse]
    context_used: Optional[str] = None

# ── Benchmark ────────────────────────────────────────────────────
class BenchmarkRequest(BaseModel):
    queries:       List[str] = Field(..., min_length=1, max_length=10)
    models:        List[ModelName] = Field(default=list(ModelName))
    modes:         List[Mode]      = Field(default=list(Mode))
    reference_answers: Optional[List[str]] = None

class MetricSummary(BaseModel):
    rouge1_mean:  float
    rouge2_mean:  float
    rougeL_mean:  float
    bleu_mean:    float
    latency_mean: float

class BenchmarkResult(BaseModel):
    model:   str
    mode:    str
    metrics: MetricSummary

class BenchmarkResponse(BaseModel):
    num_queries:  int
    results:      List[BenchmarkResult]

# ── Health ───────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status:    str
    ollama:    str
    qdrant:    str
    models:    List[str]
    gpu:       Optional[str] = None
