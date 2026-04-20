# run_evaluation.py — Comparative SLM evaluation with XAI CoT prompting

import json
import time
import ollama
from pathlib import Path
import numpy as np
from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo
import argparse

from rag_service import RAGService, QueryRequest
#from app.config import *

MODELS = {
    'phi-3.5-mini': 'phi3.5',
    'phi-4-mini': 'phi4-mini',
    'qwen2.5-3b': 'qwen2.5:3b',
    'llama-3.2-3b': 'llama3.2:3b'
}

PROMPT_TEMPLATE = '''You are an expert nutritionist.
{{PATIENT_PROFILE}}

Task:
1. Analyze the patient's metabolic risks step by step.
2. Identify dietary constraints for diabetes, hypertension, and dyslipidemia.
3. Select appropriate meals from the given options.
4. Justify each meal selection using clinical reasoning.
5. Ensure calorie deficit for weight loss.

Nutritional Context from IFCT/INDB Database:
{{RAG_CONTEXT}}

Think step-by-step and explain your reasoning clearly before giving the final meal plan.
Format each meal with:
- Nutrients: kcal | Carbs:xxg | Protein:xxg | Fat:xxg | Fiber:xxg | Sodium:xxmg
- XAI Explanation: Why this meal for this patient'''

def get_vram():
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    info = nvmlDeviceGetMemoryInfo(handle)
    return info.used / 1024**3  # GB

def main(model_name: str):
    rag = RAGService()

    with open("output/questions_patient1.json", "r") as f:
        questions = json.load(f)

    results = []
    model_tag = MODELS[model_name]

    for q in questions:
        req = QueryRequest(
            query=q["question"],
            chunk_types=q["filters"].get("chunk_types", []),
            is_diabetes_friendly=q["filters"].get("is_diabetes_friendly"),
            is_low_sodium=q["filters"].get("is_low_sodium"),
            is_high_fiber=q["filters"].get("is_high_fiber")
        )

        # Retrieve
        context = rag.retrieve(q["question"], req)

        # Build prompt
        prompt = PROMPT_TEMPLATE.format(
            PATIENT_PROFILE="Age: 55, Male BMI: 31 (Obese) HbA1c: 8.2% BP: 150/95 LDL: 160 TG: 220",
            RAG_CONTEXT=context.prompt_block
        )

        # Generate
        t0 = time.perf_counter()
        vram_before = get_vram()
        response = ollama.chat(model=model_tag, messages=[{'role': 'user', 'content': prompt}])
        latency_ms = (time.perf_counter() - t0) * 1000
        vram_used_gb = get_vram() - vram_before

        result = {
            "model": model_name,
            "question_id": q["id"],
            "query": q["question"][:200] + "...",
            "rag_context_len": len(context.chunks),
            "generated_answer": response['message']['content'],
            "reference_answer": q["reference_answer"],
            "latency_ms": round(latency_ms, 2),
            "vram_gb": round(vram_used_gb, 2),
            "cot_present": "Step 1:" in response['message']['content'],
            "xai_present": "XAI Explanation:" in response['message']['content']
        }
        results.append(result)
        print(f"✅ {model_name} | {q['id']} | {latency_ms:.0f}ms | {vram_used_gb:.1f}GB")

    # Save results
    out_path = Path(f"output/results_{model_name}.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"💾 Saved {len(results)} results: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    args = parser.parse_args()
    main(args.model)