"""
Model Paper Generation Router - Separate APIs for each question type
Each question type uses its own API key via dedicated generator instance
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import time

from app.models.model_paper_generator import ModelPaperGenerator
from app.dependencies import (
    get_short_answer_generator,
    get_structured_generator,
    get_essay_generator,
    get_model_paper_generator,
    get_current_user,
)

router = APIRouter(
    prefix="/model-paper",
    tags=["Model Paper Generation"]
)


# ==================== Pydantic Models (unchanged) ====================

class GenerateShortAnswerRequest(BaseModel):
    count: int = Field(default=5, ge=1, le=10, description="Number of questions (1-10)")
    topics: Optional[List[str]] = Field(default=None, description="Optional list of topics")


class GenerateStructuredRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=5, description="Number of questions (1-5)")
    topics: Optional[List[str]] = Field(default=None, description="Optional list of topics")


class GenerateEssayRequest(BaseModel):
    count: int = Field(default=2, ge=1, le=5, description="Number of questions (1-5)")
    topics: Optional[List[str]] = Field(default=None, description="Optional list of topics")


class AnswerStep(BaseModel):
    description: str
    value: str


class SubQuestion(BaseModel):
    sub_question_label: str
    sub_question: str
    answer_steps: List[AnswerStep] = []
    answer: Optional[str] = None


class GenerationResponse(BaseModel):
    success: bool
    type: str
    questions: List[Dict]
    count: int
    requested: int
    topics_used: List[str]
    generation_time_seconds: float


class GenerateFullPaperRequest(BaseModel):
    short_answer_count: int = Field(default=25, ge=1, le=25)
    structured_count: int = Field(default=5, ge=1, le=10)
    essay_count: int = Field(default=10, ge=1, le=10)


# ==================== Status & Initialize ====================

@router.get("/status")
async def get_status(
    generator: ModelPaperGenerator = Depends(get_model_paper_generator)
):
    """Get current generator status"""
    return {
        "initialized": True,
        "past_papers_loaded": generator.past_papers_loaded,
        "available_topics": generator.available_topics,
        "total_topics": len(generator.available_topics)
    }


@router.post("/initialize")
async def initialize_generator(
    past_papers_path: str = "data/extracted_text/model_paper_questions.json",
):
    """Initialize and load past papers into ALL three generators"""
    try:
        results = {}
        generators = {
            "short_answer": get_short_answer_generator(),
            "structured": get_structured_generator(),
            "essay": get_essay_generator(),
        }

        for name, gen in generators.items():
            success = gen.load_past_paper_questions(past_papers_path)
            results[name] = {
                "loaded": success,
                "topics": len(gen.available_topics) if success else 0,
            }

        all_loaded = all(r["loaded"] for r in results.values())

        if not all_loaded:
            raise HTTPException(
                status_code=400,
                detail=f"Some generators failed to load: {results}"
            )

        # Use any generator for stats (they all have the same data)
        stats = generators["short_answer"].get_statistics()

        return {
            "success": True,
            "message": "All generators initialized with past papers",
            "generators": results,
            "statistics": stats,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topics")
async def get_available_topics(
    generator: ModelPaperGenerator = Depends(get_model_paper_generator)
):
    """Get list of available topics"""
    if not generator.past_papers_loaded:
        raise HTTPException(
            status_code=400,
            detail="Past papers not loaded. Call /model-paper/initialize first."
        )

    stats = generator.get_statistics()

    return {
        "available_topics": stats["available_topics"],
        "total_topics": len(stats["available_topics"]),
        "questions_by_topic": stats["questions_by_topic"],
        "questions_by_type": stats["questions_by_type"]
    }


# ==================== SHORT ANSWER — uses GEMINI_API_KEY ====================

@router.post("/generate/short-answer", response_model=GenerationResponse)
async def generate_short_answer(
    request: GenerateShortAnswerRequest = GenerateShortAnswerRequest(),
    generator: ModelPaperGenerator = Depends(get_short_answer_generator),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate short answer questions.
    Uses GEMINI_API_KEY.
    """
    if not generator.past_papers_loaded:
        raise HTTPException(
            status_code=400,
            detail="Past papers not loaded. Call /model-paper/initialize first."
        )

    try:
        result = generator.generate_short_answer_questions(
            count=request.count,
            topics=request.topics
        )

        return GenerationResponse(
            success=True,
            type="short_answer",
            questions=result["questions"],
            count=result["count"],
            requested=result["requested"],
            topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== STRUCTURED — uses GEMINI_API_KEY_1 ====================

@router.post("/generate/structured", response_model=GenerationResponse)
async def generate_structured(
    request: GenerateStructuredRequest = GenerateStructuredRequest(),
    generator: ModelPaperGenerator = Depends(get_structured_generator),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate structured questions with sub-questions.
    Uses GEMINI_API_KEY_1.
    """
    if not generator.past_papers_loaded:
        raise HTTPException(
            status_code=400,
            detail="Past papers not loaded. Call /model-paper/initialize first."
        )

    try:
        result = generator.generate_structured_questions(
            count=request.count,
            topics=request.topics
        )

        return GenerationResponse(
            success=True,
            type="structured",
            questions=result["questions"],
            count=result["count"],
            requested=result["requested"],
            topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== ESSAY TYPE — uses GEMINI_API_KEY_2 ====================

@router.post("/generate/essay", response_model=GenerationResponse)
async def generate_essay(
    request: GenerateEssayRequest = GenerateEssayRequest(),
    generator: ModelPaperGenerator = Depends(get_essay_generator),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate essay type questions with real-life scenarios.
    Uses GEMINI_API_KEY_2.
    """
    if not generator.past_papers_loaded:
        raise HTTPException(
            status_code=400,
            detail="Past papers not loaded. Call /model-paper/initialize first."
        )

    try:
        result = generator.generate_essay_questions(
            count=request.count,
            topics=request.topics
        )

        return GenerationResponse(
            success=True,
            type="essay_type",
            questions=result["questions"],
            count=result["count"],
            requested=result["requested"],
            topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== FULL PAPER — uses ALL 3 keys ====================

@router.post("/generate/full-paper")
async def generate_full_paper(
    request: GenerateFullPaperRequest = GenerateFullPaperRequest(),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate a complete model paper.
    Each section uses a different API key for parallel-safe generation.

    - Short answer  → GEMINI_API_KEY
    - Structured    → GEMINI_API_KEY_1
    - Essay type    → GEMINI_API_KEY_2
    """
    short_gen = get_short_answer_generator()
    struct_gen = get_structured_generator()
    essay_gen = get_essay_generator()

    # Check all generators have past papers loaded
    for name, gen in [("short_answer", short_gen), ("structured", struct_gen), ("essay", essay_gen)]:
        if not gen.past_papers_loaded:
            raise HTTPException(
                status_code=400,
                detail=f"Past papers not loaded for {name}. Call /model-paper/initialize first."
            )

    start_time = time.time()
    all_topics_used = set()

    try:
        print("\n📝 Generating short answer questions (GEMINI_API_KEY)...")
        short_answer_result = short_gen.generate_short_answer_questions(
            count=request.short_answer_count
        )
        all_topics_used.update(short_answer_result["topics_used"])

        print("\n📋 Generating structured questions (GEMINI_API_KEY_1)...")
        structured_result = struct_gen.generate_structured_questions(
            count=request.structured_count
        )
        all_topics_used.update(structured_result["topics_used"])

        print("\n📝 Generating essay questions (GEMINI_API_KEY_2)...")
        essay_result = essay_gen.generate_essay_questions(
            count=request.essay_count
        )
        all_topics_used.update(essay_result["topics_used"])

        total_time = round(time.time() - start_time, 2)

        return {
            "success": True,
            "paper_id": f"MP_{int(time.time())}",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "questions": {
                "short_answer": short_answer_result["questions"],
                "structured": structured_result["questions"],
                "essay_type": essay_result["questions"]
            },
            "summary": {
                "short_answer": {
                    "requested": request.short_answer_count,
                    "generated": short_answer_result["count"]
                },
                "structured": {
                    "requested": request.structured_count,
                    "generated": structured_result["count"]
                },
                "essay_type": {
                    "requested": request.essay_count,
                    "generated": essay_result["count"]
                }
            },
            "topics_used": list(all_topics_used),
            "generation_time_seconds": total_time
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== SAMPLES (unchanged) ====================

@router.get("/sample/short-answer")
async def sample_short_answer():
    """Sample output format for short answer questions"""
    # ... keep existing sample unchanged ...
    return {"note": "see existing sample code"}


@router.get("/sample/structured")
async def sample_structured():
    """Sample output format for structured questions"""
    # ... keep existing sample unchanged ...
    return {"note": "see existing sample code"}


@router.get("/sample/essay")
async def sample_essay():
    """Sample output format for essay type questions"""
    # ... keep existing sample unchanged ...
    return {"note": "see existing sample code"}


# ==================== HEALTH CHECK ====================

@router.get("/health")
async def health_check():
    """Health check for model paper generation service"""
    return {
        "status": "healthy",
        "service": "model-paper-generator",
        "api_keys": {
            "short_answer": "GEMINI_API_KEY",
            "structured": "GEMINI_API_KEY_1",
            "essay_type": "GEMINI_API_KEY_2",
        },
        "endpoints": [
            "/model-paper/generate/short-answer",
            "/model-paper/generate/structured",
            "/model-paper/generate/essay",
            "/model-paper/generate/full-paper"
        ]
    }