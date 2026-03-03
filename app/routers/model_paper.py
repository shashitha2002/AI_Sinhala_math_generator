"""
Model Paper Generation Router
- 3 separate API keys for parallel generation
- Auto-initializes past papers if not loaded
- Saves generated papers to MongoDB
- Frontend-aligned API routes
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime
from bson import ObjectId
import time
import copy

from app.models.model_paper_generator import ModelPaperGenerator
from app.dependencies import (
    get_short_answer_generator,
    get_structured_generator,
    get_essay_generator,
    get_model_paper_generator,
    get_current_user,
    ensure_all_generators_loaded,
    are_generators_ready,
)
from app.database import model_paper_collection

router = APIRouter(
    prefix="/model-paper",
    tags=["Model Paper Generation"]
)


# ==================== Helper: Auto-load past papers ====================

PAST_PAPERS_PATH = "data/extracted_text/model_paper_questions.json"


def ensure_generators_or_fail():
    """
    Automatically load past papers into all 3 generators if not already loaded.
    Raises HTTPException if loading fails.
    """
    if are_generators_ready():
        return
    
    print("\n⚠️ Generators not ready. Auto-initializing past papers...")
    results = ensure_all_generators_loaded(PAST_PAPERS_PATH)
    
    failed = [name for name, loaded in results.items() if not loaded]
    if failed:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load past papers for: {', '.join(failed)}. "
                   f"Ensure '{PAST_PAPERS_PATH}' exists and is valid JSON."
        )
    
    print("✅ All 3 generators initialized successfully!")


def strip_answers_from_questions(questions: Dict) -> Dict:
    """
    Remove answer values from questions so students can't see them.
    Keeps descriptions (step prompts) but blanks out the values.
    """
    stripped = copy.deepcopy(questions)
    
    # Strip short answer questions
    for q in stripped.get("short_answer", []):
        for step in q.get("answer_steps", []):
            step["value"] = ""  # Blank out the answer value
        q["final_answer"] = ""
    
    # Strip structured questions
    for q in stripped.get("structured", []):
        for sub in q.get("sub_questions", []):
            for step in sub.get("answer_steps", []):
                step["value"] = ""
            sub["answer"] = ""
    
    # Strip essay questions
    for q in stripped.get("essay_type", []):
        for sub in q.get("sub_questions", []):
            for step in sub.get("answer_steps", []):
                step["value"] = ""
            sub["answer"] = ""
    
    return stripped


# ==================== Pydantic Models ====================

class GenerateShortAnswerRequest(BaseModel):
    count: int = Field(default=5, ge=1, le=10)
    topics: Optional[List[str]] = Field(default=None)


class GenerateStructuredRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=5)
    topics: Optional[List[str]] = Field(default=None)


class GenerateEssayRequest(BaseModel):
    count: int = Field(default=2, ge=1, le=5)
    topics: Optional[List[str]] = Field(default=None)


class GenerateFullPaperRequest(BaseModel):
    short_answer_count: int = Field(default=25, ge=1, le=25)
    structured_count: int = Field(default=5, ge=1, le=10)
    essay_count: int = Field(default=10, ge=1, le=10)


class GenerationResponse(BaseModel):
    success: bool
    type: str
    questions: List[Dict]
    count: int
    requested: int
    topics_used: List[str]
    generation_time_seconds: float


# --- Frontend-aligned answer models ---

class StartPaperRequest(BaseModel):
    paper_id: str


class ShortAnswerAnswer(BaseModel):
    question_number: int
    step_answers: Dict[str, str] = {}  # {"0": "value", "1": "value", ...}
    final_answer: str = ""


class SubQuestionAnswer(BaseModel):
    sub_question_label: str
    step_answers: Dict[str, str] = {}
    final_answer: str = ""


class StructuredAnswer(BaseModel):
    question_number: int
    sub_questions: List[SubQuestionAnswer] = []


class SubmitPaperRequest(BaseModel):
    paper_id: str
    time_spent_seconds: float = 0
    answers: Optional[Dict[str, Any]] = None  # {short_answer: [...], structured: [...], essay_type: [...]}


# ==================== Status & Initialize ====================

@router.get("/status")
async def get_status():
    """Get current generator status"""
    try:
        short_gen = get_short_answer_generator()
        struct_gen = get_structured_generator()
        essay_gen = get_essay_generator()
        
        return {
            "initialized": True,
            "all_ready": are_generators_ready(),
            "generators": {
                "short_answer": {
                    "loaded": short_gen.past_papers_loaded,
                    "api_key": "GEMINI_API_KEY"
                },
                "structured": {
                    "loaded": struct_gen.past_papers_loaded,
                    "api_key": "GEMINI_API_KEY_1"
                },
                "essay": {
                    "loaded": essay_gen.past_papers_loaded,
                    "api_key": "GEMINI_API_KEY_2"
                },
            },
            "available_topics": short_gen.available_topics if short_gen.past_papers_loaded else [],
        }
    except Exception as e:
        return {
            "initialized": False,
            "all_ready": False,
            "error": str(e)
        }


@router.post("/initialize")
async def initialize_generators(
    past_papers_path: str = PAST_PAPERS_PATH,
    current_user: dict = Depends(get_current_user)
):
    """Explicitly initialize all 3 generators with past papers"""
    try:
        results = ensure_all_generators_loaded(past_papers_path)
        
        failed = [k for k, v in results.items() if not v]
        if failed:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to load past papers for: {', '.join(failed)}"
            )
        
        gen = get_model_paper_generator()
        return {
            "success": True,
            "message": "All 3 generators initialized",
            "generators": results,
            "statistics": gen.get_statistics()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topics")
async def get_available_topics():
    """Get list of available topics"""
    ensure_generators_or_fail()
    gen = get_model_paper_generator()
    stats = gen.get_statistics()
    return {
        "available_topics": stats["available_topics"],
        "total_topics": len(stats["available_topics"]),
        "questions_by_topic": stats["questions_by_topic"],
        "questions_by_type": stats["questions_by_type"]
    }


# ==================== INDIVIDUAL GENERATION ENDPOINTS ====================

@router.post("/generate/short-answer", response_model=GenerationResponse)
async def generate_short_answer(
    request: GenerateShortAnswerRequest = GenerateShortAnswerRequest(),
    current_user: dict = Depends(get_current_user)
):
    """Generate short answer questions using GEMINI_API_KEY"""
    ensure_generators_or_fail()
    generator = get_short_answer_generator()
    
    try:
        result = generator.generate_short_answer_questions(
            count=request.count, topics=request.topics
        )
        return GenerationResponse(
            success=True, type="short_answer",
            questions=result["questions"], count=result["count"],
            requested=result["requested"], topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate/structured", response_model=GenerationResponse)
async def generate_structured(
    request: GenerateStructuredRequest = GenerateStructuredRequest(),
    current_user: dict = Depends(get_current_user)
):
    """Generate structured questions using GEMINI_API_KEY_1"""
    ensure_generators_or_fail()
    generator = get_structured_generator()
    
    try:
        result = generator.generate_structured_questions(
            count=request.count, topics=request.topics
        )
        return GenerationResponse(
            success=True, type="structured",
            questions=result["questions"], count=result["count"],
            requested=result["requested"], topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate/essay", response_model=GenerationResponse)
async def generate_essay(
    request: GenerateEssayRequest = GenerateEssayRequest(),
    current_user: dict = Depends(get_current_user)
):
    """Generate essay type questions using GEMINI_API_KEY_2"""
    ensure_generators_or_fail()
    generator = get_essay_generator()
    
    try:
        result = generator.generate_essay_questions(
            count=request.count, topics=request.topics
        )
        return GenerationResponse(
            success=True, type="essay_type",
            questions=result["questions"], count=result["count"],
            requested=result["requested"], topics_used=result["topics_used"],
            generation_time_seconds=result["generation_time_seconds"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== GENERATE FULL PAPER + SAVE TO MONGODB ====================

@router.post("/generate/full-paper")
async def generate_full_paper(
    request: GenerateFullPaperRequest = GenerateFullPaperRequest(),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate a complete model paper and save to MongoDB.
    Returns paper WITH answers (for immediate answer-sheet access).
    Use /start to get the exam version (without answers).
    """
    ensure_generators_or_fail()
    
    short_gen = get_short_answer_generator()
    struct_gen = get_structured_generator()
    essay_gen = get_essay_generator()
    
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
        
        paper_id = f"MP_{int(time.time())}"
        now = datetime.utcnow()
        
        paper_document = {
            "paper_id": paper_id,
            "user_id": str(current_user["_id"]),
            "user_email": current_user.get("email", ""),
            "generated_at": now,
            "status": "generated",  # generated | in_progress | submitted | evaluated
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
            "generation_time_seconds": total_time,
            "student_answers": None,
            "score": None,
            "time_taken_seconds": None,
            "submitted_at": None,
        }
        
        # Save to MongoDB
        insert_result = await model_paper_collection.insert_one(paper_document)
        mongo_id = str(insert_result.inserted_id)
        
        print(f"✅ Paper saved to MongoDB: {mongo_id}")
        
        return {
            "success": True,
            "_id": mongo_id,
            "paper_id": paper_id,
            "generated_at": now.isoformat(),
            "questions": paper_document["questions"],
            "summary": paper_document["summary"],
            "topics_used": paper_document["topics_used"],
            "generation_time_seconds": total_time
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== START EXAM (strip answers) ====================

@router.post("/start")
async def start_paper(
    request: StartPaperRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Start the exam for a generated paper.
    Returns questions WITHOUT answer values so students can't cheat.
    Updates paper status to 'in_progress'.
    
    Frontend calls this when student clicks "Start Exam".
    """
    user_id = str(current_user["_id"])
    
    # Try to find by MongoDB _id first, then by paper_id string
    paper = None
    try:
        paper = await model_paper_collection.find_one({
            "_id": ObjectId(request.paper_id),
            "user_id": user_id
        })
    except Exception:
        pass
    
    if not paper:
        paper = await model_paper_collection.find_one({
            "paper_id": request.paper_id,
            "user_id": user_id
        })
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if paper.get("status") == "submitted":
        raise HTTPException(status_code=400, detail="Paper already submitted. Cannot restart.")
    
    # Update status to in_progress
    await model_paper_collection.update_one(
        {"_id": paper["_id"]},
        {
            "$set": {
                "status": "in_progress",
                "started_at": datetime.utcnow(),
            }
        }
    )
    
    # Strip answers from questions
    exam_questions = strip_answers_from_questions(paper["questions"])
    
    mongo_id = str(paper["_id"])
    
    return {
        "success": True,
        "_id": mongo_id,
        "paper_id": paper["paper_id"],
        "status": "in_progress",
        "questions": exam_questions,
        "summary": paper.get("summary", {}),
        "topics_used": paper.get("topics_used", []),
    }


# ==================== SAVE PROGRESS (auto-save) ====================

@router.post("/save-progress")
async def save_progress(
    request: SubmitPaperRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Auto-save student progress. Does NOT mark as submitted.
    Frontend can call this periodically (e.g., every 60 seconds).
    """
    user_id = str(current_user["_id"])
    
    # Find paper by _id or paper_id
    paper = None
    try:
        paper = await model_paper_collection.find_one({
            "_id": ObjectId(request.paper_id),
            "user_id": user_id
        })
    except Exception:
        pass
    
    if not paper:
        paper = await model_paper_collection.find_one({
            "paper_id": request.paper_id,
            "user_id": user_id
        })
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if paper.get("status") == "submitted":
        raise HTTPException(status_code=400, detail="Cannot update submitted paper")
    
    await model_paper_collection.update_one(
        {"_id": paper["_id"]},
        {
            "$set": {
                "status": "in_progress",
                "student_answers": request.answers,
                "time_taken_seconds": request.time_spent_seconds,
                "last_saved_at": datetime.utcnow(),
            }
        }
    )
    
    return {"success": True, "message": "Progress saved"}


# ==================== SUBMIT FINAL ANSWERS ====================

@router.post("/submit")
async def submit_paper(
    request: SubmitPaperRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Submit final student answers.
    Marks the paper as 'submitted'. Cannot be undone.
    """
    user_id = str(current_user["_id"])
    
    # Find paper
    paper = None
    try:
        paper = await model_paper_collection.find_one({
            "_id": ObjectId(request.paper_id),
            "user_id": user_id
        })
    except Exception:
        pass
    
    if not paper:
        paper = await model_paper_collection.find_one({
            "paper_id": request.paper_id,
            "user_id": user_id
        })
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if paper.get("status") == "submitted":
        raise HTTPException(status_code=400, detail="Paper already submitted")
    
    now = datetime.utcnow()
    
    await model_paper_collection.update_one(
        {"_id": paper["_id"]},
        {
            "$set": {
                "status": "submitted",
                "student_answers": request.answers,
                "time_taken_seconds": request.time_spent_seconds,
                "submitted_at": now,
            }
        }
    )
    
    return {
        "success": True,
        "message": "Paper submitted successfully",
        "paper_id": str(paper["_id"]),
        "submitted_at": now.isoformat(),
        "time_taken_seconds": request.time_spent_seconds
    }


# ==================== GET ANSWER SHEET (after submission) ====================

@router.get("/answer-sheet/{paper_id}")
async def get_answer_sheet(
    paper_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get the answer sheet for a submitted paper.
    Returns questions WITH correct answers AND student answers side by side.
    Only available after submission.
    """
    user_id = str(current_user["_id"])
    
    # Find paper
    paper = None
    try:
        paper = await model_paper_collection.find_one({
            "_id": ObjectId(paper_id),
            "user_id": user_id
        })
    except Exception:
        pass
    
    if not paper:
        paper = await model_paper_collection.find_one({
            "paper_id": paper_id,
            "user_id": user_id
        })
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    if paper.get("status") not in ("submitted", "evaluated"):
        raise HTTPException(
            status_code=400,
            detail="Answer sheet only available after submission"
        )
    
    return {
        "success": True,
        "_id": str(paper["_id"]),
        "paper_id": paper["paper_id"],
        "questions": paper["questions"],  # Full questions WITH answers
        "student_answers": paper.get("student_answers"),
        "score": paper.get("score"),
        "time_taken_seconds": paper.get("time_taken_seconds"),
        "submitted_at": paper["submitted_at"].isoformat() if paper.get("submitted_at") else None,
        "generated_at": paper["generated_at"].isoformat() if paper.get("generated_at") else None,
    }


# ==================== GET USER'S PAPERS ====================

@router.get("/my-papers")
async def get_my_papers(
    current_user: dict = Depends(get_current_user),
    limit: int = 10,
    skip: int = 0
):
    """Get all model papers for the current user (list view, no questions)"""
    user_id = str(current_user["_id"])
    
    cursor = model_paper_collection.find(
        {"user_id": user_id},
        {
            "questions": 0  # Exclude questions for list view
        }
    ).sort("generated_at", -1).skip(skip).limit(limit)
    
    papers = []
    async for paper in cursor:
        paper["_id"] = str(paper["_id"])
        # Convert datetime objects
        if paper.get("generated_at"):
            paper["generated_at"] = paper["generated_at"].isoformat()
        if paper.get("submitted_at"):
            paper["submitted_at"] = paper["submitted_at"].isoformat()
        if paper.get("started_at"):
            paper["started_at"] = paper["started_at"].isoformat()
        if paper.get("last_saved_at"):
            paper["last_saved_at"] = paper["last_saved_at"].isoformat()
        papers.append(paper)
    
    total = await model_paper_collection.count_documents({"user_id": user_id})
    
    return {
        "success": True,
        "papers": papers,
        "total": total,
        "limit": limit,
        "skip": skip
    }


# ==================== GET SPECIFIC PAPER (with questions) ====================

@router.get("/papers/{paper_mongo_id}")
async def get_paper_by_id(
    paper_mongo_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Get a specific model paper by MongoDB _id (includes questions)"""
    try:
        paper = await model_paper_collection.find_one({
            "_id": ObjectId(paper_mongo_id),
            "user_id": str(current_user["_id"])
        })
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid paper ID format")
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    paper["_id"] = str(paper["_id"])
    
    if paper.get("generated_at"):
        paper["generated_at"] = paper["generated_at"].isoformat()
    if paper.get("submitted_at"):
        paper["submitted_at"] = paper["submitted_at"].isoformat()
    if paper.get("started_at"):
        paper["started_at"] = paper["started_at"].isoformat()
    if paper.get("last_saved_at"):
        paper["last_saved_at"] = paper["last_saved_at"].isoformat()
    
    return {
        "success": True,
        "paper": paper
    }


@router.get("/sample-output", tags=["Model Paper Generation"])
async def get_sample_output():
    """
    Get a sample of the output format (no authentication required)
    
    Useful for understanding the API response structure for frontend development
    """
    return {
        "paper_id": "MP_20260206_143022",
        "generated_at": "2026-02-06 14:30:22",
        "questions": {
            "short_answer": [
                {
                    "question_number": 1,
                    "question": "සුළු කරන්න: (3/4x) + (2/3x) - (1/6x)",
                    "topics": ["වීජීය භාග"],
                    "answer_steps": [
                        {"description": "පොදු හරය සොයන්න", "value": "12x"},
                        {"description": "භාග සමාන කරන්න", "value": "9/12x + 8/12x - 2/12x"},
                        {"description": "අවසාන පිළිතුර", "value": "15/12x = 5/4x"}
                    ]
                }
            ],
            "structured": [
                {
                    "question_number": 1,
                    "question": "රවී රුපියල් 50000 ක් බැංකුවක 8% වාර්ෂික පොලී අනුපාතයකට තැන්පත් කරයි.",
                    "topics": ["පොලිය"],
                    "sub_questions": [
                        {
                            "sub_question_label": "(අ)",
                            "sub_question": "පළමු වසර අවසානයේ ලැබෙන පොලිය සොයන්න",
                            "answer_steps": [
                                {"description": "සූත්‍රය යොදන්න", "value": "P×R×T/100 = 50000×8×1/100"},
                                {"description": "අවසාන පිළිතුර", "value": "රු. 4000"}
                            ]
                        },
                        {
                            "sub_question_label": "(ආ)",
                            "sub_question": "දෙවන වසර අවසානයේ මුළු මුදල සොයන්න",
                            "answer_steps": [
                                {"description": "පළමු වසරේ මුදල", "value": "50000 + 4000 = 54000"},
                                {"description": "දෙවන වසරේ පොලිය", "value": "54000 × 8/100 = 4320"},
                                {"description": "මුළු මුදල", "value": "රු. 58320"}
                            ]
                        }
                    ]
                }
            ],
            "essay_type": [
                {
                    "question_number": 1,
                    "question": "පැත්තක දිග a වූ ඝනකය�� පරිමාව සහ පෘෂ්ඨ වර්ගඵලය ගණනය කිරීමට ලඝුගණක භාවිතා කරන්න.",
                    "topics": ["ඝන වස්තුවල පරිමාව", "ලඝුගණක"],
                    "sub_questions": [
                        {
                            "sub_question_label": "(i)",
                            "sub_question": "ඝනකයේ පරිමාව a³ බව පෙන්වන්න",
                            "answer_steps": [
                                {"description": "පරිමා සූත්‍රය", "value": "V = a × a × a = a³"}
                            ]
                        },
                        {
                            "sub_question_label": "(ii)",
                            "sub_question": "a = 2.5 cm නම් lg භාවිතයෙන් පරිමාව සොයන්න",
                            "answer_steps": [
                                {"description": "lg V = 3 × lg a", "value": "3 × lg 2.5"},
                                {"description": "lg 2.5 සොයන්න", "value": "0.3979"},
                                {"description": "3 × 0.3979", "value": "1.1937"},
                                {"description": "antilog සොයන්න", "value": "15.625 cm³"}
                            ]
                        }
                    ],
                    "final_answer_steps": None
                }
            ]
        },
        "metadata": {
            "topics_used": ["වීජීය භාග", "පොලිය", "ඝන වස්තුවල පරිමාව", "ලඝුගණක"],
            "api_calls": 15,
            "generation_time_seconds": 180.5,
            "success_rate": {
                "short_answer": {"requested": 25, "generated": 25},
                "structured": {"requested": 5, "generated": 5},
                "essay_type": {"requested": 10, "generated": 10}
            }
        },
        "_web_display_hint": {
            "format": "description _____________ (input field)",
            "example": "පොදු හරය සොයන්න _____________ [Student enters: 12x]"
        }
    }


# ==================== HEALTH ====================

@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "all_generators_ready": are_generators_ready(),
        "service": "model-paper-generator"
    }