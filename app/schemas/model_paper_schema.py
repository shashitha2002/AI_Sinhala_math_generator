"""
MongoDB Schema definitions for Model Paper storage
"""

from datetime import datetime
from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class ModelPaperDocument:
    """
    MongoDB document structure for model_papers collection
    
    {
        "_id": ObjectId,
        "paper_id": "MP_1771778733",
        "user_id": ObjectId (ref to users),
        "status": "generated" | "in_progress" | "submitted" | "expired",
        "generated_at": datetime,
        "started_at": datetime | null,
        "submitted_at": datetime | null,
        "time_limit_seconds": 10800,  # 3 hours
        "questions": {
            "short_answer": [...],
            "structured": [...],
            "essay_type": [...]
        },
        "summary": {
            "short_answer": {"requested": 25, "generated": 15},
            "structured": {"requested": 5, "generated": 5},
            "essay_type": {"requested": 10, "generated": 4}
        },
        "topics_used": [...],
        "generation_time_seconds": 243.22,
        "answers": {
            "short_answer": {
                "1": {"step_answers": {"0": "ar² = 12", ...}, "final_answer": "3"},
                ...
            },
            "structured": {
                "1": {
                    "sub_questions": {
                        "(අ)": {"step_answers": {"0": "..."}, "final_answer": "..."},
                        ...
                    }
                },
                ...
            },
            "essay_type": { ... same as structured ... }
        },
        "time_spent_seconds": 5400,
        "score": null | { ... evaluation results ... }
    }
    """
    pass


# === Pydantic models for API ===

class StepAnswer(BaseModel):
    step_index: int
    value: str


class ShortAnswerSubmission(BaseModel):
    question_number: int
    step_answers: Dict[str, str] = Field(default_factory=dict, description="step_index -> answer")
    final_answer: str = ""


class SubQuestionSubmission(BaseModel):
    sub_question_label: str
    step_answers: Dict[str, str] = Field(default_factory=dict)
    final_answer: str = ""


class StructuredAnswerSubmission(BaseModel):
    question_number: int
    sub_questions: List[SubQuestionSubmission] = []


class EssayAnswerSubmission(BaseModel):
    question_number: int
    sub_questions: List[SubQuestionSubmission] = []


class SubmitModelPaperRequest(BaseModel):
    paper_id: str
    time_spent_seconds: int = 0
    answers: Dict = Field(
        ...,
        description="""
        {
            "short_answer": [
                {"question_number": 1, "step_answers": {"0": "val", "1": "val"}, "final_answer": "3"},
                ...
            ],
            "structured": [
                {
                    "question_number": 1,
                    "sub_questions": [
                        {"sub_question_label": "(අ)", "step_answers": {"0": "val"}, "final_answer": "..."},
                        ...
                    ]
                },
                ...
            ],
            "essay_type": [ ... same structure as structured ... ]
        }
        """
    )


class StartPaperRequest(BaseModel):
    paper_id: str


class PaperStatusResponse(BaseModel):
    paper_id: str
    status: str
    started_at: Optional[str] = None
    time_remaining_seconds: Optional[int] = None
    submitted_at: Optional[str] = None