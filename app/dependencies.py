import os
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from typing import Optional

from app.database import users_collection
from app.auth_utils import SECRET_KEY, ALGORITHM
from app.models.rag_model import SinhalaRAGSystem
from app.models.model_paper_generator import ModelPaperGenerator

# ==================== Auth Dependency ====================

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    user = await users_collection.find_one({"email": email})
    if user is None:
        raise credentials_exception
    return user


# ==================== RAG System Dependency (Singleton) ====================

_rag_instance: Optional[SinhalaRAGSystem] = None

def get_rag_system() -> SinhalaRAGSystem:
    global _rag_instance
    if _rag_instance is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")
        print("🚀 Initializing RAG System...")
        _rag_instance = SinhalaRAGSystem(api_key=api_key)
    return _rag_instance


# ==================== Model Paper Generator Dependencies ====================
# Each question type gets its own generator instance with its own API key
#
#   GEMINI_API_KEY   → Short Answer questions
#   GEMINI_API_KEY_1 → Structured questions
#   GEMINI_API_KEY_2 → Essay Type questions

_short_answer_generator: Optional[ModelPaperGenerator] = None
_structured_generator: Optional[ModelPaperGenerator] = None
_essay_generator: Optional[ModelPaperGenerator] = None


def _init_generator(env_var: str, label: str) -> ModelPaperGenerator:
    """Helper to create a generator with a specific API key"""
    api_key = os.getenv(env_var)
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail=f"{env_var} not configured for {label} generation"
        )
    print(f"🚀 Initializing {label} Generator ({env_var})...")
    generator = ModelPaperGenerator(api_key=api_key)
    return generator


def get_short_answer_generator() -> ModelPaperGenerator:
    """Generator for short answer questions — uses GEMINI_API_KEY"""
    global _short_answer_generator
    if _short_answer_generator is None:
        _short_answer_generator = _init_generator("GEMINI_API_KEY", "Short Answer")
    return _short_answer_generator


def get_structured_generator() -> ModelPaperGenerator:
    """Generator for structured questions — uses GEMINI_API_KEY_1"""
    global _structured_generator
    if _structured_generator is None:
        _structured_generator = _init_generator("GEMINI_API_KEY_1", "Structured")
    return _structured_generator


def get_essay_generator() -> ModelPaperGenerator:
    """Generator for essay questions — uses GEMINI_API_KEY_2"""
    global _essay_generator
    if _essay_generator is None:
        _essay_generator = _init_generator("GEMINI_API_KEY_2", "Essay Type")
    return _essay_generator


def get_model_paper_generator() -> ModelPaperGenerator:
    """Legacy — returns the short answer generator for status/topics endpoints"""
    return get_short_answer_generator()