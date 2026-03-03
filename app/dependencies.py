import os
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from typing import Optional, Dict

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


# ==================== 3 Separate Model Paper Generators ====================

_short_answer_generator: Optional[ModelPaperGenerator] = None
_structured_generator: Optional[ModelPaperGenerator] = None
_essay_generator: Optional[ModelPaperGenerator] = None

# Track initialization status
_generators_initialized = False


def get_short_answer_generator() -> ModelPaperGenerator:
    """Short answer questions → GEMINI_API_KEY"""
    global _short_answer_generator
    if _short_answer_generator is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")
        print("🚀 Initializing Short Answer Generator (GEMINI_API_KEY)...")
        _short_answer_generator = ModelPaperGenerator(api_key=api_key)
    return _short_answer_generator


def get_structured_generator() -> ModelPaperGenerator:
    """Structured questions → GEMINI_API_KEY_1"""
    global _structured_generator
    if _structured_generator is None:
        api_key = os.getenv("GEMINI_API_KEY_1")
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY_1 not configured")
        print("🚀 Initializing Structured Generator (GEMINI_API_KEY_1)...")
        _structured_generator = ModelPaperGenerator(api_key=api_key)
    return _structured_generator


def get_essay_generator() -> ModelPaperGenerator:
    """Essay questions → GEMINI_API_KEY_2"""
    global _essay_generator
    if _essay_generator is None:
        api_key = os.getenv("GEMINI_API_KEY_2")
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY_2 not configured")
        print("🚀 Initializing Essay Generator (GEMINI_API_KEY_2)...")
        _essay_generator = ModelPaperGenerator(api_key=api_key)
    return _essay_generator


def get_model_paper_generator() -> ModelPaperGenerator:
    """Legacy: returns short answer generator for status/topics endpoints"""
    return get_short_answer_generator()


def ensure_all_generators_loaded(
    past_papers_path: str = "data/extracted_text/model_paper_questions.json"
) -> Dict[str, bool]:
    """
    Ensure ALL 3 generators have past papers loaded.
    This is idempotent — safe to call multiple times.
    Returns dict with load status for each generator.
    """
    global _generators_initialized
    
    generators = {
        "short_answer": get_short_answer_generator(),
        "structured": get_structured_generator(),
        "essay": get_essay_generator(),
    }
    
    results = {}
    for name, gen in generators.items():
        if gen.past_papers_loaded:
            results[name] = True
            print(f"  ✅ {name}: already loaded")
        else:
            try:
                loaded = gen.load_past_paper_questions(past_papers_path)
                results[name] = loaded
                print(f"  {'✅' if loaded else '❌'} {name}: {'loaded' if loaded else 'failed'}")
            except Exception as e:
                results[name] = False
                print(f"  ❌ {name}: error - {e}")
    
    _generators_initialized = all(results.values())
    return results


def are_generators_ready() -> bool:
    """Quick check if all generators have past papers loaded"""
    try:
        return (
            get_short_answer_generator().past_papers_loaded
            and get_structured_generator().past_papers_loaded
            and get_essay_generator().past_papers_loaded
        )
    except Exception:
        return False