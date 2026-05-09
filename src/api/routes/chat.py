from fastapi import APIRouter
from ..models.request_models import ChatRequest
from ..services.rag_service import ask_question

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("", include_in_schema=False)
@router.post("/")
async def chat(request: ChatRequest):

    response = ask_question(request.question)

    return response