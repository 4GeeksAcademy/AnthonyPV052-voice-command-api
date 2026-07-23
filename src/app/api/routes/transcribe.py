from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from groq import Groq

from src.app.core.config import get_settings
from src.app.schemas.voice import InstructionRequest, TranscribeFlowResponse
from src.app.services.instruction_service import execute_instruction, route_transcription
from src.app.utils.language import normalize_transcription_language

router = APIRouter(tags=["transcribe"])


@router.get("/")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/transcribe", response_model=TranscribeFlowResponse)
async def transcribe_and_run_flow(
    request: Request,
    file: UploadFile | None = File(default=None),
    language: str | None = Form(default=None),
) -> TranscribeFlowResponse:
    transcription = await _resolve_transcription(request, file, language)
    instruction = route_transcription(transcription)
    result = execute_instruction(instruction)

    return TranscribeFlowResponse(
        transcription=transcription,
        instruction=instruction,
        result=result,
    )


async def _resolve_transcription(
    request: Request,
    file: UploadFile | None,
    language: str | None,
) -> str:
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        try:
            raw_payload = await request.json()
            payload = InstructionRequest.model_validate(raw_payload)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid JSON body. Expected {'transcription': '...'}.",
            ) from exc
        return payload.transcription.strip()

    if file is None:
        if "multipart/form-data" in content_type:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Missing audio file field named 'file'.",
            )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either JSON {'transcription': '...'} or multipart audio file.",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Received empty audio file.",
        )

    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key)
    normalized_language = normalize_transcription_language(language)
    transcription_kwargs = {
        "model": settings.groq_transcription_model,
        "file": (file.filename or "audio.webm", audio_bytes),
    }
    if normalized_language:
        transcription_kwargs["language"] = normalized_language

    try:
        transcript = client.audio.transcriptions.create(**transcription_kwargs)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq transcription request failed.",
        ) from exc
    text = (getattr(transcript, "text", "") or "").strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq transcription returned empty text.",
        )
    return text
