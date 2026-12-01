import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, ValidationError
from views.gym_finder import gym_finder_view

# Configuración
BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-3.1-flash-lite"

if not API_KEY:
    raise ValueError("No se encontró la API Key de Gemini.")

client = genai.Client(api_key=API_KEY)

# Crear servidor
app = FastAPI(
    title="GymGuide AI API",
    description="Backend del asistente inteligente de gimnasio",
    version="1.0.0",
)


# Estructura de los ejercicios
class Exercise(BaseModel):
    nombre: str
    descripcion: str
    instrucciones: list[str]


# Estructura del reconocimiento
class ScanResult(BaseModel):
    identificada: bool
    nombre: str
    nombre_ingles: str
    categoria: str
    descripcion: str
    dificultad: str
    musculos_principales: list[str]
    musculos_secundarios: list[str]
    ejercicios: list[Exercise]
    errores_frecuentes: list[str]
    precauciones: list[str]


# Ruta principal
@app.get("/")
def root():
    return {
        "app": "GymGuide AI",
        "version": "1.0.0",
        "estado": "Servidor funcionando",
    }


# Verificar disponibilidad
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL,
    }


# Reconocimiento de máquinas
@app.post("/api/v1/scan", response_model=ScanResult)
def scan_machine(file: UploadFile = File(...)):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp",
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Formato de imagen no permitido.",
        )

    max_size = 10 * 1024 * 1024
    image_data = file.file.read(max_size + 1)

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="La imagen está vacía.",
        )

    if len(image_data) > max_size:
        raise HTTPException(
            status_code=413,
            detail="La imagen supera los 10 MB.",
        )

    prompt = """
    Eres GymScan, un especialista en equipamiento
    deportivo y entrenamiento físico.

    Analiza la fotografía de la máquina de gimnasio.

    Responde en español de México.

    Identifica el equipo únicamente cuando sea
    razonablemente reconocible.

    Describe los músculos trabajados, los ejercicios
    compatibles, las instrucciones de uso, los errores
    frecuentes y las precauciones.

    Utiliza explicaciones claras para principiantes.

    No inventes características de la máquina.
    No recomiendes cargas específicas.
    No sugieras ejercicios incompatibles con el equipo.

    Si no puedes identificar la máquina:
    - establece identificada como false;
    - explica el motivo en descripcion;
    - solicita una fotografía más clara;
    - deja vacíos los datos que no puedas determinar.
    """

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=image_data,
                    mime_type=file.content_type,
                ),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ScanResult,
                temperature=0.3,
            ),
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="La IA no devolvió información.",
            )

        return ScanResult.model_validate_json(
            response.text
        )

    except errors.APIError as error:

        if error.code == 503:
            raise HTTPException(
                status_code=503,
                detail="La IA está saturada. Intenta nuevamente.",
            )

        if error.code == 429:
            raise HTTPException(
                status_code=429,
                detail="Se alcanzó el límite de solicitudes.",
            )

        raise HTTPException(
            status_code=502,
            detail="No fue posible consultar Gemini.",
        )

    except ValidationError:
        raise HTTPException(
            status_code=502,
            detail="La IA devolvió información no válida.",
        )


# ==========================================
# GYMCOACH - ASISTENTE DE ENTRENAMIENTO
# ==========================================

import io
import wave


class CoachQuestion(BaseModel):
    pregunta: str


class CoachResponse(BaseModel):
    pregunta: str
    respuesta: str


COACH_PROMPT = """
Eres GymCoach AI, el asistente inteligente
de entrenamiento de GymGuide AI.

Responde en español de México.

Tu especialidad es:

- Ejercicios de gimnasio.
- Técnicas de entrenamiento.
- Grupos musculares.
- Uso correcto de máquinas.
- Rutinas para principiantes.
- Calentamiento y recuperación.

Proporciona respuestas claras, prácticas
y fáciles de entender.

Prioriza la seguridad y la técnica correcta.

No realices diagnósticos médicos.
No recomiendes cargas peligrosas.
No inventes información.

Si recibes audio, transcribe la pregunta
del usuario y responde a su consulta.

Si el audio no es comprensible, indícalo.

Devuelve la pregunta y la respuesta
en el formato solicitado.
"""


def generate_coach_response(contents):

    try:

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CoachResponse,
                temperature=0.4,
            ),
        )

        if not response.text:

            raise HTTPException(
                status_code=502,
                detail="La IA no devolvió una respuesta.",
            )

        return CoachResponse.model_validate_json(
            response.text
        )

    except errors.APIError as error:

        if error.code == 503:

            raise HTTPException(
                status_code=503,
                detail="La IA está ocupada. Intenta nuevamente.",
            )

        if error.code == 429:

            raise HTTPException(
                status_code=429,
                detail="Se alcanzó el límite de consultas.",
            )

        raise HTTPException(
            status_code=502,
            detail="No fue posible consultar Gemini.",
        )

    except ValidationError:

        raise HTTPException(
            status_code=502,
            detail="La respuesta de la IA no es válida.",
        )


# Consultas mediante texto
@app.post(
    "/api/v1/coach/text",
    response_model=CoachResponse,
)
def coach_text(data: CoachQuestion):

    question = data.pregunta.strip()

    if not question or len(question) > 2000:

        raise HTTPException(
            status_code=400,
            detail="Escribe una pregunta de 1 a 2000 caracteres.",
        )

    return generate_coach_response([
        COACH_PROMPT,
        question,
    ])


# Consultas mediante micrófono
@app.post(
    "/api/v1/coach/audio",
    response_model=CoachResponse,
)
def coach_audio(file: UploadFile = File(...)):

    audio_data = file.file.read(
        5 * 1024 * 1024 + 1
    )

    if not audio_data:

        raise HTTPException(
            status_code=400,
            detail="La grabación está vacía.",
        )

    if len(audio_data) > 5 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="El audio es demasiado grande.",
        )

    try:

        with wave.open(
            io.BytesIO(audio_data), "rb"
        ) as audio:

            duration = (
                audio.getnframes()
                / audio.getframerate()
            )

            if duration < 0.5 or duration > 60:

                raise HTTPException(
                    status_code=400,
                    detail="Graba entre 1 y 60 segundos.",
                )

    except (wave.Error, EOFError):

        raise HTTPException(
            status_code=400,
            detail="El audio no tiene un formato WAV válido.",
        )

    return generate_coach_response([
        COACH_PROMPT,
        types.Part.from_bytes(
            data=audio_data,
            mime_type="audio/wav",
        ),
    ])


# ==========================================
# SEGURIDAD DE GYMGUIDE AI
# ==========================================

import secrets
import time
from collections import deque

from fastapi import Request
from fastapi.responses import JSONResponse


ACCESS_TOKEN = os.getenv("GYMGUIDE_ACCESS_TOKEN")

if not ACCESS_TOKEN:
    raise RuntimeError(
        "Falta configurar GYMGUIDE_ACCESS_TOKEN"
    )

MAX_REQUESTS = 10
TIME_WINDOW = 60

request_history = deque()


@app.middleware("http")
async def protect_api(request: Request, call_next):

    if request.url.path.startswith("/api/"):

        provided_token = request.headers.get(
            "X-API-Key", ""
        )

        if not secrets.compare_digest(
            provided_token.encode("utf-8"),
            ACCESS_TOKEN.encode("utf-8"),
        ):

            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Acceso no autorizado."
                },
            )

        now = time.monotonic()

        while (
            request_history
            and now - request_history[0] >= TIME_WINDOW
        ):
            request_history.popleft()

        if len(request_history) >= MAX_REQUESTS:

            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "60"},
                content={
                    "detail": (
                        "Demasiadas consultas. "
                        "Intenta nuevamente en un minuto."
                    )
                },
            )

        request_history.append(now)

    return await call_next(request)
