import difflib
import base64
import json
import io
import os
import re
from pathlib import Path
from typing import List, Optional

import piexif
from PIL import Image
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

app = FastAPI(title="AniWalk AI Backend (MVP)")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class IdentifyRequest(BaseModel):
    latitude: float
    longitude: float
    heading: Optional[float] = None
    image_base64: str = Field(..., description="Base64-encoded image bytes (no data URI).")
    mime_type: str = "image/jpeg"
    nearby_places: Optional[List[str]] = None


class IdentifyResponse(BaseModel):
    location_guess: str
    model: str


class GeminiCandidate(BaseModel):
    place_name: Optional[str] = None
    anime_title: Optional[str] = None
    episode: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)

    model_config = {"extra": "forbid"}


class GeminiIdentifyStructured(BaseModel):
    candidates: List[GeminiCandidate] = Field(default_factory=list)

    model_config = {"extra": "forbid"}


class AnnictWork(BaseModel):
    id: Optional[int] = None
    title: Optional[str] = None
    title_kana: Optional[str] = None
    media: Optional[str] = None
    media_text: Optional[str] = None
    season_name: Optional[str] = None
    official_site_url: Optional[str] = None
    wikipedia_url: Optional[str] = None
    episodes_count: Optional[int] = None
    watchers_count: Optional[int] = None


class IdentifyEnrichResponse(BaseModel):
    place_name: str
    anime_title: Optional[str] = None
    episode: Optional[str] = None
    candidates: Optional[List[GeminiCandidate]] = None
    selected_index: Optional[int] = None
    annict_work: Optional[AnnictWork] = None
    annict_error: Optional[str] = None
    model: str


class AnnictLookupRequest(BaseModel):
    title: str


class AnnictLookupResponse(BaseModel):
    annict_work: Optional[AnnictWork] = None
    annict_error: Optional[str] = None


class ExifRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image bytes (no data URI).")


class ExifResponse(BaseModel):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    heading: Optional[float] = None
    source: str
    error: Optional[str] = None


def _normalize_b64(data: str) -> str:
    # Strip data URI prefix if present and remove whitespace/newlines.
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    return "".join(data.strip().split())


def _strip_code_fences(text: str) -> str:
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
        return "\n".join(lines[1:-1]).strip()
    return text.strip()


def _extract_json_object(text: str) -> Optional[dict]:
    text = _strip_code_fences(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _normalize_structured_payload(data: dict) -> dict:
    # Map common alternate keys to the strict schema.
    normalized: dict = {"candidates": []}
    if not isinstance(data, dict):
        return normalized

    candidates = None
    if isinstance(data.get("candidates"), list):
        candidates = data["candidates"]
    elif isinstance(data.get("results"), list):
        candidates = data["results"]
    elif isinstance(data.get("matches"), list):
        candidates = data["matches"]

    if candidates is None:
        candidates = [data]

    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        cand = dict(raw)
        if "place_name" not in cand:
            cand["place_name"] = cand.get("place") or cand.get("location")
        if "anime_title" not in cand:
            cand["anime_title"] = cand.get("title") or cand.get("work_title")
        if "episode" not in cand:
            cand["episode"] = cand.get("ep") or cand.get("episode_title")
        if "confidence" not in cand:
            cand["confidence"] = cand.get("score") or cand.get("probability")
        normalized["candidates"].append(cand)

    return normalized


def _select_best_candidate(candidates: List[GeminiCandidate]) -> Optional[int]:
    if not candidates:
        return None
    return max(range(len(candidates)), key=lambda idx: candidates[idx].confidence)


_TITLE_BRACKETS_RE = re.compile(r"(\(.*?\)|（.*?）|\[.*?\]|【.*?】|\{.*?\}|＜.*?＞|〈.*?〉|《.*?》|「.*?」|『.*?』)")
_SEASON_RE = re.compile(
    r"(第\s*\d+\s*(期|シーズン)|\bseason\s*\d+\b|\b\d+(st|nd|rd|th)\s*season\b|\bpart\s*\d+\b|\b\d+\s*期\b|\b\d+\s*シーズン\b)",
    re.IGNORECASE,
)
_MOVIE_RE = re.compile(r"(劇場版|映画|movie|the movie)", re.IGNORECASE)
_OVA_RE = re.compile(r"(ova|oad|sp|special|特別編|番外編|特典)", re.IGNORECASE)


def _strip_brackets(text: str) -> str:
    return _TITLE_BRACKETS_RE.sub("", text)


def _normalize_title(text: str) -> str:
    if not text:
        return ""
    cleaned = _strip_brackets(text)
    cleaned = _SEASON_RE.sub("", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[・･:：\-‐–—_/,，。.!！?？~〜\"'`´]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _compact_title(text: str) -> str:
    return re.sub(r"\s+", "", _normalize_title(text))


def _build_title_variants(title: str) -> List[str]:
    variants: List[str] = []
    if not title:
        return variants

    def add(value: str) -> None:
        value = value.strip()
        if value and value not in variants:
            variants.append(value)

    add(title)
    no_brackets = _strip_brackets(title)
    if no_brackets != title:
        add(no_brackets)
    no_season = _SEASON_RE.sub("", no_brackets)
    if no_season != no_brackets:
        add(no_season)
    no_movie = _MOVIE_RE.sub("", no_season)
    if no_movie != no_season:
        add(no_movie)
    normalized = _normalize_title(title)
    if normalized and normalized != title:
        add(normalized)

    return variants


def _detect_format_flags(title: str) -> dict:
    lower = (title or "").lower()
    return {
        "movie": bool(_MOVIE_RE.search(lower)),
        "ova": bool(_OVA_RE.search(lower)),
    }


def _title_similarity(query: str, candidate: str) -> float:
    if not query or not candidate:
        return 0.0
    q_norm = _normalize_title(query)
    c_norm = _normalize_title(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    if _compact_title(q_norm) == _compact_title(c_norm):
        return 0.98
    if q_norm in c_norm or c_norm in q_norm:
        return 0.9
    return difflib.SequenceMatcher(None, q_norm, c_norm).ratio()


def _score_work(query_title: str, variants: List[str], node: dict) -> float:
    title = node.get("title") or ""
    title_kana = node.get("titleKana") or ""
    best = 0.0
    for q in variants:
        best = max(best, _title_similarity(q, title), _title_similarity(q, title_kana))

    score = best * 100.0
    query_flags = _detect_format_flags(query_title)
    cand_flags = _detect_format_flags(title)
    if query_flags["movie"] and cand_flags["movie"]:
        score += 5.0
    elif query_flags["movie"] != cand_flags["movie"]:
        score -= 6.0
    if query_flags["ova"] and cand_flags["ova"]:
        score += 3.0
    elif query_flags["ova"] != cand_flags["ova"]:
        score -= 4.0

    watchers = node.get("watchersCount") or 0
    score += min(watchers, 50000) / 50000 * 5.0
    return score


def _map_annict_work(node: dict) -> AnnictWork:
    return AnnictWork(
        id=node.get("annictId") or node.get("id"),
        title=node.get("title"),
        title_kana=node.get("titleKana"),
        media=node.get("media"),
        media_text=None,
        season_name=node.get("seasonName"),
        official_site_url=node.get("officialSiteUrl"),
        wikipedia_url=node.get("wikipediaUrl"),
        episodes_count=node.get("episodesCount"),
        watchers_count=node.get("watchersCount"),
    )


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.upper() == "UNKNOWN":
        return None
    return cleaned


def _extract_text(response_json: dict) -> Optional[str]:
    candidates = response_json.get("candidates", [])
    if not candidates:
        return None
    parts = candidates[0].get("content", {}).get("parts", [])
    for part in parts:
        text = part.get("text")
        if text:
            return text.strip()
    return None


def _rational_to_float(value) -> Optional[float]:
    try:
        return float(value[0]) / float(value[1])
    except Exception:
        return None


def _convert_gps_to_degrees(values) -> Optional[float]:
    if not values or len(values) != 3:
        return None
    d = _rational_to_float(values[0])
    m = _rational_to_float(values[1])
    s = _rational_to_float(values[2])
    if d is None or m is None or s is None:
        return None
    return d + (m / 60.0) + (s / 3600.0)


def _extract_exif_gps(image_bytes: bytes) -> ExifResponse:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        exif_dict = piexif.load(image.info.get("exif", b""))
    except Exception as exc:
        return ExifResponse(source="none", error=str(exc))

    gps = exif_dict.get("GPS") or {}
    if not gps:
        return ExifResponse(source="none")

    lat_values = gps.get(piexif.GPSIFD.GPSLatitude)
    lat_ref = gps.get(piexif.GPSIFD.GPSLatitudeRef)
    lon_values = gps.get(piexif.GPSIFD.GPSLongitude)
    lon_ref = gps.get(piexif.GPSIFD.GPSLongitudeRef)
    heading_value = gps.get(piexif.GPSIFD.GPSImgDirection)

    lat = _convert_gps_to_degrees(lat_values)
    lon = _convert_gps_to_degrees(lon_values)

    if lat is not None and lat_ref in (b"S", "S"):
        lat = -lat
    if lon is not None and lon_ref in (b"W", "W"):
        lon = -lon

    heading = _rational_to_float(heading_value) if heading_value else None

    if lat is None or lon is None:
        return ExifResponse(source="none")

    return ExifResponse(latitude=lat, longitude=lon, heading=heading, source="exif")


def _build_context(
    latitude: float,
    longitude: float,
    heading: Optional[float],
    nearby_places: Optional[List[str]],
) -> str:
    parts = [f"Location: lat={latitude}, lon={longitude}."]
    if heading is not None:
        parts.append(f"Heading={heading}.")
    if nearby_places:
        parts.append("Nearby places: " + ", ".join(nearby_places) + ".")
    return " ".join(parts)


def call_gemini(
    prompt: str,
    image_b64: str,
    mime_type: str,
    max_output_tokens: int = 128,
    temperature: float = 0.2,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    endpoint = os.getenv("GEMINI_ENDPOINT")
    model = os.getenv("GEMINI_MODEL")
    if not model and not endpoint:
        raise RuntimeError("Set GEMINI_MODEL or GEMINI_ENDPOINT.")
    if model and model.startswith("models/"):
        model = model.split("/", 1)[1]

    api_base = os.getenv("GEMINI_API_URL", "https://generativelanguage.googleapis.com/v1beta")
    url = endpoint or f"{api_base}/models/{model}:generateContent"

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": _normalize_b64(image_b64),
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }

    resp = requests.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30,
    )

    if not resp.ok:
        raise RuntimeError(f"Gemini API error: {resp.status_code} {resp.text}")

    text = _extract_text(resp.json())
    if not text:
        raise RuntimeError("Gemini returned no text.")

    return text


def call_gemini_identify(
    image_b64: str,
    mime_type: str,
    latitude: float,
    longitude: float,
    heading: Optional[float],
    nearby_places: Optional[List[str]],
) -> str:
    prompt = (
        "You are an anime pilgrimage spot identifier. "
        "Given the image and the location data, return ONE best-matching place name in Japan. "
        "If no match is likely, return ONLY 'UNKNOWN'. "
        f"{_build_context(latitude, longitude, heading, nearby_places)}"
    )
    return call_gemini(prompt, image_b64, mime_type)


def call_gemini_identify_structured(
    image_b64: str,
    mime_type: str,
    latitude: float,
    longitude: float,
    heading: Optional[float],
    nearby_places: Optional[List[str]],
) -> dict:
    candidate_count = max(1, int(os.getenv("GEMINI_CANDIDATES", "3")))
    base_prompt = (
        "You are an anime pilgrimage spot identifier. "
        "Return ONLY a JSON object with a 'candidates' array. "
        "Each candidate MUST include keys: place_name, anime_title, episode, confidence (0.0-1.0). "
        f"Provide EXACTLY {candidate_count} candidates sorted by confidence descending. "
        "If unknown, use null. Do not include markdown or extra keys. "
        "Example: {\"candidates\": [{\"place_name\":\"...\",\"anime_title\":\"...\",\"episode\":\"...\",\"confidence\":0.72}]}. "
        f"{_build_context(latitude, longitude, heading, nearby_places)}"
    )
    retries = max(1, int(os.getenv("GEMINI_JSON_RETRIES", "2")))
    last_error = None

    for attempt in range(retries):
        prompt = base_prompt
        if attempt > 0:
            prompt = (
                "STRICT JSON ONLY. "
                "No prose, no code fences. "
                + base_prompt
            )
        text = call_gemini(
            prompt,
            image_b64,
            mime_type,
            max_output_tokens=512,
            temperature=0.0,
        )
        data = _extract_json_object(text)
        if not data:
            last_error = f"non-JSON: {text}"
            continue
        normalized = _normalize_structured_payload(data)
        try:
            structured = GeminiIdentifyStructured(**normalized)
            if not structured.candidates:
                last_error = "empty candidates"
                continue
            if len(structured.candidates) != candidate_count:
                last_error = f"expected {candidate_count} candidates, got {len(structured.candidates)}"
                continue
            return structured
        except ValidationError as exc:
            last_error = f"validation error: {exc}"
            continue

    raise RuntimeError(f"Gemini returned invalid JSON after {retries} attempts: {last_error}")


def call_annict_work_by_title(title: str) -> Optional[AnnictWork]:
    token = os.getenv("ANNICT_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("ANNICT_ACCESS_TOKEN is not set.")

    endpoint = os.getenv("ANNICT_GRAPHQL_ENDPOINT", "https://api.annict.com/graphql")
    first = max(1, int(os.getenv("ANNICT_SEARCH_FIRST", "10")))
    min_score = float(os.getenv("ANNICT_MIN_SCORE", "65"))
    variants = _build_title_variants(title)
    if not variants:
        return None
    query = """
    query SearchWorks($titles: [String!], $first: Int, $orderBy: WorkOrder) {
      searchWorks(titles: $titles, first: $first, orderBy: $orderBy) {
        edges {
          node {
            annictId
            title
            titleKana
            media
            seasonName
            officialSiteUrl
            wikipediaUrl
            episodesCount
            watchersCount
          }
        }
      }
    }
    """
    variables = {
        "titles": variants,
        "first": first,
        "orderBy": {"field": "WATCHERS_COUNT", "direction": "DESC"},
    }

    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={"query": query, "variables": variables},
        timeout=30,
    )
    if not resp.ok:
        raise RuntimeError(f"Annict GraphQL error: {resp.status_code} {resp.text}")

    payload = resp.json()
    if payload.get("errors"):
        raise RuntimeError(f"Annict GraphQL error: {payload['errors']}")

    edges = (
        payload.get("data", {})
        .get("searchWorks", {})
        .get("edges", [])
    )
    if not edges:
        return None

    best_score = None
    best_node = None
    for edge in edges:
        node = edge.get("node") or {}
        if not node:
            continue
        score = _score_work(title, variants, node)
        if best_score is None or score > best_score:
            best_score = score
            best_node = node

    if not best_node:
        return None
    if best_score is not None and best_score < min_score:
        return None
    return _map_annict_work(best_node)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.post("/identify", response_model=IdentifyResponse)
def identify(req: IdentifyRequest):
    try:
        result = call_gemini_identify(
            image_b64=req.image_base64,
            mime_type=req.mime_type,
            latitude=req.latitude,
            longitude=req.longitude,
            heading=req.heading,
            nearby_places=req.nearby_places,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    model = os.getenv("GEMINI_MODEL") or "custom-endpoint"
    return IdentifyResponse(location_guess=result, model=model)


@app.post("/annict_lookup", response_model=AnnictLookupResponse)
def annict_lookup(req: AnnictLookupRequest):
    try:
        work = call_annict_work_by_title(req.title)
        return AnnictLookupResponse(annict_work=work)
    except Exception as exc:
        return AnnictLookupResponse(annict_error=str(exc))


@app.post("/extract_exif", response_model=ExifResponse)
def extract_exif(req: ExifRequest):
    try:
        image_bytes = base64.b64decode(_normalize_b64(req.image_base64))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64: {exc}") from exc

    result = _extract_exif_gps(image_bytes)
    return result


@app.post("/identify_enrich", response_model=IdentifyEnrichResponse)
def identify_enrich(req: IdentifyRequest):
    try:
        structured = call_gemini_identify_structured(
            image_b64=req.image_base64,
            mime_type=req.mime_type,
            latitude=req.latitude,
            longitude=req.longitude,
            heading=req.heading,
            nearby_places=req.nearby_places,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    cleaned_candidates: List[GeminiCandidate] = []
    for cand in structured.candidates:
        cleaned_candidates.append(
            GeminiCandidate(
                place_name=_clean_optional_text(cand.place_name),
                anime_title=_clean_optional_text(cand.anime_title),
                episode=_clean_optional_text(cand.episode),
                confidence=cand.confidence,
            )
        )

    selected_index = _select_best_candidate(cleaned_candidates)
    selected = cleaned_candidates[selected_index] if selected_index is not None else None

    threshold = float(os.getenv("GEMINI_CONFIDENCE_THRESHOLD", "0.6"))
    if selected and selected.confidence < threshold:
        selected = None

    place_name = _clean_optional_text(selected.place_name if selected else None)
    if not place_name:
        place_name = "UNKNOWN"

    anime_title = _clean_optional_text(selected.anime_title if selected else None)
    episode = _clean_optional_text(selected.episode if selected else None)

    annict_work = None
    annict_error = None
    if anime_title:
        try:
            annict_work = call_annict_work_by_title(anime_title)
        except Exception as exc:
            annict_error = str(exc)

    model = os.getenv("GEMINI_MODEL") or "custom-endpoint"
    return IdentifyEnrichResponse(
        place_name=place_name,
        anime_title=anime_title,
        episode=episode,
        candidates=cleaned_candidates,
        selected_index=selected_index,
        annict_work=annict_work,
        annict_error=annict_error,
        model=model,
    )
