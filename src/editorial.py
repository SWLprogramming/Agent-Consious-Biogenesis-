import base64
import json
import re
import time
import requests

STYLE_GUIDELINE = """
Style constraints:
- Clean, luminous, minimalist editorial illustration on a bright, airy off-white / light cream paper background with warm golden-yellow and soft amber-terracotta accents.
- Medium & Technique: Delicate watercolor washes blended with crisp, expressive organic ink line-art and subtle botanical or geometric balance motifs.
- Composition: Bold, clear, spacious symbolic visual metaphor representing human self-regulation, conscious biogenesis, or biological coherence, with generous open space around the central motif.
- Branding: A small, neat coral-red circular emblem in the top corner with clean script "Selfwaylive".
- STRICT RULE: Do not put paragraphs of text, floating labels, sentences, or watermarks inside the image. Keep visual storytelling clean and symbolic.
""".strip()


def generate_editorial_package(item: dict, eval_data: dict, gemini_key: str) -> dict | None:
    title = item.get("title", "")
    source = item.get("source", "")
    published = item.get("published", "")
    url = item.get("url") or (f"https://doi.org/{item['doi']}" if item.get("doi") else "")
    abstract = item.get("abstract", "")

    summary_ru = eval_data.get("summary_ru", "")
    takeaway_ru = eval_data.get("key_takeaway_ru", "")
    clusters = ", ".join(eval_data.get("clusters", []))

    prompt = f"""
Ты — редактор научного канала и блога о сознании, саморегуляции и биогенезе "Selfwaylive".
На основе научной публикации подготовь редакционный пакет для модерации и публикации в Facebook.

Входные данные:
- Название: {title}
- Источник и дата: {source} | {published}
- Ссылка: {url}
- Кластеры: {clusters}
- Краткое резюме оценки: {summary_ru}
- Главный тезис: {takeaway_ru}
- Аннотация: {abstract}

Верни строго валидный JSON с тремя полями:
1. "explanation_ru": Короткий разбор сути исследования простым и живым языком (4–6 предложений), без тяжёлого академического жаргона. Объясни, о чём работа, в чём её суть и почему это важно на практике.
2. "fb_post_ru": Готовый пост для Facebook на русском языке по структуре:
   - короткий понятный контекст исследования;
   - описание практики, механизма или ключевой идеи;
   - ссылка на публикацию ({url}) и 2–3 лаконичных хэштега.
   Пиши живо, ясно и без канцеляризмов.
3. "image_prompt": Подробный промпт на английском языке для генерации иллюстрации.
   {STYLE_GUIDELINE}
   Опиши центральную визуальную метафору, точно отражающую тему этой статьи.

Отвечай ТОЛЬКО JSON без markdown-блоков:
{{
  "explanation_ru": "...",
  "fb_post_ru": "...",
  "image_prompt": "..."
}}
""".strip()

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={gemini_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4},
    }

    for attempt in range(3):
        try:
            resp = requests.post(endpoint, json=payload, timeout=45)
            if resp.status_code == 429:
                wait = 5 * (attempt + 1)
                print(f"[WARN] Editorial 429 for '{title[:40]}', sleep {wait}s", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            parsed = json.loads(match.group(0) if match else cleaned)
            if all(k in parsed for k in ("explanation_ru", "fb_post_ru", "image_prompt")):
                return parsed
            raise ValueError("Missing required keys in editorial package")
        except Exception as exc:
            print(f"[WARN] Editorial attempt {attempt + 1}/3 failed: {exc}", flush=True)
            time.sleep(2)

    return None


_IMAGE_MODEL_CACHE: str | None = None

_FALLBACK_IMAGE_MODELS = (
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image-preview",
)


def _resolve_image_model(gemini_key: str) -> str:
    global _IMAGE_MODEL_CACHE
    if _IMAGE_MODEL_CACHE:
        return _IMAGE_MODEL_CACHE

    try:
        resp = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}",
            timeout=20,
        )
        if resp.ok:
            models = resp.json().get("models", [])
            candidates = []
            for m in models:
                name = m.get("name", "").removeprefix("models/")
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" in methods and "image" in name.lower():
                    candidates.append(name)

            for preferred in _FALLBACK_IMAGE_MODELS:
                if preferred in candidates:
                    _IMAGE_MODEL_CACHE = preferred
                    return _IMAGE_MODEL_CACHE
            if candidates:
                _IMAGE_MODEL_CACHE = candidates[0]
                return _IMAGE_MODEL_CACHE
    except Exception as exc:
        print(f"[WARN] Model discovery failed: {exc}", flush=True)

    _IMAGE_MODEL_CACHE = _FALLBACK_IMAGE_MODELS[0]
    return _IMAGE_MODEL_CACHE


def generate_illustration(image_prompt: str, gemini_key: str) -> bytes | None:
    model_name = _resolve_image_model(gemini_key)
    models_to_try = [model_name] + [
        m for m in _FALLBACK_IMAGE_MODELS if m != model_name
    ]

    for current_model in models_to_try:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{current_model}:generateContent?key={gemini_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": image_prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }

        for attempt in range(2):
            try:
                resp = requests.post(endpoint, json=payload, timeout=60)
                if resp.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                if resp.status_code in (400, 404):
                    print(
                        f"[WARN] Model {current_model} unavailable ({resp.status_code}): {resp.text[:200]}",
                        flush=True,
                    )
                    break
                if resp.status_code != 200:
                    print(
                        f"[WARN] Image gen status {resp.status_code}: {resp.text[:300]}",
                        flush=True,
                    )
                    return None

                data = resp.json()
                parts = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [])
                )
                for part in parts:
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        global _IMAGE_MODEL_CACHE
                        _IMAGE_MODEL_CACHE = current_model
                        return base64.b64decode(inline["data"])
                break
            except Exception as exc:
                print(f"[WARN] Illustration generation error ({current_model}): {exc}", flush=True)
                time.sleep(2)

    return None
