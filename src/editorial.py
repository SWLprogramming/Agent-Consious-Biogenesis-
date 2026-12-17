import json
import re
import time
import requests

STYLE_GUIDELINE = """
Style constraints:
- Minimalist artistic editorial illustration on a soft, warm off-white / light cream paper textured background.
- Medium & Technique: Delicate watercolor washes blended with fine organic ink line-art. 
- Palette: Natural earthy tones — warm terracotta, soft ochre, golden sand, gentle muted indigo, and warm peach. 
- Composition: Centered symbolic, thoughtful visual metaphor representing human physiology, self-regulation, or biology of conscious biogenesis. Clear, clean, spacious framing with ample breathing room around elements.
- Branding: A small, discrete, friendly round coral-red circular emblem in the top corner with soft hand-script "Selfwaylive".
- STRICT RULE: Do not render paragraphs of text, messy labels, words, or unreadable typography inside the illustration. Only a clean artistic symbolic visual.
"""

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
Ты — редактор научного блога о сознании, саморегуляции и биогенезе "Selfwaylive".
Подготовь редакционный пакет на основе научной публикации.

Входные данные:
- Название: {title}
- Источник и дата: {source} | {published}
- Ссылка: {url}
- Кластеры: {clusters}
- Краткое резюме: {summary_ru}
- Главный тезис: {takeaway_ru}
- Аннотация: {abstract}

Подготовь JSON с тремя полями:
1. "explanation_ru": Краткий разбор сути исследования простым человеческим языком (4–6 предложений). Без заумного жаргона. Объясни, о чём работа, какова её главная идея и что это значит на практике.
2. "fb_post_ru": Готовый пост для Facebook на русском языке:
   - Короткий, вовлекающий контекст (простым и живым языком);
   - Суть, прикладной механизм или практическая идея, которую можно применить;
   - В конце — ссылка на публикацию ({url}) и лаконичный хэштег #саморегуляция #нейробиология #биогенез.
   Пиши без канцеляризмов, живо и естественно, как для людей.
3. "image_prompt": Подробный, детальный промпт на английском языке для генерации художественной редакционной иллюстрации к этой статье.
   {STYLE_GUIDELINE}
   Опиши центральную метафору, связанную с темой исследования (например, человек, восстанавливающий баланс, потоки регуляции, телесные границы, соединение ума и тела, природный/биологический паттерн самоорганизации), гармонично вписанную в указанный стиль.

Верни ТОЛЬКО валидный JSON:
{{
  "explanation_ru": "текст",
  "fb_post_ru": "текст",
  "image_prompt": "промпт"
}}
""".strip()

    url_endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={gemini_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"},
    }

    for attempt in range(3):
        try:
            resp = requests.post(url_endpoint, json=payload, timeout=45)
            if resp.status_code == 429:
                wait = 5 * (attempt + 1)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            parsed = json.loads(text)
            if all(k in parsed for k in ("explanation_ru", "fb_post_ru", "image_prompt")):
                return parsed
        except Exception as exc:
            print(f"[WARN] Editorial generation failed: {exc}", flush=True)
            time.sleep(2)
    return None


def generate_illustration(image_prompt: str, gemini_key: str) -> bytes | None:
    """
    Генерация изображения через Imagen 3 (Google API).
    """
    url_endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/imagen-3.0-generate-002:generateImages?key={gemini_key}"
    payload = {
        "prompt": image_prompt,
        "numberOfImages": 1,
        "aspectRatio": "1:1",
        "outputMimeType": "image/jpeg"
    }
    try:
        resp = requests.post(url_endpoint, json=payload, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            b64_data = data["generatedImages"][0]["image"]["imageBytes"]
            import base64
            return base64.b64decode(b64_data)
        else:
            print(f"[WARN] Imagen API returned status {resp.status_code}: {resp.text}", flush=True)
    except Exception as exc:
        print(f"[WARN] Image generation failed: {exc}", flush=True)
    return None
  
