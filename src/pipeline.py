import datetime as dt
import hashlib
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LIBRARY_DIR = ROOT_DIR / "library"
SEEN_FILE = DATA_DIR / "seen.json"
INDEX_FILE = DATA_DIR / "index.json"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9а-яё]+", "", title.lower().strip())


def slugify(text: str, max_len: int = 55) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    if not cleaned:
        cleaned = "publication"
    return cleaned[:max_len].strip("-")


def reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index:
        return ""
    words: Dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words.keys()))


def fetch_openalex(query: str, from_date: str, email: str = "", limit: int = 12) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {
        "search": query,
        "filter": f"from_publication_date:{from_date}",
        "sort": "cited_by_count:desc",
        "per-page": limit,
    }
    if email:
        params["mailto"] = email

    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    resp = requests.get(url, timeout=25)
    resp.raise_for_status()
    data = resp.json()

    results = []
    for item in data.get("results", []):
        title = (item.get("title") or "").strip()
        if not title:
            continue
        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        doi_raw = item.get("doi") or ""
        doi = doi_raw.replace("https://doi.org/", "").strip().lower()
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in (item.get("authorships") or [])[:6]
            if a.get("author", {}).get("display_name")
        ]
        results.append({
            "id": item.get("id", ""),
            "title": title,
            "authors": authors,
            "year": item.get("publication_year"),
            "source": "OpenAlex",
            "doi": doi,
            "url": item.get("primary_location", {}).get("landing_page_url") or doi_raw or item.get("id", ""),
            "abstract": abstract,
        })
    return results


def fetch_arxiv(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    search_query = urllib.parse.quote(f"all:{query}")
    url = (
        f"https://export.arxiv.org/api/query?"
        f"search_query={search_query}&start=0&max_results={limit}&sortBy=submittedDate&sortOrder=descending"
    )
    resp = requests.get(url, timeout=25)
    resp.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)
    results = []

    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        id_el = entry.find("atom:id", ns)
        pub_el = entry.find("atom:published", ns)

        title = re.sub(r"\s+", " ", (title_el.text or "")).strip()
        abstract = re.sub(r"\s+", " ", (summary_el.text or "")).strip()
        if not title:
            continue

        authors = [
            (a.find("atom:name", ns).text or "").strip()
            for a in entry.findall("atom:author", ns)[:6]
            if a.find("atom:name", ns) is not None and a.find("atom:name", ns).text
        ]
        year = None
        if pub_el is not None and pub_el.text and len(pub_el.text) >= 4:
            year = int(pub_el.text[:4])

        entry_url = (id_el.text or "").strip() if id_el is not None else ""
        arxiv_id = entry_url.split("/abs/")[-1] if "/abs/" in entry_url else entry_url

        results.append({
            "id": arxiv_id,
            "title": title,
            "authors": authors,
            "year": year,
            "source": "arXiv",
            "doi": "",
            "url": entry_url,
            "abstract": abstract,
        })
    return results


def passes_stop_words(article: Dict[str, Any], stop_words: List[str]) -> bool:
    haystack = f"{article.get('title', '')} {article.get('abstract', '')}".lower()
    return not any(sw.lower() in haystack for sw in stop_words)


def call_gemini_json(api_key: str, model: str, prompt: str) -> Dict[str, Any]:
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(endpoint, json=payload, timeout=45)
    resp.raise_for_status()
    data = resp.json()
    raw_text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )
    return json.loads(raw_text)


def evaluate_and_synthesize(
    api_key: str,
    model: str,
    article: Dict[str, Any],
    clusters: List[Dict[str, str]],
) -> Dict[str, Any]:
    clusters_text = "\n".join(
        f"- {c['name']}: {c['description'].strip()}" for c in clusters
    )
    prompt = f"""Ты научный аналитик, специализирующийся на теме «осознанный биогенез» (связь сознания, восприятия, когнитивных/информационных процессов, агентности и самоорганизации/происхождения живых систем).

Оцени публикацию и верни ТОЛЬКО валидный JSON следующей структуры:
{{
  "relevance_score": 0,
  "type": "review | experiment | theory | preprint",
  "clusters": ["название подходящего кластера из списка"],
  "key_thesis": "2-3 предложения на русском о главном тезисе статьи",
  "methods_model": "1-2 предложения на русском: эксперимент, модель, обзор или теоретическая рамка",
  "bridge_to_biogenesis": "1-2 предложения на русском: как это соотносится с осознанным биогенезом",
  "limitations": "1-2 предложения на русском: ключевые ограничения или допущения",
  "telegram_summary": "1 короткое предложение на русском (до 140 символов) для дайджеста"
}}

Доступные кластеры:
{clusters_text}

Публикация:
Название: {article.get("title")}
Год: {article.get("year")}
Источник: {article.get("source")}
Аннотация: {(article.get("abstract") or "")[:2500]}
"""
    return call_gemini_json(api_key=api_key, model=model, prompt=prompt)


def build_markdown_card(article: Dict[str, Any], analysis: Dict[str, Any], date_str: str) -> str:
    authors_json = json.dumps(article.get("authors") or [], ensure_ascii=False)
    clusters_json = json.dumps(analysis.get("clusters") or [], ensure_ascii=False)
    safe_title = (article.get("title") or "").replace('"', '\\"')
    safe_doi = (article.get("doi") or "").replace('"', '\\"')
    safe_url = (article.get("url") or "").replace('"', '\\"')
    pub_type = analysis.get("type") or "theory"
    score = analysis.get("relevance_score", 0)

    return f"""---
title: "{safe_title}"
authors: {authors_json}
year: {article.get("year") or "null"}
source: "{article.get("source")}"
doi: "{safe_doi}"
url: "{safe_url}"
type: "{pub_type}"
clusters: {clusters_json}
relevance_score: {score}
collected_at: "{date_str}"
status: "new"
---

### Ключевой тезис
{analysis.get("key_thesis", "").strip()}

### Методы / Модель
{analysis.get("methods_model", "").strip()}

### Мост к осознанному биогенезу
{analysis.get("bridge_to_biogenesis", "").strip()}

### Ограничения
{analysis.get("limitations", "").strip()}
"""


def send_telegram_message(token: str, chat_id: str, text: str) -> None:
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:4000],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=20)
    resp.raise_for_status()


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def main() -> None:
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    openalex_email = os.environ.get("OPENALEX_EMAIL", "").strip()
    repo_url = os.environ.get("GITHUB_REPO_URL", "").strip()
    days_back = int(os.environ.get("DAYS_BACK", "2"))

    if not gemini_key:
        raise RuntimeError("Missing GEMINI_API_KEY")

    categories_cfg = load_yaml(ROOT_DIR / "config" / "categories.yaml")
    queries_cfg = load_yaml(ROOT_DIR / "config" / "queries.yaml")
    clusters = categories_cfg.get("clusters", [])
    settings = queries_cfg.get("settings", {})
    queries = queries_cfg.get("queries", [])
    stop_words = queries_cfg.get("stop_words", [])

    min_score = int(settings.get("min_score", 72))
    max_per_run = int(settings.get("max_per_run", 5))
    max_candidates = int(settings.get("max_candidates", 40))
    model = settings.get("gemini_model", "gemini-2.5-flash")

    seen = load_json(SEEN_FILE, {"keys": []})
    seen_keys = set(seen.get("keys", []))
    index_entries = load_json(INDEX_FILE, [])

    today = dt.datetime.now(dt.timezone.utc).date()
    date_str = today.isoformat()
    month_str = today.strftime("%Y-%m")
    from_date = (today - dt.timedelta(days=days_back)).isoformat()

    candidates: List[Dict[str, Any]] = []
    batch_keys = set()

    for q in queries:
        try:
            for item in fetch_openalex(q, from_date=from_date, email=openalex_email, limit=8):
                key = item["doi"] or normalize_title(item["title"])
                if key and key not in seen_keys and key not in batch_keys:
                    batch_keys.add(key)
                    candidates.append(item)
        except Exception as exc:
            print(f"[OpenAlex warning] {q}: {exc}")

        try:
            for item in fetch_arxiv(q, limit=5):
                key = item["doi"] or normalize_title(item["title"])
                if key and key not in seen_keys and key not in batch_keys:
                    batch_keys.add(key)
                    candidates.append(item)
        except Exception as exc:
            print(f"[arXiv warning] {q}: {exc}")

        if len(candidates) >= max_candidates:
            break

    checked_count = 0
    selected_items: List[Dict[str, Any]] = []

    for article in candidates[:max_candidates]:
        key = article["doi"] or normalize_title(article["title"])
        if not key:
            continue

        seen_keys.add(key)
        checked_count += 1

        if not article.get("abstract") or not passes_stop_words(article, stop_words):
            continue

        try:
            analysis = evaluate_and_synthesize(
                api_key=gemini_key,
                model=model,
                article=article,
                clusters=clusters,
            )
        except Exception as exc:
            print(f"[LLM warning] {article.get('title')}: {exc}")
            continue

        score = int(analysis.get("relevance_score", 0))
        if score < min_score:
            continue

        rel_dir = Path("library") / month_str
        out_dir = ROOT_DIR / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        digest_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:6]
        filename = f"{date_str}_{slugify(article['title'])}_{digest_hash}.md"
        rel_path = (rel_dir / filename).as_posix()

        md_content = build_markdown_card(article, analysis, date_str)
        (ROOT_DIR / rel_path).write_text(md_content, encoding="utf-8")

        entry = {
            "date": date_str,
            "title": article["title"],
            "year": article.get("year"),
            "source": article.get("source"),
            "doi": article.get("doi"),
            "url": article.get("url"),
            "path": rel_path,
            "score": score,
            "type": analysis.get("type", "theory"),
            "clusters": analysis.get("clusters", []),
            "summary": analysis.get("telegram_summary", ""),
        }
        index_entries.append(entry)
        selected_items.append(entry)

        if len(selected_items) >= max_per_run:
            break

        time.sleep(1)

    save_json(SEEN_FILE, {"updated_at": date_str, "keys": sorted(seen_keys)})
    save_json(INDEX_FILE, index_entries)

    if selected_items:
        lines = [
            f"<b>Осознанный биогенез — дайджест ({date_str})</b>",
            f"Отобрано: <b>{len(selected_items)}</b> из {checked_count} проверенных",
            "",
        ]
        for idx, item in enumerate(selected_items, 1):
            title_esc = escape_html(item["title"])
            summary_esc = escape_html(item.get("summary") or "")
            clusters_esc = escape_html(", ".join(item.get("clusters") or []))
            card_link = f"{repo_url}/blob/main/{item['path']}" if repo_url else item["path"]
            src_link = item["url"] or (f"https://doi.org/{item['doi']}" if item.get("doi") else "")

            block = [
                f"<b>{idx}. [{item['score']}/100] {title_esc}</b>",
                f"<i>{clusters_esc} • {escape_html(str(item.get('type', '')))}</i>",
            ]
            if summary_esc:
                block.append(summary_esc)
            links = [f"<a href=\"{escape_html(card_link)}\">Карточка</a>"]
            if src_link:
                links.append(f"<a href=\"{escape_html(src_link)}\">Источник</a>")
            block.append(" • ".join(links))
            lines.append("\n".join(block))
            lines.append("")

        send_telegram_message(tg_token, tg_chat_id, "\n".join(lines).strip())
    else:
        send_telegram_message(
            tg_token,
            tg_chat_id,
            f"<b>Осознанный биогенез ({date_str})</b>\nНовых публикаций выше порога ({min_score}) не найдено (проверено: {checked_count}).",
        )


if __name__ == "__main__":
    main()
