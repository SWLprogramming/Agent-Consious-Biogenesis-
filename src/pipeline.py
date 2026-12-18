import datetime
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
from editorial import generate_editorial_package, generate_illustration

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
LIBRARY_DIR = ROOT / "library"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def normalize_title(title: str) -> str:
    return re.sub(r"\W+", "", (title or "").lower())


def make_dedup_key(item: dict) -> str:
    doi = (item.get("doi") or "").strip().lower()
    if doi:
        return f"doi:{doi}"
    return f"title:{normalize_title(item.get('title', ''))}"


def reconstruct_openalex_abstract(inv_index: dict | None) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    positions = {}
    for word, pos_list in inv_index.items():
        for pos in pos_list:
            positions[pos] = word
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions.keys()))


def fetch_openalex(query: str, from_date: str, limit: int, email: str) -> list[dict]:
    params = {
        "search": query,
        "filter": f"from_publication_date:{from_date}",
        "per-page": limit,
        "sort": "publication_date:desc",
    }
    
    if email:
        params["mailto"] = email
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if api_key:
        params["api_key"] = api_key

    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    try:
        resp = requests.get(url, timeout=25)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[WARN] OpenAlex error for '{query}': {exc}")
        return []

    items = []
    for work in data.get("results", []):
        title = (work.get("title") or "").strip()
        abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        if not title or len(abstract) < 80:
            continue

        authors = []
        for authorship in (work.get("authorships") or [])[:6]:
            name = ((authorship.get("author") or {}).get("display_name") or "").strip()
            if name:
                authors.append(name)

        doi_raw = work.get("doi") or ""
        doi = doi_raw.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        url_out = work.get("primary_location", {}).get("landing_page_url") or doi_raw or work.get("id") or ""

        items.append(
            {
                "source": "openalex",
                "title": title,
                "authors": authors,
                "published": work.get("publication_date") or from_date,
                "doi": doi,
                "url": url_out,
                "abstract": abstract[:2200],
            }
        )
    return items


def fetch_arxiv(search_query: str, cutoff_date: datetime.date, limit: int) -> list[dict]:
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": limit,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    try:
        resp = requests.get(url, timeout=25)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        print(f"[WARN] arXiv error for '{search_query}': {exc}")
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items = []
    for entry in root.findall("atom:entry", ns):
        published_raw = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        pub_date_str = published_raw[:10]
        try:
            pub_date = datetime.date.fromisoformat(pub_date_str)
            if pub_date < cutoff_date:
                continue
        except ValueError:
            pub_date_str = cutoff_date.isoformat()

        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns) or "")).strip()
        abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns) or "")).strip()
        if not title or len(abstract) < 80:
            continue

        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ][:6]
        authors = [a for a in authors if a]

        link_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()

        items.append(
            {
                "source": "arxiv",
                "title": title,
                "authors": authors,
                "published": pub_date_str,
                "doi": "",
                "url": link_url,
                "abstract": abstract[:2200],
            }
        )
    return items


def has_stop_word(item: dict, stop_words: list[str]) -> bool:
    haystack = f"{item.get('title', '')} {item.get('abstract', '')}".lower()
    return any(sw.lower() in haystack for sw in stop_words if sw)


def collect_round_robin_candidates(
    queries_cfg: list[dict],
    from_date: str,
    cutoff_date: datetime.date,
    openalex_email: str,
    max_candidates: int,
) -> tuple[list[dict], int]:
    """Собирает кандидатов по всем запросам по кругу, чтобы не обрезать хвост списка."""
    per_query_pools: list[list[dict]] = []
    raw_total = 0

    for q in queries_cfg:
        limit = int(q.get("per_source_limit", 6))
        oa_items = fetch_openalex(q.get("openalex", ""), from_date, limit, openalex_email)
        time.sleep(0.25)
        ax_items = fetch_arxiv(q.get("arxiv", ""), cutoff_date, max(4, limit // 2))
        time.sleep(0.4)

        combined = []
        for it in oa_items + ax_items:
            it["seed_cluster"] = q.get("cluster", "")
            combined.append(it)

        raw_total += len(combined)
        per_query_pools.append(combined)

    selected: list[dict] = []
    seen_in_batch: set[str] = set()
    idx = 0
    while len(selected) < max_candidates:
        added_this_pass = False
        for pool in per_query_pools:
            if idx < len(pool):
                item = pool[idx]
                key = make_dedup_key(item)
                if key not in seen_in_batch:
                    seen_in_batch.add(key)
                    selected.append(item)
                    added_this_pass = True
                    if len(selected) >= max_candidates:
                        break
        if not added_this_pass:
            break
        idx += 1

    return selected, raw_total


def evaluate_with_gemini(item: dict, clusters: list[dict], api_key: str) -> dict | None:
    cluster_lines = []
    for c in clusters:
        cid = c.get("id", "")
        cname = c.get("title_ru") or c.get("name") or c.get("title") or cid
        cdesc = c.get("description", "")
        cluster_lines.append(f"- {cid} ({cname}): {cdesc}")
    cluster_desc = "\n".join(cluster_lines)

    prompt_parts = [
        "Ты — научный аналитик исследовательского направления «Осознанный биогенез».",
        "Оцени публикацию по 6 тематическим кластерам ниже.",
        "",
        "ВАЖНЫЕ ПРАВИЛА ОЦЕНКИ:",
        "1. Не требуй, чтобы статья покрывала все 6 кластеров или буквально использовала термин «осознанный биогенез».",
        "2. Статья ценна, если глубоко раскрывает ХОТЯ БЫ ОДИН кластер.",
        "3. Пересечение 2 и более кластеров — сильный плюс (добавь бонус до +12 баллов, но не выше 100).",
        "4. Оценивай строго по тексту аннотации и названия, без домыслов.",
        "",
        "Кластеры:",
        cluster_desc,
        "",
        "Публикация:",
        f"Название: {item['title']}",
        f"Источник: {item['source']} | Дата: {item['published']}",
        f"Аннотация: {item['abstract']}",
        "",
        "Верни ТОЛЬКО валидный JSON без markdown-ограждений вида ```json:",
        "{",
        '  "relevance_score": <целое число от 0 до 100>,',
        '  "clusters": ["id_кластера_1", ...],',
        '  "is_intersection": <true или false>,',
        '  "summary_ru": "<2-3 предложения на русском: суть работы и почему она релевантна выбранным кластерам>",',
        '  "key_takeaway_ru": "<1 короткий тезис на русском>"',
        "}",
    ]
    prompt = "\n".join(prompt_parts)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }

    for attempt in range(3):
        try:
            resp = requests.post(url, json=payload, timeout=45)
            if resp.status_code == 429:
                wait = 5 * (attempt + 1)
                print(f"[WARN] Gemini 429 for '{item.get('title', '')[:40]}', sleep {wait}s", flush=True)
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
            raw_json = match.group(0) if match else cleaned
            parsed = json.loads(raw_json)
            score = int(parsed.get("relevance_score", 0))
            parsed["relevance_score"] = max(0, min(100, score))
            return parsed
        except Exception as exc:
            print(f"[WARN] Gemini attempt {attempt + 1}/3 failed for '{item.get('title', '')[:40]}': {exc}", flush=True)
            time.sleep(2)

    return None



def slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (slug[:max_len] or "paper").strip("-")


def save_card(item: dict, eval_data: dict) -> Path:
    pub_date = item.get("published") or datetime.date.today().isoformat()
    month_dir = LIBRARY_DIR / pub_date[:7]
    month_dir.mkdir(parents=True, exist_ok=True)

    slug = slugify(item.get("title", ""))
    suffix = re.sub(r"[^a-z0-9]", "", make_dedup_key(item)[-8:].lower()) or "id"
    card_path = month_dir / f"{pub_date}-{slug}-{suffix}.md"

    frontmatter = {
        "title": item.get("title", ""),
        "authors": item.get("authors", []),
        "published": pub_date,
        "source": item.get("source", ""),
        "doi": item.get("doi", ""),
        "url": item.get("url", ""),
        "clusters": eval_data.get("clusters", []),
        "is_intersection": bool(eval_data.get("is_intersection", False)),
        "relevance_score": eval_data.get("relevance_score", 0),
    }

    fm_yaml = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    body = (
        f"---\n{fm_yaml}\n---\n\n"
        f"# {item.get('title', '')}\n\n"
        f"**Оценка релевантности:** {eval_data.get('relevance_score', 0)}/100"
        f"{' · **Пересечение кластеров**' if eval_data.get('is_intersection') else ''}\n\n"
        f"**Кластеры:** {', '.join(eval_data.get('clusters', [])) or '—'}\n\n"
        f"**Источник:** [{item.get('source', '')}]({item.get('url', '')}) ({pub_date})\n\n"
        f"## Ключевой тезис\n{eval_data.get('key_takeaway_ru', '')}\n\n"
        f"## Краткий синтез\n{eval_data.get('summary_ru', '')}\n\n"
        f"## Аннотация (оригинал)\n{item.get('abstract', '')}\n"
    )
    card_path.write_text(body, encoding="utf-8")
    return card_path


def send_telegram(token: str, chat_id: str, text: str) -> None:
    if not token or not chat_id:
        print("[INFO] Telegram secrets not set; skipping notification.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Разбиваем на части по ~3800 символов, чтобы не упереться в лимит 4096 Telegram
    chunks = []
    current = ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > 3800:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)

    for chunk in chunks:
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": chunk,
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            if not resp.ok:
                print(f"[WARN] Telegram API response {resp.status_code}: {resp.text}")
        except Exception as exc:
            print(f"[WARN] Telegram send error: {exc}")


def main() -> None:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable")

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    openalex_email = os.getenv("OPENALEX_EMAIL", "").strip()

    queries_cfg_raw = load_yaml(CONFIG_DIR / "queries.yaml")
    categories_cfg = load_yaml(CONFIG_DIR / "categories.yaml")

    days_back_env = os.getenv("DAYS_BACK", "").strip()
    days_back = int(days_back_env) if days_back_env.isdigit() else int(queries_cfg_raw.get("days_back", 7))
    max_per_run = int(queries_cfg_raw.get("max_per_run", 10))
    min_score = int(queries_cfg_raw.get("min_score", 55))
    max_candidates = int(queries_cfg_raw.get("max_candidates", 120))
    stop_words = queries_cfg_raw.get("stop_words", [])
    queries = queries_cfg_raw.get("queries", [])
    clusters = categories_cfg.get("clusters", [])

    cutoff_date = datetime.date.today() - datetime.timedelta(days=days_back)
    from_date_str = cutoff_date.isoformat()

    seen_path = DATA_DIR / "seen.json"
    index_path = DATA_DIR / "index.json"
    seen_data = load_json(seen_path, {"keys": []})
    seen_keys = set(seen_data.get("keys", []))
    index_items = load_json(index_path, [])

    candidates, raw_fetched = collect_round_robin_candidates(
        queries_cfg=queries,
        from_date=from_date_str,
        cutoff_date=cutoff_date,
        openalex_email=openalex_email,
        max_candidates=max_candidates,
    )

    buckets = {"80_100": 0, "65_79": 0, "55_64": 0, "below_55": 0}
    evaluated_count = 0
    skipped_seen = 0
    skipped_stopwords = 0
    qualified_records: list[dict] = []

    for item in candidates:
        key = make_dedup_key(item)
        if key in seen_keys:
            skipped_seen += 1
            continue

        if has_stop_word(item, stop_words):
            skipped_stopwords += 1
            seen_keys.add(key)
            continue

        eval_res = evaluate_with_gemini(item, clusters, gemini_key)
        if not eval_res:
            continue

        evaluated_count += 1
        score = eval_res["relevance_score"]
        seen_keys.add(key)

        if score >= 80:
            buckets["80_100"] += 1
        elif score >= 65:
            buckets["65_79"] += 1
        elif score >= 55:
            buckets["55_64"] += 1
        else:
            buckets["below_55"] += 1

        if score >= min_score:
            qualified_records.append((score, item, eval_res))

        time.sleep(0.4)

    # Сортируем по убыванию балла и берём не больше max_per_run
    qualified_records.sort(key=lambda tup: tup[0], reverse=True)
    selected_records = qualified_records[:max_per_run]

    saved_cards = []
    for score, item, eval_res in selected_records:
        card_path = save_card(item, eval_res)
        rel_path = str(card_path.relative_to(ROOT))
        saved_cards.append((score, item, eval_res, rel_path))
        index_items.append(
            {
                "title": item.get("title", ""),
                "published": item.get("published", ""),
                "source": item.get("source", ""),
                "url": item.get("url", ""),
                "clusters": eval_res.get("clusters", []),
                "is_intersection": bool(eval_res.get("is_intersection", False)),
                "relevance_score": score,
                "path": rel_path,
            }
        )

    save_json(seen_path, {"keys": sorted(seen_keys)})
    save_json(index_path, index_items)

    stats_line = (
        f"Собрано: {raw_fetched} | Отобрано кандидатов: {len(candidates)} | "
        f"Оценено Gemini: {evaluated_count} (стоп-слова: {skipped_stopwords}, дубли: {skipped_seen})\n"
        f"Баллы: ≥80: {buckets['80_100']} | 65–79: {buckets['65_79']} | "
        f"55–64: {buckets['55_64']} | <55: {buckets['below_55']}"
    )
    print(stats_line)

    today_str = datetime.date.today().isoformat()
    if not saved_cards:
        msg = (
            f"Осознанный биогенез ({today_str}, за {days_back} дн.)\n"
            f"Публикаций с баллом ≥{min_score} не найдено.\n\n"
            f"{stats_line}"
        )
    else:
        lines = [
            f"Осознанный биогенез ({today_str}, за {days_back} дн.)",
            f"Отобрано карточек: {len(saved_cards)} (порог ≥{min_score})",
            "",
            stats_line,
            "",
        ]
        for idx, (score, item, eval_res, _) in enumerate(saved_cards, start=1):
            badge = " [ПЕРЕСЕЧЕНИЕ]" if eval_res.get("is_intersection") else ""
            cl_str = ", ".join(eval_res.get("clusters", [])) or "—"
            lines.append(f"{idx}. [{score}/100]{badge} {item.get('title', '')}")
            lines.append(f"Кластеры: {cl_str} | {item.get('published', '')}")
            lines.append(f"{eval_res.get('key_takeaway_ru', '')}")
            lines.append(f"{item.get('url', '')}")
            lines.append("")
        msg = "\n".join(lines).strip()

    send_telegram(tg_token, tg_chat_id, msg)
        if saved_cards and tg_token and tg_chat_id:
        images_dir = Path("data/images")
        images_dir.mkdir(parents=True, exist_ok=True)
        top_for_fb = saved_cards[:2]

        for score, item, eval_res, _ in top_for_fb:
            pkg = generate_editorial_package(item, eval_res, gemini_key)
            if not pkg:
                continue

            slug_source = item.get("doi") or item.get("url") or item.get("title") or "post"
            digest = hashlib.md5(slug_source.encode("utf-8")).hexdigest()[:10]
            img_bytes = generate_illustration(pkg["image_prompt"], gemini_key)

            if img_bytes:
                (images_dir / f"{digest}.jpg").write_bytes(img_bytes)
                short_caption = f"[{score}/100] {item.get('title', '')}"[:1024]
                try:
                    resp = requests.post(
                        f"https://api.telegram.org/bot{tg_token}/sendPhoto",
                        data={"chat_id": tg_chat_id, "caption": short_caption},
                        files={"photo": ("illustration.jpg", img_bytes, "image/jpeg")},
                        timeout=60,
                    )
                    if not resp.ok:
                        print(f"[WARN] Telegram sendPhoto {resp.status_code}: {resp.text[:200]}", flush=True)
                except Exception as exc:
                    print(f"[WARN] Telegram sendPhoto error: {exc}", flush=True)

            full_text = (
                f"РАЗБОР ({score}/100):\n{pkg['explanation_ru']}\n\n"
                f"ПОСТ ДЛЯ FACEBOOK:\n{pkg['fb_post_ru']}"
            )
            send_telegram(tg_token, tg_chat_id, full_text)

if __name__ == "__main__":
    main()
