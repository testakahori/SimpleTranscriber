"""人物マスタ（呼び名→正式表記、声紋ファイル、役職）"""
import re
from functools import lru_cache

import yaml

from .config import PROFILES_DIR

PEOPLE_PATH = PROFILES_DIR / "people.yaml"


def load_people() -> list[dict]:
    if PEOPLE_PATH.exists():
        try:
            with open(PEOPLE_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            people = data.get("people", []) or []
            return [p for p in people if p.get("display_name")]
        except Exception:
            return []
    return []


def save_people(people: list[dict]) -> None:
    PEOPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PEOPLE_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump({"people": people}, f, allow_unicode=True, sort_keys=False)


_TITLE = re.compile(r"(?:さん|さま|様|氏|君|くん|先生|部長|課長|社長|主任|係長|教授|殿)")
_TITLE_END = re.compile(_TITLE.pattern + r"$")
_BOUNDARY = re.compile(r"[\s、。，,！？!?・:：/|「」『』（）()\[\]]")
_KANJI = re.compile(r"[一-鿿々]")


@lru_cache(maxsize=8)
def _name_pattern(terms):
    return re.compile("|".join([r"<[^>]*>"] + [re.escape(t) for t in sorted(terms, key=len, reverse=True)]))


def _name_context(match) -> bool:
    """表記統一と校正・照合の人名判定で同じ境界を使う。"""
    term = match.group()
    before = match.string[match.start() - 1] if match.start() else ""
    after = match.string[match.end():]
    if _TITLE.match(after) or _TITLE_END.search(term):
        return True
    left = not before or _BOUNDARY.match(before)
    right = not after or _BOUNDARY.match(after)
    # 「はまだ仮の記録」のように、助詞と副詞をつないだだけでも名字になる。
    if len(term) == 1 or re.fullmatch(r"[ぁ-ゖー]{2,3}", term):
        return bool(left and right)
    if re.fullmatch(r"[A-Za-z0-9_]+", term):
        return not re.match(r"\w", before, re.ASCII) and not re.match(r"\w", after, re.ASCII)
    if _KANJI.match(term[0]) and _KANJI.match(before):
        return False
    if _KANJI.match(term[-1]) and _KANJI.match(after):
        return False
    if re.fullmatch(r"[ぁ-ゖー]+", term):
        return bool((left or not re.match(r"[ぁ-ゖー]", before))
                    and (right or re.match(r"(?:が|は|に|の|と|を|へ|も|です|から)", after)))
    if re.fullmatch(r"[ァ-ヺー]+", term):
        return not re.match(r"[ァ-ヺー]", before) and not re.match(r"[ァ-ヺー]", after)
    return True


def name_matches(text: str, names: dict):
    if names:
        for m in _name_pattern(tuple(sorted(names))).finditer(text):
            if m.group() in names and _name_context(m):
                yield m


def alias_map(people: list[dict]) -> dict:
    """同名の別人がいる呼び名は自動変換しない。正式表記は短い別名から保護する。"""
    names = {}
    for p in people:
        display = p.get("display_name", "")
        if not display:
            continue
        for alias in [display, *(p.get("aliases") or [])]:
            term = str(alias).strip()
            if term:
                names.setdefault(term, set()).add(display)
    return {t: next(iter(options)) if len(options) == 1 else t for t, options in names.items()}


def normalize_names(text: str, names: dict) -> str:
    if not names:
        return text
    def replace(m):
        term = m.group()
        if term not in names or not _name_context(m):
            return term
        display = names[term]
        title = _TITLE_END.search(term)
        if title and title.start() >= 2 and not _TITLE_END.search(display):
            return display + title.group()
        return display
    return _name_pattern(tuple(sorted(names))).sub(replace, text)


def apply_aliases(text: str, people: list[dict] | None = None) -> str:
    return normalize_names(text, alias_map(load_people() if people is None else people))


def initial_prompt_terms(people: list[dict] | None = None) -> list[str]:
    """Whisperの initial_prompt に入れる人名リスト（正式表記＋呼び名）。
    「質問者1」「話者A」のような仮の名前は入れない（聞き取りにくい所でWhisperが
    「質問者4。質問者5 質問者6…」と続きを捏造していた）"""
    if people is None:
        people = load_people()
    terms = []
    for p in people:
        if p.get("display_name"):
            terms.append(p["display_name"])
        terms.extend(str(a).strip() for a in (p.get("aliases") or []) if str(a).strip())
    return [t for t in terms if not _PLACEHOLDER_RE.match(t) and not _SPLIT_SUFFIX_RE.search(t)]


_SPLIT_SUFFIX_RE = re.compile(r"(（[0-9０-９]+）|\([0-9]+\))$")  # 「話者を分ける」が付ける仮の番号
_PLACEHOLDER_RE = re.compile(r"^(質問者|話者|参加者|発表者|司会|スピーカー|speaker|不明|unknown)\s*([0-9０-９]+|[A-ZＡ-Ｚ])?"
                             r"(（[0-9０-９]+）|\([0-9]+\)|-[0-9]+)?$", re.IGNORECASE)


def people_summary_md(people: list[dict] | None = None) -> str:
    """LLMプロンプトに注入する人物マスタの要約"""
    if people is None:
        people = load_people()
    if not people:
        return "（人物マスタ未登録）"
    lines = []
    for p in people:
        aliases = "、".join(str(a) for a in (p.get("aliases") or []))
        role = p.get("role", "")
        line = f"- 正式表記: {p.get('display_name')}"
        if aliases:
            line += f" ／ 呼び名: {aliases}"
        if role:
            line += f" ／ 役職: {role}"
        lines.append(line)
    return "\n".join(lines)


# --- Gradio Dataframe 変換 ---

def to_table(people: list[dict] | None = None) -> list[list[str]]:
    if people is None:
        people = load_people()
    rows = []
    for p in people:
        rows.append([
            p.get("display_name", ""),
            ", ".join(str(a) for a in (p.get("aliases") or [])),
            p.get("role", "") or "",
        ])
    return rows or [["", "", ""]]


def from_table(rows) -> list[dict]:
    people = []
    for row in rows:
        if not row or not str(row[0]).strip():
            continue
        display = str(row[0]).strip()
        aliases_raw = str(row[1]) if len(row) > 1 and row[1] is not None else ""
        aliases = [a.strip() for a in aliases_raw.replace("、", ",").split(",") if a.strip()]
        role = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
        person = {"display_name": display, "aliases": aliases}
        if role:
            person["role"] = role
        people.append(person)
    return people
