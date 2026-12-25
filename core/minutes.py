"""LLMによる文書生成: 校正（赤字補完）・議事録・要約と考察・文字起こしとの照合"""
import json
import logging
import re
from collections import Counter

from . import decision_checks, glossary, llm, meeting_terms, people, text_fidelity
from .config import PROMPTS_DIR
from .utterances import RED_CLOSE, RED_OPEN, RED_RE, format_hms, strip_marks

MINUTES_PROMPT = "議事録プロンプト_v4.md"
PROOFREAD_PROMPT = "校正プロンプト_行単位.md"
EDIT_PROMPT = "校正プロンプト_差分.md"
INSIGHTS_PROMPT = "要約と考察プロンプト.md"
VERIFY_PROMPT = "照合プロンプト.md"
PROOFREAD_CHUNK_CHARS = 1200
PROOFREAD_CHUNK_LINES = 24
MINUTES_TEMPLATE = PROMPTS_DIR.parent / "議事録テンプレート.md"

# 事実を書き写す処理（校正・議事録・区間メモ・照合）は低温で安定させる。考察だけ既定の 0.3
FACTUAL_TEMPERATURE = 0.1

U_OPEN, U_CLOSE = "⟦", "⟧"


def _load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"プロンプトファイルが見つかりません: {path}")


def _context_block(memo: str = "") -> str:
    block = "\n\n# 人物マスタ（呼び名→正式表記）\n" + people.people_summary_md()
    terms = glossary.load_glossary()
    if terms:
        block += "\n\n# 用語辞書（この表記を正とする）\n" + "、".join(terms)
    if memo and memo.strip():
        block += "\n\n# 会議の背景メモ（人が書いた議題・参加者・背景。固有名詞や文脈の手掛かりにする）\n" + memo.strip()
    block += "\n\n人物マスタと用語辞書は表記の参考であり、発言・担当・決定の根拠ではない。会議メモも発言の代わりにしない。"
    return block


# =====================================================================
# 校正（発言単位・構造を壊さない）
# =====================================================================

def _to_uncertain(marked: str) -> str:
    return RED_RE.sub(lambda m: f"{U_OPEN}{m.group(1)}{U_CLOSE}", marked)


def _from_uncertain(text: str) -> str:
    text = re.sub(f"{U_OPEN}(.*?){U_CLOSE}", lambda m: f"{RED_OPEN}{m.group(1)}{RED_CLOSE}", text)
    return text.replace(U_OPEN, "").replace(U_CLOSE, "")


_LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
MISTAKE_HINTS = 40  # 校正の参考に渡す「過去に直した誤変換」の最大件数


def _mistake_hints(text: str, corrections: list) -> str:
    """修正表・一括置換で人が直した「誤→正」を、校正の参考として渡す（同じ誤変換の再発を防ぐ）"""
    pairs = []
    for c in corrections:
        wrong, right = str(c.get("wrong", "")), str(c.get("right", ""))
        if wrong in text and glossary._learnable(wrong, right):
            pairs.append((int(c.get("count", 1)), wrong, right))
    if not pairs:
        return ""
    pairs.sort(key=lambda x: -x[0])
    return ("\n\n# 過去の誤変換候補（同じ話題・意味の場合だけ参考にする。別の意味で正しい語を置換しない）\n"
            + "、".join(f"{w}→{r}" for _, w, r in pairs[:MISTAKE_HINTS]))


def _removes_modifier(original, start, old, new, words):
    """「契約の更新→更新」など、音が明瞭な修飾語の脱落を防ぐ。"""
    if not words or not old.endswith(new):
        return False
    deleted = old[:-len(new)]
    if not re.fullmatch(r"[一-鿿ァ-ヺー][一-鿿ぁ-ゖァ-ヺー]{1,10}の", deleted):
        return False
    raw = "".join(w.get("word", "") for w in words)
    if raw.strip() != original:
        return False
    pos = len(raw.lstrip()) - len(raw)
    for word in words:
        end = pos + len(word.get("word", ""))
        if start < end and pos < start + len(deleted) and word.get("prob", 0) < .85:
            return False
        pos = end
    return True


def _drops_spoken_ending(old, new):
    """前後が同一で話し言葉の語尾だけ消した変更は、校正の対象外。"""
    return new != old and re.sub(r"や(?:と|ね|で|な)(?=かつ|[、。 ]|$)", "", old) == new


def _apply_proof_edits(original: str, body: str, following: str = "", terms=None, words=None) -> str | None:
    """修正箇所を元の発言に照合する。位置が曖昧な行や途中で切れた行は丸ごと保留。"""
    edits = []
    for pair in re.split(r"[|｜]", body):
        if pair.count("→") != 1:
            return None
        old, new = (s.replace(U_OPEN, "").replace(U_CLOSE, "").strip() for s in pair.split("→"))
        if not old or not new or len(new) > len(old) + 10 or any(c in new for c in "<>[]"):
            return None
        # 一部のモデルは行全体の「=」を語句単位にも使う。本文には書き込まない。
        if old not in original:
            return None
        if old == new or new in ("=", "＝"):
            continue
        if "=" in new or "＝" in new:
            return None
        start = original.find(old)
        if start < 0 or original.find(old, start + 1) >= 0:
            return None
        if len(new) >= 3 and (original[start + len(old):].startswith(new) or original[:start].endswith(new)):
            return None  # 隣の語を複写した修正
        # 行末に次行の語を補うと「清風学園の／学園に…」のような二重化が起きる。
        # 元の音声にない語を足さず、この候補だけを除外する。
        if (len(following) >= 2 and start + len(old) == len(original)
                and following[:2] in new and following[:2] not in old):
            continue
        if terms and len(new) < len(old) and any(
                terms.get(old[i:i + 2], 0) >= 3 and old[i:i + 2] not in new for i in range(len(old) - 1)):
            continue  # 「成長能力→成長力」のような、会議内で繰り返される熟語の一部の脱落
        if _removes_modifier(original, start, old, new, words):
            continue
        if _drops_spoken_ending(old, new):
            continue
        # 方言や口語の標準語化、文頭のつなぎ語の削除は誤字の訂正には含めない。
        if (re.search(r"はった|やね$|こんだけ|っていう", old)
                and (old.replace("はった", "いた").replace("やね", "ね").replace("こんだけ", "こんなに")
                     .replace("っていう", "という") == new)):
            continue
        if not start and re.sub(r"^(?:なので|次|それで)[、,]", "", old) == new:
            continue
        if old.endswith("は") and old[:-1] == new or old.startswith("という") and old[3:] == new:
            continue
        edits.append((start, start + len(old), new))
    parts, cursor = [], 0
    for start, end, value in sorted(edits):
        if start < cursor:
            return None
        parts.extend((original[cursor:start], value))
        cursor = end
    return "".join(parts) + original[cursor:]


def proofread_utterances(settings: dict, utterances: list[dict], progress_cb=None,
                         skip=None, on_chunk=None, memo: str = "") -> tuple[int, int]:
    """発言リストをその場で校正する。(校正できた発言数, 変更された発言数) を返す。

    LLMの出力で番号が欠けた行は元のまま残す（壊さないことを優先）。
    skip: True を返した発言は校正しない（校正済み・手修正済み → 途中から再開できる）
    on_chunk: 1回分終わるごとに呼ぶ（途中保存用）
    memo: 会議メモ（議題・参加者）。同音異義語を文脈で選ぶ手掛かりになる
    """
    context = _context_block(memo)
    system = _load_prompt(PROOFREAD_PROMPT) + context
    compact = _load_prompt(EDIT_PROMPT) + context if (PROMPTS_DIR / EDIT_PROMPT).exists() else None
    corrections = glossary.load_corrections()
    examples = glossary.load_context_examples()
    names = text_fidelity.name_map(people.load_people(), (u.get("speaker", "") for u in utterances))
    vocabulary = meeting_terms.phrase_vocabulary(utterances)
    known = set(glossary.load_glossary())
    pairs = Counter(m[1] for row in utterances for m in re.finditer(r"(?=([一-鿿]{2}))", row.get("text", "")))

    chunks, cur, size = [], [], 0
    for i, u in enumerate(utterances):
        if u.get("human") or (skip and skip(u)):
            continue
        length = len(u.get("text", ""))
        if cur and (size + length > PROOFREAD_CHUNK_CHARS or len(cur) >= PROOFREAD_CHUNK_LINES):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += length
    if cur:
        chunks.append(cur)

    done = changed = 0
    for ci, idxs in enumerate(chunks):
        originals = {i: utterances[i]["text"] for i in idxs}
        rejected_facts = set()
        # 説明を含む複数行でも一意な差分なら全文の書き写しを省ける。
        # 同じフレーズが反復する説明、長い単独行、非常に長い行は全文で受け取る。
        lengths = [len(utterances[i]["text"]) for i in idxs]
        short = sum(lengths) <= len(idxs) * 90 and sum(n > 160 for n in lengths) < 2
        # 短い返事の多い会議で少数の長い説明のため全行を書き直すのを避ける。
        # 同じ表現の反復や長文中心のまとまりは従来の全文回答を維持する。
        limit = 360 if len(idxs) >= 12 and sum(n > 240 for n in lengths) <= 2 else 240
        mixed = len(idxs) >= 4 and max(lengths) <= limit and not any(
            re.search(r"(.{14}).*\1", s) for s in originals.values())
        use_edits = bool(compact) and ((short and max(lengths) <= 240) or mixed)
        for i in idxs:
            utterances[i].pop("proofread", None)
            utterances[i]["proofread_pending"] = True
        lines = []
        for i in idxs:
            u = utterances[i]
            sp = u.get("speaker") or "話者"
            content = _to_uncertain(u.get('marked') or u['text'])
            lines.append(f"[{i + 1}] {sp}: {content}")
        # 前後の文脈（校正対象外）を少し添える。直後の発言は、質問→回答の流れで語を選ぶのに効く
        ctx_before = " ".join(utterances[j]["text"] for j in range(max(0, idxs[0] - 2), idxs[0]))
        ctx_after = " ".join(utterances[j]["text"] for j in range(idxs[-1] + 1, min(len(utterances), idxs[-1] + 2)))
        user = ""
        if ctx_before:
            user += f"（参考: 直前の発言）{ctx_before[-250:]}\n\n"
        user += "\n".join(lines)
        if ctx_after:
            user += f"\n\n（参考: 直後の発言）{ctx_after[:250]}"
        try:
            plain = "\n".join(utterances[i]["text"] for i in idxs)
            chunk_system = ((compact if use_edits else system) + _mistake_hints(plain, corrections)
                            + glossary.context_hints(plain, examples=examples))
            reply = llm.generate(settings, chunk_system, user, think=False, temperature=FACTUAL_TEMPERATURE)
        except llm.LLMError:
            raise
        except Exception as e:
            logging.warning(f"校正チャンク{ci}で失敗: {e}")
            continue
        responses = [m for line in reply.splitlines() if (m := _LINE_RE.match(line))]
        occurrences = Counter(int(m[1]) for m in responses)
        edit_rows = {int(m[1]) for m in responses if "→" in m[2]
                     and (use_edits or "→" not in originals.get(int(m[1]) - 1, ""))}
        accepted = set()
        for m in responses:
            n = int(m.group(1)) - 1
            body = m.group(2).strip()
            if n not in idxs or n in accepted or not body:
                continue
            if n + 1 in edit_rows and occurrences[n + 1] != 1:
                continue
            u = utterances[n]
            # LLMが話者名を復唱した場合だけ取り除く（「10:30に集合」等の本文は壊さない）
            sp = (u.get("speaker") or "話者")
            for prefix in (f"{sp}:", f"{sp}："):
                if body.startswith(prefix):
                    body = body[len(prefix):].strip()
            if body == "=":
                accepted.add(n)
                u["proofread"] = True
                u.pop("proofread_pending", None)
                done += 1
                continue
            if n + 1 in edit_rows:
                following = utterances[n + 1]["text"].lstrip() if n + 1 < len(utterances) else ""
                new_marked = _apply_proof_edits(u["text"], body, following, pairs, u.get("words"))
                if new_marked is None:
                    continue
            elif use_edits and re.search(r"(?:=>|->|⇒|｜|\|)", body):
                continue
            else:
                # 従来の全文形式を使うカスタムプロンプトにも対応
                new_marked = _from_uncertain(body)
            new_text = strip_marks(new_marked)
            if _drops_spoken_ending(u["text"], new_text):
                new_marked, new_text = u.get("marked") or u["text"], u["text"]
            # 極端な短縮・水増し、まとまった文の削除は誤動作とみなして元のまま残す
            if not (0.5 <= len(new_text) / max(len(u["text"]), 1) <= 1.6):
                continue
            if _drops_content(u["text"], new_text):
                logging.info(f"校正で発言内容が削除されたため不採用: {u['text'][:40]}")
                continue
            if text_fidelity.correction_changes_facts(u["text"], new_text, names):
                rejected_facts.add(n)
                logging.info("校正が人物・数値・否定や未確定表現を変更したため保留: 発言%d", n + 1)
                continue
            new_marked = text_fidelity.mark_corrections(u.get("marked") or u["text"], new_marked)
            u["marked"], u["text"] = new_marked, new_text
            accepted.add(n)
            u["proofread"] = True
            u.pop("proofread_pending", None)
            done += 1
        # 新規認識と同じ規則を、過去の認識結果にも適用。危険なAI回答は一文字も転記しない。
        for i in accepted | rejected_facts:
            row = utterances[i]
            if row.get("words"):
                revised = meeting_terms.reconcile_phrases(originals[i], row["text"], vocabulary, names, known)
                if revised != row["text"]:
                    row["marked"] = text_fidelity.mark_corrections(row.get("marked") or row["text"], revised)
                    row["text"] = revised
            changed += int(row["text"] != originals[i])
        if on_chunk:
            on_chunk()
        if progress_cb:
            progress_cb((ci + 1) / len(chunks))
    return done, changed


# =====================================================================
# 議事録・要約
# =====================================================================

_FILLER_RE = re.compile(r"^[、。\s]*(えー+|えっと|あのー*|あー+|うーん|まあ|その|なんか)[、。\s]*$")


def _drops_content(old: str, new: str) -> bool:
    """校正で意味のある文言がまとまって消えていないか（フィラー削除は許容）"""
    import difflib
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        removed = old[i1:i2]
        if op == "delete" and len(removed.strip("、。 　")) >= 6 and not _FILLER_RE.match(removed):
            return True
        if op == "replace" and (i2 - i1) >= 10 and (j2 - j1) < (i2 - i1) * 0.4:
            return True
    return False


def transcript_for_llm(utterances: list[dict]) -> str:
    """文書の更新判定に使う元の形式。生成時にだけ表示用の赤字タグを短縮する。"""
    lines = []
    for u in utterances:
        sp = u.get("speaker") or "発言者"
        lines.append(f"[{format_hms(u['start'])}] {sp}: {u.get('marked') or u['text']}")
    return "\n".join(lines)


def _document_text(transcript: str, memo: str) -> str:
    # 既存の文書ハッシュは変えず、会議メモはシステム側で一度だけ渡す。
    if memo:
        transcript = transcript.removeprefix(f"（会議メモ: {memo}）\n\n")
    return _to_uncertain(transcript)


def _header(source_name: str, meeting_date: str) -> str:
    head = ""
    if source_name:
        head += f"ファイル名: {source_name}\n"
    if meeting_date:
        head += f"会議日（録音ファイルの日時）: {meeting_date}\n"
    return head


NOTES_SYSTEM = """あなたは会議の書記です。渡されるのは長い会議の文字起こしの一部（各発言に時刻と話者名が付いている）です。
後で議事録にまとめるための「詳細メモ」を作ってください。このメモは文字起こしの代わりに使われるので、意味を変えないことが最優先です。
- 話題ごとに、誰が何を報告・提案・質問・回答・反対したかを、発言の時刻 [hh:mm:ss] 付きで漏れなく箇条書きにする
- 決定事項、担当者と期限つきの依頼、未確定・保留の事項、数字・金額・日付・固有名詞は必ず残す
- 担当者が複数なら全員を同じ組で残す。発言者・依頼者・報告者と実行担当者を区別し、担当を述べた原文を引用する
- 重要な発言（決定・依頼・数字・反対意見・条件）は要約せず、発言のまま「」で引用する
- 否定（〜ない）・条件（〜なら、〜の場合）・推量（〜かもしれない）・質問か断定かを落とさない。誰の主張かを取り違えない
- 提案の撤回・訂正・例外があれば対象と変更前後を時刻付きで残す。了承した人と実行担当者を区別する
- ⟦ ⟧ は不確かな箇所。記号も残す
- 相づち・重複・挨拶は省き、同じ発言は一度だけ記録する。推測・前置きは禁止。全体を1800字以内にまとめる"""
NOTES_OUTPUT_RESERVE = 4096  # 区間メモ1本の出力に空けておくトークン数
NOTES_OVERLAP_LINES = 3      # 区間の境目で話が切れないよう、直前の数行を参考として添える
NOTES_OVERLAP_CHARS = 400    # 参考行の合計の上限（長い発言でも予算を超えないよう切り詰める）
NOTES_MAX_DEPTH = 2          # 区間メモ自体が上限を超える超長時間会議は、メモをさらにメモにする回数の上限


_notes_cache: dict = {}  # 文字起こし → 区間メモ（議事録と要約で同じメモを使い回す）


def _split_lines_by_chars(lines: list[str], limit: int) -> list[list[str]]:
    parts, cur, size = [], [], 0
    width = max(1, limit - 1)
    for raw in lines:
        for i in range(0, max(1, len(raw)), width):
            line = raw[i:i + width]
            if cur and size + len(line) + 1 > limit:
                parts.append(cur)
                cur, size = [], 0
            cur.append(line)
            size += len(line) + 1
    if cur:
        parts.append(cur)
    return parts


def _overlap_tail(part: list[str]) -> list[str]:
    """直前の区間の末尾数行（合計 NOTES_OVERLAP_CHARS 以内に切り詰める）"""
    tail, size = [], 0
    for line in reversed(part[-NOTES_OVERLAP_LINES:]):
        room = NOTES_OVERLAP_CHARS - size
        if room <= 20:
            break
        line = line if len(line) <= room else "…" + line[-(room - 1):]
        tail.insert(0, line)
        size += len(line) + 1
    return tail


def _notes_for(settings: dict, notes_system: str, text: str, progress_cb=None, depth: int = 1) -> str:
    """文字起こし（またはメモ）を区間に分けて詳細メモにする。区間の大きさは上限から逆算する"""
    limit = (llm.input_budget_chars(settings, notes_system, NOTES_OUTPUT_RESERVE)
             - NOTES_OVERLAP_CHARS - 200)  # 参考行・区間番号の分
    if limit < 1000:
        raise llm.LLMError("LLMのコンテキスト上限（ollama_max_ctx）が小さすぎて、文字起こしを区間に分けられません。")
    parts = _split_lines_by_chars(text.split("\n"), limit)
    notes = []
    for i, part in enumerate(parts, 1):
        if progress_cb:
            progress_cb((i - 1) / len(parts), f"長い会議のため区間メモを作成中... {i}/{len(parts)}区間"
                        + (f"（{depth}段目）" if depth > 1 else ""))
        prev_tail = _overlap_tail(parts[i - 2]) if i > 1 else []
        user = f"（全{len(parts)}区間のうち第{i}区間）\n\n"
        if prev_tail:
            user += "（参考: 直前の区間の末尾。メモの対象外）\n" + "\n".join(prev_tail) + "\n\n（ここから第" + str(i) + "区間）\n"
        user += "\n".join(part)
        memo = llm.generate(settings, notes_system, user, think=False, temperature=FACTUAL_TEMPERATURE,
                            output_reserve=NOTES_OUTPUT_RESERVE, max_output_tokens=NOTES_OUTPUT_RESERVE)
        if not _strip_code_fence(memo):
            raise llm.LLMError(f"第{i}区間のメモが空のため、文書作成を中止しました。")
        notes.append(f"## 第{i}区間のメモ\n{_strip_code_fence(memo)}")
    logging.info(f"長時間会議のため {len(parts)} 区間のメモに圧縮します（{depth}段目）")
    return "\n\n".join(notes)


def _shrink_transcript(settings: dict, system: str, transcript: str, progress_cb=None) -> str:
    """長すぎてLLMの入力上限を超える文字起こしを、区間ごとの詳細メモに圧縮する。
    区間の大きさは上限（ollama_max_ctx）から逆算する（固定の18000字だと上限 16384 では
    先頭が黙って切り捨てられていた）。メモ自体がまだ上限を超える時は、メモをさらに区間メモにする"""
    if llm.fits_context(settings, system, transcript):
        return transcript
    import hashlib
    notes_system = NOTES_SYSTEM + _context_block()
    key = hashlib.sha256(json.dumps([settings["llm"].get("ollama_model"), llm.max_ctx(settings),
                                     notes_system, transcript], ensure_ascii=False).encode()).digest()
    cached = _notes_cache.get(key)
    if cached and llm.fits_context(settings, system, cached):
        return cached
    head = ("（注: 会議が長いため、以下は文字起こしを区間ごとに要約した詳細メモです。"
            "各項目の [hh:mm:ss] は元の発言の時刻です）\n\n")
    text = transcript
    for depth in range(1, NOTES_MAX_DEPTH + 1):
        text = _notes_for(settings, notes_system, text, progress_cb, depth)
        if llm.fits_context(settings, system, head + text):
            break
    shrunk = head + text
    _notes_cache.clear()  # 直近1件だけ保持（メモリを食わないように）
    _notes_cache[key] = shrunk
    return shrunk


def _document_input(settings, system, header, transcript, memo, progress_cb):
    text = _document_text(transcript, memo)
    body = _shrink_transcript(settings, system + header, text, progress_cb)
    if not llm.fits_context(settings, system, header + body):
        raise llm.LLMError("区間メモが入力上限を超えました。設定のコンテキスト上限を上げて再試行してください。")
    return header + body


def _template_block() -> str:
    """ルートの 議事録テンプレート.md があれば、その形に合わせるよう指示する（書き換えれば形を変えられる）"""
    if not MINUTES_TEMPLATE.exists():
        return ""
    tpl = MINUTES_TEMPLATE.read_text(encoding="utf-8").strip()
    if not tpl:
        return ""
    return ("\n\n# 議事録テンプレート（見出しの名前・順番・構成はこのテンプレートを最優先で守ること。"
            "議題の数や箇条書きの数は会議の内容に合わせて増減してよい）\n" + tpl)


def generate_minutes(settings: dict, transcript: str, source_name: str = "",
                     meeting_date: str = "", memo: str = "", progress_cb=None) -> str:
    system = _load_prompt(MINUTES_PROMPT) + _template_block() + _context_block(memo) + _readability_rules(settings)
    header = _header(source_name, meeting_date) + "\n次の文字起こしから議事録を作成してください。\n\n"
    user = _document_input(settings, system, header, transcript, memo, progress_cb)
    if progress_cb:
        progress_cb(0.9, "議事録を作成中...")
    draft = llm.generate(settings, system, user, temperature=FACTUAL_TEMPERATURE)
    return tidy_minutes(_from_uncertain(_strip_code_fence(draft)))


def tidy_minutes(md: str) -> str:
    """Markdownとして崩れないよう整える:
    【見出し】の前後に空行、「日時: …」のような1行項目は改行を保持（行末に2スペース）"""
    out = []
    for line in md.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"【[^】]+】", stripped):
            if out and out[-1] != "":
                out.append("")
            out.extend([stripped, ""])
            continue
        if re.match(r"^[^\s#|\-*>][^:：]{0,12}[:：]\s*\S", stripped) and not stripped.endswith("  "):
            line = line.rstrip() + "  "
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def generate_insights(settings: dict, transcript: str, source_name: str = "",
                      meeting_date: str = "", memo: str = "", progress_cb=None) -> str:
    system = _load_prompt(INSIGHTS_PROMPT) + _context_block(memo) + _readability_rules(settings)
    header = _header(source_name, meeting_date) + "\n次の文字起こしを分析してください。\n\n"
    user = _document_input(settings, system, header, transcript, memo, progress_cb)
    links = _insight_links(_document_text(transcript, memo))
    if links and llm.fits_context(settings, system, user + links):
        user += links
    if progress_cb:
        progress_cb(0.9, "要約と考察を作成中...")
    draft = _from_uncertain(_strip_code_fence(llm.generate(settings, system, user)))
    return _check_insight_sources(draft, _document_text(transcript, memo))


def _strip_code_fence(text: str) -> str:
    """LLMが全体を ```markdown フェンスで囲んだ場合に剥がす"""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        if lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _readability_rules(settings):
    if not settings.get("llm", {}).get("yomiyasu", True):
        return ""
    return "\n\n" + _load_prompt("yomiyasu_議事録向け.md")


# =====================================================================
# 文字起こしとの照合（議事録・要約の各項目を、根拠の発言と突き合わせて直す）
# =====================================================================
#
# 議事録は文字起こし全体を読んで書くため、長い会議では区間メモ経由になり、否定・条件・担当の
# 取り違えが起きる。ここでは文書を項目（箇条書き・表の行・要約の段落）に分け、項目が示す時刻
# [hh:mm:ss] 前後の発言と同じ議題の訂正を原文から取り、事実関係を照合する。
# 会議の長さに関係なく、1項目あたりの根拠は小さく収まる。

_TS_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2}):(\d{2})(?!\d)")
_VERDICT_RE = re.compile(r"^\s*\[(\d+)\]\s*(OK|ＯＫ|修正|確認できず)\s*[:：]?\s*(.*)$")
EVIDENCE_WINDOW_SEC = 75.0
EVIDENCE_MAX_CHARS = 1400
VERIFY_BATCH_ITEMS = 8
VERIFY_OUTPUT_RESERVE = 3072
UNVERIFIED_MARK = "（文字起こしで確認できず）"
REVIEW_MARK = "（要確認：原文との照合未完了）"
_QUOTE_RE = re.compile(r"^\s*\[(\d+)\]\s*根拠\s*[:：]\s*(.+)$")
_PEER_QUOTE = re.compile(r"^\s*\[(\d+)\]\s*別文書相違\s*[:：]\s*(\d+:\d\d:\d\d)\s*「([^」]+)」\s*$")

# 判定の対象外（AIの所見・解釈・会議概要の形式項目）
_SKIP_SECTIONS = ("AIの意見", "会議概要", "考察")
# 箇条書き以外の段落も対象にする節（要点サマリー・3行要約）
_PARAGRAPH_SECTIONS = ("要点サマリー", "要約")
# 「確認できず」を付けない節（「聞き逃されている論点」のように、発言が無いこと自体を指摘する項目があるため）
_NO_UNVERIFIED_SECTIONS = ("リスク",)
FIX_MIN_SIMILARITY = 0.5   # 修正前後の本文（根拠時刻を除く）の類似度がこれ未満なら、別の項目の内容が混ざったとみなして採用しない
_EVIDENCE_NOTE_RE = re.compile(r"[（(]\s*根拠[^）)]*[）)]")


def _to_sec(m) -> float:
    h, mi, s = (int(x) for x in m.groups())
    return h * 3600 + mi * 60 + s


def _transcript_lines(transcript: str) -> list[tuple[float, str]]:
    """「[hh:mm:ss] 話者: 本文」の発言行 → [(秒, 行)]。時刻で始まらない行（会議メモなど）は根拠に使わない"""
    rows = []
    for line in transcript.split("\n"):
        line = line.strip()
        m = _TS_RE.match(line.lstrip("[").strip()) if line else None
        if m:
            rows.append((_to_sec(m), line))
    return rows


_KEYWORD_RE = re.compile(r"[一-鿿々]{2,}|[ァ-ヺー]{2,}|[A-Za-z0-9０-９]{2,}")


def _keywords(text: str) -> set[str]:
    words = set(_KEYWORD_RE.findall(strip_marks(text)))
    return {w for w in words if w not in ("根拠", "担当", "期限", "未定", "確認", "必要", "事項")}


def _insight_links(transcript):
    """少数の発言に共通する語から、離れた説明・条件・訂正を比較する手掛かりを作る。"""
    by_word = {}
    contrast = set()
    for sec, line in _transcript_lines(transcript):
        m = re.match(r"^\[[^]]+\]\s*[^:：]+[:：]\s*(.*)$", line)
        if not m:
            continue
        body = re.sub(r"⟦.*?⟧", " ", m[1])
        if re.search(r"例外|ただし|場合|一方|変更|未定|保留|訂正|代わり|まだ|ない|ません|ですか|ますか", body):
            contrast.add(sec)
        for key in _keywords(body) - {"先生", "皆様", "自分", "以上", "説明", "場合", "質問"}:
            if not key.isdigit() and len(key) <= 16:
                by_word.setdefault(key, set()).add(sec)
    # 頻出語の総当たりを避ける。名前だけでは話題の一致とみなさない。
    from itertools import combinations
    shared = {}
    for key, times in by_word.items():
        if 2 <= len(times) <= 8:
            for pair in combinations(sorted(times), 2):
                if pair[1] - pair[0] >= 15:
                    shared.setdefault(pair, []).append(key)
    def rank(pair):
        weight = sum(min(len(k), 4) / len(by_word[k]) for k in shared[pair])
        return (weight + .5 * bool(contrast.intersection(pair)), -pair[0], -pair[1])
    hints, used = [], set()
    for a, b in sorted(shared, key=rank, reverse=True):
        if a in used or b in used:
            continue
        keys = sorted(shared[a, b], key=lambda k: (len(by_word[k]), -len(k), k))
        if len(keys) == 1 and len(keys[0]) < 3:
            continue
        hints.append(f"- {format_hms(a)} / {format_hms(b)}　共通語「{'・'.join(keys[:3])}」")
        used.update((a, b))
        if len(hints) == 4:
            break
    if not hints:
        return ""
    return ("\n\n# 考察で読み比べる発言候補\n" + "\n".join(hints)
            + "\n共通語は検索の目印。本文で関係を確かめ、関係の薄い組は使わない。"
            "考察では一項目ごとに二つの発言を比較し、最初の発言の短い原文だけを「」に入れる。"
            "二つの発言が示す条件の違い、仮説、別の可能性を見分ける確認方法を述べ、末尾に両方の根拠時刻を書く。")


def _evidence(lines: list[tuple[float, str]], item: str) -> tuple[str, str]:
    """項目の根拠になりそうな発言を集める → (根拠の本文, 取り方)。
    取り方: "time"=項目の時刻の前後 / "keyword"=語の重なり（時刻が無い項目） / ""=見つからない"""
    if not lines:
        return "", ""
    picked, how, rank = set(), "", {}
    stamps = [_to_sec(m) for m in _TS_RE.finditer(item)]
    for t in stamps:
        for i, (sec, _) in enumerate(lines):
            if abs(sec - t) <= EVIDENCE_WINDOW_SEC:
                picked.add(i)
    if picked:
        how = "time"
    else:
        keys = _keywords(item)
        if keys:
            # 話者欄だけの一致より、発言本文に作業名・対象語がある行を優先する。
            scored = []
            for i, (_, line) in enumerate(lines):
                body = re.sub(r"^\[[^]]+\]\s*[^:：]*[:：]\s*", "", strip_marks(_from_uncertain(line)))
                score = sum(3 if k in body else 1 if k in line else 0 for k in keys)
                scored.append((score, i))
            scored.sort(key=lambda x: (-x[0], x[1]))
            for score, i in scored[:3]:
                if score <= 0:
                    break
                rank[i] = len(rank)
                picked.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(lines))
            if picked:
                how = "keyword"
    if not picked:
        return "", ""
    order = sorted(picked)
    text = "\n".join(lines[i][1] for i in order)
    if len(text) > EVIDENCE_MAX_CHARS:
        # 一致した発言が前後の長い参考行で押し出されないようにする。
        def distance(i):
            return rank.get(i, 3) if rank else min(abs(lines[i][0] - t) for t in stamps)
        chosen, size = [], 0
        for i in sorted(order, key=distance):
            if size + len(lines[i][1]) + 1 > EVIDENCE_MAX_CHARS:
                continue
            chosen.append(i)
            size += len(lines[i][1]) + 1
        text = "\n".join(lines[i][1] for i in sorted(chosen))
    return text, how


def _section_name(line: str) -> str | None:
    s = line.strip()
    m = re.fullmatch(r"【([^】]+)】", s)
    if m:
        return m.group(1)
    m = re.match(r"^#{1,3}\s+(.+)$", s)
    if m and not s.startswith("### 議題"):
        return re.sub(r"^[^\w一-鿿ぁ-ゖァ-ヺ]+", "", m.group(1)).strip()
    return None


INSIGHT_REVIEW = "（要確認・考察の根拠）"


def _check_insight_sources(md: str, transcript: str) -> str:
    """考察の参照時刻と短い引用を原発言で検査。解釈自体の真偽は判定しない。"""
    sources = {}
    for sec, line in _transcript_lines(transcript):
        m = re.match(r"^\[[^]]+\]\s*[^:：]+[:：]\s*(.*)$", line)
        if m:
            sources.setdefault(sec, []).append(strip_marks(_from_uncertain(m[1])))
    section, lines = "", md.split("\n")
    for i, line in enumerate(lines):
        heading = _section_name(line)
        if heading is not None:
            section = heading
            continue
        if "考察" not in section or not re.match(r"^\s*(?:[-*・]|\d+[.．)])\s*\S", line):
            continue
        notes = re.findall(r"[（(]\s*(?:根拠|引用元)[^）)]*[）)]", line)
        stamps = [m for note in notes for m in _TS_RE.finditer(note)]
        quotes = re.findall(r"「([^」]+)」", strip_marks(line))
        invalid = not stamps or any(m[2] >= "60" or m[3] >= "60" or _to_sec(m) not in sources
                                    for m in stamps)
        cited = [text for m in stamps for text in sources.get(_to_sec(m), ())]
        missing = [q for q in quotes if not any(q in text for text in cited)]
        # モデルが関連する発言の時刻だけを示した場合、長い逐語引用が全文で一か所に
        # 特定できれば、元の参照先と区別して引用元を追記する。近似一致は採用しない。
        located = set()
        for q in missing:
            if len(q) < 8:
                break
            hits = [sec for sec, texts in sources.items() for text in texts if q in text]
            if len(hits) != 1:
                break
            located.add(hits[0])
        else:
            if located and not invalid:
                lines[i] = line.rstrip() + "（引用元 " + " / ".join(format_hms(t) for t in sorted(located)) + "）"
                continue
        if invalid or not quotes or missing:
            if INSIGHT_REVIEW not in line:
                lines[i] = line.rstrip() + INSIGHT_REVIEW
    return "\n".join(lines)


def verifiable_items(md: str) -> list[tuple[int, str]]:
    """照合する項目 [(行番号, 行)]。箇条書き・表の行（見出し行は除く）・要約の段落。"""
    return [(i, line) for i, line, _ in _items_with_sections(md)]


def _items_with_sections(md: str, include_insights=False) -> list[tuple[int, str, str]]:
    """[(行番号, 行, 節の名前)]"""
    items, section, table_header_seen = [], "", False
    for i, line in enumerate(md.split("\n")):
        name = _section_name(line)
        if name is not None:
            section, table_header_seen = name, False
            continue
        s = line.strip()
        if not s or any(k in section for k in _SKIP_SECTIONS if not (include_insights and k == "考察")):
            continue
        if s.startswith("|"):
            if re.fullmatch(r"\|[\s\-:|]+\|", s):
                continue
            if not table_header_seen:
                table_header_seen = True
                continue
            if s.replace("|", "").strip():
                items.append((i, line, section))
            continue
        if re.match(r"^\s*([-*・]|\d+[.．)])\s*\S", s):
            if re.sub(r"^\s*([-*・]|\d+[.．)])\s*", "", s).strip("（）() "):
                items.append((i, line, section))
            continue
        if (any(k in section for k in _PARAGRAPH_SECTIONS) or (include_insights and "考察" in section)) and not s.startswith("#"):
            items.append((i, line, section))
    return items


def _split_prefix(line: str) -> tuple[str, str]:
    """箇条書き記号・番号などの接頭辞と本文に分ける（表の行は接頭辞なし）"""
    m = re.match(r"^(\s*(?:[-*・]|\d+[.．)])\s+)(.*)$", line)
    if m:
        return m.group(1), m.group(2)
    return "", line


def _acceptable_fix(old: str, new: str, others=()) -> bool:
    """LLMの「修正」を採用してよいか。書式・長さ・元の項目との近さ・根拠時刻の維持を確かめ、
    同じ回で渡した別の項目の内容（番号の取り違え）が混ざったものは採用しない"""
    import difflib
    new = new.strip()
    if not new or len(new) < 2:
        return False
    if old.strip().startswith("|") != new.startswith("|"):
        return False
    if new.startswith("|") and new.count("|") != old.strip().count("|"):
        return False
    plain_old, plain_new = strip_marks(old).strip(), strip_marks(new)
    ratio = len(plain_new) / max(len(plain_old), 1)
    if not 0.3 <= ratio <= 3.0:
        return False
    if {m.group(0) for m in _TS_RE.finditer(plain_old)} - {m.group(0) for m in _TS_RE.finditer(plain_new)}:
        return False  # 根拠の時刻が消えた・変わった

    def core(text):  # 「（根拠 hh:mm:ss）」は多くの項目で共通なので、似ている度合いからは除く
        return re.sub(r"\s+", "", _EVIDENCE_NOTE_RE.sub("", text))

    own = difflib.SequenceMatcher(None, core(plain_old), core(plain_new), autojunk=False).ratio()
    if own < FIX_MIN_SIMILARITY:
        return False
    for other in others:
        plain_other = strip_marks(other).strip()
        if plain_other != plain_old and \
                difflib.SequenceMatcher(None, core(plain_other), core(plain_new), autojunk=False).ratio() > own:
            return False
    return True


def _quoted_attribution_supported(item, section, evidence, quotes, names):
    """人名を含む項目は実在する発言引用で支える。近傍の話者名一覧だけでは担当の根拠にしない。"""
    if item.strip().startswith("|"):
        cells = [strip_marks(c).strip() for c in item.strip().strip("|").split("|")]
        if len(cells) < 3 or not all(cells) or people._PLACEHOLDER_RE.fullmatch(cells[1]):
            return False
    claimed = text_fidelity.names_in(item + " " + section, names)
    if not claimed:
        return True
    if not isinstance(quotes, list) or not quotes or len(quotes) > 4:
        return False
    supported = set()
    # 同じ人の別の仕事の引用を根拠に使わない。語が一致しない言い換えは要確認へ回す。
    item_core = _EVIDENCE_NOTE_RE.sub("", item)
    item_core = strip_marks(item_core)
    for match in reversed(list(people.name_matches(item_core, names))):
        item_core = item_core[:match.start()] + item_core[match.end():]
    keys = _keywords(item_core) - {"担当者", "報告者", "期限", "未定"}
    for quote in quotes:
        if not isinstance(quote, dict):
            return False
        stamp, text = quote.get("time"), quote.get("quote")
        if not isinstance(stamp, str) or not isinstance(text, str) or len(text.strip()) < 6:
            return False
        text = strip_marks(_from_uncertain(text))
        if keys and not any(k in text for k in keys):
            return False
        matched = False
        for _, line in _transcript_lines(evidence):
            m = re.match(r"^\[([^]]+)\]\s*([^:：]+)[:：]\s*(.*)$", strip_marks(line))
            if not m or m.group(1) != stamp or text not in m.group(3):
                continue
            matched = True
            supported.update(text_fidelity.names_in(text, names))
            # 「私が送る」等は発言者を根拠にできる。他人についての報告では話者を担当にしない。
            if re.search(r"私(?:が|は|も)|私たち(?:が|は)|こちら(?:で|が)", text):
                supported.update(text_fidelity.names_in(m.group(2), names))
            # 「Aから説明があった」は話者Aの引用で支えられる。実行担当の主張とは分ける。
            for alias in names:
                if alias == m.group(2) and re.search(re.escape(alias) + r"(?:から|が|は|による).{0,45}(?:報告|説明|発言|述べ|質問|提案)", item):
                    supported.add(names[alias])
        if not matched:
            return False
    if re.search(r"担当|対応|依頼|実行|送付|提出|手配|アクション", item + section) or item.strip().startswith("|"):
        return claimed == supported  # 共同担当の一人だけを落とした候補も要確認にする。
    return claimed <= supported


def _extend_evidence(ev, related):
    """後で出た訂正を時刻近傍の発言に加える。既存の根拠行は削らない。"""
    parts = ev.splitlines()
    size = len(ev)
    for line in related:
        if line not in parts and size + len(line) + 1 <= EVIDENCE_MAX_CHARS + 360:
            parts.append(line)
            size += len(line) + 1
    return "\n".join(sorted(parts, key=lambda line: line.split("]", 1)[0]))


def _verification_input(batch):
    """同一発言を何度も送らず、参照できる項目番号を添える。項目別の原文検査は維持。"""
    plain = "\n\n".join(e[4] for e in batch)
    if len(batch) == 1:
        return plain
    drafts, targets = [], {}
    for n, _, _, _, block, *_ in batch:
        draft, _, evidence = block.partition("\n根拠候補:\n")
        drafts.append(draft)
        for line in evidence.splitlines():
            targets.setdefault(line, []).append(str(n))
    parts = ["\n\n".join(drafts), "\n根拠候補（各発言は直前の対象番号だけに使用）"]
    previous = None
    for line in sorted(targets, key=lambda s: s.split("]", 1)[0]):
        if targets[line] != previous:
            previous = targets[line]
            parts.append("対象番号 " + ",".join(previous))
        parts.append(line)
    compact = "\n".join(parts)
    return compact if len(compact) < .9 * len(plain) else plain


def _peer_excerpt(stamp, quote, evidence):
    """比較先への注意書きは、候補の時刻と逐語引用の両方が実在する場合に限る。"""
    if not 8 <= len(quote) <= 160:
        return ""
    for _, line in _transcript_lines(evidence):
        m = re.match(r"^\[([^]]+)\]\s*[^:：]+[:：]\s*(.*)$", line)
        if m and stamp == m[1] and quote in m[2]:
            return f"「{quote}」（根拠 {stamp}）"
    return ""


def _has_source_quote(body, evidence):
    """根拠時刻の発言に、引用した一節が実際に含まれているか。"""
    quotes = re.findall("「([^」]+)」", strip_marks(body))
    stamps = {m[0] for m in _TS_RE.finditer(body)}
    texts = [m[2] for _, line in _transcript_lines(evidence)
             if (m := re.match(r"^\[([^]]+)\]\s*[^:：]+[:：]\s*(.*)$", strip_marks(line))) and m[1] in stamps]
    return bool(quotes) and all(any(q in text for text in texts) for q in quotes)


def _source_excerpt(body, evidence, quotes):
    """修正案が大きすぎる場合に、該当する原文を時刻・不確かさごと表示する。"""
    stamps = {m[0] for m in _TS_RE.finditer(body)}
    keys = _keywords(_EVIDENCE_NOTE_RE.sub("", body))
    sources = []
    for _, line in _transcript_lines(evidence):
        m = re.match(r"^\[([^]]+)\]\s*[^:：]+[:：]\s*(.*)$", line)
        if not m or m[1] not in stamps:
            continue
        original = strip_marks(m[2])
        cited = (any(q in original for q in re.findall("「([^」]+)」", strip_marks(body)))
                 or any(isinstance(q, dict) and q.get("time") == m[1] and isinstance(q.get("quote"), str)
                        and len(q["quote"]) >= 6 and strip_marks(_from_uncertain(q["quote"])) in original
                        for q in quotes))
        if cited or (len(keys & _keywords(original)) >= 2 and len(original) <= 180):
            sources.append(f"「{m[2]}」（根拠 {m[1]}）")
    return " / ".join(sources) if sources and sum(map(len, sources)) <= 350 else ""


def verify_document(settings: dict, transcript: str, md: str, memo: str = "",
                    progress_cb=None, companion: str = "") -> tuple[str, dict]:
    """文書の各項目を文字起こしと照合して直す。(修正後の文書, 集計) を返す。
    集計: {"checked", "fixed", "unverified", "skipped", "failed", "error"}。
    LLMの応答が壊れていた項目は元のまま残す。途中でLLMが落ちた時は、そこまでの修正を残して error に理由を入れる。
    段落（要点サマリー・要約）と、語の重なりでしか根拠を探せなかった項目は、修正せず OK／確認できず だけを使う
    （部分的な根拠で書き直させると内容が縮む）。"""
    lines = md.split("\n")
    items = _items_with_sections(md, include_insights=True)
    report = {"checked": 0, "fixed": 0, "unverified": 0, "skipped": 0, "failed": 0,
              "pending": 0, "error": "", "items": []}
    if not items:
        return md, report
    # 先に表示用タグを短縮する。タグの長さで根拠の発言を切り落とさない。
    evidence_lines = _transcript_lines(_document_text(transcript, memo))
    index = decision_checks.Evidence(evidence_lines, (s for _, s, _ in _items_with_sections(
        companion, include_insights=True)))
    report.update(compared=0, premises=0, conflicts=0, peer_conflicts=[])
    # 比較先そのものは書き換えず、参照した版にだけ原文を添えて案内する。
    for _, peer_line, peer_section in _items_with_sections(companion, include_insights=True):
        status = index.status_evidence(peer_line)
        if status:
            report["peer_conflicts"].append(strip_marks(_from_uncertain(status)))
            continue
        schedule = index.schedule_evidence(peer_line)
        if schedule:
            report["peer_conflicts"].append(strip_marks(_from_uncertain(schedule)))
            continue
        joint = index.joint_proposal(peer_line)
        if joint:
            report["peer_conflicts"].append(strip_marks(_from_uncertain(joint)))
            continue
        if "要確認" in peer_line or "確認できず" in peer_line:
            continue
        dispute = index.contradiction(_split_prefix(peer_line)[1], "考察" in peer_section)
        if dispute and all(len(item.text) <= 160 for item in dispute):
            report["peer_conflicts"].append(" / ".join(item.quote() for item in dispute))
    # 正式表記・背景メモは事実の根拠にしない。原文以外から担当者を選ばせない。
    system = _load_prompt(VERIFY_PROMPT)
    speakers = []
    for _, line in evidence_lines:
        m = re.match(r"^\[[^]]+\]\s*([^:：]+)[:：]", line)
        if m and not people._PLACEHOLDER_RE.match(m.group(1)):
            speakers.append(m.group(1))
    names = text_fidelity.name_map(people.load_people(), speakers)
    budget = llm.input_budget_chars(settings, system, VERIFY_OUTPUT_RESERVE)

    entries = []
    schedule_quotes = {}
    exception_quotes = {}
    resolved = set()

    def flag(li, prefix, body, mark, reason):
        if mark not in body:
            lines[li] = _keep_break(lines[li], _append_mark(prefix, body, mark))
        report["pending" if mark == REVIEW_MARK else "unverified"] += 1
        report["items"].append({"line": li + 1, "status": reason, "draft": body})
        resolved.add(li)

    for n, (li, line, section) in enumerate(items, 1):
        prefix, body = _split_prefix(line)
        analysis = "考察" in section
        report["premises"] += int(analysis)
        other = index.counterpart(body)
        report["compared"] += int(bool(other))
        status = index.status_evidence(body)
        if status:
            report["items"].append(dict(line=li + 1, status="conflict", draft=body, result=status))
            report["conflicts"] += 1
            report["fixed"] += 1
            if status.startswith("例外あり") and not analysis:
                # 一般条件も引き続き照合する。例外を添えただけで本文を確認済みにしない。
                exception_quotes[li] = status
            else:
                lines[li] = _keep_break(line, prefix + ("推論は保留。" if analysis else "") + status)
                report["checked"] += 1
                continue
        schedule = _from_uncertain(index.schedule_evidence(body))
        if schedule:
            # 一つの箇条書きに別の日程もあれば、その部分を通常の照合から落とさない。
            rest = decision_checks.schedule_remainder(body)
            report["items"].append(dict(line=li + 1, status="conflict", draft=body, result=schedule))
            report["conflicts"] += 1
            report["fixed"] += 1
            if analysis or not rest:
                result = ("前提が未確定のため推論は保留。" if analysis else "") + schedule
                lines[li] = _keep_break(line, prefix + result)
                report["checked"] += 1
                continue
            schedule_quotes[li] = schedule
            body = rest
            lines[li] = _keep_break(line, prefix + body)
        conflict = index.contradiction(body, analysis)
        if conflict and all(len(item.text) <= 160 for item in conflict):
            # 引用元の肯否と食い違う断言や、その断言を前提にした推論を残さない。
            # 前後で意見が割れた場合には一方を議決として扱わない。
            result = " / ".join(item.quote() for item in conflict)
            if len(conflict) > 1:
                result = "意見が分かれており結論は未確定。発言は" + result
            elif analysis:
                result = "前提を原文に合わせ、推論は保留。" + result
            lines[li] = _keep_break(line, prefix + result)
            report["items"].append(dict(line=li + 1, status="conflict", draft=body, result=result))
            report["conflicts"] += 1
            report["fixed"] += 1
            report["checked"] += 1
            continue
        ev, how = _evidence(evidence_lines, body)
        if ev:
            ev = _extend_evidence(ev, index.related(body))
        if not ev:
            report["skipped"] += 1  # 根拠候補が探せない項目は判定しない（勝手に消さない）
            if not any(k in section for k in _NO_UNVERIFIED_SECTIONS):
                flag(li, prefix, body, REVIEW_MARK, "no_evidence")
            continue
        fixable = how == "time" and not any(k in section for k in _PARAGRAPH_SECTIONS)
        markable = not any(k in section for k in _NO_UNVERIFIED_SECTIONS)
        quote = "引用必須" if text_fidelity.names_in(body + " " + section, names) else "判定のみ"
        comparison = f"\n別文書の関連記述（根拠には使わない）: {_to_uncertain(other)}" if other else ""
        block = f"[{n}] 下書き: {_to_uncertain(body)}\n節: {section}\n出力: {quote}{comparison}\n根拠候補:\n{ev}"
        entries.append((n, li, prefix, body, block, fixable, markable, section, _from_uncertain(ev)))

    batches, cur, size = [], [], 0
    for e in entries:
        block = e[4]
        if cur and (len(cur) >= VERIFY_BATCH_ITEMS or size + len(block) + 2 > budget):
            batches.append(cur)
            cur, size = [], 0
        cur.append(e)
        size += len(block) + 2
    if cur:
        batches.append(cur)

    for bi, batch in enumerate(batches):
        if progress_cb:
            progress_cb(bi / len(batches), f"文字起こしと照合中... {bi + 1}/{len(batches)}")
        user = _verification_input(batch)
        try:
            reply = llm.generate(settings, system, user, think=False, temperature=FACTUAL_TEMPERATURE,
                                 output_reserve=VERIFY_OUTPUT_RESERVE)
        except llm.LLMError as e:
            report["error"] = str(e)  # ここまでの修正は残す
            report["failed"] += len(batches) - bi
            break
        except Exception as e:
            logging.warning(f"照合バッチ{bi}で失敗: {e}")
            report["failed"] += 1
            continue
        verdicts, quotes, duplicate, peer_quotes = {}, {}, set(), {}
        for line in reply.splitlines():
            peer = _PEER_QUOTE.match(line)
            if peer:
                peer_quotes[int(peer[1])] = (peer[2], peer[3])
                continue
            qm = _QUOTE_RE.match(line)
            if qm:
                try:
                    quotes[int(qm.group(1))] = json.loads(qm.group(2))
                except (ValueError, TypeError):
                    pass
                continue
            m = _VERDICT_RE.match(line)
            if m:
                n = int(m.group(1))
                if n in verdicts:
                    duplicate.add(n)
                verdicts[n] = (m.group(2), m.group(3).strip())
        bodies = [e[3] for e in batch]
        for n, li, prefix, body, _, fixable, markable, section, ev in batch:
            if n not in verdicts or n in duplicate:
                continue
            kind, text = verdicts[n]
            report["checked"] += 1
            if n in peer_quotes and index.counterpart(body):
                excerpt = _peer_excerpt(*peer_quotes[n], ev)
                if excerpt and excerpt not in report["peer_conflicts"]:
                    report["peer_conflicts"].append(excerpt)
            analysis = "考察" in section
            # 「共同作成を提案して了承を得た」を「先方へ作成を依頼」に
            # 変えた回答は、引用自体が正確でも採用しない。
            proposal = _from_uncertain(index.joint_proposal(body))
            if proposal and (kind != "修正" or index.joint_proposal(text)):
                lines[li] = _keep_break(lines[li], prefix + proposal)
                report["items"].append(dict(line=li + 1, status="conflict", draft=body, result=proposal))
                report["conflicts"] += 1
                report["fixed"] += 1
                resolved.add(li)
                continue
            if kind in ("OK", "ＯＫ"):
                if not _quoted_attribution_supported(body, section, ev, quotes.get(n), names):
                    continue
                if analysis and not _has_source_quote(body, ev):
                    continue
                resolved.add(li)
                report["items"].append({"line": li + 1, "status": "matched", "quotes": quotes.get(n, [])})
                continue
            if kind == "確認できず":
                if markable:
                    flag(li, prefix, body, UNVERIFIED_MARK, "unverified")
                resolved.add(li)
                continue
            # 修正: 接頭辞を復唱していたら剥がす
            fixed = _from_uncertain(text)
            if prefix and fixed.startswith(prefix.strip()):
                fixed = fixed[len(prefix.strip()):].strip()
            old_stamps = {m[0] for m in _TS_RE.finditer(body)}
            acceptable = (fixable and fixed != body and _acceptable_fix(body, fixed, [b for b in bodies if b != body])
                          and _quoted_attribution_supported(fixed, section, ev, quotes.get(n), names)
                          and not index.contradiction(fixed, analysis) and not index.joint_proposal(fixed)
                          and not index.schedule_evidence(fixed)
                          and not index.status_evidence(fixed)
                          and (not analysis or _has_source_quote(fixed, ev))
                          and all(m[0] in old_stamps or f"[{m[0]}]" in ev for m in _TS_RE.finditer(fixed)))
            if not acceptable:
                if body.startswith("|") or not (analysis or proposal or index.counterpart(body)):
                    continue
                excerpt = _source_excerpt(body, ev, quotes.get(n) if isinstance(quotes.get(n), list) else [])
                if proposal:
                    fixed = proposal
                elif excerpt:
                    fixed = ("推論は保留。発言は" if analysis else "原文の発言は") + excerpt
                else:
                    continue
                report["conflicts"] += 1
            lines[li] = _keep_break(lines[li], prefix + fixed)
            report["fixed"] += 1
            resolved.add(li)
            report["items"].append({"line": li + 1, "status": "fixed", "draft": body,
                                    "result": fixed, "quotes": quotes.get(n, [])})
    # 欠落回答・失敗・不採用の修正案を「確認済み」に見せない。
    for _, li, prefix, body, _, _, markable, _, _ in entries:
        if li not in resolved and markable:
            flag(li, prefix, body, REVIEW_MARK, "not_validated")
    for li, quote in schedule_quotes.items():
        prefix, body = _split_prefix(lines[li])
        lines[li] = prefix + quote + " " + body
    for li, quote in exception_quotes.items():
        if "だけは" not in lines[li] and "例外" not in lines[li]:
            lines[li] = _keep_break(lines[li], lines[li].rstrip() + " " + quote)
    result = "\n".join(lines)
    if report["premises"]:
        result = _check_insight_sources(result, _document_text(transcript, memo))
    return result, report


def _keep_break(old_line: str, new_line: str) -> str:
    """tidy_minutes が付けた行末2スペース（改行の維持）を残す"""
    if old_line.endswith("  ") and not new_line.endswith("  "):
        return new_line.rstrip() + "  "
    return new_line


def _append_mark(prefix: str, body: str, mark: str = UNVERIFIED_MARK) -> str:
    if body.strip().startswith("|"):
        cells = body.split("|")
        for k in range(1, len(cells) - 1):
            if cells[k].strip():
                cells[k] = cells[k].rstrip() + mark + " "
                break
        return "|".join(cells)
    return prefix + body.rstrip() + mark


_FOLLOWUP = re.compile(
    r"(?:確認|調査|共有|送付|提出|連絡|対応)(?:します|しておきます|しておきましょう|いたします|していただけますか)"
    r"|(?:送ります|調べておきます|お送りします|持ち帰ります|共有いただけますか)"
)


def uncited_followups(transcript: str, md: str, memo: str = "") -> list[str]:
    """確認・依頼の表現を含む発言のうち、根拠時刻が議事録にないもの。担当や約束とは断定しない。"""
    cited = {_to_sec(m) for note in _EVIDENCE_NOTE_RE.findall(strip_marks(md)) for m in _TS_RE.finditer(note)}
    candidates = []
    for sec, line in _transcript_lines(_document_text(transcript, memo)):
        text = _from_uncertain(line)
        if sec not in cited and _FOLLOWUP.search(strip_marks(text)):
            candidates.append(format_hms(sec))
    return list(dict.fromkeys(candidates))


def verify_summary(report: dict) -> str:
    """UI向けの一言"""
    if not report:
        return "照合できる項目がありませんでした。"
    if not report.get("checked"):
        if report.get("error") or report.get("failed"):
            reason = f"（{report['error']}）" if report.get("error") else ""
            return f"文字起こしとの照合はAIの応答が得られず完了しませんでした{reason}。未完了の項目に要確認を付けて保存しています。"
        if report.get("pending"):
            return f"照合できなかった{report['pending']}項目に要確認を付けました。原文を確認してください。"
        return "照合できる項目がありませんでした。"
    msg = f"{report['checked']}項目を文字起こしと照合"
    if report.get("fixed"):
        msg += f"し、{report['fixed']}項目を根拠に合わせて修正"
    if report.get("unverified"):
        msg += f"。{report['unverified']}項目は根拠が見つからず「{UNVERIFIED_MARK}」を付記"
    if report.get("skipped"):
        msg += f"（{report['skipped']}項目は根拠候補を探せず未判定）"
    msg += "しました。"
    if report.get("premises"):
        msg += f" 考察の前提{report['premises']}項目を照合対象に含めました。"
    if report.get("compared"):
        msg += f" 議事録と要約・考察の関連記述を{report['compared']}か所で突き合わせました。"
    if report.get("conflicts"):
        msg += f" 原文と結論が食い違う{report['conflicts']}項目は時刻付きの発言に置き換えました。"
    if report.get("pending"):
        msg += f" {report['pending']}項目は引用・回答・修正案を検証できず、要確認のままです。"
    if report.get("error"):
        msg += f" 途中でAIの応答が止まったため、残りの{report.get('failed', 0)}回分は照合していません（{report['error']}）。"
    elif report.get("failed"):
        msg += f" {report['failed']}回分は応答が壊れていたため照合していません。"
    followups = report.get("uncited_followups", [])
    if followups:
        times = "、".join(followups[:5]) + (" ほか" if len(followups) > 5 else "")
        msg += f"\n\n確認・依頼の表現を含む発言のうち、{len(followups)}か所の時刻が議事録の根拠にありません（{times}）。記載漏れがないか確認してください。"
    return msg
