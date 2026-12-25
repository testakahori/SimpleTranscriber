"""会話中の用語と読みを照合する。元の単語・時刻・確信度と学習辞書は変更しない。"""
import logging
import re
from collections import Counter, defaultdict
from functools import lru_cache

import yaml

from . import config, glossary, punctuate, text_fidelity


_TERM = re.compile(r"[一-鿿々ァ-ヺー]{2,}")
_KANA = re.compile(r"[ァ-ヺー]{4,}")
_HONORIFIC = re.compile(r"(?:さん|氏|様|君|くん|先生|社長|部長|課長)")
_VOICE = str.maketrans("ガギグゲゴザジズゼゾダヂヅデドバビブベボ", "カキクケコサシスセソタチツテトハヒフヘホ")

# 漢字の塊では判別できない活用・列挙・動詞の主語。元の表記に対して一度だけ照合する。
_PHRASE = re.compile(
    r"(?P<begin>初め)(?=ても(?:よろしい|よい|いい|大丈夫|構わない|構いません))"
    r"|(?P<close>(?:受付|受け付け|募集|応募|申込(?:み)?|予約)を占め)(?=る|た|て|ます|ました|ない)"
    r"|(?P<detail>打ち分け|内分け)(?=が|を|は|も|の|です|で|[。、]|$)"
    r"|(?P<party>アイディ|アイデ|アイテ)(?=が(?:引き受け|引受け|承諾|辞退|同意|承認|断っ|断る))"
    r"|(?P<operation>倒産)(?=(?:も|が)?(?:でき|出来|可能))"
    r"|(?P<location>回答箇所)"
    r"|(?P<network>ノーカル)(?=ネットワーク(?:内|側|上|に|で|を|の))"
    r"|(?P<assistant>プロード|フロード|クラウド)"
    r"|(?P<session>ステーション)"
    r"|(?P<useful>フェリー)(?=です|だな|だと)"
    r"|(?P<employment>銀?上金[、・]?非上金|非?上勤|給食|現印表|銀表)"
    r"|(?P<deadline>ノーキー|脳筋)(?![ァ-ヺー])"
    r"|(?P<now>家事件)(?=では|での|で、)"
    r"|(?P<dialect>札の弁|鹿児島目)"
    r"|(?P<quality>弁ポサ)(?=みたい|が|を|の)"
    r"|(?P<bundle>動画意識)(?=も|が|を)"
    r"|(?P<acknowledge>勝ち込まれました)(?=[。、 ]|$)"
    r"|(?P<school>制風)(?=は|と|が|を|の)"
    r"|(?P<material>授業)(?=としては?作)"
    r"|(?P<leave>振り返る)(?=ことができ)"
    r"|(?P<date_join>日本当)(?=だっ(?:たら|たのに))"
    r"|(?P<rollcall>出血)(?=を?(?:取|とっ|とる|入れ|つけ|付け|変え|修正|登録|入力))"
    r"|(?P<attendance>公決|高欠|後欠|相対|総体|時刻|三田国|座国時刻|座告時刻)"
)
_SCHOOL = ("出欠", "欠席", "遅刻", "早退", "出席", "打刻", "授業", "学期", "学生", "勤怠", "科目")


def _phrase_value(match, vocabulary):
    """読みが似ていても別の意味で成立する文脈では元の語を残す。"""
    left = match.string[max(0, match.start() - 64):match.start()]
    right = match.string[match.end():match.end() + 64]
    nearby = left + " " + right
    term = match.group()
    if match.lastgroup == "leave" and left.endswith(("休暇として", "休日に", "代休に")):
        return "振り替える"
    if match.lastgroup == "date_join" and re.search(r"(?<!\d)(?:1[012]|[1-9])月(?:[1-9]|[12]\d|3[01])$", left):
        return "日、本当"
    if match.lastgroup == "dialect":
        if vocabulary.get("鹿児島弁", 0):
            if term == "札の弁" and vocabulary.get("薩摩") and re.match(r"を(?:喋|しゃべ|話)", right):
                return "薩摩弁"
            if term == "鹿児島目" and right.startswith("っぽさ"):
                return "鹿児島弁"
    elif match.lastgroup == "quality":
        if re.search(r"(?:鹿児島|関西|大阪|京都|東北|博多|薩摩)$", left):
            return "弁っぽさ"
    elif match.lastgroup == "bundle":
        if re.search(r"ソフトウェア|納品|添付|データ|ファイル", nearby) and re.search(
                r"ついてくる|付いてくる|まとめて|納品|送付", nearby):
            return "動画一式"
    elif match.lastgroup == "acknowledge":
        if re.search(r"はい[、 ]*$", left) and not re.search("試合|勝負|優勝|対戦|競馬", nearby):
            return "かしこまりました"
    elif match.lastgroup == "school":
        if (vocabulary.get("清風", 0) >= 3 and not re.search("空調|風量|風向|送風|換気|ダクト", nearby)
                and re.search("さん|作って|案件|プロジェクト", nearby)):
            return "清風"
    elif match.lastgroup == "material":
        if (vocabulary.get("資料", 0) >= 3 and "アウトプット" in left
                and not re.search("授業|科目|教科|講師|単位|教える", nearby)):
            return "資料"
    elif match.lastgroup == "begin":
        # 「初めてでも」「初めての方」等の初回の意味と区別する。
        if re.search(r"(?:^|[、。？！?!\s]|では|それでは|じゃあ|を|から|そろそろ|もう)$", left):
            return "始め"
    elif match.lastgroup == "close":
        if (not re.match(r"る(?:割合|比率|面積|人|部分|スペース)", right)
                and not re.search(r"(?:割合|比率|全体の|半数|[割%％])", left[-18:])
                and (re.match(r"(?:る(?:とき|時|前|操作|手順|には)|てください|ます|ました)", right)
                     or any(w in nearby for w in ("締切", "期限", "確定", "終了", "ボタン")))):
            return term[:-2] + "締め"
    elif match.lastgroup == "detail":
        if (any(w in nearby for w in ("金額", "経費", "費用", "予算", "売上", "合計", "人数", "件数",
                                      "集計", "比率", "割合", "明細", "出席率", "欠席", "遅刻"))
                and not any(w in nearby for w in ("打法", "打球", "打者", "コース", "ラケット", "球種"))):
            return "内訳"
    elif match.lastgroup == "party":
        if (any(w in nearby for w in ("依頼", "代理", "交代", "申し込み", "申請", "招待"))
                and not re.search(r"アカウント|ログイン|パスワード|ユーザー|識別|番号|さん|氏名", nearby)):
            return "相手"
    elif match.lastgroup == "operation":
        if re.search(r"(?:マウス|クリック|ドラッグ|スクロール|タップ)(?:操作)?の$", left):
            return "動作"
    elif match.lastgroup == "location":
        if (re.match(r"[、,（(]?(?:モジュール|クラス|関数|設定項目|コード)", right)
                and re.search("削除|修正|変更|置換", right)
                and not re.search("アンケート|設問|回答欄|フォーム", nearby)):
            return "該当箇所"
    elif match.lastgroup == "network":
        if not left.endswith("ネットワーク") and not _HONORIFIC.match(right[len("ネットワーク"):]):
            return "ローカル"
    elif match.lastgroup == "assistant":
        # 「クラウド」は一般名詞でもある。拡張機能と会議内の複数の言及で限定。
        if vocabulary.get("クロード", 0) >= 2 and not re.search("[ァ-ヺー]$", left) and (
                (term != "クラウド" and re.match(r"(?:コード)?\s*(?:って|の)\s*拡張\s*機能", right))
                or (re.search(r"タブ[にで]$", left) and re.match(r"の(?:ステーション|セッション)", right))):
            return "クロード"
    elif match.lastgroup == "session":
        if (vocabulary.get("クロード", 0) >= 2 and re.search(r"タブ[にで](?:[クプフ]ロード|クラウド)の$", left)
                and re.match(r"(?:を)?(?:[一1１]つ|作成|追加|開く)", right)):
            return "セッション"
    elif match.lastgroup == "useful":
        if (re.search(r"(?:本当に[、,]?|どんなことでも|非常に|すごく)$", left)
                and sum(w in nearby for w in ("学習", "回答", "エージェント", "精度", "ブラウザ", "拡張機能")) >= 2
                and not re.search("船|港|旅行|乗る|航路|交通|予約|移動", nearby)):
            return "便利"
    elif match.lastgroup == "employment":
        if term == "給食":
            if (re.search(r"(?:入社|入職|採用)[、・,]?(?:退社|退職)[、・,]?$", left)
                    and re.match("[、・,]?復職", right)):
                return "休職"
            if (re.match(r"中の(?:人|方|職員|社員)", right)
                    and re.search(r"退職処理|在籍者|人事台帳|労働者名簿|復職", nearby)
                    and re.search(r"名簿|リスト|一覧|在籍", nearby)
                    and not re.search(r"献立|食事|配膳|昼食|給食費|食べ|アレルギー", nearby)):
                return "休職"
        elif term in ("現印表", "銀表"):
            if (not re.search(r"[一-鿿]$", left) and re.match(r"が(?:ない|必要)", right)
                    and ("人員" in nearby or ("職員" in nearby and "非上金" in right))):
                return "現員表"
        elif (term == "上勤" and left.endswith("事務と") and "学生" in nearby and "学科" in nearby):
            return "常勤"
        elif term == "上勤" and not left and right in ("、", "・") and vocabulary.get("常勤区分"):
            return "常勤"
        elif (any(w in nearby for w in ("職員", "教員", "講師", "先生", "担任", "非常勤", "勤務形態"))
              and not _HONORIFIC.match(right)):
            if term.startswith("銀") and re.search(r"現在の[、,]?$", left) and "職員" in right:
                return "人員の常勤・非常勤"
            if term.startswith("上金"):
                return "常勤・非常勤"
            if re.match(r"(?:の|が|は|と|を|[、・,]|職員|教員|講師|者)", right):
                return term.replace("上勤", "常勤")
    elif match.lastgroup == "deadline":
        if term == "脳筋" and not (vocabulary.get("納期", 0) >= 2 and "予測" in left and right.startswith("に対して")):
            return term
        if (not re.search("[ァ-ヺー]$", left) and not _HONORIFIC.match(right)
                and re.match("に対して|やから|だから|を守|が遅|に間に合|までに|の変更", right)
                and any(w in nearby for w in ("約束", "実装", "開発", "納品", "予測", "スケジュール", "着手"))
                and not any(w in nearby for w in ("鍵", "認証", "キー入力", "暗号"))):
            return "納期"
    elif match.lastgroup == "now":
        if (not re.search("[一-鿿]$", left) and re.search(r"取得|実装|対応|確認|利用|判明|登録", right)
                and not re.search(r"裁判|判決|弁護|家事事件|刑事|民事|捜査|犯人", nearby)):
            return "現時点"
    elif match.lastgroup == "rollcall":
        if (any(w in nearby for w in ("担任", "出席", "欠席", "授業", "非常勤", "学科", "履修"))
                and not re.search(r"けが|怪我|血液|止血|出血量|病院|医療|手術|傷口|患者|診察|看護|保健室", nearby)):
            return "出欠"
    else:
        if _HONORIFIC.match(right) or sum(w in nearby for w in _SCHOOL) < 2:
            return term
        if term == "時刻" and re.search(r"欠席[、・,と]?$", left) and re.match(
                r"[、・,と](?:早退|相対|総体)(?:の|[、・,と])", right):
            return "遅刻" if left.endswith(("、", "・", ",", "と")) else "、遅刻"
        if term in ("相対", "総体") and re.search(r"(?:遅刻|欠席時刻)[、・,とか]$", left):
            if not re.match(r"的|性|評価|比較|値|差|[一-鿿]", right):
                return "早退"
        if term in ("公決", "高欠", "後欠") and "欠席" in nearby and not re.match(r"[一-鿿]", right):
            school_list = ("遅刻" in nearby and ("出席" in nearby or "出欠" in nearby)
                           and any(s in nearby for s in ("授業", "学生", "学期")))
            if (vocabulary["公欠"] >= 2 or school_list) and not re.search(r"議決|採決|決議|議案|議会", nearby):
                return "公欠"
        if term == "三田国" and vocabulary["未打刻"] >= 1 and re.match(
                r"(?:と対象外|のまま|の学生|は出席|を欠席)", right):
            return "未打刻"
        if term in ("座国時刻", "座告時刻") and vocabulary["打刻"] and "時刻" in nearby:
            return "打刻時刻"
    return term


def phrase_vocabulary(rows):
    text = "\n".join(r["text"] for r in rows)
    counts = {term: text.count(term) for term in ("公欠", "未打刻", "打刻", "クロード", "納期",
                                                 "鹿児島弁", "薩摩", "清風", "資料")}
    counts["常勤区分"] = int(bool(re.search(r"(?:^|\n)上勤[、・]\n非常勤[、・の].{0,20}職員", text)))
    return counts


def _phrase_edits(text, vocabulary, names, known):
    """修正できる語だけを原文の位置付きで返す。"""
    for match in _PHRASE.finditer(text):
        source = match.group()
        value = _phrase_value(match, vocabulary)
        if value != source and source not in known and not text_fidelity.names_in(source, names):
            yield match.span(), value


def _fix_phrases(text, vocabulary, names, known):
    """保護した用語・人物名・数字を別の語に置き換えない。"""
    parts, last = [], 0
    for (start, end), value in _phrase_edits(text, vocabulary, names, known):
        parts.extend((text[last:start], value))
        last = end
    if not parts:
        return text, 0
    revised = "".join(parts) + text[last:]
    if text_fidelity.correction_changes_facts(text, revised, names):
        return text, 0
    return revised, len(parts) // 2


def reconcile_phrases(original, proposed, vocabulary, names, known):
    """機械校正が同じ語だけを言い換えた場合は、音に近く文脈で裏付けられる表記を優先する。"""
    import difflib
    revised, _ = _fix_phrases(proposed, vocabulary, names, known)
    if original == proposed:
        return revised
    choices = dict(_phrase_edits(original, vocabulary, names, known))
    if not choices:
        return revised
    parts, start = [], 0
    for op, a, b, c, d in difflib.SequenceMatcher(None, original, revised, autojunk=False).get_opcodes():
        if op != "replace" or (a, b) not in choices:
            continue
        token = re.fullmatch(r"([、。 ]*)([一-鿿ァ-ヺー]{1,6})([、。 ]*)", revised[c:d])
        if token and token[2] not in known and not text_fidelity.names_in(token[2], names):
            parts.extend((revised[start:c], token[1], choices[a, b], token[3]))
            start = d
    result = "".join(parts) + revised[start:]
    if result != revised and text_fidelity.correction_changes_facts(revised, result, names):
        return revised
    return result


@lru_cache(maxsize=4096)
def _reading(word):
    tokenizer = punctuate._janome()
    if not tokenizer:
        return ""
    reading = "".join(t.reading for t in tokenizer.tokenize(word))
    return reading if re.fullmatch("[ァ-ヺー]+", reading) else ""


def _similar(a, b):
    """同音、清濁一か所、または読みの途中の一音の過不足だけを許す。"""
    if not a or not b or min(len(a), len(b)) < 3:
        return False
    if len(a) == len(b):
        return (a.translate(_VOICE) == b.translate(_VOICE)
                and sum(c != d for c, d in zip(a, b)) <= 1)
    if len(a) < len(b):
        a, b = b, a
    return len(a) == len(b) + 1 and any(a[:i] + a[i + 1:] == b for i in range(1, len(a) - 1))


def _vocabulary():
    path = config.PROMPTS_DIR / "認識用語.yaml"
    try:
        groups = _vocabulary_yaml(path.read_text(encoding="utf-8"))
        result = []
        for g in groups:
            cues, exclude, terms = tuple(g["関連語"]), tuple(g.get("除外", ())), dict(g["用語"])
            if all(isinstance(s, str) and s for s in (*cues, *exclude, *terms, *terms.values())):
                result.append((cues, exclude, terms))
        return result
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        logging.warning("認識用語を読み込めないため会話中の表記だけを使用します")
        return []


@lru_cache(maxsize=1)
def _vocabulary_yaml(content):
    return yaml.safe_load(content) or []


def _variants(text, match, counts, groups, known, readings):
    source = match.group()
    a, b = match.span()
    nearby = text[max(0, a - 64):a] + " " + text[b:b + 64]
    # 同じ会議で繰り返された同音語。直前か直後に同じ言い回しも必要。
    sound = _reading(source)
    for target in readings.get(sound, ()):
        if counts[target] < 3 * max(1, counts[source]):
            continue
        if any(target in terms and any(w in nearby for w in exclude) for _, exclude, terms in groups):
            continue
        left, right = text[max(0, a - 4):a], text[b:b + 4]
        if ((_TERM.search(left) and re.fullmatch(r"\w{4}", left) and left + target in text)
                or (_TERM.search(right) and re.fullmatch(r"\w{4}", right) and target + right in text)):
            yield target
    # 未知の複合語は、接頭辞・接尾辞を残したまま読みに合う箇所を調べる。
    for cues, exclude, terms in groups:
        if any(w in nearby or w in source for w in exclude):
            continue
        support = sum(w in nearby for w in cues)
        if support < 2:
            continue
        for term, reading in terms.items():
            n = len(term)
            if not n <= len(source) <= n + 1 or term in source:
                continue
            for i in range(len(source) - n + 1):
                part = source[i:i + n]
                if part in known or not _similar(_reading(part), reading):
                    continue
                # 複合語では「未〜」「〜済」など、意味を変えない修飾部分だけ残す。
                if len(source) > n and (source[:i] not in ("", "未", "再", "各")
                                        or source[i + n:] not in ("", "済", "欄", "届", "率", "日")):
                    continue
                attested = term in known or counts[term] >= 2
                if not attested and (support < 3 or n < 3):
                    continue
                if _reading(part) != reading and not (counts[term] >= 3 or term in known):
                    continue
                yield source[:i] + term + source[i + n:]


def _kana_gaps(rows, known, names):
    """会議内で複数回はっきり聞き取れたカタカナ語から、語中の一字抜けを探す。"""
    counts, clear, low = Counter(), Counter(), []
    for index, row in enumerate(rows):
        words = row.get("words") or []
        if not words or not _KANA.search(row["text"]):
            continue
        text = "".join(w["word"] for w in words)
        if text.strip() != row["text"]:
            continue
        confidence = [w.get("prob", 1) for w in words for _ in w["word"]]
        leading = len(text) - len(text.lstrip())
        for match in _KANA.finditer(text):
            word = match.group()
            if (len(word) > 24 or _HONORIFIC.match(text, match.end())
                    or text_fidelity.names_in(word, names)):
                continue
            counts[word] += 1
            scores = confidence[match.start():match.end()]
            if sum(scores) / len(scores) >= .85:
                clear[word] += 1
            if min(scores) < .8 and word not in known:
                low.append((index, match.start() - leading, word, scores))
    variants = defaultdict(set)
    for full, n in clear.items():
        if n >= 2:
            for pos in range(1, len(full) - 1):
                variants[full[:pos] + full[pos + 1:]].add((full, pos))
    gaps = defaultdict(dict)
    for index, start, word, scores in low:
        if len(variants[word]) != 1:
            continue
        full, pos = next(iter(variants[word]))
        if counts[full] < 2 * counts[word] or min(scores[pos - 1:pos + 1]) >= .8:
            continue
        # 「チャネル」のように単独で辞書に載る既存語も保護する。
        if any(t.surface == word and t.reading != "*" for t in punctuate._janome().tokenize(word)):
            continue
        gaps[index][start] = full
    return gaps


_FALSE_LABEL = re.compile(r"おだ[。、]?しょー[、 ]*")
_ECHO = re.compile(r"([ァ-ヺー]{4,12})([ァ-ヺー]{2,6})\1")


def _unsupported(span):
    return (span and span[0].get("prob", 1) < .5
            and sum(w.get("start", -1) == w.get("end", -2) for w in span) >= 2)


def _split_labels(rows):
    """声の切り替わりで、挿入されたラベルが2行に分かれた場合。"""
    boundaries = set()
    for i, row in enumerate(rows[:-1]):
        if not row["text"].endswith("おだ"):
            continue
        nxt = rows[i + 1]
        if not nxt["text"].startswith("しょー") or any(
                r.get("human") or r.get("proofread") or not r.get("words") for r in (row, nxt)):
            continue
        span = row["words"][-2:] + nxt["words"][:2]
        if (len(span) != 4 or not _unsupported(span) or not _FALSE_LABEL.fullmatch("".join(w["word"] for w in span))
                or span[2]["start"] - span[1]["end"] > .6
                or not row["text"][:-2].strip() or not nxt["text"][3:].lstrip("、 ")
                or row["text"][-3] in "「『" or re.match(r"さん|君|様|氏|先生|」|』", nxt["text"][3:])):
            continue
        boundaries.add(i)
    return boundaries


def _remove_unspoken(text, words, names, known, repeated_label):
    """低確信の挿入語だけを、音が割り当てられていない単語時刻で確認する。"""
    if not ((repeated_label and "しょー" in text) or _ECHO.search(text)):
        return text, 0
    raw = "".join(w["word"] for w in words)
    offsets, pos = {}, 0
    for i, w in enumerate(words):
        offsets[pos] = i
        pos += len(w["word"])
    offsets[pos] = len(words)

    def unsupported(a, b):
        return a in offsets and b in offsets and _unsupported(words[offsets[a]:offsets[b]])

    changed = 0
    # Whisperが無音の語頭に何度も補った話者名。引用・呼びかけや登録名は残す。
    if repeated_label and not re.search(r"[「『]おだ|しょー(?:さん|君|様|氏|先生|」|』)", text):
        hits = list(_FALSE_LABEL.finditer(raw))
        if hits and len(hits) == len(_FALSE_LABEL.findall(text)) and all(
                unsupported(m.start(), m.start() + len(m[0].rstrip(" "))) for m in hits):
            revised = _FALSE_LABEL.sub("", text).strip()
            if revised and revised != text:
                text, changed = revised, len(hits)
    # 長い外来語が二重に現れ、間の語に一切発音時間がない場合。
    for m in _ECHO.finditer(raw):
        if (m[0] in known or m[2] in known or text.count(m[0]) != 1 or raw.count(m[0]) != 1
                or text_fidelity.names_in(m[0], names) or not unsupported(m.start(2), m.end(2))
                or m.end() not in offsets):
            continue
        extra = words[offsets[m.start(2)]:offsets[m.end()]]
        if 0 <= extra[-1].get("end", 1) - extra[0].get("start", 0) <= .15:
            text = text.replace(m[0], m[1], 1)
            changed += 1
    return text, changed


def _reply_correction(rows, index, text, known, names):
    row = rows[index]
    words = row["words"]
    if (index and re.fullmatch(r"誤解です[。、 ](?:すいません|すみません)[。]?", text)
            and words[0]["word"] in ("誤", "誤解") and words[0].get("prob", 1) < .65
            and "誤解" not in known and row.get("speaker") not in (None, "", "不明")):
        prev = rows[index - 1]
        if (prev.get("speaker") == row["speaker"] and prev["text"].strip("。 、") == "なるほど"
                and 0 <= row.get("start", -1) - prev.get("end", 100) <= 12):
            return "了解" + text[2:]
    # 質問と返答の両端に低確信の話者ラベルと同じ頭文字が重なっている。
    if (index + 1 < len(rows) and text.endswith(("大丈夫ですかね大平", "大丈夫ですか大平"))
            and len(words) >= 2 and words[-2]["word"] == "大" and words[-1]["word"] == "平"
            and words[-2].get("prob", 1) < .3 and words[-1].get("prob", 1) < .6
            and "大平" not in known and not text_fidelity.names_in("大平", names)):
        nxt = rows[index + 1]
        if (nxt.get("words") and nxt["text"].lstrip().startswith("大丈夫です")
                and nxt["words"][0]["word"] == " 大" and nxt["words"][0].get("prob", 1) < .05
                and nxt.get("speaker") != row.get("speaker") and not nxt.get("human")
                and abs(nxt.get("start", -1) - row.get("end", 100)) <= .1):
            return text[:-2] + "？"
    return text


def correct(rows, people):
    """同一会議だけの自動表記補正。候補が競合する場合は原文を残す。"""
    if not rows or not punctuate._janome():
        return 0
    text = "\n".join(row["text"] for row in rows)
    counts = Counter(_TERM.findall(text))
    known = set(glossary.load_glossary())
    groups = _vocabulary()
    vocabulary = phrase_vocabulary(rows)
    names = text_fidelity.name_map(people, (row.get("speaker", "") for row in rows))
    repeated_label = (text.count("しょー") >= 2 and len(_FALSE_LABEL.findall(text.replace("\n", ""))) >= 2
                      and "おだしょー" not in known and not text_fidelity.names_in("おだしょー", names))
    boundaries = _split_labels(rows) if repeated_label else set()
    gaps = _kana_gaps(rows, known, names)
    readings = defaultdict(list)
    for word, count in counts.items():
        if count >= 3 and len(word) <= 8 and _reading(word):
            readings[_reading(word)].append(word)
    offset = changed = 0
    for index, row in enumerate(rows):
        original = row["text"]
        end = offset + len(original)
        if row.get("words") and not (row.get("human") or row.get("proofread")):
            parts, last = [], offset
            for match in _TERM.finditer(text, offset, end):
                source = match.group()
                if (len(source) > 8 or source in known or _HONORIFIC.match(text, match.end())
                        or source.endswith(("先生", "氏", "様", "社長", "部長", "課長"))
                        or text_fidelity.names_in(source, names)):
                    continue
                choices = set(_variants(text, match, counts, groups, known, readings)) - {source}
                if index in gaps:
                    for katakana in _KANA.finditer(source):
                        full = gaps[index].get(match.start() - offset + katakana.start())
                        if full:
                            choices.add(source[:katakana.start()] + full + source[katakana.end():])
                if len(choices) != 1:
                    continue
                value = choices.pop()
                if text_fidelity.correction_changes_facts(source, value, names):
                    continue
                parts.extend((text[last:match.start()], value))
                last = match.end()
            normalized = "".join(parts) + text[last:end] if parts else original
            normalized, removed = _remove_unspoken(normalized, row["words"], names, known, repeated_label)
            if index - 1 in boundaries:
                normalized = normalized.removeprefix("しょー").lstrip("、 ")
            if index in boundaries:
                normalized = normalized.removesuffix("おだ").rstrip()
                removed += 1
            revised, count = _fix_phrases(normalized, vocabulary, names, known)
            reply = _reply_correction(rows, index, revised, known, names)
            count += int(reply != revised)
            revised = reply
            if revised != original and not text_fidelity.correction_changes_facts(original, revised, names):
                row["marked"] = text_fidelity.mark_corrections(row["marked"], revised)
                row["text"] = row["recognized_text"] = revised
                changed += len(parts) // 2 + count + removed
        offset = end + 1
    return changed
