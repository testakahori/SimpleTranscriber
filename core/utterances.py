"""文字起こし結果の構造化: 単語 → 発話（時刻・話者・内容）→ Markdown / HTML / 字幕

発話 (utterance) の形:
    {"start": float, "end": float, "speaker": str,
     "text": str,        # プレーンテキスト（編集・検索・LLM入力用）
     "marked": str,      # 低信頼箇所を赤spanで囲んだテキスト（表示用）
     "words": [{"start", "end", "word", "prob"}]}
"""
import html
import re

from .punctuate import embedded_reply, glue_word_heads

RED_OPEN = '<span style="color:red">'
RED_CLOSE = "</span>"
RED_RE = re.compile(r'<span style="color:red">(.*?)</span>', re.DOTALL)

SENTENCE_END = "。？！?!"
SPLIT_PUNCT = "。？！?!、，,"
MAX_UTTERANCE_SEC = 45.0  # 同じ話者でもこれを超えたら文末で区切る（読みやすさ）

# 話者ごとの色（見分けやすい順）
SPEAKER_COLORS = [
    "#2563eb", "#db2777", "#059669", "#d97706", "#7c3aed",
    "#0891b2", "#dc2626", "#65a30d", "#c026d3", "#475569",
]


# =====================================================================
# 時刻フォーマット
# =====================================================================

def format_hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_srt_time(seconds: float, sep: str = ",") -> str:
    ms_total = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def parse_time(value) -> float:
    """'HH:MM:SS,mmm' / 'HH:MM:SS.mmm' / 'MM:SS' / 秒数 → 秒"""
    if value is None:
        raise ValueError("時刻が空です")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"時刻の形式が不正です: {value}")
    parts = [float(p) for p in parts]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# =====================================================================
# 発話の構築
# =====================================================================

_REPLIES = frozenset((
    "はい", "いいえ", "いえ", "うん", "ええ", "そうです", "そうですね", "そうですよね",
    "そうそう", "そうなんです", "そうなんですね", "そうか", "なるほど", "了解", "了解です",
    "分かりました", "わかりました", "承知しました", "大丈夫です", "お願いします",
    "かしこまりました", "そうなんですよ",
))
_RESPONSE = re.compile("(?:" + "|".join(sorted(_REPLIES)) + ")+")
_REPLY_PREFIXES = {s[:i] for s in _REPLIES for i in range(1, len(s) + 1)}
_TURN_END = re.compile(r"(?:[。？！?!、，,]|です|ます|ですかね?|ますかね?|でしょうか|ですね|だよね|よね|してね|ました|ません|ください)$")


def response_spans(words):
    """音節に割れた返事を含む [開始, 終了) を列挙。語中の「は｜い」等は区切らない。"""
    i = 0
    while i < len(words):
        text, stop = "", i
        for j in range(i, min(i + 7, len(words))):
            w = words[j]
            if j > i and w["start"] - words[j - 1]["end"] > 0.36:
                break
            text += w["word"].strip().rstrip(SPLIT_PUNCT)
            if text not in _REPLY_PREFIXES:
                break
            if text in _REPLIES:
                stop = j + 1
            if w["word"].rstrip().endswith(tuple(SPLIT_PUNCT)):
                break
        if stop == i:
            i += 1
            continue
        a, b = words[i]["start"], words[stop - 1]["end"]
        before = "".join(w["word"] for w in words[max(0, i - 4):i]).rstrip()
        if stop < len(words) and embedded_reply(before, "".join(w["word"] for w in words[i:stop + 2])):
            i = stop
            continue
        left = i == 0 or a - words[i - 1]["end"] >= .22 or _TURN_END.search(before)
        right = (stop == len(words) or words[stop]["start"] - b >= .22
                 or words[stop - 1]["word"].rstrip().endswith(tuple(SPLIT_PUNCT)))
        # 質問直後の「はい」は後続の説明に時間を取られ、数十msに縮むことがある。
        compressed = (left and words[i]["word"].strip().rstrip(SPLIT_PUNCT) == "はい"
                      and stop < len(words) and words[stop]["start"] - b <= .2)
        # 「話も｜はいはい｜それは」のように両端に句読点も間もない場合。
        # 人が入れ替わることもあるため、それぞれの区間は別に返す。
        repeated = (stop == i + 1 and words[i]["word"].strip().rstrip(SPLIT_PUNCT) == "はい"
                    and ((stop < len(words) and words[stop]["start"] - b <= .12
                          and words[stop]["word"].strip().rstrip(SPLIT_PUNCT) == "はい")
                         or (i and a - words[i - 1]["end"] <= .12
                             and words[i - 1]["word"].strip().rstrip(SPLIT_PUNCT) == "はい")))
        if (text.startswith("そうそう") and stop < len(words) and before.endswith(("ですか", "ますか"))
                and words[stop]["word"].startswith("そう")):
            repeated = True
        squeezed = stop == i + 1 and text == "そうですね" and right and b - a >= .04
        if ((.12 <= b - a <= 1.6 or compressed and .02 <= b - a < .12 or squeezed and b - a < .12)
                and (left or right or repeated)
                and (left or words[i]["word"].strip() != "は")
                and (right or not words[stop]["word"].lstrip().startswith(("っ", "る", "り", "れ", "たん")))):
            yield i, stop
        i = stop


def _independent_turn(words, start, end):
    """前後の切れ目が明確な短い発言と、質問直後の返事を平滑化で消さない。"""
    if words[end]["end"] - words[start]["start"] < 0.12:
        return False
    def boundary(i):
        if i == 0 or i == len(words):
            return True
        return (words[i]["start"] - words[i - 1]["end"] >= PHRASE_GAP
                or words[i - 1]["word"].rstrip().endswith(tuple(SENTENCE_END)))

    if boundary(start) and boundary(end + 1):
        return True
    response = "".join(w["word"] for w in words[start:end + 1]).strip(" 、。？！?!，,")
    return bool(_RESPONSE.fullmatch(response)
                and (boundary(start) or boundary(end + 1) or words[end]["word"].endswith("、")))


def _smooth_word_speakers(words: list[dict], labels: list[str]) -> list[str]:
    """1〜2語だけ・0.6秒未満で話者が入れ替わるチラつきを前後に吸収する"""
    labels = list(labels)
    n = len(labels)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        dur = words[j]["end"] - words[i]["start"]
        if (j - i + 1) <= 2 and dur < 0.6 and not _independent_turn(words, i, j):
            prev_l = labels[i - 1] if i > 0 else None
            next_l = labels[j + 1] if j + 1 < n else None
            fill = prev_l or next_l
            if prev_l and next_l and prev_l != next_l:
                fill = prev_l
            if fill and "不明" not in (prev_l, labels[i], next_l):
                for k in range(i, j + 1):
                    labels[k] = fill
        i = j + 1
    return labels


def _snap_segment_edges(words: list[dict], labels: list[str]) -> list[str]:
    """Whisperの文の先頭・末尾1〜2語だけ話者が違う場合、文の大半の話者に揃える。
    話者交代は文の切れ目で起きることが多く、境界の声紋窓が前の人の声を拾いやすいため。"""
    labels = list(labels)
    n = len(labels)
    if n < 4:
        return labels
    for edge in ("head", "tail"):
        idx = list(range(n)) if edge == "head" else list(range(n - 1, -1, -1))
        k = 0
        while k < n and labels[idx[k]] == labels[idx[0]]:
            k += 1
        if 0 < k <= 2 and k < n:
            span = [words[i] for i in idx[:k]]
            dur = max(w["end"] for w in span) - min(w["start"] for w in span)
            body = labels[idx[k]]
            if (dur < 0.8 and not _independent_turn(words, min(idx[:k]), max(idx[:k]))
                    and labels.count(body) >= n * 0.6):
                for i in idx[:k]:
                    labels[i] = body
    return labels


PHRASE_GAP = 0.3         # 単語間がこれ以上空いたら別のまとまり
KEEP_MINOR_RUN_SEC = 1.5  # まとまりの中でもこれ以上続く別話者は本当の交代とみなして残す


def _vote_phrase_speakers(words: list[dict], labels: list[str]) -> list[str]:
    """話者を「句読点や間で区切ったまとまり」ごとに多数決で決める。
    単語ごとに決めると、話者の境目が語の途中に来て「こから出て／るんですか？」のように
    文が割れるため。まとまりの中で長く続く別話者（重なった発言など）だけは残す。"""
    labels = list(labels)
    n = len(words)
    start = 0
    for i in range(n):
        last = i == n - 1
        if not last:
            ends = (words[i]["word"].rstrip()[-1:] in SPLIT_PUNCT
                    or (labels[i] == "不明") != (labels[i + 1] == "不明"))
            if not ends and words[i + 1]["start"] - words[i]["end"] < PHRASE_GAP:
                continue
        span = range(start, i + 1)
        start = i + 1
        if len({labels[k] for k in span}) < 2:
            continue
        runs, k = [], span[0]
        while k <= span[-1]:
            j = k
            while j + 1 <= span[-1] and labels[j + 1] == labels[k]:
                j += 1
            runs.append((k, j, words[j]["end"] - words[k]["start"]))
            k = j + 1
        dur = {}
        for a, b, d in runs:
            dur[labels[a]] = dur.get(labels[a], 0.0) + d
        major = max(dur, key=dur.get)
        for a, b, d in runs:
            if labels[a] != major and d < KEEP_MINOR_RUN_SEC and not _independent_turn(words, a, b):
                for k in range(a, b + 1):
                    labels[k] = major
    return labels


# 「一番」「一緒」の「一」が長音「ー」になる誤認識。前がかな・カタカナなら本物の伸ばし棒なので触らない
_ICHI_RE = re.compile(r"(?<![ぁ-ゖァ-ヺーｦ-ﾟa-zA-Zａ-ｚＡ-Ｚ])ー(?=[番緒応旦度回部方般斉括覧貫致切体瞬員式周層環同列連気杯歩段通人つ個件本枚点位種名時日年月週])")
# 伸ばし棒の後にはまず来ない字（「けどー番」「がー緒に」）。前がひらがなでも「一」に直す
_ICHI_STRONG_RE = re.compile(r"(?<![ァ-ヺーｦ-ﾟ])ー(?=[番緒応旦般斉括覧貫瞬])")


def fix_ichi(text: str) -> str:
    return _ICHI_STRONG_RE.sub("一", _ICHI_RE.sub("一", text or ""))


def _marked_text(words: list[dict], threshold: float) -> str:
    parts, in_red = [], False
    for w in words:
        low = w.get("prob", 1.0) < threshold or bool(w.get("recovered") or w.get("original_word"))
        if low and not in_red:
            parts.append(RED_OPEN)
            in_red = True
        elif not low and in_red:
            parts.append(RED_CLOSE)
            in_red = False
        parts.append(w["word"])
    if in_red:
        parts.append(RED_CLOSE)
    text = "".join(parts).strip()
    # 空の赤spanを除去
    return text.replace(RED_OPEN + RED_CLOSE, "")


def strip_marks(text: str) -> str:
    return RED_RE.sub(r"\1", text or "")


def _finish(utt: dict, threshold: float) -> dict:
    words = utt["words"]
    utt["start"] = words[0]["start"]
    utt["end"] = words[-1]["end"]
    utt["text"] = "".join(w["word"] for w in words).strip()
    utt["marked"] = _marked_text(words, threshold)
    return utt


def _split_uncertain_replies(words, labels, original, spans):
    """声の割当てが一人に潰れた短いやりとりを分ける。返答者の名前は推測しない。"""
    if len(set(original) - {"", "不明"}) < 2:
        return

    def phrase(a, b):
        return "".join(w["word"] for w in words[a:b]).strip()

    def gap(k):
        return words[k]["start"] - words[k - 1]["end"] if k < len(words) else float("inf")

    def separate(a, b, check_until):
        if (a and labels[a] and words[b - 1]["end"] - words[a]["start"] <= 1.8
                and all(labels[k] == original[k] == labels[a] for k in range(a - 1, check_until))):
            labels[a:b] = ["不明"] * (b - a)

    for i, j in spans:
        if not i or labels[i - 1] != labels[i]:
            continue
        head = phrase(i, j).rstrip(SPLIT_PUNCT)
        if head not in ("はい", "そうなんですね"):
            continue
        before = phrase(max(0, i - 18), i)
        # 「入ってないです。／入ってない。／はい。」のような短い復唱。
        # 最初の発言と「はい」は同じ話者のまま、間の復唱だけを分ける。
        if head == "はい" and gap(i) <= .2 and gap(j) >= .5 and before.endswith("。"):
            prior, _, echo = before[:-1].rpartition("。")
            if (4 <= len(echo) <= 10 and echo.endswith(("ない", "ません"))
                    and prior.endswith(echo + "です")):
                k = i - 1
                while k > 0 and len(phrase(k, i)) < len(echo) + 1:
                    k -= 1
                if phrase(k, i) == echo + "。" and k and gap(k) <= .35:
                    separate(k, i, j)
                    continue
        # 説明・依頼に対する複合応答と、質問の対象をそのまま繰り返す回答。
        if j == len(words) or gap(j) > .15:
            continue
        for k in range(j + 1, min(len(words), j + 8) + 1):
            if gap(k - 1) > .22 or words[k - 1]["end"] - words[i]["start"] > 1.8:
                break
            reply = phrase(j, k).rstrip(SPLIT_PUNCT)
            if reply in ("分かりました", "わかりました", "承知しました"):
                # 説明の語尾と重なった「はい」が前の人、後半だけが別人になる場合。
                # 二人の返答が続く可能性のある間や、後続の説明がある場合はまとめない。
                if (head == "はい" and gap(j) <= .08 and gap(k) >= .65
                        and words[k - 1]["end"] - words[i]["start"] <= .85
                        and before.rstrip(SPLIT_PUNCT).endswith(("ます", "ください"))
                        and labels[j] != labels[i] and all(labels[t] == labels[j] for t in range(j, k))):
                    labels[i:k] = ["不明"] * (k - i)
                    break
                if ((head == "そうなんですね" and gap(i) >= .15)
                        or (gap(k) >= .65 and before.rstrip(SPLIT_PUNCT).endswith(
                            ("ですけど", "ますけど", "ます", "ください", "ですか", "ませんか")))):
                    separate(i, k, k)
                break
            if head != "はい" or gap(k) < .5:
                continue
            answer = re.fullmatch(r"(.{2,8})です(?:ね)?", reply)
            if ((reply == "ありがとうございます" and before.rstrip(SPLIT_PUNCT).endswith("お願いします"))
                    or (answer and before.rstrip(SPLIT_PUNCT).endswith(answer[1] + "ですか"))):
                separate(i, k, k)
                break


def build_utterances(segments: list[dict], word_speakers: dict | None,
                     threshold: float = 0.5) -> list[dict]:
    """Whisperセグメント（＋単語ごとの話者）→ 発話リスト"""
    # 全単語を一列に並べる（単語情報の無いセグメントは疑似単語1個にする）
    flat_words, flat_labels, original_labels = [], [], []
    for si, seg in enumerate(segments):
        words = seg.get("words") or [{
            "start": seg["start"], "end": seg["end"], "word": seg.get("text", ""), "prob": 1.0,
        }]
        labels = (word_speakers or {}).get(si) or [""] * len(words)
        if len(labels) != len(words):
            labels = [labels[0]] * len(words)
        if word_speakers:
            original_labels.extend(lab for w, lab in zip(words, labels) if w.get("word"))
            labels = _snap_segment_edges(words, labels)
        for w, lab in zip(words, labels):
            if not w.get("word"):
                continue
            flat_words.append(dict(w, seg=si))
            flat_labels.append(lab)

    if not flat_words:
        return []
    glue_word_heads(flat_words, flat_labels)
    if word_speakers:
        flat_labels = _smooth_word_speakers(flat_words, flat_labels)
        flat_labels = _vote_phrase_speakers(flat_words, flat_labels)
        # 文末と返事が同じセグメントに入った場合も、返事の途中で話者を切らない。
        spans = list(response_spans(flat_words))
        for start, end in spans:
            speaker = original_labels[start]
            if speaker and all(v == speaker for v in original_labels[start:end]):
                flat_labels[start:end] = [speaker] * (end - start)
                if speaker == "不明":
                    # 複数の挨拶が重なっても、直前の一人分の挨拶は独立させる。
                    k = start
                    while k and start - k < 9 and flat_words[k - 1]["seg"] == flat_words[start - 1]["seg"]:
                        k -= 1
                    if (k < start and len(set(original_labels[k:start])) == 1
                            and "".join(w["word"] for w in flat_words[k:start]).endswith("お願いいたします")):
                        flat_labels[k:start] = original_labels[k:start]
                    continue
                # 「はい、ございますね」全体が声紋照合済みでも、長い次の文の
                # 多数決が後半だけを奪うことがある。同じ認識区間の末尾まで保護する。
                if (flat_words[start]["word"].strip().rstrip(SPLIT_PUNCT) == "はい"
                        and end < len(flat_words) and flat_words[end]["start"] - flat_words[end - 1]["end"] <= 1.2):
                    for stop in range(end + 1, min(end + 5, len(flat_words)) + 1):
                        if flat_words[stop - 1]["seg"] != flat_words[start]["seg"] or original_labels[stop - 1] != speaker:
                            break
                        follow = "".join(w["word"] for w in flat_words[end:stop]).rstrip(SPLIT_PUNCT)
                        if follow in ("ありますね", "ございますね", "できますね", "そうです"):
                            flat_labels[end:stop] = [speaker] * (stop - end)
                            break
                # 「分｜か｜ります、はい」のように語末だけが次の返事の人に
                # 残っていたら、短く割れた「分かります」全体の声を尊重する。
                if start and flat_labels[start - 1] != speaker == original_labels[start - 1]:
                    # 返事と同じ声で連続した短い復唱も切り離さない。
                    tail = "".join(w["word"] for w in flat_words[max(0, start - 8):start])
                    match = re.search(r"(?:確かに(?:確かに)?|そうですよね)[、，,]?$", tail)
                    if match:
                        k, length = start, 0
                        while k and length < len(match[0]):
                            k -= 1
                            length += len(flat_words[k]["word"])
                        if (length == len(match[0]) and flat_words[start]["start"] - flat_words[k]["start"] <= 1.2
                                and flat_words[start]["start"] - flat_words[start - 1]["end"] < .15
                                and all(v == speaker for v in original_labels[k:start])):
                            flat_labels[k:start] = [speaker] * (start - k)
                    # 「〜じゃん／現状は、はい」など、短い話し始めが多数決で前の人に戻った場合。
                    k = start
                    while k and original_labels[k - 1] == speaker and flat_words[k - 1]["seg"] == flat_words[start]["seg"]:
                        k -= 1
                    if (k and 2 <= start - k <= 5 and original_labels[k - 1] != speaker
                            and .4 <= flat_words[start]["start"] - flat_words[k]["start"] <= 1.2
                            and re.fullmatch(r"[一-鿿]{2,4}は[、,]?", "".join(w["word"] for w in flat_words[k:start]))
                            and re.search(r"(じゃん|ですよね|ですか)[、。？?]?$",
                                          "".join(w["word"] for w in flat_words[max(0, k - 5):k]))):
                        flat_labels[k:start] = [speaker] * (start - k)
                    tail = "".join(w["word"] for w in flat_words[max(0, start - 6):start])
                    match = re.search(r"(?:分かります|わかります|分かりました|わかりました)[、,，]$", tail)
                    if match:
                        k, length = start, 0
                        while k and length < len(match[0]):
                            k -= 1
                            length += len(flat_words[k]["word"])
                        if (length == len(match[0]) and flat_words[start - 1]["end"] - flat_words[k]["start"] <= 1.
                                and flat_words[start]["start"] - flat_words[start - 1]["end"] < .22):
                            flat_labels[k:start] = [speaker] * (start - k)
                # 返事の直前にある「〜と思います」「〜ですかね」まで返答者に
                # 吸収されたときは、直前の複数語が同じ話者ならその境界を戻す。
                if start >= 2 and original_labels[start - 1] == original_labels[start - 2] != speaker:
                    tail = "".join(w["word"] for w in flat_words[max(0, start - 4):start])
                    if _TURN_END.search(tail.rstrip()):
                        k = start - 1
                        while (k >= 0 and original_labels[k] == original_labels[start - 1]
                               and flat_labels[k] == speaker):
                            flat_labels[k] = original_labels[k]
                            k -= 1
        _split_uncertain_replies(flat_words, flat_labels, original_labels, spans)

    utterances = []
    cur = None
    for w, lab in zip(flat_words, flat_labels):
        new_turn = cur is None or lab != cur["speaker"]
        if not new_turn and not word_speakers and w["seg"] != cur["last_seg"]:
            # 話者分離なし: Whisperのセグメント境界で区切る
            new_turn = True
        if not new_turn:
            last = cur["words"][-1]
            long_enough = w["start"] - cur["words"][0]["start"] > MAX_UTTERANCE_SEC
            ends_sentence = last["word"].strip()[-1:] in SENTENCE_END
            if (long_enough and ends_sentence) or w["start"] - last["end"] > 8.0:
                new_turn = True
        if new_turn:
            if cur:
                utterances.append(_finish(cur, threshold))
            cur = {"speaker": lab, "words": []}
        cur["words"].append({k: w[k] for k in ("start", "end", "word", "prob")})
        cur["last_seg"] = w["seg"]
    if cur:
        utterances.append(_finish(cur, threshold))
    for u in utterances:
        u.pop("last_seg", None)
    return [u for u in utterances if u["text"]]


def count_edited(utterances: list[dict], normalize=None) -> int:
    """本文が単語データ（音声認識の結果）と食い違う発言の数＝AI校正・手修正された発言。
    normalize: 自動で掛かる置換（人名の別名・用語の直し）を単語側にも掛ける関数"""
    def clean(s):
        return re.sub(r"[\s、。？！?!，,]", "", s or "")

    norm = normalize or (lambda s: s)
    return sum(1 for u in utterances if u.get("words")
               and not (u.get("recognized_text") and u.get("text") == u["recognized_text"])
               and clean(u.get("text")) != clean(norm("".join(w.get("word", "") for w in u["words"]))))


def relabel_preserving_edits(utterances: list[dict], labels: dict, threshold=0.5) -> list[dict]:
    """修正済み本文は単語から作り直さず、発言内で最も長い話者を付ける。"""
    import copy
    from collections import defaultdict
    result = []
    for i, original in enumerate(utterances):
        speakers = labels.get(i) or [original.get("speaker", "")]
        edited = (original.get("human") or original.get("proofread")
                  or original.get("recognized_text") or count_edited([original]))
        if edited or not original.get("words"):
            u = copy.deepcopy(original)
            weights = defaultdict(float)
            words = original.get("words") or [{"start": u["start"], "end": u["end"]}]
            for j, word in enumerate(words):
                speaker = speakers[j] if j < len(speakers) else speakers[0]
                weights[speaker] += max(0.01, word["end"] - word["start"])
            u["speaker"] = max(weights, key=weights.get)
            u.pop("speaker_inferred", None)
            result.append(u)
        else:
            result.extend(build_utterances([original], {0: speakers}, threshold))
    return result


def reflow(utterances: list[dict], threshold: float = 0.5) -> list[dict]:
    """保存済みの発話を、今の句読点・話者まとめ規則で組み直す（音声の再解析なし）。
    以前の話者は単語ごとのラベルとして引き継ぐ。文字は単語データから作り直すので、
    AI校正・手修正の結果は元に戻る。"""
    from .punctuate import repair_words

    words, labels = [], []
    for u in utterances:
        for w in u.get("words") or []:
            if w.get("word"):
                words.append(dict(w))
                labels.append(u.get("speaker", ""))
    if not words:
        return utterances
    repair_words(words, labels)
    rebuilt = build_utterances([{"start": words[0]["start"], "end": words[-1]["end"], "words": words}],
                              {0: labels} if any(labels) else None, threshold)
    # 旧データなど単語時刻のない発言も残す。
    rebuilt.extend(dict(u) for u in utterances if not u.get("words"))
    return sorted(rebuilt, key=lambda u: u["start"])


# =====================================================================
# フィラー除去
# =====================================================================

# 意味を持たない言いよどみだけを対象にする。「その」「なんか」「まあ」「あの（＋名詞）」
# 「ええ（=はい）」は意味を持つことが多いので残す。
# 直前が同じ母音で終わるかな（「へえー」「じゃあー」など）の時は語の伸ばしとみなして残す
# 直前が漢字なら送り仮名（「考えー」「答えー」）とみなして残す
_NOT_E_ROW = r"(?<![えけげせぜてでねへべぺめれ一-鿿々])"
_NOT_A_ROW = r"(?<![あかがさざただなはばぱまやゃらわ一-鿿々])"
FILLER_RE = re.compile(
    rf"(?:{_NOT_E_ROW}(?:え[ーぇ]+っ?と|えっと"            # えーと / えーっと / えっと
    r"|えー+(?![ーっ]*[！!？?]))"                          # えー（驚きの「えーっ！」は残す）
    r"|ええと|あの[ーぉ]+"                                  # ええと / あのー
    rf"|{_NOT_A_ROW}あ[ーぁ]+(?!いう|いっ|やっ|やる|して|する|なる|なっ)"  # あー（「あーいう」は残す）
    r"|う[ーぅ]+ん|(?<![^\s、。？！?!])ん[ーん]+)"           # うーん / (文頭の)んー
    r"[ーっ]*[、，,]?"
)


def remove_fillers(utterances: list[dict], threshold: float = 0.5) -> tuple[list[dict], int]:
    """「えー」「えーっと」「うーん」などを単語単位で消す（時刻・赤字情報は保つ）。
    フィラーだけの発話は丸ごと消す。Returns: (発話リスト, 消したフィラー数)"""
    removed = 0
    out = []
    for u in utterances:
        words = [dict(w) for w in (u.get("words") or []) if w.get("word")]
        joined = "".join(w["word"] for w in words)
        spans = [m.span() for m in FILLER_RE.finditer(joined)]
        if not spans:
            out.append(u)
            continue
        drop = set()
        for a, b in spans:
            drop.update(range(a, b))
        removed += len(spans)
        pos = 0
        for w in words:
            n = len(w["word"])
            w["word"] = "".join(ch for k, ch in enumerate(w["word"]) if pos + k not in drop)
            pos += n
        words = [w for w in words if w["word"].strip()]
        # 文頭・句読点の直後に残った「、」を掃除
        prev = ""
        for w in words:
            s = w["word"]
            while s[:1] in "、，," and (not prev or prev[-1:] in "、，,。？！?! "):
                s = s[1:]
            w["word"] = s
            prev = (prev + s)[-1:] if s else prev
        words = [w for w in words if w["word"].strip()]
        # 「そうですね、えー。」→「そうですね、。」にならないよう、文末記号・発話末の前の「、」も消す
        for i, w in enumerate(words):
            nxt = words[i + 1]["word"][:1] if i + 1 < len(words) else ""
            if w["word"][-1:] in "、，," and (not nxt or nxt in "。？！?!"):
                w["word"] = w["word"][:-1]
        words = [w for w in words if w["word"].strip()]
        if not words:
            continue
        v = dict(u, words=words)
        _finish(v, threshold)
        if v["text"]:
            out.append(v)
    return out, removed


def count_text(utterances: list[dict], needle: str) -> tuple[int, int]:
    """(含む発言の数, 出現回数)"""
    if not needle:
        return 0, 0
    hits = [u.get("text", "").count(needle) for u in utterances]
    return sum(1 for h in hits if h), sum(hits)


def replace_text(utterances: list[dict], wrong: str, right: str) -> int:
    """全発言の本文で wrong → right に置き換える。変更した発言の数を返す。
    置き換えた発言も引き続きAI校正の対象（手修正扱いにはしない）。赤字の区切りをまたぐ場合は、
    その発言の赤字を解除して本文を正とする。"""
    if not wrong or wrong == right:
        return 0
    changed = 0
    for u in utterances:
        text = u.get("text", "")
        if wrong not in text:
            continue
        new_text = text.replace(wrong, right)
        marked = u.get("marked") or text
        new_marked = marked.replace(wrong, right)
        if strip_marks(new_marked) != new_text:
            new_marked = new_text
        u["text"], u["marked"] = new_text, new_marked.replace(RED_OPEN + RED_CLOSE, "")
        changed += 1
    return changed


def needs_review(u: dict) -> bool:
    """聞き取りが不明瞭（赤字）・話者未確定・AI校正の再確認がある発言か"""
    return u.get("speaker") == "不明" or RED_OPEN in (u.get("marked") or "") or bool(u.get("proofread_pending"))


def next_review_index(utterances: list[dict], after: int) -> int | None:
    """after（0始まり）より後で最初の要確認の発言。無ければ先頭から探す。見つからなければ None"""
    n = len(utterances)
    if not n:
        return None
    for k in range(1, n + 1):
        i = (after + k) % n
        if needs_review(utterances[i]):
            return i
    return None


def rename_speaker(utterances: list[dict], old: str, new: str) -> int:
    n = 0
    for u in utterances:
        if u.get("speaker") == old:
            u["speaker"] = new
            n += 1
    return n


def speaker_stats(utterances: list[dict]) -> list[tuple[str, float, int]]:
    """[(話者, 発話秒数, 発話回数)] を発話時間の多い順に"""
    stats = {}
    for u in utterances:
        sp = u.get("speaker") or ""
        if not sp:
            continue
        sec, cnt = stats.get(sp, (0.0, 0))
        stats[sp] = (sec + max(0.0, u["end"] - u["start"]), cnt + 1)
    return sorted(((k, v[0], v[1]) for k, v in stats.items()), key=lambda x: -x[1])


def speaker_color_map(utterances: list[dict]) -> dict:
    order = []
    for u in utterances:
        sp = u.get("speaker") or ""
        if sp and sp not in order:
            order.append(sp)
    return {sp: SPEAKER_COLORS[i % len(SPEAKER_COLORS)] for i, sp in enumerate(order)}


# =====================================================================
# 1文ずつの行（表示・Markdown共通）
# =====================================================================

SENTENCE_SPLIT = "。？！?!"
MAX_ROW_CHARS = 80  # 句点が無く長く続く発話は読点で区切る


def _char_times(u: dict) -> list[tuple[float, float]]:
    """発話テキスト1文字ごとの (開始, 終了) 時刻"""
    text = u.get("text", "")
    words = _aligned_words(u)
    times = []
    for w in words:
        n = len(w["word"])
        if n == 0:
            continue
        step = (w["end"] - w["start"]) / n
        times += [(w["start"] + step * k, w["start"] + step * (k + 1)) for k in range(n)]
    joined = "".join(w["word"] for w in words)
    lead = len(joined) - len(joined.lstrip())
    times = times[lead:lead + len(text)]
    if len(times) != len(text):  # 念のため: 発話全体で均等割り
        n = max(len(text), 1)
        step = (u["end"] - u["start"]) / n
        times = [(u["start"] + step * k, u["start"] + step * (k + 1)) for k in range(len(text))]
    return times


def _split_points(text: str) -> list[int]:
    """文の区切り位置（区切り文字の直後のindex）"""
    cuts, last = [], 0
    for i, ch in enumerate(text):
        if ch in SENTENCE_SPLIT:
            cuts.append(i + 1)
            last = i + 1
        elif i - last >= MAX_ROW_CHARS and ch in "、，,":
            cuts.append(i + 1)
            last = i + 1
    if not cuts or cuts[-1] != len(text):
        cuts.append(len(text))
    return cuts


def _marked_slices(marked: str, plain_len: int):
    """赤spanを含む文字列について、プレーン文字index → marked内の位置と「赤の中か」を返す"""
    pos, in_red, i = [], [], 0
    red = False
    while i < len(marked):
        if marked.startswith(RED_OPEN, i):
            red = True
            i += len(RED_OPEN)
            continue
        if marked.startswith(RED_CLOSE, i):
            red = False
            i += len(RED_CLOSE)
            continue
        pos.append(i)
        in_red.append(red)
        i += 1
    return pos, in_red


def sentence_rows(utterances: list[dict]) -> list[dict]:
    """発話を1文ずつに区切った行 [{start, end, speaker, text, marked}]"""
    rows = []
    for ui, u in enumerate(utterances, 1):
        text = u.get("text", "")
        if not text.strip():
            continue
        marked = u.get("marked") or text
        times = _char_times(u)
        pos, in_red = _marked_slices(marked, len(text))
        use_marked = len(pos) == len(text)
        start = 0
        for cut in _split_points(text):
            piece = text[start:cut]
            if piece.strip():
                lo = start + (len(piece) - len(piece.lstrip()))
                hi = cut - (len(piece) - len(piece.rstrip()))
                if use_marked and hi > lo:
                    frag = marked[pos[lo]:pos[hi - 1] + 1]
                    if in_red[lo] and not frag.startswith(RED_OPEN):
                        frag = RED_OPEN + frag
                    if frag.count(RED_OPEN) > frag.count(RED_CLOSE):
                        frag += RED_CLOSE
                else:
                    frag = text[lo:hi]
                if rows and not text[lo:hi].strip(SPLIT_PUNCT) \
                        and rows[-1]["speaker"] == u.get("speaker", ""):
                    # 「。」だけの行は作らず前の行に付ける
                    rows[-1]["text"] += text[lo:hi]
                    rows[-1]["marked"] += text[lo:hi]
                    start = cut
                    continue
                rows.append({"start": times[lo][0] if times else u["start"],
                             "end": times[hi - 1][1] if times else u["end"],
                             "speaker": u.get("speaker", ""),
                             "speaker_inferred": bool(u.get("speaker_inferred")),
                             "utterance_index": ui, "review_pending": bool(u.get("proofread_pending")),
                             "text": text[lo:hi], "marked": frag.replace(RED_OPEN + RED_CLOSE, "")})
            start = cut
    return rows


# =====================================================================
# Markdown
# =====================================================================

def _fmt_dur(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}時間{m}分{s}秒" if h else (f"{m}分{s}秒" if m else f"{s}秒")


def render_md(utterances: list[dict], source_name: str = "", duration: float = 0.0,
              meta_line: str = "", plain: bool = False) -> str:
    """plain=True なら赤字タグなし（ダウンロード用の読みやすい版）"""
    lines = []
    if source_name:
        lines.append(f"# 文字起こし: {source_name}")
        lines.append("")
    info = []
    if duration:
        info.append(f"収録時間: {_fmt_dur(duration)}")
    if meta_line:
        info.append(meta_line)
    if info:
        lines.append(" ／ ".join(info))
        lines.append("")

    stats = speaker_stats(utterances)
    if stats:
        total = sum(s[1] for s in stats) or 1.0
        lines.append("| 話者 | 発話時間 | 割合 | 発話数 |")
        lines.append("|---|---|---|---|")
        for sp, sec, cnt in stats:
            lines.append(f"| {sp} | {_fmt_dur(sec)} | {sec / total * 100:.0f}% | {cnt} |")
        lines.append("")

    if not plain:
        lines.append('※ <span style="color:red">赤字</span>は音声が不明瞭で認識の確信度が低い、'
                     "またはAIが文脈から推測した箇所です。")
        lines.append("")

    # 1文ずつ「番号 / 時刻 / 話者: 本文」。Markdownで改行が消えないよう行末に2スペース
    for i, r in enumerate(sentence_rows(utterances), 1):
        lines.append(f"{i}  ")
        lines.append(f"{format_srt_time(r['start'])} --> {format_srt_time(r['end'])}  ")
        speaker = r.get("speaker") or ""
        body = strip_marks(r["marked"]) if plain else r["marked"]
        lines.append(f"**{speaker}:** {body}" if speaker else body)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# =====================================================================
# HTML（アプリ内の見やすい表示）
# =====================================================================

def _escape_keep_red(text: str) -> str:
    po, pc = "\x00RO\x00", "\x00RC\x00"
    t = (text or "").replace(RED_OPEN, po).replace(RED_CLOSE, pc)
    t = html.escape(t)
    return t.replace(po, '<span class="st-red">').replace(pc, "</span>")


VIEW_CSS = """
<style>
.st-wrap{font-family:system-ui,-apple-system,"Segoe UI","Hiragino Sans","Yu Gothic UI",sans-serif;
  line-height:1.75;color:var(--body-text-color,#111)}
.st-stats{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
.st-chip{display:flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;
  background:var(--block-background-fill,#f4f4f5);border:1px solid var(--border-color-primary,#e4e4e7);font-size:13px}
.st-dot{width:10px;height:10px;border-radius:50%;flex:none}
.st-bar{height:6px;border-radius:3px;background:var(--border-color-primary,#e4e4e7);overflow:hidden;width:60px}
.st-bar>i{display:block;height:100%}
.st-list{max-height:640px;overflow-y:auto;padding-right:4px}
.st-u{padding:9px 6px;border-bottom:1px solid var(--border-color-primary,#eee)}
.st-u.st-turn{border-top:2px solid var(--border-color-primary,#ddd)}
.st-no{font-size:12px;color:var(--body-text-color-subdued,#71717a);font-variant-numeric:tabular-nums}
.st-time{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-size:12px;
  color:var(--body-text-color-subdued,#71717a);cursor:pointer;user-select:none;display:inline-block}
.st-time:hover{text-decoration:underline}
.st-time:focus-visible{outline:2px solid currentColor;outline-offset:3px}
button.st-time{background:transparent;border:0;padding:4px 0;text-align:left}
.st-sp{font-weight:700}
.st-text{white-space:pre-wrap;word-break:break-word}
.st-red{color:#dc2626;background:rgba(220,38,38,.08);border-radius:3px}
.st-red{text-decoration:underline dotted;text-underline-offset:3px}
.st-review-bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:10px 0}
.st-review-bar button{padding:8px 14px;border:1px solid var(--border-color-primary,#ccc);border-radius:6px;
  background:var(--background-fill-secondary,#f8fafc);color:inherit;cursor:pointer;font:inherit}
.st-review-bar button:focus-visible,.st-list:focus-visible,.st-u:focus{outline:2px solid #a74608;outline-offset:2px}
.st-review-badge{display:inline-block;margin-left:8px;padding:1px 7px;background:#fffbeb;color:#92400e;
  border:1px solid #d6a85c;border-radius:4px;font-size:12px;font-weight:600}
.st-review-position{font-size:13px}
.st-legend{font-size:12px;color:var(--body-text-color-subdued,#71717a);margin-bottom:8px}
.st-player{width:100%;margin:0 0 10px}
.st-edit-link{margin-left:10px;padding:0 8px;font-size:12px;line-height:20px;border:1px solid var(--border-color-primary,#ccc);
  border-radius:4px;background:var(--background-fill-secondary,#f8fafc);color:inherit;cursor:pointer;font-family:inherit}
.st-edit-link:hover{border-color:#b45309;color:#b45309}

</style>
"""


def render_html(utterances: list[dict], audio_url: str = "") -> str:
    if not utterances:
        return '<div class="st-wrap">文字起こし結果がありません。</div>'
    colors = speaker_color_map(utterances)
    stats = speaker_stats(utterances)
    total = sum(s[1] for s in stats) or 1.0

    out = [VIEW_CSS, '<div class="st-wrap">']
    if audio_url:
        out.append(f'<audio class="st-player" id="st-player" controls preload="metadata" '
                   f'src="{html.escape(audio_url)}"></audio>')
    if stats:
        out.append('<div class="st-stats">')
        for sp, sec, cnt in stats:
            c = colors.get(sp, "#888")
            pct = sec / total * 100
            out.append(
                f'<span class="st-chip"><span class="st-dot" style="background:{c}"></span>'
                f'<b>{html.escape(sp)}</b>{_fmt_dur(sec)}'
                f'<span class="st-bar"><i style="width:{pct:.0f}%;background:{c}"></i></span>'
                f'{pct:.0f}%</span>'
            )
        out.append("</div>")
    rows = sentence_rows(utterances)
    def needs_review(row):
        return row["speaker"] == "不明" or RED_OPEN in row["marked"] or row["review_pending"]

    review_count = sum(needs_review(row) for row in rows)
    if review_count:
        next_js = (
            "var w=this.closest('.st-wrap'),r=w.querySelectorAll('.st-u[data-review=\"true\"]');"
            "var i=(Number(w.dataset.reviewIndex??-1)+1)%r.length;w.dataset.reviewIndex=i;"
            "r[i].scrollIntoView({block:'nearest'});r[i].focus({preventScroll:true});"
            "w.querySelector('.st-review-position').textContent=(i+1)+' / '+r.length+' 箇所';"
        )
        out.append(f'<div class="st-review-bar"><strong>要確認 {review_count}箇所</strong>'
                   f'<button type="button" onclick="{html.escape(next_js, quote=True)}">次の要確認へ</button>'
                   '<span class="st-review-position" role="status" aria-live="polite"></span></div>')
    legend = "「要確認」は聞き取りが不明瞭・AIの推測・校正の再確認がある箇所です。「話者未確定」の名前は発言ごとに修正できます。"
    if audio_url:
        legend += "　・　時刻をクリックするとその位置から再生"
    out.append(f'<div class="st-legend">{legend}</div>')

    out.append('<div class="st-list" tabindex="0" role="region" aria-label="文字起こし本文">')
    seek_js = ("var a=document.getElementById('st-player');"
               "if(a){a.currentTime=%.2f;a.play();}")
    prev = None
    for r in rows:
        sp = r.get("speaker") or ""
        c = colors.get(sp, "#888")
        onclick = f' onclick="{seek_js % r["start"]}"' if audio_url else ""
        turn = " st-turn" if prev is not None and sp != prev else ""
        prev = sp
        review = needs_review(r)
        reason = "AI校正の再確認" if r["review_pending"] else "要確認"
        if sp == "不明":
            reason = "話者未確定" + ("・AI校正の再確認" if r["review_pending"] else "")
        badge = f'<span class="st-review-badge">{reason}</span>' if review else ""
        # 「✎ 修正」で、その発言を「修正」タブの1件ずつの編集欄に開く（番号を window に置いて、
        # 画面外の Gradio ボタン #st-item-pick-btn を押す。ボタン側の js が値を Gradio に渡す）
        pick_js = html.escape(
            f"window.stPickedItem='{r['utterance_index']}|'+Date.now();"
            "var b=document.querySelector('#st-item-pick-btn');"
            "if(b){(b.tagName==='BUTTON'?b:b.querySelector('button')).click();}", quote=True)
        edit_btn = (f'<button type="button" class="st-edit-link" onclick="{pick_js}" '
                    f'aria-label="発言{r["utterance_index"]}を修正">✎ 修正</button>')
        out.append(f'<div class="st-u{turn}" tabindex="-1" role="group" data-review="{str(review).lower()}" '
                   f'aria-label="発言{r["utterance_index"]}{" 要確認" if review else ""}">'
                   f'<div class="st-no">発言 {r["utterance_index"]}{badge}{edit_btn}</div>')
        tag = "button" if audio_url else "div"
        attrs = f' type="button" aria-label="{format_hms(r["start"])}から再生"' if audio_url else ""
        out.append(f'<{tag} class="st-time"{attrs}{onclick}>{format_srt_time(r["start"])} --&gt; '
                   f'{format_srt_time(r["end"])}</{tag}>')
        hint = "（推定）" if r["speaker_inferred"] else ""
        label = f'<span class="st-sp" style="color:{c}">{html.escape(sp)}{hint}:</span> ' if sp else ""
        out.append(f'<div class="st-text">{label}{_escape_keep_red(r["marked"])}</div></div>')
    out.append("</div></div>")
    return "".join(out)


# =====================================================================
# 字幕（SRT / VTT）
# =====================================================================

DEFAULT_SUB_OPTS = {
    "max_chars_line": 20,     # 1行の最大文字数（日本語字幕の目安: 16〜20）
    "max_lines": 2,
    "max_duration": 6.0,      # 1枚の最大表示秒数
    "min_duration": 1.0,      # 1枚の最小表示秒数（読めない速さを防ぐ）
    "pause_split": 0.6,       # この秒数以上の無音で字幕を切り替える
    "speaker_prefix": False,  # 先頭に（話者名）を付ける
    "drop_period": True,      # 字幕慣習に合わせて句点「。」を削除
}


def _visible_len(text: str) -> int:
    return len(text.strip())


def _char_class(ch: str) -> str:
    o = ord(ch)
    if 0x3040 <= o <= 0x309F:
        return "hira"
    if 0x30A0 <= o <= 0x30FF or ch == "ー":
        return "kata"
    if 0x4E00 <= o <= 0x9FFF or ch in "々〆":
        return "kanji"
    if ch.isdigit():
        return "digit"
    if ch.isascii() and ch.isalpha():
        return "alpha"
    return "other"


def _best_split(text: str, max_chars: int, lines: int) -> int:
    """先頭1行の切れ目を選ぶ（残りは lines-1 行に収める前提）"""
    target = len(text) / lines
    rest_cap = max_chars * (lines - 1)
    best, best_score = None, None
    for i in range(1, len(text)):
        head, rest = text[:i].strip(), text[i:].strip()
        if len(head) > max_chars + 4 or len(rest) > rest_cap + 4 * (lines - 1):
            continue
        score = abs(i - target)
        over = max(0, len(head) - max_chars) + max(0, len(rest) - rest_cap)
        score += over * 3
        a, b = text[i - 1], text[i]
        if _char_class(a) == _char_class(b) and _char_class(a) in ("kata", "digit", "alpha"):
            score += 8  # カタカナ語・数字・英単語の途中では切らない
        elif _char_class(a) == _char_class(b) == "kanji":
            score += 3
        elif a in "をはがでにとへもや" and _char_class(b) != "hira":
            score -= 3  # 助詞の後は自然な切れ目
        if b in "　 ":
            score -= 8  # 文の切れ目（句点を消した跡）で改行するのが最も自然
        elif a in SENTENCE_END:
            score -= 10
        elif a in SPLIT_PUNCT:
            score -= 6
        elif a in "　 ":
            score -= 4
        if best_score is None or score < best_score:
            best, best_score = i, score
    return best if best is not None else int(target)


def _wrap_lines(text: str, max_chars: int, max_lines: int) -> str:
    """長い字幕を読点・区切りの良い位置で最大 max_lines 行に改行する"""
    text = text.strip()
    if len(text) <= max_chars or max_lines < 2:
        return text
    lines = min(max_lines, max(2, -(-len(text) // max_chars)))
    i = _best_split(text, max_chars, lines)
    return text[:i].strip() + "\n" + _wrap_lines(text[i:], max_chars, lines - 1)


def _aligned_words(u: dict) -> list[dict]:
    """発話の現在のテキスト（校正・手修正・人名統一後）を、元の単語タイミングに対応付ける。
    テキストが変わっていなければ元の単語をそのまま返す。"""
    import difflib

    text = (u.get("text") or "").strip()
    words = [w for w in (u.get("words") or []) if w.get("word")]
    if not words:
        return [{"start": u["start"], "end": u["end"], "word": text}]
    joined = "".join(w["word"] for w in words)
    if joined.strip() == text:
        return words

    times = []  # 元テキスト1文字ごとの (start, end)
    for w in words:
        n = len(w["word"])
        step = (w["end"] - w["start"]) / n
        times += [(w["start"] + step * k, w["start"] + step * (k + 1)) for k in range(n)]

    new_times = [None] * len(text)
    sm = difflib.SequenceMatcher(None, joined, text, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(j2 - j1):
                new_times[j1 + k] = times[i1 + k]
        elif op in ("replace", "insert"):
            if i2 > i1:
                t0, t1 = times[i1][0], times[i2 - 1][1]
            else:
                t0 = t1 = times[i1 - 1][1] if i1 > 0 else times[0][0]
            span = j2 - j1
            for k in range(span):
                new_times[j1 + k] = (t0 + (t1 - t0) * k / span, t0 + (t1 - t0) * (k + 1) / span)
    return [{"start": a, "end": b, "word": ch} for ch, (a, b) in zip(text, new_times)]


def build_cues(utterances: list[dict], opts: dict | None = None) -> list[dict]:
    """発話 → 字幕キュー [{start, end, speaker, text}]"""
    o = dict(DEFAULT_SUB_OPTS, **(opts or {}))
    max_chars = int(o["max_chars_line"]) * int(o["max_lines"])
    cues = []

    for u in utterances:
        words = _aligned_words(u)
        buf = []

        def flush():
            if not buf:
                return
            text = "".join(w["word"] for w in buf).strip()
            if text:
                cues.append({"start": buf[0]["start"], "end": buf[-1]["end"],
                             "speaker": u.get("speaker", ""), "text": text})
            buf.clear()

        for w in words:
            if buf:
                cur_text = "".join(x["word"] for x in buf)
                too_long = _visible_len(cur_text + w["word"]) > max_chars
                too_slow = w["end"] - buf[0]["start"] > o["max_duration"]
                gap = w["start"] - buf[-1]["end"]
                # 数文字しか溜まっていない所では切らない（「平」「岡です」のような分断を防ぐ）
                paused = gap >= max(o["pause_split"] * 2.5, 1.5) or \
                    (gap >= o["pause_split"] and _visible_len(cur_text) >= 4)
                if too_long or too_slow or paused:
                    # 句読点で切れる位置まで戻せるなら戻す（文の途中で切れにくくする）
                    cut = None
                    if too_long or too_slow:
                        for k in range(len(buf) - 1, 0, -1):
                            if buf[k - 1]["word"].strip()[-1:] in SPLIT_PUNCT:
                                if _visible_len("".join(x["word"] for x in buf[:k])) >= max_chars * 0.4:
                                    cut = k
                                break
                    if cut:
                        rest = buf[cut:]
                        del buf[cut:]
                        flush()
                        buf.extend(rest)
                    else:
                        flush()
            buf.append(w)
            if w["word"].strip()[-1:] in SENTENCE_END and \
                    _visible_len("".join(x["word"] for x in buf)) >= 6:
                flush()
        flush()

    return finalize_cues(_merge_short_cues(cues, o), o)


def _merge_short_cues(cues: list[dict], o: dict) -> list[dict]:
    """表示時間が短すぎる字幕を、同じ話者の隣の字幕とまとめる（読めない速さを防ぐ）"""
    max_chars = int(o["max_chars_line"]) * int(o["max_lines"])
    merged = []
    for c in cues:
        c = dict(c)
        if merged:
            p = merged[-1]
            short = (p["end"] - p["start"] < o["min_duration"]) or \
                (c["end"] - c["start"] < o["min_duration"])
            fits = _visible_len(p["text"] + c["text"]) <= max_chars and \
                c["end"] - p["start"] <= o["max_duration"] * 1.3
            if short and fits and p["speaker"] == c["speaker"] and c["start"] - p["end"] < 1.0:
                sep = "" if p["text"][-1:] in SPLIT_PUNCT else "　"
                p["text"] = p["text"] + sep + c["text"]
                p["end"] = c["end"]
                continue
        merged.append(c)
    return merged


def finalize_cues(cues: list[dict], opts: dict | None = None, add_tail: bool = True) -> list[dict]:
    """表示時間の補正・重なり解消・改行・句点処理（add_tail: 末尾に0.2秒の余韻を足す）"""
    o = dict(DEFAULT_SUB_OPTS, **(opts or {}))
    cues = sorted((dict(c) for c in cues if str(c.get("text", "")).strip()),
                  key=lambda c: c["start"])
    for i, c in enumerate(cues):
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else None
        # 最低表示時間を確保（次の字幕にかぶらない範囲で延長）
        if c["end"] - c["start"] < o["min_duration"]:
            want = c["start"] + o["min_duration"]
            c["end"] = min(want, nxt - 0.05) if nxt is not None else want
        # 少しだけ余韻を持たせる
        tail = c["end"] + (0.2 if add_tail else 0.0)
        c["end"] = min(tail, nxt - 0.05) if nxt is not None else tail
        if c["end"] <= c["start"]:
            c["end"] = c["start"] + 0.3
        text = str(c["text"]).replace("\n", "").strip()
        if o["drop_period"]:
            text = re.sub(r"。(?=.)", "　", text).rstrip("。").strip()
        c["text"] = _wrap_lines(text, int(o["max_chars_line"]), int(o["max_lines"]))
    return cues


def cue_display_text(cue: dict, speaker_prefix: bool) -> str:
    text = cue["text"]
    if speaker_prefix and cue.get("speaker"):
        text = f"（{cue['speaker']}）{text}"
    return text


def cues_to_srt(cues: list[dict], speaker_prefix: bool = False) -> str:
    out = []
    for i, c in enumerate(cues, 1):
        out += [str(i), f"{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}",
                cue_display_text(c, speaker_prefix), ""]
    return "\n".join(out)


def cues_to_vtt(cues: list[dict], speaker_prefix: bool = False) -> str:
    out = ["WEBVTT", ""]
    for c in cues:
        text = cue_display_text(c, False)
        if speaker_prefix and c.get("speaker"):
            text = f"<v {c['speaker']}>{text}"
        out += [f"{format_srt_time(c['start'], '.')} --> {format_srt_time(c['end'], '.')}", text, ""]
    return "\n".join(out)


_TS = r"(?:\d{1,2}:)?\d{1,2}:\d{2}[,.]\d{1,3}"
_SRT_TIME_RE = re.compile(rf"({_TS})\s*-->\s*({_TS})")


def parse_srt(text: str, known_speakers=None) -> list[dict]:
    """SRT/VTT文字列 → キュー（外部字幕の読み込み用）

    先頭の（名前）は known_speakers に含まれる場合だけ話者として扱う（（拍手）等は本文のまま）。"""
    known = set(known_speakers or [])
    cues = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", ""))
    for block in blocks:
        lines = [line for line in block.strip().split("\n") if line.strip()]
        for idx, line in enumerate(lines):
            m = _SRT_TIME_RE.search(line)
            if m:
                body = "\n".join(lines[idx + 1:]).strip()
                speaker = ""
                sm = re.match(r"^[（(]([^）)]{1,20})[）)]", body)
                if sm and sm.group(1) in known and body[sm.end():].strip():
                    speaker, body = sm.group(1), body[sm.end():].strip()
                vm = re.match(r"^<v ([^>]+)>", body)
                if vm:
                    speaker, body = vm.group(1), body[vm.end():].strip()
                if body:
                    cues.append({"start": parse_time(m.group(1)), "end": parse_time(m.group(2)),
                                 "speaker": speaker, "text": body})
                break
    return cues


def validate_cues(cues: list[dict], opts: dict | None = None) -> list[str]:
    """字幕の品質チェック結果（人が読む警告）"""
    o = dict(DEFAULT_SUB_OPTS, **(opts or {}))
    warns = []
    for i, c in enumerate(cues, 1):
        dur = c["end"] - c["start"]
        text = str(c["text"])
        chars = len(text.replace("\n", ""))
        if dur <= 0:
            warns.append(f"#{i}: 終了時刻が開始時刻以前です")
        elif chars / dur > 12:
            warns.append(f"#{i}: 読む速度が速すぎます（{chars / dur:.1f}文字/秒）")
        if any(len(line) > o["max_chars_line"] + 4 for line in text.split("\n")):
            warns.append(f"#{i}: 1行が長すぎます")
        if text.count("\n") + 1 > o["max_lines"]:
            warns.append(f"#{i}: 行数が多すぎます")
        if i < len(cues) and c["end"] > cues[i]["start"] + 1e-3:
            warns.append(f"#{i}: 次の字幕と時間が重なっています")
    return warns
