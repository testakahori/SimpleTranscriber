"""日付の食い違いと、声が重なった短い空白だけを既に読み込んだWhisperで聞き直す。"""
import re
from bisect import bisect_left

from . import transcriber, utterances as U


_DATE = re.compile(r"(?<!\d)(1[012]|[1-9])月([1-9]|[12]\d|3[01])日")
_REPLY = re.compile(r"確かに|なるほど|そうですね|そうです|了解です|[分わ]かりました|お願いします|ありがとうございます")


def date_candidates(words):
    """十の位だけ落ちた疑いがある復唱を抽出。月違いの予定の列挙や訂正は触らない。"""
    last = None
    for i in range(len(words) - 3):
        month, unit, day, suffix = words[i:i + 4]
        if unit["word"] != "月" or not re.fullmatch(r"日[、。]?", suffix["word"]):
            continue
        match = _DATE.fullmatch(month["word"].strip() + "月" + day["word"] + "日")
        if not match or (match[1] == "11" and match[2] == "31"):
            continue
        if (last and match[1] in ("1", "2") and last[0] == "1" + match[1] and last[1] == match[2]
                and last[2] >= .9 and month.get("prob", 1) < .45
                and 1 <= month["start"] - last[3] <= 20 and day.get("prob", 0) >= .85):
            link = "".join(w["word"] for w in words[last[4] + 4:i])
            if (re.search(r"ですか|ますか|でしょうか|[?？]", link)
                    and re.search(r"はい|そうです|ございます", link)
                    and not re.search(r"訂正|変更|違|来年|翌年|延期|ではなく|じゃなく|いいえ|別件|それと|あと|月", link)):
                yield month, suffix["end"], last[0] + "月" + last[1] + "日"
        last = match[1], match[2], month.get("prob", 0), month["start"], i


def overlap_candidates(words, tracks):
    """説明者と重なり、文字がない区間に独立した短い声が残るときだけ候補にする。"""
    if not tracks:
        return
    tracks = sorted(tracks)
    starts = [t[0] for t in tracks]
    for i in range(1, len(words)):
        a, b = words[i - 1]["end"], words[i]["start"]
        if not .65 <= b - a <= 2.4:
            continue
        pos = bisect_left(starts, a - .12)
        turns = [(s, e, k) for s, e, k in tracks[pos:bisect_left(starts, b)]
                 if .36 <= e - s <= 1.5 and e <= b + .08 and k not in ("", "不明")]
        if len(turns) != 1:
            continue
        s, e, speaker = turns[0]
        if any(who != speaker and x < a and y >= s + .12
               for x, y, who in tracks[max(0, pos - 4):pos]):
            yield i, a, b, s, e, speaker


def _listen(model, audio, start, end):
    audio.seek(max(0, round(start * 16000)))
    clip = audio.read(round((end - max(0, start)) * 16000), dtype="float32")
    if len(clip) < 6400:
        return "", 0
    parts, _ = model.transcribe(clip, language="ja", beam_size=5, temperature=0,
                                word_timestamps=True, condition_on_previous_text=False, max_new_tokens=96)
    result = []
    for part in parts:
        if transcriber._is_hallucination(part) or part.no_speech_prob > .45:
            return "", 0
        result.extend(part.words or [])
    if not result:
        return "", 0
    return ("".join(w.word for w in result).strip(" 、。？！!?"),
            sum(w.probability for w in result) / len(result))


def _insert(rows, insertions, threshold):
    """補完した返事は説明に連結せず、前後の単語の時刻・声紋学習対象を維持する。"""
    out = []
    for row in rows:
        if not any(id(w) in insertions for w in row["words"]):
            out.append(row)
            continue
        start = 0
        for i, word in enumerate(row["words"]):
            if id(word) in insertions:
                if i > start:
                    out.append(U._finish(dict(row, words=row["words"][start:i]), threshold))
                out.append(insertions[id(word)])
                start = i
        out.append(U._finish(dict(row, words=row["words"][start:]), threshold))
    return out


def review(wav, rows, tracks, model, threshold, pause):
    import soundfile as sf
    words = [w for row in rows for w in row["words"]]
    dates = list(date_candidates(words))
    gaps = list(overlap_candidates(words, tracks))
    if not dates and not gaps:
        return rows, 0, 0
    revised, added = {}, {}
    with sf.SoundFile(wav) as audio:
        if audio.samplerate != 16000 or audio.channels != 1:
            return rows, 0, 0
        # 長時間の録音でも再認識の回数を制限。既存の設定や主認識のビーム幅は変えない。
        for month, end, expected in dates[:4]:
            pause()
            start = month["start"]
            # 語頭が直前の応答に重なっても欠けない長さで、前後の文脈を変えて再認識する。
            for a, b in [(start - 1.45, end + 4), (start - 1.6, end + 5)]:
                heard, score = _listen(model, audio, a, b)
                if score < .7 or _DATE.findall(heard) != _DATE.findall(expected):
                    break
            else:
                revised[id(month)] = "1" + month["word"].strip()
        for i, a, b, s, e, speaker in gaps[:min(8, 1 + int(len(audio) / 16000 // 600))]:
            pause()
            text, score = _listen(model, audio, a - .17, b + .13)
            if score < .80 or not _REPLY.fullmatch(text):
                continue
            nearby = "".join(w["word"] for w in words[max(0, i - 12):i + 12])
            if text in nearby:
                continue
            other, confidence = _listen(model, audio, a - .1, b)
            if other != text or confidence < .8:
                continue
            w = dict(start=max(a, s), end=min(b, e), word=text + "。", prob=min(score, confidence),
                     recovered=True)
            added[id(words[i])] = U._finish(dict(speaker=speaker, words=[w], speaker_inferred=True,
                                                 recovered=True), threshold)
    if revised:
        for row in rows:
            for w in row["words"]:
                if id(w) in revised:
                    w.update(original_word=w["word"], word=revised[id(w)])
            U._finish(row, threshold)
    return _insert(rows, added, threshold) if added else rows, len(revised), len(added)
