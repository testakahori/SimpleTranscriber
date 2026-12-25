"""faster-whisper による文字起こし（GPU自動検出・単語タイムスタンプ付き）"""
import copy
import gc
import logging
import re
import time
from bisect import bisect_right
from itertools import groupby

_models = {}  # (name, device) -> WhisperModel

# 表示名 → faster-whisper に渡すモデルID
MODEL_CHOICES = ["auto", "large-v3", "large-v3-turbo", "kotoba-whisper-v2.0", "medium", "small"]

# 速度モード（実会議4分×2の実測。RTX 5060 Ti / large-v3）
#   accurate: 1区間ずつ・ビーム幅5          … 基準（実時間の約2〜3倍速）
#   hybrid:   18秒単位の一括処理＋不確かな区間の逐次再認識（別の試験で評価）
#   balanced: 1区間ずつ・ビーム幅1          … 約2.4倍速・取りこぼし約5%増
#   fast:     16区間まとめて処理(batched)   … 約8倍速・取りこぼし約15%増
SPEED_CHOICES = [("精度優先", "accurate"), ("高速＋再認識", "hybrid"),
                 ("バランス", "balanced"), ("高速", "fast")]
BATCHED_SPEEDS = ("fast", "hybrid")
DECODING_CHOICES = [("抜け・繰り返しを抑える（推奨）", "stable"),
                    ("文脈・用語ヒントを優先（従来方式）", "context")]
MODEL_IDS = {
    "kotoba-whisper-v2.0": "kotoba-tech/kotoba-whisper-v2.0-faster",
}

# Whisperが無音・BGM区間でよく捏造する定型文（日本語YouTube字幕由来）
HALLUCINATION_PATTERNS = [
    r"ご視聴ありがとうございました",
    r"チャンネル登録",
    r"高評価",
    r"字幕(は|を|作成|提供)",
    r"最後まで(ご覧|見て)",
    r"次回もお楽しみに",
    r"^(ん|う|あ)+[。、]?$",
]
_HALLUCINATION_RE = re.compile("|".join(HALLUCINATION_PATTERNS))


PUNCT_PROMPT = "では、会議を始めます。本日の議題は、来月のスケジュールについてです。よろしくお願いします。"


def detect_device() -> tuple[str, str]:
    """(device, compute_type) を返す。CUDAが使えれば float16、無ければ CPU int8。"""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def resolve_model_name(selected: str, device: str) -> str:
    if selected and selected != "auto":
        return selected
    return "large-v3" if device == "cuda" else "small"


def get_model(name: str):
    from faster_whisper import WhisperModel

    device, compute_type = detect_device()
    key = (name, device)
    if key in _models:
        return _models[key]

    model_id = MODEL_IDS.get(name, name)
    try:
        logging.info(f"モデル '{name}' をロード中 (device={device}, compute={compute_type})...")
        model = WhisperModel(model_id, device=device, compute_type=compute_type)
    except Exception as e:
        if device == "cuda":
            logging.warning(f"GPUロードに失敗したためCPUにフォールバックします: {e}")
            model = WhisperModel(model_id, device="cpu", compute_type="int8")
            key = (name, "cpu")
        else:
            raise
    _models[key] = model
    logging.info("モデルのロード完了")
    return model


def unload() -> None:
    """Whisperモデルを解放してVRAMを空ける（後段のLLMにGPUを譲るため）"""
    _models.clear()
    gc.collect()


def resident_model(name):
    """後処理からの再照合用。途中保存からの再開時にWhisperを再ロードしない。"""
    return _models.get((name, "cuda"))


def _unstretch(w: dict) -> dict:
    """文字数に比べて長すぎる単語（直前の無音を取り込んでいる）の開始時刻を後ろへ寄せる。
    一括処理モードで起きやすく、放置すると「間」が消えて句読点・話者割り当てが狂う。"""
    n = max(len(w["word"].strip()), 1)
    if w["end"] - w["start"] > 0.3 * n + 0.8:
        w["start"] = w["end"] - (0.18 * n + 0.3)
    return w


def _is_hallucination(seg) -> bool:
    text = seg.text.strip()
    if not text:
        return True
    # 無音判定が強く、かつ自信の低いセグメント
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
        return True
    # 同じ文字列の繰り返しループ
    if seg.compression_ratio > 2.6:
        return True
    # 定型ハルシネーション: 短い・無音寄り・自信が低い、が揃った時だけ除外
    # （会議で本当に「字幕を入れる」等と話した場合を消さないため）
    if _HALLUCINATION_RE.search(text) and len(text) <= 30 and \
            (seg.no_speech_prob > 0.3 or seg.avg_logprob < -0.7):
        return True
    return False


GAP_RETRY_SEC = 20.0  # 発話検出(VAD)が使えない時: 文字が1つも無い区間がこれ以上続いたらやり直す
MISS_MIN_SEC = 3.0    # 声があるのに文字が無い所がこれ以上あれば、その部分だけやり直す
COVER_PAD_SEC = 1.0   # 単語の前後これだけは文字があるとみなす（単語の時刻のずれ）
# やり直しは数秒の切れ端が数百か所になることがある。1か所ずつは軽く済ませる:
#   温度を変えた再試行は2段まで（既定の6段×ビーム5だと、繰り返しループした所で1か所数十秒かかった）
#   1窓で出す文字数の上限を切れ端の長さに合わせる（「岡田 岡田 岡田…」と延々続けさせない）
GAP_TEMPERATURES = (0.0, 0.4)
GAP_TOKENS_PER_SEC = 14  # 30秒窓で430（Whisperの上限448未満）
MAIN_PASS_SHARE = 0.9  # 進捗バーのうち1回目の文字起こしの割合（残りは抜けのやり直し）
_REPEAT_RE = re.compile(r"(\S{1,8}?)(?:\s*\1){3,}")  # 同じ語が4回以上続く（短い切れ端で起きる捏造）


def _segment_dict(seg, offset: float = 0.0) -> dict:
    words = [_unstretch({"start": float(w.start) + offset, "end": float(w.end) + offset,
                         "word": w.word, "prob": float(w.probability)})
             for w in (seg.words or [])]
    return {"start": float(seg.start) + offset, "end": float(seg.end) + offset,
            "text": seg.text.strip(), "words": words}


def _merge_spans(spans: list, join_sec: float = 0.0) -> list:
    out = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] <= join_sec:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _speech_audio(wav_path):
    """主認識と抜け検査で同じ発話区間を使う。録音全体の再読込・再検出を避ける。"""
    import soundfile as sf
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    samples, rate = sf.read(wav_path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    chunks = get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=500, speech_pad_ms=300),
                                   sampling_rate=rate)
    return samples, rate, chunks


def _batch_speech(info):
    """一括処理が返す16kHzサンプル位置を再利用。形式が異なる版では再検出する。"""
    options = getattr(info, "transcription_options", None)
    chunks = getattr(options, "clip_timestamps", None)
    if not isinstance(chunks, list) or not chunks:
        return None
    try:
        spans = [(c["start"] / 16000, c["end"] / 16000) for c in chunks]
        if (all(0 <= a < b <= info.duration + 0.01 for a, b in spans)
                and all(cur[0] >= prev[1] for prev, cur in zip(spans, spans[1:]))
                and abs(sum(b - a for a, b in spans) - info.duration_after_vad) < .01):
            return spans
    except (AttributeError, TypeError, KeyError):
        pass
    return None


def _main_pass(engine, path, options, reuse_vad):
    """通常の16kHz PCMは発話部分を一度の配列連結で詰め、認識後に元の時刻へ戻す。"""
    if reuse_vad and getattr(getattr(engine, "feature_extractor", None), "sampling_rate", None) == 16000:
        try:
            import numpy as np
            from faster_whisper.transcribe import restore_speech_timestamps
            samples, rate, chunks = _speech_audio(path)
        except (ImportError, OSError, RuntimeError, ValueError):
            logging.warning("発話区間の事前検出が使えないため通常の認識に切り替えます")
        else:
            if rate == 16000 and chunks:
                duration = len(samples) / rate
                speech = [(s["start"] / rate, s["end"] / rate) for s in chunks]
                audio = np.concatenate([samples[s["start"]:s["end"]] for s in chunks])
                del samples
                segments, info = engine.transcribe(audio, **dict(options, vad_filter=False))
                return restore_speech_timestamps(segments, chunks, rate), info, duration, speech
    segments, info = engine.transcribe(path, **options)
    return segments, info, getattr(info, "duration", 0.0), None


def _missed_spans(wav_path: str, segments: list[dict], total: float, speech=None,
                  sensitive=False) -> list[tuple[float, float]]:
    """声がある（VAD）のに文字が1つも付いていない部分 → [(開始, 終了)]。
    VADが使えない時は、文字が GAP_RETRY_SEC 以上続けて無い区間を返す。"""
    pad = 0.4 if sensitive else COVER_PAD_SEC
    minimum = 1.6 if sensitive else MISS_MIN_SEC
    covered = []
    for s in segments:
        spans = [(w["start"], w["end"]) for w in s.get("words") or []] or [(s["start"], s["end"])]
        covered += [(a - pad, b + pad) for a, b in spans]
    covered = _merge_spans(covered)
    try:
        if speech is None:
            audio_, rate, chunks = _speech_audio(wav_path)
            speech = [(t["start"] / rate, t["end"] / rate) for t in chunks]
            del audio_
    except Exception as e:
        logging.warning(f"発話検出に失敗したため、文字の無い長い区間だけを確認します: {e}")
        edges = [-COVER_PAD_SEC] + [x for c in covered for x in c] + [total + COVER_PAD_SEC]
        return [(max(0.0, a), min(total, b)) for a, b in zip(edges[::2], edges[1::2])
                if min(total, b) - max(0.0, a) >= GAP_RETRY_SEC]

    # 声の区間から、文字がある所を引く
    missed = []
    pos = 0
    for s, e in speech:
        t = s
        while pos < len(covered) and covered[pos][1] <= t:
            pos += 1
        for k in range(pos, len(covered)):
            cs, ce = covered[k]
            if cs >= e:
                break
            if cs > t:
                missed.append((t, cs))
            t = max(t, ce)
        if t < e:
            missed.append((t, e))
    # 近い切れ端はまとめて1回でやり直す。声の合計が短い所（咳・相づち）は対象外
    out = []
    pos = 0
    # 単語の両側の空白を結ぶと、既に認識した単語まで再度足してしまう。
    for a, b in _merge_spans(missed, join_sec=min(2.0, 2 * pad - 0.01)):
        voiced = 0.0
        while pos < len(missed) and missed[pos][0] < b:
            ms, me = missed[pos]
            voiced += me - ms
            pos += 1
        b = min(total, b) if total else b
        if voiced >= minimum and b > a:
            out.append((max(0.0, a), b))
    return out


def _with_insertions(segments, additions):
    """長いセグメントの途中に補完語が入る場合も、既存の語を時刻順に保つ。"""
    if not additions:
        return list(segments)
    starts = sorted(s["start"] for s in additions)
    result = list(additions)
    for seg in segments:
        words = seg.get("words") or []
        i = bisect_right(starts, seg["start"])
        if not words or i == len(starts) or starts[i] >= seg["end"]:
            result.append(seg)
            continue
        for _, group in groupby(words, key=lambda w: bisect_right(starts, w["start"])):
            part = list(group)
            result.append(dict(seg, words=part, start=part[0]["start"], end=part[-1]["end"],
                               text="".join(w["word"] for w in part).strip()))
    return sorted(result, key=lambda s: s["start"])


def _fill_gaps(model, wav_path: str, segments: list[dict], total: float, kwargs: dict,
               progress_cb=None, checkpoint_cb=None, resume_state=None, pause_cb=None,
               speech=None, sensitive=False) -> dict:
    """声があるのに文字が無い部分を、前の文脈を使わずにもう一度文字起こしして segments に足す。

    Whisperは「無音らしく自信も低い」30秒窓を黙って飛ばす。前の発言を文脈にしていると、
    文脈が崩れた所から窓を飛ばし続け、実会議（2時間）で38分ぶん丸ごと抜けていた
    （その区間だけを文字起こしすると普通に取れる）。短い抜けも同じ仕組みで起きる。
    Returns: {"dropped": 除外したハルシネーション数, "refilled_sec": 補った区間の長さ,
              "missing_sec": やり直しても文字にならなかった声の長さ}"""
    import soundfile as sf

    pause = pause_cb or (lambda: None)
    pause()
    stats = dict((resume_state or {}).get("stats") or {"dropped": 0, "refilled_sec": 0.0, "missing_sec": 0.0})
    spans = resume_state["spans"] if resume_state else _missed_spans(wav_path, segments, total, speech, sensitive)
    first = resume_state.get("next_index", 0) if resume_state else 0
    if not spans:
        return stats
    rate = sf.info(wav_path).samplerate
    # 人名などのヒントは短い切れ端だと「その名前を繰り返す」捏造を招くので渡さない
    kwargs = {k: v for k, v in kwargs.items() if k not in ("initial_prompt", "hotwords")}
    kwargs.update(condition_on_previous_text=False, temperature=list(GAP_TEMPERATURES))
    added = []

    def save_progress(completed):
        if checkpoint_cb:
            checkpoint_cb({"phase": "recovery", "segments": _with_insertions(segments, added),
                           "duration": total, "processed_sec": total,
                           "completed_spans": completed, "total_spans": len(spans),
                           "recovery": {"spans": spans, "next_index": completed, "stats": dict(stats)}})

    save_progress(first)  # 1窓目の処理前に計画を保存。文字にならなかった窓も再開時に繰り返さない。
    for i in range(first, len(spans)):
        pause()
        a, b = spans[i]
        if progress_cb:
            try:
                progress_cb(i / len(spans), f"聞き取れなかった所をやり直し中... {i + 1}/{len(spans)}か所")
            except Exception:
                pass
        lo = max(0.0, a - 0.5)  # 語頭が切れないよう少し広めに聞かせ、足すのは抜けの中の単語だけ
        audio_, _ = sf.read(wav_path, start=int(lo * rate), stop=int((b + 0.5) * rate), dtype="float32")
        if audio_.ndim > 1:
            audio_ = audio_.mean(axis=1)
        window = min(b + 0.5 - lo, 30.0)
        segs, _ = model.transcribe(audio_, max_new_tokens=int(window * GAP_TOKENS_PER_SEC) + 10, **kwargs)
        n, bad_run, prev = 0, 0, None
        for seg in segs:
            text = seg.text.strip()
            if _is_hallucination(seg) or _REPEAT_RE.search(text) or text == prev:
                stats["dropped"] += 1
                bad_run += 1
                if bad_run >= 2:  # 捏造のループに入った。この切れ端は諦めて次へ（続けても同じ文が出るだけ）
                    break
                continue
            bad_run, prev = 0, text
            d = _segment_dict(seg, lo)
            d["words"] = [dict(w, start=max(a, w["start"]), end=min(b, w["end"]))
                          for w in d["words"] if a <= (w["start"] + w["end"]) / 2 <= b]
            if not d["words"]:
                continue
            if b - a < MISS_MIN_SEC and (_confidence(d["words"]) < 0.7 or seg.no_speech_prob > 0.45):
                continue
            d["start"], d["end"] = d["words"][0]["start"], d["words"][-1]["end"]
            d["text"] = "".join(w["word"] for w in d["words"]).strip()
            added.append(d)
            n += 1
        if n:
            stats["refilled_sec"] += b - a
            logging.warning(f"文字起こしの抜けを補いました: {a:.0f}s〜{b:.0f}s（{n}区間）")
        save_progress(i + 1)
        pause()
    segments[:] = _with_insertions(segments, added)
    remain = _missed_spans(wav_path, segments, total, speech, sensitive)
    stats["missing_sec"] = sum(b - a for a, b in remain)
    if remain:
        logging.warning("やり直しても文字にならなかった声: " +
                        "、".join(f"{a:.0f}s〜{b:.0f}s" for a, b in remain[:20]))
    stats["refilled_sec"] = round(stats["refilled_sec"], 1)
    stats["missing_sec"] = round(stats["missing_sec"], 1)
    return stats


def _confidence(words):
    weights = [max(1, len(w["word"].strip())) for w in words]
    return sum(w["prob"] * n for w, n in zip(words, weights)) / max(1, sum(weights))


def _needs_second_pass(seg):
    """確信度が全体に低いか、不確かな語が連続する区間に絞る。"""
    words = seg["words"]
    duration = seg["end"] - seg["start"]
    return (2 <= duration <= 26 and len(words) >= 3
            and (_confidence(words) < 0.86
                 or any(a["prob"] < 0.5 and b["prob"] < 0.5 for a, b in zip(words, words[1:]))))


def _prefer_retry(old, words, names):
    """別の発言や高確信度の語への変更、数字・人名・否定の変更は採用しない。"""
    import difflib
    from .text_fidelity import correction_changes_facts

    def chars(tokens):
        return [(c, w["prob"]) for w in tokens for c in w["word"] if c not in " 、。！？!?，,　"]

    first, second = chars(old), chars(words)
    a, b = ("".join(c for c, _ in seq) for seq in (first, second))
    if not a or a == b or not 0.9 <= len(b) / len(a) <= 1.2:
        return False
    if correction_changes_facts("".join(w["word"] for w in old), "".join(w["word"] for w in words), names):
        return False
    if _confidence(words) < max(0.8, _confidence(old) + 0.025):
        return False
    diff = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if diff.ratio() < 0.78:
        return False
    for op, i, j, k, end in diff.get_opcodes():
        if op == "equal":
            continue
        # 文字の削除はしない。挿入は低確信度の語の直前・直後だけ。
        source = first[i:j] or first[max(0, i-1):i+1]
        if op == "delete" or min(p for _, p in source) >= 0.6 or min(p for _, p in second[k:end]) < 0.75:
            return False
        if op == "replace" and max(p for _, p in source) >= 0.85:
            return False
    return True


def _relisten(model, wav_path, seg, language, names):
    import soundfile as sf

    start, end = seg["start"], seg["end"]
    with sf.SoundFile(wav_path) as wav:
        rate = wav.samplerate
        offset = wav.seek(max(0, int((start - 0.4) * rate))) / rate
        audio = wav.read(int((end + 0.4 - offset) * rate), dtype="float32")
    candidates, _ = model.transcribe(
        audio, language=language if language != "auto" else None,
        word_timestamps=True, beam_size=5, condition_on_previous_text=False,
        temperature=0.0, max_new_tokens=int((end - start + 1) * GAP_TOKENS_PER_SEC) + 10)
    words = []
    for part in candidates:
        if _is_hallucination(part) or _REPEAT_RE.search(part.text):
            return seg
        for w in _segment_dict(part, offset)["words"]:
            if start <= (w["start"] + w["end"]) / 2 <= end:
                words.append(dict(w, start=max(start, w["start"]), end=min(end, w["end"])))
    if not words or words[0]["start"] > start + 0.8 or words[-1]["end"] < end - 0.8:
        return seg
    if not _prefer_retry(seg["words"], words, names):
        return seg
    return dict(start=words[0]["start"], end=words[-1]["end"], words=words,
                text="".join(w["word"] for w in words).strip())


def resume_boundary(data: dict) -> float:
    """境界の語頭を保護するため2秒戻し、その位置にかかる発言は先頭から聞き直す。"""
    boundary = max(0.0, float(data.get("processed_sec", 0)) - 2.0)
    while True:
        crossings = [s["start"] for s in data.get("segments", []) if s["start"] < boundary < s["end"]]
        if not crossings:
            return boundary
        boundary = min(crossings)


def transcribe(wav_path: str, model_name: str = "auto", language: str = "ja",
               initial_prompt: str = "", hotwords: str = "", duration: float = 0.0,
               progress_cb=None, speed: str = "accurate", decoding: str = "stable",
               checkpoint_cb=None, silence_guard: bool = True, resume: dict | None = None, pause_cb=None) -> dict:
    """文字起こしを実行し、単語レベル確信度付きのセグメント一覧を返す。

    checkpoint_cb: 認識済みの中間結果を同期的に受け取る任意の保存関数。
        呼び出し側で保存頻度を制御する。保存失敗は握りつぶさず呼び出し元へ返す。
    silence_guard: faster-whisper内の無音に囲まれた誤認のスキップ。
        雑音で1秒刻みの再認識が続く場合は無効化できる。VAD・外側の除外は維持。
    resume: 保存済みのセグメント・処理段階・補完計画。主認識中なら境界付近だけ戻して再開する。
    pause_cb: 保存可能な区切りで一時停止の要求を確認する。例外は呼び出し元へ返す。
    Returns:
        {
          "language": str, "duration": float, "elapsed": float,
          "segments": [
            {"start": float, "end": float, "text": str,
             "words": [{"start": float, "end": float, "word": str, "prob": float}]}
          ]
        }
    """
    pause = pause_cb or (lambda: None)
    pause()
    if decoding not in {value for _, value in DECODING_CHOICES}:
        raise ValueError(f"不明な認識方式: {decoding}")
    device, _ = detect_device()
    saved_info = (resume or {}).get("asr_info", {})
    name = saved_info.get("model") or resolve_model_name(model_name, device)
    model = get_model(name)
    pause()

    kwargs = dict(
        beam_size=5,
        best_of=5,
        word_timestamps=True,
        # 雑音で崩れた認識を次の窓へ引き継ぐと、繰り返しや長い抜けが続く。
        # stableでは窓ごとにリセットする。温度の再試行は既定の6段を維持する。
        condition_on_previous_text=decoding == "context",
        # 無音が続く所で捏造された単語をスキップ
        hallucination_silence_threshold=2.0 if silence_guard else None,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=300),
    )
    language = saved_info.get("language") or language
    if language and language != "auto":
        kwargs["language"] = language
    engine = model
    batched = speed in BATCHED_SPEEDS
    if batched:
        # 16区間まとめてGPUに流す。文脈継続・お手本プロンプト・ホットワードは
        # 一括処理だと逆に文字を大きく落とすため使わない（句読点は punctuate.py で補う）
        from faster_whisper import BatchedInferencePipeline
        engine = BatchedInferencePipeline(model=model)
        for k in ("best_of", "condition_on_previous_text", "hallucination_silence_threshold",
                  "vad_parameters"):
            kwargs.pop(k, None)
        kwargs.update(batch_size=16, chunk_length=15)
        if speed == "hybrid":
            # 会話の細かい間を残して文脈を確保し、確信度が低い所だけ逐次認識で見直す。
            kwargs.update(chunk_length=18, vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=300))
    else:
        if speed == "balanced":
            kwargs.update(beam_size=1, best_of=1)
        # 句読点付きのお手本を与えると、Whisperが「、」「。」を付けやすくなる
        kwargs["initial_prompt"] = (PUNCT_PROMPT + (initial_prompt or ""))[:800]
        # hotwordsは全窓に繰り返し入るので、聞き取れない所で人名一覧を捏造しやすい。
        # stableでも最初の窓のinitial_promptは残し、用語の手掛かりを与える。
        if hotwords and decoding == "context":
            kwargs["hotwords"] = hotwords[:500]

    from .audio import asr_tail
    start_time = time.time()
    previous_elapsed = (resume or {}).get("elapsed", 0.0)
    total = duration or (resume or {}).get("duration", 0.0)
    segments = copy.deepcopy((resume or {}).get("segments", []))
    dropped = (resume or {}).get("dropped", 0)
    info_dict = dict(model=name, device=device, language=language, speed=speed,
                     decoding="batched" if batched else decoding,
                     silence_guard=None if batched else silence_guard,
                     rechecked=saved_info.get("rechecked", 0), revised=saved_info.get("revised", 0))

    def emit(snapshot):
        if checkpoint_cb:
            checkpoint_cb({**snapshot, "asr_info": dict(info_dict),
                           "elapsed": previous_elapsed + time.time() - start_time})

    main_done = resume and resume.get("phase") in ("main_complete", "recovery", "postprocess")
    speech = None
    if not main_done:
        if speed == "hybrid":
            from . import people, text_fidelity
            names = text_fidelity.name_map(people.load_people())
        start = resume_boundary(resume) if resume else 0.0
        segments = [s for s in segments if s["end"] <= start]
        with asr_tail(wav_path, start) as (tail, offset):
            pause()
            segments_iter, info, tail_duration, speech = _main_pass(
                engine, tail, kwargs, reuse_vad=not batched and offset == 0)
            if speed == "hybrid" and offset == 0:
                speech = _batch_speech(info)
            pause()
            total = total or tail_duration or 0.0
            info_dict["language"] = getattr(info, "language", language)
            for seg in segments_iter:
                end = min(total, float(seg.end) + offset) if total else float(seg.end) + offset
                if progress_cb and total > 0:
                    try:
                        progress_cb(MAIN_PASS_SHARE * min(end / total, 1.0))
                    except Exception:
                        pass
                if _is_hallucination(seg):
                    dropped += 1
                    logging.info(f"ハルシネーション疑いを除外: [{seg.start + offset:.1f}s] {seg.text.strip()[:40]}")
                else:
                    row = _segment_dict(seg, offset)
                    if speed == "hybrid" and _needs_second_pass(row):
                        pause()
                        revised = _relisten(model, wav_path, row, info_dict["language"], names)
                        info_dict["rechecked"] += 1
                        info_dict["revised"] += int(revised is not row)
                        row = revised
                    segments.append(row)
                emit({"phase": "main", "segments": segments, "duration": total,
                      "processed_sec": end, "dropped": dropped})
                pause()
                logging.info(f"進捗: [{seg.start + offset:.1f}s -> {seg.end + offset:.1f}s]")
        emit({"phase": "main_complete", "segments": segments, "duration": total,
              "processed_sec": total, "dropped": dropped})
    pause()

    retry_kwargs = {k: v for k, v in kwargs.items() if k not in ("batch_size", "chunk_length")}
    fill_cb = None
    if progress_cb:
        def fill_cb(f, desc):
            progress_cb(MAIN_PASS_SHARE + (1 - MAIN_PASS_SHARE) * f, desc)
    fill = _fill_gaps(model, wav_path, segments, total, retry_kwargs,
                      progress_cb=fill_cb, checkpoint_cb=emit if checkpoint_cb else None,
                      resume_state=(resume or {}).get("recovery") if main_done else None, pause_cb=pause,
                      speech=speech, sensitive=speed in ("accurate", "hybrid"))
    dropped += fill["dropped"]

    elapsed = previous_elapsed + time.time() - start_time
    logging.info(f"文字起こし完了 ({elapsed:.1f}秒, model={name}, device={device}, 除外={dropped})")
    return {
        "language": info_dict["language"],
        "duration": total,
        "elapsed": elapsed,
        "model": name,
        "speed": speed,
        "decoding": info_dict["decoding"],
        "silence_guard": info_dict["silence_guard"],
        "rechecked": info_dict["rechecked"],
        "revised": info_dict["revised"],
        "device": device,
        "dropped": dropped,
        "refilled_sec": fill["refilled_sec"],
        "missing_sec": fill["missing_sec"],
        "segments": segments,
    }
