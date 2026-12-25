import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 完全ローカルで使うツールなので、gradio / Hugging Face への利用状況の送信を止める
# （起動のたびに外部へ通信していて、ネットワークが遅い時は起動も遅くなっていた）
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# OSの証明書ストアを使う（セキュリティソフトのSSL検査環境でもモデルDLが通るように）
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import datetime
import copy
import html
import json
import logging
import threading
import time
import traceback
from pathlib import Path

import gradio as gr
import httpx

from core import audio, checkpoints, config, diarization, document_status, glossary, llm, minutes, noise_profile, output, people, transcriber
from core import export as export_mod
from core import search as search_mod
from core import utterances as U
from core import job_history, run_control, worker
from core.pipeline import _finalize_text, _plain_md, _save_job as _write_job, _voice_tag, text_normalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

config.ensure_dirs()

FILE_TYPES = [f".{e.lstrip('.')}" for e in audio.SUPPORTED_EXTS]
SPEAKER_COUNT_CHOICES = [("自動", 0)] + [(f"{n}人", n) for n in range(1, 11)]
ITEM_VIEWS = 7   # 1件ずつの修正欄（番号・見出し・再生・前後の発言・話者・本文・開いている発言の記録）
VIEW_COUNT = 9 + 1 + ITEM_VIEWS  # 既存9（本文〜修正表、末尾は注意表示）＋分割用の話者一覧＋修正欄
PROOFREAD_SCOPE_CHOICES = [("すべての発言", "all"), ("要確認の発言だけ（速い）", "review")]


def _save_job(job, action="発言の修正", backup=True):
    try:
        job_history.save(job, _write_job, action, backup)
    except (ValueError, OSError) as e:
        raise gr.Error(f"保存できませんでした: {e}") from e


def _require_saved(state, allow=None):
    dirty = (state or {}).get("_dirty", set())
    if any(kind != allow for kind in dirty):
        raise gr.Error("未保存の編集があります。「修正を保存」「話者名を確定」、または「保存済みの内容に戻す」を先に押してください。")
    if state and not state.get("incomplete"):
        try:
            job_history.ensure_current(state)
        except ValueError as e:
            raise gr.Error(str(e)) from e


def mark_unsaved(state, kind):
    if not state or state.get("incomplete"):
        return state
    state = copy.deepcopy(state)
    state.setdefault("_dirty", set()).add(kind)
    return state


def discard_edits(state):
    if not state:
        raise gr.Error("結果を開いてください。")
    job = _load_job(Path(state["job_dir"]).name)
    if not job:
        raise gr.Error("保存済みの結果を開けませんでした。画面の編集内容は残しています。")
    return ("保存済みの内容に戻しました。", job) + _job_views(job, item=0)


def restore_edits(state, version):
    _require_saved(state)
    if not state or state.get("incomplete"):
        raise gr.Error("完成した結果を開いてください。")
    try:
        job = job_history.restore(state, version, _write_job)
    except (ValueError, OSError) as e:
        raise gr.Error(str(e)) from e
    return ("編集前の本文・話者を復元しました。人物辞書・修正学習・声紋は変更していません。", job) + _job_views(job, item=0)


def open_search_result(rows, state, event: gr.SelectData):
    _require_saved(state)
    table = _rows(rows)
    row = event.index[0] if isinstance(event.index, (tuple, list)) else event.index
    if not isinstance(row, int) or not 0 <= row < len(table):
        raise gr.Error("検索結果の行を選んでください。")
    name, filename = table[row][:2]
    if name not in output.list_editable_jobs():
        raise gr.Error("この結果は本文データのない旧形式です。Word/PDF出力から文書を確認してください。")
    tab = {"議事録.md": "minutes", "要約と考察.md": "insights"}.get(filename, "transcript")
    return open_job(name, state) + (gr.update(selected="transcribe"), gr.update(selected=tab))


def use_reduced_audio(path, state):
    _require_saved(state)
    if not path or not Path(path).is_file():
        raise gr.Error("先にノイズ補正を実行してください。")
    return ([path], False, gr.update(selected="transcribe"),
            "補正音声をセットしました。背景ノイズ除去はOFFです。内容を確認して「文字起こしを開始」を押してください。",
            gr.update(selected="new"))


def document_hint(state, filename):
    if not state:
        return "音声を文字起こしするか、「保存した会議」を開くと作成できます。"
    if state.get("incomplete"):
        return "文字起こしが途中です。「保存した会議」から再開し、全編が完了してから作成してください。"
    if state.get("_dirty"):
        return "未保存の編集があります。「修正」で保存してから作成してください。"
    if not any(u.get("text", "").strip() for u in state.get("utterances", [])):
        return "発言がないため作成できません。元音声と文字起こし結果を確認してください。"
    status = document_status.status(state, filename)
    if status == "stale":
        return "**本文が更新されています。** 最新の内容で作り直してください。ダウンロードは更新前の文書です。"
    if status == "unknown":
        return "この文書の生成元を確認できません。現在の本文から作り直すと、更新状況を確認できます。"
    if status == "current":
        notice = document_status.comparison_notice(state, filename)
        if notice:
            return notice
        return "保存済みの本文から作成した文書です。内容を確認してMarkdownをダウンロードできます。"
    return ("保存済みの本文から作成します。作成後も聞き取り違いや決定事項を確認してください。"
            if filename == "議事録.md" else
            "要約に加え、AIの考察を作成します。考察は発言そのものとは分けて確認してください。")


def document_button(state, filename):
    if state and (Path(state["job_dir"]) / filename).exists():
        return filename.removesuffix(".md") + "を作り直す"
    return filename.removesuffix(".md") + "を作成"


def pause_button_state(request: gr.Request = None):
    status = run_control.status(getattr(request, "session_hash", None))
    return gr.update(interactive=status == "running",
                     value="保存して停止中…" if status == "pausing" else "一時停止して保存")


def workflow_controls(state):
    dirty = (state or {}).get("_dirty", set())
    complete = bool(state and not state.get("incomplete"))
    ready = complete and not dirty
    can_generate = ready and any(u.get("text", "").strip() for u in state.get("utterances", []))
    versions = job_history.choices(state)
    if not state:
        context = "**音声の準備 → 本文の確認・修正 → 議事録の作成**"
    else:
        status = "途中保存・全編未完了" if state.get("incomplete") else "文字起こし完了"
        context = (f"**表示中: {Path(state['job_dir']).name}**  \n"
                   f"{status} ／ 音声 {U.format_hms(state.get('duration', 0))} ／ 発言 {len(state['utterances'])}件")
        if complete:
            pending = sum(bool(u.get("proofread_pending")) for u in state["utterances"])
            context += f" ／ AI校正の再確認 {pending}件" if pending else ""
            context += "  \n本文を聞き直し、「修正」で保存してから議事録や要約を作成してください。"
    return (
        context, "⚠️ 未保存の編集があります。「修正」タブで保存・確定するか、保存済みの内容に戻してください。" if dirty else "",
        gr.update(choices=versions, value=None),
        gr.update(interactive=bool(versions) and ready),  # restore
        gr.update(interactive=complete),  # 競合した古い画面も保存済みの内容へ読み直せる。
        gr.update(interactive=bool(state and state.get("incomplete")) and not dirty),  # resume
        gr.update(interactive=ready and bool(state.get("audio_path")) if state else False),
        gr.update(interactive=ready), gr.update(interactive=can_generate),  # reflow/proofread
        gr.update(interactive=can_generate, value=document_button(state, "議事録.md")),
        gr.update(interactive=can_generate, value=document_button(state, "要約と考察.md")),
        gr.update(interactive=complete and "text" not in dirty),  # assign
        gr.update(interactive=complete and "speakers" not in dirty),  # save text
        gr.update(interactive=complete and "text" not in dirty),  # speaker table
        gr.update(interactive=complete and "speakers" not in dirty),  # edit table
        gr.update(interactive=not dirty, value=Path(state["job_dir"]).name if state else None),
        document_hint(state, "議事録.md"), document_hint(state, "要約と考察.md"),
        gr.update(interactive=complete),  # 本文から修正への移動
        gr.update(interactive=ready and bool(state.get("audio_path")) if state else False),  # 話者を分ける
    )


def preview_noise_sample(source, start, end):
    """見本にする範囲だけを原音から切り出して確認する。"""
    import subprocess
    import tempfile
    if not source:
        raise gr.Error("元音声を選んでください")
    try:
        a, b = noise_profile.seconds(start), noise_profile.seconds(end)
        if not 0.5 <= b - a <= 30:
            raise ValueError("0.5〜30秒の範囲を選んでください")
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        subprocess.run([audio.find_ffmpeg(), "-y", "-ss", str(a), "-i", source, "-t", str(b - a),
                        "-vn", "-ac", "1", "-ar", "16000", tmp.name],
                       capture_output=True, check=True)
        if audio.get_duration(tmp.name) < 0.5:
            raise ValueError("選択した区間が録音の外にあります")
        return tmp.name
    except (ValueError, subprocess.SubprocessError) as e:
        raise gr.Error(str(e)) from e


def apply_noise_sample(source, start, end, strength, progress=gr.Progress()):
    import uuid
    if not source:
        raise gr.Error("元音声を選んでください")
    folder = config.OUTPUT_DIR / (datetime.datetime.now().strftime("noise_profile_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    try:
        result = noise_profile.create_trial(source, start, end, folder, strength / 100,
                                            progress=lambda f: progress(f, desc="ノイズの見本を使って全体を補正中"))
    except (ValueError, audio.AudioError) as e:
        raise gr.Error(str(e)) from e
    return (f"保存しました: `{result['folder']}`。削った音に説明者の言葉があれば、強さを下げてください。",
            str(folder / "reduced.wav"), str(folder / "removed.wav"), str(folder / "reduced.wav"))


def _rows(df) -> list[list]:
    """gr.Dataframe の値（pandas / list）→ list[list]"""
    if df is None:
        return []
    if hasattr(df, "values"):
        return df.values.tolist()
    return [list(r) for r in df]


def _cell(row, i, default=""):
    if len(row) <= i or row[i] is None:
        return default
    v = row[i]
    if isinstance(v, float) and v != v:  # NaN
        return default
    return str(v).strip()




def _file_url(path: str | None) -> str:
    from urllib.parse import quote
    return f"/gradio_api/file={quote(Path(path).as_posix(), safe='/:')}" if path else ""


# =====================================================================
# ジョブ（1ファイル分の結果）の保存・再描画
# =====================================================================



def _load_job(job_name: str) -> dict | None:
    job_dir = output.job_path(job_name)
    try:
        data, saved_revision = job_history.load(job_dir)
    except (ValueError, OSError) as e:
        raise gr.Error("保存済みの本文を読めません。会議フォルダ内の .history に編集前の本文が残っている場合があります。") from e
    if not data:
        partial = output.load_json(job_dir, checkpoints.FILENAME)
        return checkpoints.as_job(job_dir, partial) if partial else None
    preview = job_dir / "audio.m4a"
    return {
        "job_dir": str(job_dir),
        "source": data.get("source", job_name),
        "duration": data.get("duration", 0.0),
        "meta_line": data.get("meta_line", ""),
        "meeting_date": data.get("meeting_date", ""),
        "memo": data.get("memo", ""),
        "utterances": data.get("utterances", []),
        "cluster_embeddings": output.load_json(job_dir, "speaker_clusters.json", {}) or {},
        "audio_path": str(preview) if preview.exists() else None,
        "_revision": saved_revision,
    }


def _read_md(job: dict, name: str) -> str:
    path = Path(job["job_dir"]) / name
    if not path.exists():
        return ""
    # 文書の更新状態はタブ上部の案内にまとめ、本文内で同じ警告を繰り返さない。
    return path.read_text(encoding="utf-8")


def _job_notice(job):
    if job.get("incomplete"):
        return checkpoints.notice(job)
    groups = {"stale": [], "unknown": []}
    for name in document_status.DOCUMENTS:
        status = document_status.status(job, name)
        if status in groups:
            groups[status].append(Path(name).stem)
    notices = []
    if groups["stale"]:
        notices.append("⚠️ 更新前の文書: " + "・".join(groups["stale"]) + "。各タブから作り直せます。")
    if groups["unknown"]:
        notices.append("⚠️ 更新状況を確認できない文書: " + "・".join(groups["unknown"]) + "。各タブで確認してください。")
    return "\n\n".join(notices)






def _download_transcript(job: dict):
    """タグなしの文字起こし.md を渡す（以前のジョブで未作成なら今作る）"""
    job_dir = Path(job["job_dir"])
    if job.get("incomplete"):
        # ワーカーが更新する途中本文は上書きせず、表示中の時点の内容を渡す。
        output.write_text(job_dir, checkpoints.SNAPSHOT_TRANSCRIPT, checkpoints.markdown(job))
        return _download(job, checkpoints.SNAPSHOT_TRANSCRIPT)
    if not (job_dir / "文字起こし.md").exists() and job["utterances"]:
        output.write_text(job_dir, "文字起こし.md", _plain_md(job))
    return _download(job, "文字起こし.md")


def _download(job: dict, name: str):
    path = Path(job["job_dir"]) / name
    state = document_status.status(job, name)
    prefix = {"stale": "⚠️ 更新前: ", "unknown": "⚠️ 更新状況不明: "}.get(state, "📥 ")
    available = path.exists() and (not job.get("incomplete") or name == checkpoints.SNAPSHOT_TRANSCRIPT)
    return gr.update(label=prefix + name, value=str(path) if available else None, interactive=available)


def _speaker_labels(job: dict) -> list[str]:
    labels = []
    for u in job.get("utterances", []):
        sp = u.get("speaker") or ""
        if sp and sp not in labels:
            labels.append(sp)
    return labels


def _speaker_rows(job: dict) -> list[list]:
    """話者名の表: [今の表示, 名前（入力）, 声紋の候補]。候補は登録済み人物との類似度（近い順）"""
    labels = _speaker_labels(job)
    try:
        candidates = diarization.cluster_candidates(job.get("cluster_embeddings") or {}) if job.get("cluster_embeddings") else {}
    except Exception:
        logging.exception("声紋の候補の計算に失敗")
        candidates = {}
    rows = []
    for sp in labels:
        if sp == "不明":
            continue  # 未確定の複数の返事は同一人物とは限らない。発言ごとに修正する。
        hint = "・".join(f"{n} {s:.2f}" for n, s in candidates.get(sp, [])[:3])
        rows.append([sp, "", hint])
    return rows or [["", "", ""]]


def _split_choices(job: dict | None):
    labels = _speaker_labels(job) if job and not job.get("incomplete") else []
    return gr.update(choices=labels, value=labels[0] if labels else None)


# ---------------------------------------------------------------------
# 1件ずつの修正欄（聞きながら直す）
# ---------------------------------------------------------------------

def _item_player_html(audio_path: str | None, start: float, end: float) -> str:
    if not audio_path:
        return '<p class="st-help">この結果には再生用音声がありません。</p>'
    a, b = max(0.0, start - 0.4), end + 0.4
    url = html.escape(_file_url(audio_path), quote=True)
    play = (f"var a=document.getElementById('st-item-audio');if(a){{a.currentTime={a:.2f};a.play();"
            f"a.ontimeupdate=function(){{if(a.currentTime>={b:.2f}){{a.pause();a.ontimeupdate=null;}}}};}}")
    return (f'<div class="st-item-player"><button type="button" class="st-play-btn" '
            f'onclick="{html.escape(play, quote=True)}">▶ この発言を再生（{U.format_hms(start)}〜{U.format_hms(end)}）</button>'
            f'<audio id="st-item-audio" controls preload="metadata" src="{url}#t={a:.2f},{b:.2f}"></audio></div>')


def _item_context_md(utts: list[dict], idx: int) -> str:
    parts = []
    for j in range(max(0, idx - 2), min(len(utts), idx + 3)):
        if j == idx:
            parts.append('<div class="st-ctx st-ctx-here">（ここで修正中の発言）</div>')
            continue
        u = utts[j]
        text = u.get("text", "")
        text = text if len(text) <= 90 else text[:90] + "…"
        parts.append(f'<div class="st-ctx">{j + 1}. <span class="st-time">{U.format_hms(u["start"])}</span> '
                     f'<b>{html.escape(u.get("speaker") or "")}</b> {html.escape(text)}</div>')
    return "".join(parts)


ITEM_BACKUP_INTERVAL_SEC = 600  # 1件ずつの保存は、この間隔で1回だけ編集前の履歴を残す（毎回残すと履歴が数百MBに肥大する）
_item_backup_at: dict = {}


def _item_backup_due(job_dir: str) -> bool:
    now = time.time()
    if now - _item_backup_at.get(job_dir, 0.0) >= ITEM_BACKUP_INTERVAL_SEC:
        _item_backup_at[job_dir] = now
        return True
    return False


def _item_views(job: dict | None, idx: int | None):
    """1件ずつの修正欄の表示値（ITEM_VIEWS 個。末尾は「開いている発言」の記録）。idx は0始まり。None なら空にする"""
    utts = (job or {}).get("utterances") or []
    if not job or job.get("incomplete") or idx is None or not utts:
        return (gr.update(value=None), "本文の「✎ 修正」を押すか、番号を入れて「開く」を押すと、ここで聞きながら直せます。",
                "", "", gr.update(choices=[], value=None), gr.update(value=""), None)
    idx = max(0, min(int(idx), len(utts) - 1))
    u = utts[idx]
    flags = []
    if U.needs_review(u):
        flags.append("🔎 要確認")
    if u.get("speaker_inferred"):
        flags.append("話者は短い応答の声から推定")
    if u.get("human"):
        flags.append("✍️ 手修正済み")
    elif u.get("proofread"):
        flags.append("AI校正済み")
    header = (f"**発言 {idx + 1} / {len(utts)}**　{U.format_hms(u['start'])} → {U.format_hms(u['end'])}"
              + ("　" + "　".join(flags) if flags else ""))
    speakers = _speaker_labels(job)
    cur = u.get("speaker") or ""
    if cur and cur not in speakers:
        speakers.append(cur)
    # 保存・削除は番号欄ではなく、この記録（どの会議の何番を、どの本文で開いたか）に対して行う
    opened = {"job_dir": job["job_dir"], "index": idx, "text": u.get("text", ""), "speaker": cur}
    return (gr.update(value=idx + 1), header, _item_player_html(job.get("audio_path"), u["start"], u["end"]),
            _item_context_md(utts, idx), gr.update(choices=speakers, value=cur or None), gr.update(value=u["text"]),
            opened)


def _item_index(state, number) -> int:
    utts = (state or {}).get("utterances") or []
    try:
        idx = int(float(number)) - 1
    except (TypeError, ValueError, OverflowError):
        raise gr.Error("発言の番号を入力してください。")
    if not 0 <= idx < len(utts):
        raise gr.Error(f"1〜{len(utts)} の番号を入力してください。")
    return idx


def _item_ready(state):
    if not state or not state.get("utterances"):
        raise gr.Error("先に文字起こしを実行するか、「保存した会議」を開いてください。")
    if state.get("incomplete"):
        raise gr.Error("途中保存の結果は編集できません。全編の処理が完了してから修正してください。")


def _item_opened(state, opened) -> int:
    """修正欄に開いている発言の位置（0始まり）。別の会議・開いた後に本文が変わった時は止める"""
    if not opened or not state or opened.get("job_dir") != state.get("job_dir"):
        raise gr.Error("修正欄に発言が開かれていません。本文の「✎ 修正」か、番号を入れて「開く」を押してください。")
    idx = int(opened.get("index", -1))
    utts = state.get("utterances") or []
    if not 0 <= idx < len(utts) or utts[idx].get("text", "") != opened.get("text") \
            or (utts[idx].get("speaker") or "") != (opened.get("speaker") or ""):
        raise gr.Error("表示中の発言は別の操作で更新されています。もう一度「開く」で開き直してください。")
    return idx


def _check_unsaved(opened, text, speaker):
    """修正欄の本文・話者が開いた時から変わっていれば、移動で失わないよう止める"""
    if not opened:
        return
    if (text or "").strip() != (opened.get("text") or "").strip() or (speaker or "") != (opened.get("speaker") or ""):
        raise gr.Error("修正中の内容が保存されていません。「保存」か「保存して次へ」を押すか、内容を元に戻してから移動してください。")


def _current_index(state, number, opened) -> int | None:
    """移動の起点。開いている発言があればそれ、無ければ番号欄"""
    if opened and opened.get("job_dir") == (state or {}).get("job_dir"):
        return int(opened.get("index", 0))
    try:
        return int(float(number)) - 1
    except (TypeError, ValueError, OverflowError):
        return None


def open_item(state, number, opened=None, text=None, speaker=None):
    _item_ready(state)
    _check_unsaved(opened, text, speaker)
    return _item_views(state, _item_index(state, number))


def step_item(state, number, delta, opened=None, text=None, speaker=None):
    _item_ready(state)
    _check_unsaved(opened, text, speaker)
    n = len(state["utterances"])
    cur = _current_index(state, number, opened)
    idx = 0 if cur is None else cur + int(delta)
    return _item_views(state, max(0, min(idx, n - 1)))


def next_review_item(state, number, opened=None, text=None, speaker=None):
    _item_ready(state)
    _check_unsaved(opened, text, speaker)
    cur = _current_index(state, number, opened)
    cur = -1 if cur is None else cur
    nxt = U.next_review_index(state["utterances"], cur)
    if nxt is None:
        gr.Info("要確認の発言はありません。")
        return _item_views(state, max(cur, 0))
    return _item_views(state, nxt)


def pick_item(state, pick, opened=None, text=None, speaker=None):
    """本文の「✎ 修正」から（値は「番号|時刻」）。修正タブに切り替えて開く"""
    if not pick or not state or state.get("incomplete"):
        return (gr.update(),) + tuple(gr.update() for _ in range(ITEM_VIEWS))
    try:
        idx = int(str(pick).split("|")[0]) - 1
    except ValueError:
        return (gr.update(),) + tuple(gr.update() for _ in range(ITEM_VIEWS))
    _check_unsaved(opened, text, speaker)
    return (gr.update(selected="edit"),) + _item_views(state, idx)


def save_item(state, opened, speaker, text, advance):
    """修正欄に開いている1件だけ保存する（修正表の未保存編集があれば先にそちらを片付けてもらう）"""
    _require_saved(state)
    _item_ready(state)
    idx = _item_opened(state, opened)
    job = copy.deepcopy(state)
    u = job["utterances"][idx]
    text = (text or "").strip()
    speaker = (speaker or "").strip()
    if not text:
        raise gr.Error("内容が空です。発言を消す場合は「この発言を削除」を押してください。")
    changed, learned = [], 0
    if text != u["text"]:
        old = u["text"]
        u["text"], u["marked"], u["human"] = text, text, True
        u.pop("proofread_pending", None)
        changed.append("本文")
    if speaker != (u.get("speaker") or ""):
        err = diarization.validate_name(speaker) if speaker else None
        if err:
            raise gr.Error(f"{speaker}: {err}")
        u["speaker"] = speaker
        u.pop("speaker_inferred", None)
        changed.append("話者")
    if changed:
        job.pop("_dirty", None)
        _save_job(job, "発言の修正", backup=_item_backup_due(job["job_dir"]))
        if "本文" in changed:
            try:
                learned = glossary.learn_from_diff(old, text)
            except Exception:
                logging.exception("本文は保存しましたが修正学習に失敗しました")
        msg = f"✅ 発言 {idx + 1} を保存しました（{'・'.join(changed)}）"
        if learned:
            msg += f"。{learned}件の誤認識を学習しました（同じ修正が{glossary.PROMOTE_COUNT}回で自動適用）"
    else:
        msg = f"発言 {idx + 1} は変更がありません。"
    nxt = min(idx + 1, len(job["utterances"]) - 1) if advance else idx
    if advance and idx + 1 >= len(job["utterances"]):
        msg += "　最後の発言です。"
    return (msg, job) + _job_views(job, item=nxt)


def delete_item(state, opened):
    _require_saved(state)
    _item_ready(state)
    idx = _item_opened(state, opened)
    job = copy.deepcopy(state)
    removed = job["utterances"].pop(idx)
    job.pop("_dirty", None)
    _save_job(job, "発言の削除")
    nxt = min(idx, len(job["utterances"]) - 1) if job["utterances"] else None
    return (f"🗑️ 発言 {idx + 1}（{removed.get('text', '')[:30]}…）を削除しました。「編集履歴から復元」で戻せます。",
            job) + _job_views(job, item=nxt)


# ---------------------------------------------------------------------
# 言葉の一括置換（同じ誤変換をまとめて直す）
# ---------------------------------------------------------------------

def preview_replace(state, wrong, right):
    if not state or not state.get("utterances"):
        raise gr.Error("先に文字起こしを実行するか、「保存した会議」を開いてください。")
    wrong = (wrong or "").strip()
    if not wrong:
        return "置き換える言葉（誤）を入力してください。"
    n_utt, n_hits = U.count_text(state["utterances"], wrong)
    if not n_hits:
        return f"「{wrong}」は本文にありません。"
    examples = []
    for i, u in enumerate(state["utterances"]):
        if wrong in u.get("text", ""):
            text = u["text"]
            k = text.find(wrong)
            snippet = text[max(0, k - 18):k + len(wrong) + 18]
            examples.append(f"- 発言 {i + 1}（{U.format_hms(u['start'])}）: …{html.escape(snippet)}…")
            if len(examples) >= 4:
                break
    return (f"「{wrong}」は {n_utt} 件の発言に {n_hits} 回あります"
            + (f"。「{(right or '').strip()}」に置き換えます。" if (right or '').strip() else "。")
            + "\n\n" + "\n".join(examples))


def apply_replace(state, wrong, right, learn, number=None):
    _require_saved(state)
    if not state or not state.get("utterances"):
        raise gr.Error("先に文字起こしを実行するか、「保存した会議」を開いてください。")
    if state.get("incomplete"):
        raise gr.Error(checkpoints.READ_ONLY_NOTICE)
    wrong, right = (wrong or "").strip(), (right or "").strip()
    if not wrong or not right:
        raise gr.Error("「誤」と「正」の両方を入力してください。")
    if wrong == right:
        raise gr.Error("「誤」と「正」が同じです。")
    job = copy.deepcopy(state)
    changed = U.replace_text(job["utterances"], wrong, right)
    if not changed:
        return (f"「{wrong}」は本文にありません。", state) + tuple(gr.update() for _ in range(VIEW_COUNT))
    job.pop("_dirty", None)
    _save_job(job, f"一括置換 {wrong}→{right}")
    msg = f"✅ {changed} 件の発言で「{wrong}」→「{right}」に置き換えて保存しました。"
    if learn:
        try:
            if glossary.learn_pair(wrong, right):
                msg += (f" この修正を学習しました（同じ置換が{glossary.PROMOTE_COUNT}回たまると次回から自動適用。"
                        "用語辞書タブの「学習済み修正」で確認・削除できます）。")
            else:
                msg += " この置換は短すぎる・長すぎる・句読点を含むため、学習はしていません。"
        except Exception:
            logging.exception("一括置換の学習に失敗")
    try:
        item = max(0, min(int(float(number)) - 1, len(job["utterances"]) - 1))
    except (TypeError, ValueError, OverflowError):
        item = 0
    return (msg, job) + _job_views(job, item=item)


# ---------------------------------------------------------------------
# 話者を声紋で分ける（声の似た2人が1人にまとめられた時）
# ---------------------------------------------------------------------

def split_speaker_job(state, speaker, k, progress=gr.Progress()):
    _require_saved(state)
    none = tuple(gr.update() for _ in range(VIEW_COUNT))
    if not state:
        return ("⚠️ 先に文字起こしを実行するか、過去の結果を開いてください。", gr.update()) + none
    if state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + none
    if not speaker:
        return ("⚠️ 分ける話者を選んでください。", gr.update()) + none
    if not diarization.available():
        return ("❌ 話者分離ライブラリが未導入です。", gr.update()) + none
    if not state.get("audio_path") or not Path(state["audio_path"]).exists():
        return ("⚠️ この結果には再生用音声(audio.m4a)が無いため、分けられません。", gr.update()) + none
    job = copy.deepcopy(state)
    settings = config.load_settings()
    llm.unload_ollama(settings)
    progress(0.02, desc="準備中...")
    try:
        result = worker.run("core.pipeline:split_speaker", job["audio_path"], job["utterances"], speaker,
                            int(k or 2), settings, progress=lambda f, d: progress(f, desc=d))
    except Exception as e:
        logging.error(traceback.format_exc())
        return (f"❌ 話者を分けられませんでした: {e}", gr.update()) + none
    for i, label in result["labels"].items():
        job["utterances"][int(i)]["speaker"] = label
    job.pop("_dirty", None)
    _save_job(job, f"話者の分割 {speaker}")
    counts = "、".join(f"{n}（{result['counts'].get(n, 0)}件）" for n in result["names"])
    msg = f"✅ 「{speaker}」を {len(result['names'])} 人に分けました: {counts}"
    sep = result.get("separation", 0.0)
    if sep >= 0.85:
        msg += f"\n\n⚠️ 組同士の声紋の類似度が {sep:.2f} と高く、声がかなり似ています。分け方が不安定な可能性があるので、本文で聞き直して確認してください。"
    else:
        msg += f"\n\n組同士の声紋の類似度: {sep:.2f}（低いほどはっきり別人）"
    hints = []
    for name, cand in result.get("candidates", {}).items():
        if cand:
            hints.append(f"{name} → " + "・".join(f"{n} {s:.2f}" for n, s in cand[:3]))
    if hints:
        msg += "\n\n登録済みの声紋との照合（近い順）: " + "　／　".join(hints)
    msg += "\n\n名前は「話者に名前を付ける」で付け直せます。元に戻すには「編集履歴から復元」。"
    return (msg, job) + _job_views(job, item=0)


def _edit_rows(job: dict) -> list[list]:
    # 表に出した内容を覚えておき、保存時は「人が実際に変えたセル」だけを反映する
    job["_shown"] = [[u.get("speaker", ""), u["text"]] for u in job["utterances"]]
    return [[i + 1, U.format_hms(u["start"]), u.get("speaker", ""), u["text"]]
            for i, u in enumerate(job["utterances"])] or [[1, "", "", ""]]


def _job_views(job: dict, item: int | None = None):
    """結果表示コンポーネント一式の更新値（VIEW_COUNT 個。末尾は注意表示）。
    item: 1件ずつの修正欄に開く発言（0始まり）。None なら修正欄は変えない"""
    if not job.get("incomplete"):
        job.setdefault("_revision", job_history.revision(Path(job["job_dir"])))
    item_views = _item_views(job, item) if item is not None else tuple(gr.update() for _ in range(ITEM_VIEWS))
    return (
        U.render_html(job["utterances"], _file_url(job.get("audio_path"))),
        _read_md(job, "議事録.md") or "まだ議事録はありません。",
        _read_md(job, "要約と考察.md") or "まだ要約と考察はありません。",
        _download_transcript(job),
        _download(job, "議事録.md"),
        _download(job, "要約と考察.md"),
        gr.update(value=_speaker_rows(job), interactive=not job.get("incomplete", False)),
        gr.update(value=_edit_rows(job), interactive=not job.get("incomplete", False)),
        _split_choices(job),
        *item_views,
        _job_notice(job),
    )


# =====================================================================
# メイン処理パイプライン
# =====================================================================







def _write_meta(job: dict, opts: dict, settings: dict) -> None:
    output.write_meta(Path(job["job_dir"]), {
        "source": job["source"],
        "duration_sec": round(job.get("duration", 0.0), 1),
        **job.get("stats", {}),
        "noise_reduction": opts["noise"],
        "asr_eq": opts.get("eq", True),
        "remove_fillers": opts.get("fillers", True),
        "llm_provider": llm.provider_label(settings) if opts["use_llm"] else "なし",
        "speakers": [s[0] for s in U.speaker_stats(job["utterances"])],
        "voiceprint_matched": job.get("matched", {}),
        "proofread": job.get("proofread", ""),
        "errors": job.get("errors", []),
    })


def _recognition_options(model_name, speed, language, num_speakers, noise, eq_on, fillers_on, diarize_on,
                         meeting_date, memo, decoding, silence_guard):
    return {
        "model": model_name, "speed": speed, "language": language, "num_speakers": num_speakers,
        "decoding": decoding, "silence_guard": silence_guard,
        "noise": noise, "eq": eq_on, "fillers": fillers_on, "diarize": diarize_on, "use_llm": False,
        "meeting_date": (meeting_date or "").strip(), "memo": (memo or "").strip(),
    }


def pause_transcription(request: gr.Request):
    if run_control.request_pause(request.session_hash):
        return ("⏳ 一時停止を受け付けました。処理中の区間を終え、最新の途中結果を保存して止めます。"
                "音声準備・モデル読み込み・話者識別中は、その処理が戻るまでお待ちください。")
    return "この画面で実行中の文字起こしはありません。実行待ちの場合は処理開始後に押してください。"


def _run_asr(target, *args, settings, progress, request):
    with run_control.session(request.session_hash if request else None) as pause_file:
        # 前回のLLMがメモリに残っているとWhisperを読み込めないため、先に解放する。
        llm.unload_ollama(settings)
        return worker.run(target, *args, progress=progress, pause_file=pause_file)


def _paused_message(job):
    return (f"⏸ **{job['source']}** の途中結果と再開用音声を保存して一時停止しました。"
            "「途中保存から再開」で続行できます。アプリを閉じた場合も、履歴から開いて再開できます。")


def resume_transcription(state, files, model_name, speed, language, num_speakers, noise, eq_on, fillers_on, diarize_on,
                         meeting_date, memo, decoding="stable", silence_guard=True, current_state=None,
                         progress=gr.Progress(), request: gr.Request = None):
    _require_saved(current_state or state)
    if not state or not state.get("incomplete"):
        return ("⚠️ 履歴から「途中保存」の結果を開いてください。", gr.update()) + \
            tuple(gr.update() for _ in range(VIEW_COUNT)) + (refresh_history(),)
    settings = config.load_settings()
    opts = _recognition_options(model_name, speed, language, num_speakers, noise, eq_on, fillers_on, diarize_on,
                                meeting_date, memo, decoding, silence_guard)
    paths = [f if isinstance(f, str) else f.name for f in files or []]
    job_name = Path(state["job_dir"]).name
    try:
        progress(0, desc="途中保存を確認中...")
        job = _run_asr("core.pipeline:resume_job", state["job_dir"], paths, opts, settings,
                       settings=settings, progress=lambda f, d: progress(f, desc=d), request=request)
        if job.get("incomplete"):
            message = _paused_message(job)
        else:
            _write_meta(job, job["run_options"], settings)
            message = (f"✅ **{job['source']}** の続きを処理し、同じ保存先に完成版を保存しました。"
                       "次は ② 確認・修正で本文と話者名を確認してください。")
    except Exception as e:
        logging.error(traceback.format_exc())
        message = f"⚠️ 再開処理を完了できませんでした: {e}。保存済みの結果は保持しています。"
        job = _load_job(job_name) or state
    return (message, job) + _job_views(job, item=0 if not job.get("incomplete") else None) + (
        gr.update(choices=output.list_editable_jobs(), value=job_name),)


def run_batch(files, model_name, speed, language, num_speakers, noise, eq_on, fillers_on, diarize_on,
              meeting_date, memo, decoding="stable", silence_guard=True, current_state=None,
              progress=gr.Progress(), request: gr.Request = None):
    _require_saved(current_state)
    """① 音声 → 文字起こし（話者識別まで）。AIの校正・議事録は②③で別に行う"""
    if not files:
        return ("⚠️ ファイルを選択してください。", gr.update()) + \
            tuple(gr.update() for _ in range(VIEW_COUNT)) + (gr.update(),)
    settings = config.load_settings()
    opts = _recognition_options(model_name, speed, language, num_speakers, noise, eq_on, fillers_on, diarize_on,
                                meeting_date, memo, decoding, silence_guard)
    paths = [f if isinstance(f, str) else f.name for f in files]
    n = len(paths)

    # Whisper・話者分離は別プロセスで動かす（終わるとVRAMが全部空き、③のLLMが遅くならない）
    jobs, failures = [], []
    paused_job, paused_batch, remaining = None, False, []
    progress(0.0, desc="文字起こしの準備中（モデルを読み込んでいます）...")
    try:
        results = _run_asr("core.pipeline:transcribe_files", paths, opts, settings,
                           settings=settings, progress=lambda f, d: progress(f, desc=d), request=request)
    except Exception as e:
        logging.error(traceback.format_exc())
        results = [{"error": str(e)}]
    for r in results:
        if "job" in r:
            jobs.append(r["job"])
        elif "paused" in r:
            paused_batch, paused_job, remaining = True, r["paused"], r["remaining"]
        else:
            failures.append(f"❌ {r['error']}")

    for job in jobs:
        _write_meta(job, opts, settings)

    lines = [f"### 処理結果（{len(jobs)}/{n} 件成功）"]
    for job in jobs:
        stats = U.speaker_stats(job["utterances"])
        speakers = "、".join(s[0] for s in stats if s[0] != "不明") or "話者分離なし"
        lines.append(f"✅ **{job['source']}** → `output/{Path(job['job_dir']).name}/`  \n"
                     f"　発言 {len(job['utterances'])} 件 ／ 話者: {speakers}")
        pending = sum(count for label, _, count in stats if label == "不明")
        if pending:
            lines.append(f"　話者未確定の発言が{pending}件あります。「次の要確認へ」で個別に確認できます。")
        if job.get("matched"):
            lines.append("　🔊 声紋で自動認識: " + "、".join(
                f"{k}（一致度{v:.2f}）" for k, v in job["matched"].items()))
        if job.get("proofread"):
            lines.append(f"　✍️ {job['proofread']}")
        dropped = job.get("stats", {}).get("hallucinations_dropped", 0)
        if dropped:
            lines.append(f"　🧹 無音・雑音区間の誤認識と思われる {dropped} 箇所を除外しました")
        refilled = job.get("stats", {}).get("asr_refilled_sec", 0)
        missing = job.get("stats", {}).get("asr_missing_sec", 0)
        rechecked = job.get("stats", {}).get("asr_rechecked", 0)
        if rechecked:
            revised = job["stats"]["asr_revised"]
            lines.append(f"　認識の確信度が低い {rechecked} 区間を聞き直し、{revised} 区間で再認識結果を採用しました。")
        if job.get("speaker_refined"):
            lines.append(f"　🧭 声紋照合で {job['speaker_refined']} 区間の話者を見直しました")
        if refilled:
            lines.append(f"　🩹 文字起こしが抜けていた所（計{refilled:.0f}秒）を自動でやり直して補いました")
        if missing >= 10:
            lines.append(f"　⚠️ 声があるのに文字にならなかった所が計{missing:.0f}秒あります"
                         "（雑音・音楽・聞き取れない声の可能性。ログに時刻を出しています）")
        for err in job["errors"]:
            lines.append(f"　⚠️ {err}")
    lines.extend(failures)
    if paused_batch:
        lines.append(_paused_message(paused_job) if paused_job else "⏸ 次のファイルを始める前に一括処理を停止しました。")
        if remaining:
            lines.append("未着手のファイルは、あとで選び直して開始してください: " + "、".join(remaining))
    if failures:
        lines.append("認識済みの途中保存がある場合は「保存した会議」から確認できます。"
                     "アプリを再起動しても残ります。")
    if jobs and not paused_batch:
        lines.append("**次は ② 確認・修正**: 右の文字起こしを見て、話者名と内容を直してください"
                     "（「AI校正を実行」で誤変換をAIに直させることもできます）。"
                     "直し終わったら「議事録」タブの作成ボタン。")
    summary = "\n\n".join(lines)

    if not jobs and not paused_job:
        return (summary, gr.update()) + tuple(gr.update() for _ in range(VIEW_COUNT)) + (refresh_history(),)
    last = paused_job or jobs[-1]
    views = _job_views(last, item=0 if not last.get("incomplete") else None)
    state = {k: v for k, v in last.items() if k not in ("errors", "matched", "stats", "speaker_refined")}
    jobs_list = output.list_editable_jobs()
    return (summary, state) + views + (
        gr.update(choices=jobs_list, value=Path(last["job_dir"]).name),)


def open_job(job_name, state=None):
    _require_saved(state)
    job = _load_job(job_name) if job_name else None
    if not job:
        return ("⚠️ 開けませんでした（古い形式の出力には対応していません）", gr.update()) + \
            tuple(gr.update() for _ in range(VIEW_COUNT))
    return (f"📂 `{job_name}` を開きました", job) + _job_views(job, item=0 if not job.get("incomplete") else None)


def rediarize_job(state, num_speakers, progress=gr.Progress()):
    _require_saved(state)
    """保存済みの文字起こし（単語タイミング）と再生用音声を使って、話者識別だけやり直す"""
    none = tuple(gr.update() for _ in range(VIEW_COUNT))
    if not state:
        return ("⚠️ 先に文字起こしを実行するか、過去の結果を開いてください。", gr.update()) + none
    if state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + none
    if not diarization.available():
        return ("❌ 話者分離ライブラリが未導入です。", gr.update()) + none
    if not state.get("audio_path") or not Path(state["audio_path"]).exists():
        return ("⚠️ この結果には再生用音声(audio.m4a)が無いため、やり直せません。", gr.update()) + none
    job = copy.deepcopy(state)
    settings = config.load_settings()
    llm.unload_ollama(settings)  # GPUを空ける
    progress(0.02, desc="準備中...")
    segments = [{"start": u["start"], "end": u["end"], "text": u["text"],
                 "words": u.get("words") or []} for u in job["utterances"]]
    try:
        word_speakers, cluster_embeddings, matched = worker.run(
            "core.pipeline:rediarize", job["audio_path"], segments, int(num_speakers or 0), settings,
            progress=lambda f, d: progress(f, desc=d))
    except Exception as e:
        logging.error(traceback.format_exc())
        return (f"❌ 話者識別に失敗しました: {e}", gr.update()) + none
    if not word_speakers:
        return ("❌ 話者識別に失敗しました（ログを確認してください）", gr.update()) + none
    threshold = settings.get("postprocess", {}).get("red_threshold", 0.5)
    utts = U.relabel_preserving_edits(job["utterances"], word_speakers, threshold)
    job["utterances"] = utts
    job["cluster_embeddings"] = cluster_embeddings
    _save_job(job, "話者識別のやり直し")
    stats = U.speaker_stats(utts)
    refined = int((matched or {}).pop("_refined", 0) or 0)
    msg = (f"✅ 話者識別をやり直しました: {sum(sp != '不明' for sp, _, _ in stats)}名 ／ 発言 {len(utts)} 件"
           + ("\n\n🔊 声紋で自動認識: " + "、".join(f"{k}（{v:.2f}）" for k, v in matched.items())
              if matched else "")
           + (f"\n\n🧭 声紋照合で {refined} 区間の話者を見直しました" if refined else "")
           + "\n\nAI校正・手修正した本文は保持しました。修正済みの発言内で複数の声がある場合は、長く話した人を割り当てています。"
             "議事録に反映するには「議事録」タブの作成ボタンを押してください。")
    return (msg, job) + _job_views(job, item=0)


def reflow_job(state):
    _require_saved(state)
    """保存済みの結果を、今の句読点・話者まとめ規則で組み直す（GPU不要ですぐ終わる）"""
    none = tuple(gr.update() for _ in range(VIEW_COUNT))
    if not state:
        return ("⚠️ 先に文字起こしを実行するか、過去の結果を開いてください。", gr.update()) + none
    if state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + none
    job = copy.deepcopy(state)
    people_list = people.load_people()
    edited = U.count_edited(job["utterances"], text_normalizer(people_list))
    if edited and not job.get("_reflow_confirm"):
        job["_reflow_confirm"] = True
        return (f"⚠️ この結果は {edited} 件の発言がAI校正または手修正されています。"
                "整え直すと文字は音声認識の結果に戻り、それらの修正は消えます。"
                "\n\nそれでもよければ、もう一度ボタンを押してください"
                "（おすすめ: 先に整え直してから「AI校正を実行」をかける）。",
                job) + none
    job.pop("_reflow_confirm", None)
    settings = config.load_settings()
    threshold = settings.get("postprocess", {}).get("red_threshold", 0.5)
    before = len(U.sentence_rows(job["utterances"]))
    utts = U.reflow(job["utterances"], threshold)
    _finalize_text(utts, people_list)
    from core import meeting_terms
    meeting_terms.correct(utts, people_list)
    job["utterances"] = utts
    _save_job(job, "文の区切りの整形")
    msg = (f"✅ 文の区切り・句読点を整え直しました（{before} 行 → {len(U.sentence_rows(utts))} 行）"
           "\n\n※ 文字は音声認識の結果から作り直しました（AI校正・手修正は反映されていません）。"
           "議事録に反映するには「議事録」タブの作成ボタンを押してください。")
    return (msg, job) + _job_views(job, item=0)


def refresh_history():
    return gr.update(choices=output.list_editable_jobs())


def _learn_voices(job: dict) -> str:
    """声紋の学習（core.pipeline.learn_voices）を別プロセスで行う。失敗しても議事録作成は続ける"""
    if not diarization.available():
        return ""
    slim = {k: job.get(k) for k in ("job_dir", "audio_path", "utterances")}
    try:
        return worker.run("core.pipeline:learn_voices", slim)
    except Exception as e:
        logging.warning(f"声紋の学習に失敗: {e}")
        return ""


def _llm_ready(state):
    """②③の共通チェック。問題があればメッセージを返す"""
    if not state:
        return "⚠️ 先に文字起こしを実行するか、過去の結果を開いてください。"
    if state.get("incomplete"):
        return checkpoints.READ_ONLY_NOTICE
    if not any(u.get("text", "").strip() for u in state.get("utterances", [])):
        return "⚠️ 発言がないためAI処理を開始できません。元音声と認識結果を確認してください。"
    # Whisper・声紋モデルをVRAMから降ろして、LLM(gemma4)にGPUを譲る
    transcriber.unload()
    diarization.unload()
    return ""


def _eta(started: float, frac: float) -> str:
    if frac <= 0.02 or frac >= 1:
        return ""
    rest = (time.time() - started) * (1 - frac) / frac
    if rest >= 3600:
        return f"（残り約{int(rest // 3600)}時間{int(rest % 3600 // 60)}分）"
    return f"（残り約{max(1, int(rest // 60))}分）"


def proofread_job(state, redo, scope="all", progress=gr.Progress()):
    _require_saved(state)
    """② AI校正。校正済み・手修正済みの発言は飛ばすので、途中で止まっても続きから再開できる。
    scope="review" なら要確認（赤字・再確認）の発言だけを校正する（長い会議で速い）"""
    none = tuple(gr.update() for _ in range(VIEW_COUNT))
    err = _llm_ready(state)
    if err:
        return (err, gr.update()) + none
    job = copy.deepcopy(state)
    settings = config.load_settings()
    people_list = people.load_people()

    norm = text_normalizer(people_list)

    def skip(u):
        # 校正済み・手修正済み（本文が音声認識の結果と違う＝以前の版で手で直した分も含む）は触らない
        # AI校正で変更された本文は redo で対象に戻す。旧版の手修正推定は校正印がない場合だけ。
        if scope == "review" and not U.needs_review(u):
            return True
        return bool(u.get("human") or (u.get("proofread") and not redo)
                    or (not u.get("proofread") and not u.get("proofread_pending") and U.count_edited([u], norm)))

    todo = sum(1 for u in job["utterances"] if not skip(u))
    if not todo:
        return ("✅ 対象の発言はすべて校正済みです（最初からやり直す場合は「校正済みもやり直す」にチェック。"
                "要確認以外も校正する場合は「すべての発言」を選択）",
                job) + _job_views(job)
    started = time.time()
    progress(0, desc=f"AI校正の準備中...（対象 {todo} 発言）")
    first_save = True

    def save_chunk():
        nonlocal first_save
        _save_job(job, "AI校正", backup=first_save)
        first_save = False

    try:
        done, changed = minutes.proofread_utterances(
            settings, job["utterances"], skip=skip, on_chunk=save_chunk, memo=job.get("memo", ""),
            progress_cb=lambda f: progress(f, desc=f"AI校正中... {int(f * 100)}%{_eta(started, f)}"))
        msg = f"✅ AI校正が終わりました（{done}発言を確認、{changed}発言を修正）"
    except llm.LLMError as e:
        msg = f"⚠️ AI校正を途中で止めました: {e}\n\nここまでの結果は保存済みです。もう一度押すと続きから再開します。"
    _save_job(job, "AI校正", backup=first_save)
    pending = sum(bool(u.get("proofread_pending")) for u in job["utterances"])
    if pending:
        msg += (f"\n\n⚠️ {pending}発言はAIの回答が欠落・不適切だったため保留しました。"
                "AIの回答は採用せず、文脈で判定できる用語だけ赤字で補正しています。再度「AI校正」を押すと再試行します。")
    notice = llm.pop_fallback_notice()
    if notice:
        msg += f"\n\n⚠️ {notice}"
    msg += "\n\n直し終わったら「議事録」タブの作成ボタンを押してください。"
    return (msg, job) + _job_views(job, item=0)


def _make_doc(state, kind: str, progress, verify=None):
    _require_saved(state)
    none = tuple(gr.update() for _ in range(VIEW_COUNT))
    if state and state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + none
    learned = ""
    if state and kind == "minutes" and config.load_settings()["diarization"].get("auto_learn", True):
        # ②で直した後の話者で学習する（LLMにGPUを譲る前に済ませる）
        progress(0.02, desc="直した話者で声紋を学習中...")
        learned = _learn_voices(state)
    err = _llm_ready(state)
    if err:
        return (err, gr.update()) + none
    job = copy.deepcopy(state)
    settings = config.load_settings()
    if verify is None:
        verify = bool(settings["llm"].get("verify_documents", True))
    source = document_status.inputs(job)
    label, filename, fn = (("議事録", "議事録.md", minutes.generate_minutes) if kind == "minutes"
                           else ("要約と考察", "要約と考察.md", minutes.generate_insights))
    progress(0.1, desc=f"{label}を作成中...（長い会議は区間ごとのメモを作ってからまとめます）")
    verify_note = ""
    report = {"enabled": bool(verify)}
    try:
        md = fn(settings, source["transcript"], source["source"], source["meeting_date"],
                memo=job.get("memo", ""), progress_cb=lambda f, d: progress(0.1 + 0.5 * f, desc=d))
        if not md or not md.strip():
            raise llm.LLMError("AIから本文が返りませんでした。以前の文書は保持しています。")
        if verify:
            # 各項目を根拠の発言と突き合わせて直す。照合に失敗しても下書きは保存する
            try:
                progress(0.65, desc="文字起こしと照合中...")
                peer = document_status.companion(Path(job["job_dir"]), filename, source)
                md, report = minutes.verify_document(
                    settings, source["transcript"], md, memo=job.get("memo", ""),
                    companion=peer,
                    progress_cb=lambda f, d: progress(0.65 + 0.3 * f, desc=d))
                if peer:
                    report["companion_hash"] = document_status.digest(peer)
                if kind == "minutes":
                    report["uncited_followups"] = minutes.uncited_followups(
                        source["transcript"], md, job.get("memo", ""))
                verify_note = "🔎 " + minutes.verify_summary(report)
                report["enabled"] = True
            except Exception as e:
                logging.warning(f"{label}の照合に失敗したため、照合前の文書を保存します: {e}")
                verify_note = f"⚠️ 文字起こしとの照合は完了しませんでした（{e}）。照合前の{label}を保存しています。"
                md = "> 要確認：原文との照合が完了していません。担当者・数値・決定事項を確認してください。\n\n" + md
                report = {"enabled": True, "error": str(e)}
        document_status.save(Path(job["job_dir"]), filename, md, source, verification=report)
        msg = f"✅ {label}を作成して保存しました。内容を確認してMarkdownをダウンロードできます。"
        if verify_note:
            msg += "\n\n" + verify_note
    except (llm.LLMError, OSError) as e:
        msg = f"⚠️ {label}を作れませんでした: {e}"
    notice = llm.pop_fallback_notice()
    if notice:
        msg += f"\n\n⚠️ {notice}"
    if learned:
        msg += f"\n\n{learned}"
    # 他プロセスで編集された場合も生成元との差を正しく警告する。
    job = _load_job(Path(job["job_dir"]).name) or job
    return (msg, job) + _job_views(job)


def make_minutes(state, verify=None, progress=gr.Progress()):
    """③ 今の文字起こし（②で直した後）から、テンプレートに沿った議事録を作る。
    verify: 作成後に各項目を文字起こしと照合して直す（None なら設定 llm.verify_documents）"""
    return _make_doc(state, "minutes", progress, verify)


def make_insights(state, verify=None, progress=gr.Progress()):
    return _make_doc(state, "insights", progress, verify)


# =====================================================================
# 話者の確定・発言の修正（修正は学習される）
# =====================================================================

def assign_speakers(rows, save_voice, state):
    _require_saved(state, allow="speakers")
    if not state:
        return ("⚠️ 先に文字起こしを実行してください。", state) + tuple(gr.update() for _ in range(VIEW_COUNT))
    if state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + tuple(gr.update() for _ in range(VIEW_COUNT))
    job = copy.deepcopy(state)
    embeddings = job.get("cluster_embeddings", {}) or {}
    people_list = people.load_people()
    known_names = {p["display_name"] for p in people_list}
    mapping = {}
    for row in _rows(rows):
        label, new_name = _cell(row, 0), _cell(row, 1)
        if label and new_name and label != new_name:
            err = diarization.validate_name(new_name)
            if err:
                return (f"⚠️ {new_name}: {err}", state) + tuple(gr.update() for _ in range(VIEW_COUNT))
            mapping[label] = new_name
    if not mapping:
        return ("⚠️ 「名前」列に入力してください。", state) + tuple(gr.update() for _ in range(VIEW_COUNT))

    # 一括で置き換える（入れ替え A⇔B や連鎖 A→B→C でも話者が混ざらない）
    for u in job["utterances"]:
        u["speaker"] = mapping.get(u.get("speaker"), u.get("speaker"))
    grouped = {}
    for label, vec in embeddings.items():
        grouped.setdefault(mapping.get(label, label), []).append(vec)
    embeddings = {n: (v[0] if len(v) == 1 else [sum(x) / len(v) for x in zip(*v)])
                  for n, v in grouped.items()}
    done = []
    for label, new_name in mapping.items():
        if new_name not in known_names:
            people_list.append({"display_name": new_name, "aliases": []})
            known_names.add(new_name)
        done.append(f"{label}→{new_name}")
    job["cluster_embeddings"] = embeddings
    job.pop("_dirty", None)
    _save_job(job, "話者名の確定")
    msg = f"✅ 話者を確定しました: {'、'.join(done)}"
    learned = ""
    try:
        people.save_people(people_list)
        if save_voice:
            learned = _learn_voices(job)
        elif diarization.available():
            diarization.forget_job(_voice_tag(job["job_dir"]))
    except Exception:
        logging.exception("話者名は保存しましたが辞書・声紋の更新に失敗しました")
        msg += "\n\n⚠️ 人物辞書・声紋の更新は完了しませんでした。話者名は保存済みです。"
    if learned:
        msg += f"\n\n{learned}"
    msg += "\n\n議事録に反映するには「議事録」タブの作成ボタンを押してください。"
    return (msg, job) + _job_views(job, item=0)


def save_utterance_edits(rows, state):
    _require_saved(state, allow="text")
    if not state:
        return ("⚠️ 先に文字起こしを実行してください。", state) + tuple(gr.update() for _ in range(VIEW_COUNT))
    if state.get("incomplete"):
        return (checkpoints.READ_ONLY_NOTICE, state) + tuple(gr.update() for _ in range(VIEW_COUNT))
    job = copy.deepcopy(state)
    utts = job["utterances"]
    shown = job.get("_shown") or [[u.get("speaker", ""), u["text"]] for u in utts]
    seen, new_utts, learned, changed, corrections = set(), [], 0, 0, []
    for row in _rows(rows):
        try:
            number = float(_cell(row, 0, "0"))
            if not number.is_integer():
                raise ValueError()
            idx = int(number) - 1
        except (ValueError, OverflowError):
            raise gr.Error("行番号が不正です。保存せずに止めました。「保存済みの内容に戻す」で開き直してください。")
        if not (0 <= idx < len(utts)) or idx in seen:
            raise gr.Error("行番号の重複・範囲外を検出したため保存しません。「保存済みの内容に戻す」で開き直してください。")
        seen.add(idx)
        u = dict(utts[idx])
        old_sp, old_text = shown[idx] if idx < len(shown) else (u.get("speaker", ""), u["text"])
        speaker, text = _cell(row, 2), _cell(row, 3)
        if not text:
            changed += 1  # 空にした行は削除扱い
            continue
        if text != old_text:  # 表示していた内容から人が変えた場合のみ
            corrections.append((old_text, text))
            u["text"] = text
            u["marked"] = text  # 人が確認した文は赤字を解除
            u["human"] = True  # AI校正で上書きしない
            u.pop("proofread_pending", None)
            changed += 1
        if speaker != (old_sp or ""):
            u["speaker"] = speaker
            changed += 1
        new_utts.append(u)
    if seen != set(range(len(utts))):
        raise gr.Error("編集表の行が欠けているため保存しません。発言を削除する場合は行を消さず、内容を空にしてください。")
    new_utts.sort(key=lambda u: u["start"])
    job["utterances"] = new_utts
    job.pop("_dirty", None)
    _save_job(job)
    try:
        learned = sum(glossary.learn_from_diff(old, new) for old, new in corrections)
    except Exception:
        logging.exception("本文は保存しましたが修正学習に失敗しました")
        learned = -1
    msg = f"✅ 保存しました（{changed}箇所を変更）"
    if learned > 0:
        msg += f"。{learned}件の言い間違い・誤認識を学習しました（同じ修正が{glossary.PROMOTE_COUNT}回で自動適用）"
    elif learned < 0:
        msg += "。修正学習は失敗しましたが、本文は保存されています。"
    return (msg, job) + _job_views(job, item=0)


# =====================================================================
# 人物・声紋
# =====================================================================

def _voiceprint_rows():
    rows = diarization.list_voiceprints()
    return [[n, c] for n, c in rows] or [["（未登録）", 0]]


def _people_names():
    names = [p["display_name"] for p in people.load_people()]
    for n, _ in diarization.list_voiceprints():
        if n not in names:
            names.append(n)
    return names


def enroll_voice(name, audio_path, file_obj):
    name = (name or "").strip()
    if not name:
        return "⚠️ 名前を入力してください。", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    err = diarization.validate_name(name)
    if err:
        return f"⚠️ {err}", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    src = audio_path or (file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None))
    if not src:
        return "⚠️ 録音するか、音声ファイルをアップロードしてください。", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    if not diarization.available():
        return "❌ 話者分離ライブラリが未導入です。", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    try:
        added, sec = worker.run("core.pipeline:enroll", src, name)
    except Exception as e:
        logging.error(traceback.format_exc())
        return f"❌ 登録に失敗しました: {e}", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    people_list = people.load_people()
    if name not in {p["display_name"] for p in people_list}:
        people_list.append({"display_name": name, "aliases": []})
        people.save_people(people_list)
    total = dict(diarization.list_voiceprints()).get(name, added)
    tip = ""
    if sec < 10:
        tip = "\n\n💡 10秒以上話している音声を追加登録すると認識精度が上がります。"
    msg = (f"✅ **{name}** さんの声紋を登録しました（約{sec:.0f}秒分・{added}サンプル追加／合計{total}）。"
           f"次回の文字起こしから自動で名前が付きます。{tip}")
    return (msg, _voiceprint_rows(), gr.update(choices=_people_names()), people.to_table(),
            None, None)  # 登録に使った音声を消す（次の人に同じ音声を登録してしまう事故防止）


def delete_voice(name):
    if not name:
        return "⚠️ 削除する名前を選んでください。", gr.update(), gr.update()
    ok = diarization.delete_voiceprint(name)
    msg = f"🗑️ {name} さんの声紋を削除しました。" if ok else f"⚠️ {name} さんの声紋は見つかりません。"
    return msg, _voiceprint_rows(), gr.update(choices=_people_names(), value=None)


def test_voice(audio_path, file_obj):
    src = audio_path or (file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None))
    if not src:
        return "⚠️ 音声を録音またはアップロードしてください。"
    if not diarization.list_voiceprints():
        return "⚠️ 声紋がまだ登録されていません。"
    try:
        scores = worker.run("core.pipeline:identify", src)
    except Exception as e:
        return f"❌ 判定に失敗しました: {e}"
    thr = config.load_settings()["diarization"].get("match_similarity", 0.55)
    lines = ["| 人物 | 一致度 | 判定 |", "|---|---|---|"]
    for n, s in scores:
        lines.append(f"| {n} | {s:.3f} | {'✅ 本人と判定' if s >= thr else '—'} |")
    return "\n".join(lines) + f"\n\n判定しきい値: {thr}（設定タブで変更可）"


def save_people_table(rows):
    people.save_people(people.from_table(_rows(rows)))
    return "✅ 人物マスタを保存しました。", gr.update(choices=_people_names())


# =====================================================================
# 検索 / 出力 / 辞書 / 設定
# =====================================================================

def do_search(query):
    rows = search_mod.search_outputs(query)
    if not (query or "").strip():
        return [], "検索する言葉を入力してください。"
    if not rows:
        return [], "一致する結果はありません。言葉を短くするか、別の表記で検索してください。"
    return rows, f"{len(rows)}件見つかりました。行を選ぶと、その会議を開きます。"


def refresh_jobs(state=None):
    jobs = [name for name in output.list_jobs() if output.list_md_files(name)]
    selected = Path(state["job_dir"]).name if state else None
    selected = selected if selected in jobs else None
    files = output.list_md_files(selected) if selected else []
    preferred = "議事録.md" if "議事録.md" in files else (files[0] if files else None)
    return (gr.update(choices=jobs, value=selected), gr.update(choices=files, value=preferred))


def on_job_change(job_name):
    files = output.list_md_files(job_name) if job_name else []
    return gr.update(choices=files, value=files[0] if files else None)


def do_export(job_name, md_name, to_docx, to_pdf):
    if not job_name or not md_name:
        return "⚠️ 出力フォルダとファイルを選択してください。", None
    if not (to_docx or to_pdf):
        return "⚠️ 出力形式（Word / PDF）を選択してください。", None
    md_path = output.job_path(job_name) / md_name
    if not md_path.exists():
        return f"⚠️ ファイルが見つかりません: {md_path}", None
    generated, errors = [], []
    if to_docx:
        try:
            out = md_path.with_suffix(".docx")
            export_mod.md_to_docx(str(md_path), str(out))
            generated.append(str(out))
        except Exception as e:
            errors.append(f"Word出力失敗: {e}")
    if to_pdf:
        try:
            out = md_path.with_suffix(".pdf")
            export_mod.md_to_pdf(str(md_path), str(out))
            generated.append(str(out))
        except Exception as e:
            errors.append(f"PDF出力失敗: {e}")
    msg = "✅ 出力しました: " + ", ".join(Path(g).name for g in generated) if generated else ""
    if errors:
        msg += ("\n" if msg else "") + "\n".join(f"❌ {e}" for e in errors)
    job = _load_job(job_name)
    if job:
        warning = document_status.warning(job, md_name)
        if warning:
            msg = warning + "\n\n" + msg
    return msg, generated or None


def save_glossary_text(text):
    glossary.save_glossary([t for t in (text or "").split("\n") if t.strip()])
    return "✅ 用語辞書を保存しました。次回の文字起こしから認識ヒントに使われます。"


def save_corrections_table(rows):
    corrections = []
    for row in _rows(rows):
        wrong, right = _cell(row, 0), _cell(row, 1)
        if wrong and right:
            try:
                count = int(float(_cell(row, 2, "1")))
            except ValueError:
                count = 1
            corrections.append({"wrong": wrong, "right": right, "count": count})
    glossary.save_corrections(corrections)
    return "✅ 学習済み修正を保存しました。"


def load_corrections_table():
    rows = [[c.get("wrong", ""), c.get("right", ""), c.get("count", 1)]
            for c in glossary.load_corrections()]
    return rows or [["", "", 1]]


def load_context_examples_table():
    return [[e["before"], e["after"], e.get("context", "")]
            for e in glossary.load_context_examples()] or [["", "", ""]]


def save_context_examples_table(rows):
    examples = []
    for row in _rows(rows):
        before, after, context = (_cell(row, i) for i in range(3))
        if not before and not after:
            continue
        if not before or not after or max(len(before), len(after)) > 300 or len(context) > 200:
            raise gr.Error("修正前と修正後を各300文字以内、使う文脈を200文字以内で入力してください。")
        examples.append({"before": before, "after": after, "context": context})
    glossary.save_context_examples(examples)
    return "文脈付きの校正ヒントを保存しました。AI校正で参考にし、自動の一括置換には使いません。"


def ollama_models(url: str) -> list[str]:
    try:
        resp = httpx.get(f"{(url or 'http://localhost:11434').rstrip('/')}/api/tags", timeout=3)
        names = [m["name"] for m in resp.json().get("models", [])]
        return sorted(names, key=lambda n: (not n.startswith("gemma4"), n))
    except Exception:
        return []


def save_settings_ui(ollama_url, ollama_model, ollama_think, whisper_model, language,
                     red_threshold, cluster_sim, match_sim, hf_token):
    settings = config.load_settings()
    settings["llm"].update({
        "ollama_url": ollama_url.strip(),
        "ollama_model": (ollama_model or "").strip(),
        "ollama_think": bool(ollama_think),
    })
    settings["whisper"].update({"model": whisper_model, "language": language})
    settings["postprocess"]["red_threshold"] = float(red_threshold)
    settings["diarization"]["hf_token"] = (hf_token or "").strip()
    settings["diarization"].update({"max_speakers": int(cluster_sim),
                                    "match_similarity": float(match_sim)})
    config.save_settings(settings)
    return "✅ 設定を保存しました。"


def test_llm():
    return llm.test_connection(config.load_settings())


# =====================================================================
# UI 構築
# =====================================================================

CSS = """
.gradio-container{max-width:1500px !important;font-size:15px}
.gradio-container{--body-text-color-subdued:#526071 !important;--block-info-text-color:#526071 !important;
  --button-primary-background-fill:#b45309 !important;--button-primary-background-fill-hover:#92400e !important;
  --button-primary-text-color:#fff !important;--button-primary-border-color:#b45309 !important}
.dark .gradio-container,.gradio-container.dark{--body-text-color-subdued:#cbd5e1 !important;--block-info-text-color:#cbd5e1 !important}
#st-main-tabs [role=tab][aria-selected=true]{color:#9a3d06;border-bottom-color:#9a3d06}
.dark #st-main-tabs [role=tab][aria-selected=true]{color:#fdba74;border-bottom-color:#fdba74}
#st-title h1{font-size:25px;line-height:1.4;margin-bottom:0}
.st-subtitle p{margin-top:0;color:var(--body-text-color-subdued)}
#st-workspace{gap:24px}
#st-source-panel,#st-result-panel{min-width:0}
#st-current-job{padding:14px 16px;background:var(--background-fill-secondary);border-radius:8px}
#st-current-job p{margin:0;line-height:1.75;overflow-wrap:anywhere}
#st-draft-status:not(:empty),#st-job-notice:not(:empty){line-height:1.7}
#st-draft-status:has(.md:empty),#st-job-notice:has(.md:empty){display:none}
#st-draft-status p{padding:10px 14px;border-left:4px solid #b45309;background:var(--background-fill-secondary)}
#st-summary p{margin:.2em 0}
.st-toolbar{gap:10px}
.st-toolbar button{min-width:120px;min-height:40px}
.st-help p{font-size:13px;line-height:1.65;color:var(--body-text-color-subdued)}
.st-empty{padding:64px 20px;text-align:center;border:1px dashed var(--border-color-primary);border-radius:8px}
.st-empty strong{font-size:18px}
.st-empty p{color:var(--body-text-color-subdued);line-height:1.8}
.st-document{line-height:1.9;padding:8px 4px;overflow-wrap:anywhere}
#st-result-panel button:focus-visible,#st-source-panel button:focus-visible{outline:2px solid #a74608;outline-offset:3px}
#st-item-pick,#st-item-pick-btn{position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden;visibility:hidden}
.st-item-player{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:4px 0 8px}
.st-item-player audio{flex:1;min-width:240px;height:36px}
.st-play-btn{padding:8px 14px;border:1px solid #b45309;border-radius:6px;background:#b45309;color:#fff;cursor:pointer;font:inherit;font-weight:600}
.st-play-btn:hover{background:#92400e}
.st-ctx-box{margin:0 0 6px}
.st-ctx{font-size:13px;line-height:1.6;color:var(--body-text-color-subdued);padding:2px 0;overflow-wrap:anywhere}
.st-ctx .st-time{font-family:ui-monospace,Consolas,monospace;font-size:12px}
.st-ctx-here{color:#b45309;font-weight:600}
@media(max-width:850px){
  #st-workspace{flex-direction:column;gap:16px}
  #st-source-panel,#st-result-panel{width:100%}
  #st-title h1{font-size:21px}
  .st-empty{padding:32px 16px}
}
"""


# GPUの有無の確認は ctranslate2 / torch の読み込みで数秒〜数十秒かかる（cold start では torch
# だけで30秒以上）ので、別プロセスで調べて結果をファイルに覚えておく。アプリ本体には torch を
# 読み込ませない（GPUを使う処理はすべて別プロセス）。
_devices: dict = {}
DEVICE_CACHE = config.OUTPUT_DIR / ".device_probe.json"


def _probe_devices() -> None:
    try:
        if DEVICE_CACHE.exists():
            try:
                cached = json.loads(DEVICE_CACHE.read_text(encoding="utf-8"))
            except Exception:
                cached = None
            if isinstance(cached, dict) and cached.get("asr") in ("cuda", "cpu"):
                _devices.update(cached)
                return
            DEVICE_CACHE.unlink(missing_ok=True)  # 壊れたキャッシュは作り直す
        _devices.update(worker.run("core.pipeline:probe_devices"))
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        DEVICE_CACHE.write_text(json.dumps(_devices), encoding="utf-8")
    except Exception as e:
        logging.warning(f"GPUの確認に失敗: {e}")


_probe_thread = threading.Thread(target=_probe_devices, daemon=True)


def status_line() -> str:
    settings = config.load_settings()
    _probe_thread.join(timeout=60)
    asr = "🟢 GPU" if _devices.get("asr") == "cuda" else ("🟡 CPU" if _devices else "⏳ 確認中")
    if diarization.available():
        dia = ("✅ " + diarization.backend_label(settings["diarization"].get("hf_token", ""))
               + "・" + _devices.get("dia", "cpu").upper())
    else:
        dia = "➖ 未導入"
    return (f"文字起こし: {asr} ／ 話者識別: {dia} ／ "
            f"LLM: {llm.provider_label(settings)} ／ 登録声紋: {len(diarization.list_voiceprints())}名")


def build_ui():
    settings = config.load_settings()
    dia_available = diarization.available()  # 軽い（パッケージの有無だけ見る）
    if not _probe_thread.is_alive() and not _devices:
        _probe_thread.start()

    with gr.Blocks(title="つよつよ文字起こし＆議事録ツール") as demo:
        gr.Markdown("# つよつよ文字起こし＆議事録ツール", elem_id="st-title")
        gr.Markdown("音声を文字に。確認した内容を、議事録に。", elem_classes="st-subtitle")
        job_state = gr.State(None)
        # 本文の「✎ 修正」が発言番号を書き込む欄。画面外に置く（visible=False だとDOMに無く、
        # 「修正」タブの中だとそのタブを一度開くまで描画されず、JavaScriptから値を渡せない）
        item_pick = gr.Textbox(value="", label="pick", elem_id="st-item-pick", container=False, show_label=False)
        # 本文側の JavaScript はこのボタンを押す。ボタンの js が window.stPickedItem を Gradio の値として
        # 上の欄に書き込み（textarea に直接書いても Gradio 6.6 は変更を拾わない）、続けて pick_item を呼ぶ
        item_pick_btn = gr.Button("pick", elem_id="st-item-pick-btn")
        item_state = gr.State(None)  # 修正欄に開いている発言（会議・位置・開いた時の本文と話者）

        with gr.Tabs(elem_id="st-main-tabs") as main_tabs:
            # ======================== 文字起こし ========================
            with gr.Tab("文字起こし", id="transcribe"):
                with gr.Row(equal_height=False, elem_id="st-workspace"):
                    with gr.Column(scale=3, min_width=290, elem_id="st-source-panel"):
                        with gr.Tabs() as source_tabs:
                            with gr.Tab("新しく文字起こし", id="new"):
                                files_input = gr.File(
                                    label="音声・動画ファイル", height=150,
                                    file_count="multiple", file_types=FILE_TYPES, type="filepath",
                                )
                                speed_radio = gr.Radio(
                                    transcriber.SPEED_CHOICES,
                                    value=settings["whisper"].get("speed", "accurate"),
                                    label="文字起こしの速さ",
                                    info="精度重視なら「精度優先」。長い会議には「高速＋再認識」で不確かな区間だけ聞き直します。高速の2方式では発言が抜ける場合があります。")
                                start_btn = gr.Button("文字起こしを開始", variant="primary", size="lg", interactive=False)
                                gr.Markdown("複数ファイルは順に処理します。結果はこのPCに自動保存されます。",
                                            elem_classes="st-help")
                                with gr.Accordion("会議情報・認識の設定", open=False):
                                    meeting_date_box = gr.Textbox(
                                        label="会議日時（任意）", placeholder="例: 2026年10月20日 10:00",
                                        info="空欄ならファイル名から推定")
                                    memo_box = gr.Textbox(
                                        label="会議メモ（任意）", lines=2,
                                        placeholder="議題・参加者・議事録に残したい背景など")
                                    num_spk_dd = gr.Dropdown(
                                        SPEAKER_COUNT_CHOICES, value=0, label="話者の人数",
                                        info="分かっていれば指定。分からなければ自動のままで使えます。")
                                    model_dd = gr.Dropdown(
                                        transcriber.MODEL_CHOICES, value=settings["whisper"]["model"],
                                        label="認識モデル", info="auto: このPCに合うモデルを自動選択")
                                    decoding_radio = gr.Radio(
                                        transcriber.DECODING_CHOICES,
                                        value=settings["whisper"].get("decoding", "stable"),
                                        label="認識方式",
                                        interactive=settings["whisper"].get("speed") not in transcriber.BATCHED_SPEEDS,
                                        info="精度優先・バランスに適用します。人名・用語の表記が崩れる場合は従来方式も試せます。")
                                    silence_guard_cb = gr.Checkbox(
                                        value=settings["whisper"].get("silence_guard", True),
                                        interactive=settings["whisper"].get("speed") not in transcriber.BATCHED_SPEEDS,
                                        label="無音付近の誤認識を除外（内部スキップ）",
                                        info="雑音で処理が進まない場合はOFFを試してください。OFFでは誤った文が残る場合があります。")
                                    lang_dd = gr.Dropdown(
                                        [("日本語", "ja"), ("自動判定", "auto")],
                                        value=settings["whisper"]["language"], label="言語")
                                    eq_cb = gr.Checkbox(value=settings["audio"]["asr_eq"],
                                                       label="音質補正（低音・高域ノイズを軽減）")
                                    noise_cb = gr.Checkbox(value=settings["audio"]["noise_reduction"],
                                                          label="背景ノイズ除去（空調・雑音を軽減）")
                                    fillers_cb = gr.Checkbox(value=settings["postprocess"]["remove_fillers"],
                                                            label="「えー」「うーん」などを除く")
                                    diarize_cb = gr.Checkbox(
                                        value=dia_available, interactive=dia_available,
                                        label="話者識別・声紋照合" + ("" if dia_available else "（未導入）"))
                            with gr.Tab("保存した会議", id="history"):
                                gr.Markdown("会議を選ぶと、本文・修正履歴・議事録を開けます。")
                                history_dd = gr.Dropdown(
                                    label="会議を選択", choices=output.list_editable_jobs(), value=None)
                                history_refresh = gr.Button("一覧を更新", size="sm")
                                resume_btn = gr.Button("途中保存から再開", variant="primary", interactive=False)
                                gr.Markdown("途中保存の会議は、保存時の音声・設定で続きを処理します。"
                                            "本文の編集は全編の完了後に行えます。", elem_classes="st-help")
                        pause_btn = gr.Button("一時停止して保存", size="sm", interactive=False)
                        pause_timer = gr.Timer(2)
                        pause_status = gr.Markdown(elem_id="st-pause-status")
                        result_md = gr.Markdown(elem_id="st-summary")
                        with gr.Accordion("操作のヒント", open=False):
                            gr.Markdown("1. 音声を選んで文字起こしを開始\n"
                                        "2. 本文を聞き直し、「修正」で保存\n"
                                        "3. 「議事録」「要約と考察」で作成・ダウンロード\n\n"
                                        "一時停止は、処理中の区間が終わってから保存して止まります。")

                    with gr.Column(scale=7, min_width=320, elem_id="st-result-panel"):
                        current_job = gr.Markdown(workflow_controls(None)[0], elem_id="st-current-job")
                        job_notice = gr.Markdown(elem_id="st-job-notice")
                        draft_status = gr.Markdown(elem_id="st-draft-status")
                        with gr.Tabs(elem_id="st-result-tabs") as result_tabs:
                            with gr.Tab("本文", id="transcript"):
                                with gr.Row(elem_classes="st-toolbar"):
                                    review_jump_btn = gr.Button("修正へ進む", interactive=False)
                                    dl_transcript = gr.DownloadButton("文字起こし.md", interactive=False)
                                # Gradio 6.6のHTMLは連続更新時に古いDOMが残る。安全に整形したHTMLをMarkdownで表示する。
                                transcript_html = gr.Markdown(
                                    '<div class="st-empty"><strong>ここに文字起こしが表示されます</strong>'
                                    '<p>音声を選んで開始するか、「保存した会議」を開いてください。</p>'
                                    '<p>完了後は、時刻を押して聞き直しながら確認できます。</p></div>',
                                    sanitize_html=False, latex_delimiters=[])
                            with gr.Tab("修正", id="edit"):
                                edit_status = gr.Markdown()
                                with gr.Accordion("① 話者に名前を付ける", open=True):
                                    gr.Markdown("「名前」列に正式な名前を入力して確定します。「声紋の候補」は登録済みの声紋との近さ"
                                                "（0.55以上ならほぼ本人。2人が同じ候補に近い時は、下の「話者を分ける」も確認）。",
                                                elem_classes="st-help")
                                    speaker_table = gr.Dataframe(
                                        headers=["今の表示", "名前", "声紋の候補（近い順）"], datatype=["str", "str", "str"],
                                        column_count=(3, "fixed"), interactive=False, static_columns=[0, 2],
                                        column_widths=["28%", "34%", "38%"], wrap=True,
                                    )
                                    with gr.Row():
                                        save_voice_cb = gr.Checkbox(value=True, label="声紋を覚えて次回に使う")
                                        assign_btn = gr.Button("話者名を確定", variant="primary", interactive=False)
                                    assign_status = gr.Markdown()
                                    with gr.Row():
                                        split_dd = gr.Dropdown(choices=[], value=None, label="1人にまとめられた話者を声紋で分ける",
                                                               scale=3)
                                        split_k_dd = gr.Dropdown([("2人に", 2), ("3人に", 3)], value=2, label="分ける人数", scale=1)
                                        split_btn = gr.Button("話者を分ける", interactive=False, scale=1)
                                    gr.Markdown("声の似た2人（女性2人など）が1つの話者になっている時に使います。発言ごとの声紋で分け、"
                                                "登録済みの人物に近い組には名前を付けます。結果は本文で聞き直して確認してください。",
                                                elem_classes="st-help")
                                    split_status = gr.Markdown()
                                with gr.Accordion("② 発言ごとに聞きながら修正する", open=True):
                                    with gr.Row(elem_classes="st-toolbar"):
                                        item_prev_btn = gr.Button("◀ 前へ", size="sm")
                                        item_next_btn = gr.Button("次へ ▶", size="sm")
                                        item_review_btn = gr.Button("次の要確認へ ⏩", size="sm", variant="primary")
                                        item_no = gr.Number(label="発言の番号", value=None, precision=0, minimum=1, scale=1,
                                                            min_width=120)
                                        item_open_btn = gr.Button("開く", size="sm")
                                    item_header = gr.Markdown(_item_views(None, None)[1])
                                    item_audio = gr.Markdown("", sanitize_html=False, latex_delimiters=[])
                                    item_context = gr.Markdown("", sanitize_html=False, latex_delimiters=[],
                                                               elem_classes="st-ctx-box")
                                    with gr.Row():
                                        item_speaker = gr.Dropdown(choices=[], value=None, allow_custom_value=True,
                                                                   label="話者", scale=1)
                                        item_text = gr.Textbox(label="内容", lines=3, scale=4)
                                    with gr.Row(elem_classes="st-toolbar"):
                                        item_save_next_btn = gr.Button("保存して次へ", variant="primary")
                                        item_save_btn = gr.Button("保存")
                                        item_delete_btn = gr.Button("この発言を削除", variant="stop", size="sm")
                                    item_status = gr.Markdown()
                                with gr.Accordion("③ 同じ言葉をまとめて置き換える（漢字の誤変換など）", open=False):
                                    with gr.Row():
                                        replace_from = gr.Textbox(label="誤（今の表記）", placeholder="例: 預かり菌", scale=2)
                                        replace_to = gr.Textbox(label="正（直す表記）", placeholder="例: 預かり金", scale=2)
                                        replace_preview_btn = gr.Button("件数を確認", scale=1)
                                        replace_btn = gr.Button("すべて置き換える", variant="primary", scale=1)
                                    replace_learn_cb = gr.Checkbox(value=True, label="この修正を学習する（同じ置換が2回たまると次回から自動適用）")
                                    replace_status = gr.Markdown()
                                with gr.Accordion("④ AIに誤変換を見直してもらう", open=False):
                                    gr.Markdown("文脈から誤変換を校正します。会議メモ・用語辞書・過去に直した誤変換を参考にします。"
                                                "人が修正・保存した本文は保持します。AIの推測は本文の「要確認」から聞き直してください。",
                                                elem_classes="st-help")
                                    with gr.Row():
                                        proofread_scope_radio = gr.Radio(PROOFREAD_SCOPE_CHOICES, value="all",
                                                                         label="対象", scale=2)
                                        proofread_btn = gr.Button("AI校正を実行", interactive=False, scale=1)
                                        redo_cb = gr.Checkbox(value=False, label="校正済みもやり直す", scale=1)
                                    proofread_status = gr.Markdown()
                                with gr.Accordion("表でまとめて修正する", open=False):
                                    with gr.Row(elem_classes="st-toolbar"):
                                        save_edit_btn = gr.Button("修正を保存", variant="primary", interactive=False)
                                        discard_btn = gr.Button("保存済みの内容に戻す", interactive=False)
                                    gr.Markdown("話者・内容を編集して保存してください。内容を空にすると、その発言を削除します。"
                                                "同じ言い間違いを繰り返し修正すると、次回からの変換に学習されます。",
                                                elem_classes="st-help")
                                    edit_table = gr.Dataframe(
                                        headers=["No", "時刻", "話者", "内容"],
                                        datatype=["number", "str", "str", "str"],
                                        column_count=(4, "fixed"), interactive=False, wrap=True,
                                        static_columns=[0, 1], column_widths=["56px", "92px", "110px", "65%"],
                                        max_height=430, elem_id="st-edit-table", buttons=["fullscreen"],
                                    )
                                with gr.Accordion("編集履歴から復元", open=False):
                                    gr.Markdown("保存・AI校正・整形の前の本文と話者に戻せます。"
                                                "人物辞書・修正学習・声紋は戻りません。")
                                    version_dd = gr.Dropdown(label="戻したい編集履歴", choices=[], value=None)
                                    restore_btn = gr.Button("この履歴に戻す", interactive=False)
                                restore_status = gr.Markdown()
                                with gr.Accordion("話者識別・文の区切りをやり直す", open=False):
                                    rediarize_count_dd = gr.Dropdown(SPEAKER_COUNT_CHOICES, value=0,
                                                                    label="話者の人数（再識別用）")
                                    rediarize_btn = gr.Button("話者識別をやり直す", interactive=False)
                                    gr.Markdown("話者の再識別では修正済みの本文を保持します。"
                                                "文の整形は元の認識結果から組み直すため、修正済みの場合は再確認します。",
                                                elem_classes="st-help")
                                    reflow_btn = gr.Button("文の区切り・句読点を整え直す", interactive=False)
                            with gr.Tab("議事録", id="minutes"):
                                minutes_hint = gr.Markdown(document_hint(None, "議事録.md"))
                                with gr.Row(elem_classes="st-toolbar"):
                                    minutes_btn = gr.Button("議事録を作成", variant="primary", interactive=False)
                                    dl_minutes = gr.DownloadButton("議事録.md", interactive=False)
                                    minutes_verify_cb = gr.Checkbox(
                                        value=settings["llm"].get("verify_documents", True),
                                        label="作成後に各項目を文字起こしと照合して直す（時間は約2倍）")
                                minutes_status = gr.Markdown()
                                minutes_view = gr.Markdown("まだ議事録はありません。本文を確認してから作成してください。",
                                                           elem_classes="st-document")
                            with gr.Tab("要約と考察", id="insights"):
                                insights_hint = gr.Markdown(document_hint(None, "要約と考察.md"))
                                with gr.Row(elem_classes="st-toolbar"):
                                    insights_btn = gr.Button("要約と考察を作成", variant="primary", interactive=False)
                                    dl_insights = gr.DownloadButton("要約と考察.md", interactive=False)
                                    insights_verify_cb = gr.Checkbox(
                                        value=settings["llm"].get("verify_documents", True),
                                        label="作成後に要約・リスク・アクションを文字起こしと照合して直す")
                                insights_status = gr.Markdown()
                                insights_view = gr.Markdown("まだ要約と考察はありません。本文を確認してから作成してください。",
                                                            elem_classes="st-document")

            # ======================== ノイズの見本で補正 ========================
            with gr.Tab("ノイズ補正"):
                gr.Markdown("説明者が話しておらず、環境音だけが聞こえる範囲を選びます。"
                            "人のざわめきは声と重なるため、強く消すと発言まで削れることがあります。")
                noise_source = gr.Audio(label="元音声（再生して範囲を確認）", sources=["upload"], type="filepath")
                with gr.Row():
                    noise_start = gr.Textbox(label="見本の開始（秒数・分:秒）", value="0:00")
                    noise_end = gr.Textbox(label="見本の終了（0.5〜30秒の範囲）", value="0:05")
                noise_preview_btn = gr.Button("選んだ範囲だけを聞く")
                noise_sample_player = gr.Audio(label="ノイズに指定する範囲", interactive=False)
                noise_strength = gr.Slider(0, 80, value=35, step=5, label="除去の強さ（まずは弱めの35）")
                noise_apply_btn = gr.Button("この見本で音声全体のノイズを弱める", variant="primary")
                noise_status = gr.Markdown()
                with gr.Row():
                    noise_reduced = gr.Audio(label="除去後", type="filepath", interactive=False)
                    noise_removed = gr.Audio(label="削った音（ここに説明者の声がないか確認）", interactive=False)
                noise_download = gr.File(label="補正音声を保存", interactive=False)
                noise_use_btn = gr.Button("この補正音声を文字起こしに使う")
                gr.Markdown("元音声は変更しません。補正音声で文字起こしする場合は、"
                            "上のボタンで文字起こしタブに渡すと「背景ノイズ除去」を自動でOFFにします。")

            # ======================== 人物・声紋 ========================
            with gr.Tab("人物・声紋"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.Markdown("## 🎤 声紋を登録")
                        gr.Markdown(
                            "その人**だけ**が話している音声を録音またはアップロードしてください。"
                            "**10〜30秒**あると精度が上がります。同じ人に何回か登録すると、さらに精度が上がります。")
                        vp_name = gr.Dropdown(choices=_people_names(), allow_custom_value=True,
                                              label="名前（正式表記）", info="新しい名前も入力できます")
                        vp_audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                            label="録音 または 音声ファイル")
                        vp_file = gr.File(label="動画・その他の形式はこちら（mp4, m4a, wma など）", elem_id="vp-file",
                                          file_types=FILE_TYPES, type="filepath", height=90)
                        with gr.Row():
                            vp_enroll_btn = gr.Button("🎤 声紋を登録", variant="primary")
                            vp_test_btn = gr.Button("🔍 誰の声か判定してみる")
                        vp_status = gr.Markdown()

                    with gr.Column(scale=1):
                        gr.Markdown("## 📇 登録済みの声紋")
                        vp_table = gr.Dataframe(headers=["名前", "サンプル数"], value=_voiceprint_rows(),
                                                interactive=False)
                        with gr.Row():
                            vp_del_name = gr.Dropdown(choices=_people_names(), label="削除する声紋",
                                                      scale=3)
                            vp_del_btn = gr.Button("🗑️ 削除", variant="stop", scale=1)
                        vp_del_status = gr.Markdown()

                gr.Markdown("## 📝 人物マスタ（呼び名 → 正式表記）")
                gr.Markdown("例: 正式表記「坪内」呼び名「ボンギン, ボンギンさん」→ 文字起こし・議事録で自動的に正式表記へ統一。"
                            "音声認識のヒントにも使われます。")
                people_table = gr.Dataframe(
                    headers=["正式表記", "呼び名（カンマ区切り）", "役職・所属（任意）"],
                    column_count=(3, "fixed"), interactive=True, value=people.to_table(),
                )
                people_save_btn = gr.Button("保存", variant="primary")
                people_status = gr.Markdown()

            # ======================== 検索 ========================
            with gr.Tab("検索"):
                gr.Markdown("過去の全議事録・文字起こし・要約を横断検索します（スペース区切りでAND検索）。")
                gr.Markdown("結果の行を選ぶと、その会議の本文・議事録・要約を開きます。")
                with gr.Row():
                    search_box = gr.Textbox(label="キーワード", placeholder="例: 見積 坪内", scale=4)
                    search_btn = gr.Button("検索", variant="primary", scale=1)
                search_status = gr.Markdown("会議の内容に含まれる言葉を入力してください。")
                search_results = gr.Dataframe(headers=["フォルダ", "ファイル", "行", "内容"],
                                              interactive=False, wrap=True)

            # ======================== Word/PDF ========================
            with gr.Tab("Word / PDF") as export_tab:
                gr.Markdown("生成済みのMarkdownを提出用の Word / PDF に変換します（赤字も維持されます）。")
                with gr.Row():
                    job_dd = gr.Dropdown(label="出力フォルダ", choices=[], scale=3)
                    md_dd = gr.Dropdown(label="ファイル", choices=[], scale=2)
                    refresh_btn = gr.Button("🔄 更新", scale=1)
                with gr.Row():
                    docx_cb = gr.Checkbox(value=True, label="Word (.docx)")
                    pdf_cb = gr.Checkbox(value=True, label="PDF")
                export_btn = gr.Button("変換", variant="primary")
                export_status = gr.Markdown()
                export_files = gr.Files(label="生成ファイル")

            # ======================== 用語辞書 ========================
            with gr.Tab("用語辞書"):
                gr.Markdown("社名・製品名・専門用語を1行1語で登録すると、音声認識とAI校正の精度が上がります。")
                glossary_box = gr.Textbox(lines=10, label="用語（1行1語）",
                                          value="\n".join(glossary.load_glossary()))
                glossary_save_btn = gr.Button("保存", variant="primary")
                glossary_status = gr.Markdown()
                gr.Markdown("### 文脈付きの校正ヒント")
                gr.Markdown("「家電→架電」のような同音異義語は、使う文脈も登録してください。"
                            "AI校正で参考にし、一律には置換しません。短い発言の手修正もここに蓄積します。")
                context_examples_table = gr.Dataframe(headers=["修正前", "修正後", "使う文脈"],
                    column_count=(3, "fixed"), interactive=True, wrap=True, value=load_context_examples_table())
                with gr.Row():
                    context_examples_save = gr.Button("文脈付きヒントを保存")
                    context_examples_refresh = gr.Button("修正例を再読み込み")
                context_examples_status = gr.Markdown()
                gr.Markdown("### 学習済み修正（発言の修正から自動で貯まります）")
                gr.Markdown(f"出現回数 {glossary.PROMOTE_COUNT} 回以上で次回から自動適用されます。"
                            "文脈によって正解が変わる語は、この表から除き、上の文脈付きヒントに登録してください。")
                corrections_table = gr.Dataframe(headers=["誤", "正", "回数"],
                                                 column_count=(3, "fixed"), interactive=True,
                                                 value=load_corrections_table())
                corrections_save_btn = gr.Button("学習済み修正を保存")
                corrections_status = gr.Markdown()

            # ======================== 設定 ========================
            with gr.Tab("設定"):
                with gr.Accordion("このPCの動作環境", open=True):
                    status_md = gr.Markdown("文字起こし: 確認中… ／ 話者識別: 確認中…")
                gr.Markdown("## LLM（校正・議事録・要約の頭脳）")
                gr.Markdown("Ollama 上の gemma4 だけで動きます（完全ローカル・文字起こしは外部に送りません）。")
                with gr.Group():
                    ollama_url_box = gr.Textbox(value=settings["llm"]["ollama_url"], label="Ollama URL")
                    # モデル一覧の問い合わせ（Ollama停止時は3秒待つ）は起動後に裏で行う
                    ollama_model_box = gr.Dropdown(
                        choices=[settings["llm"]["ollama_model"]],
                        value=settings["llm"]["ollama_model"], allow_custom_value=True,
                        label="Ollamaモデル",
                        info="推奨: gemma4:31b（最高品質）。無い場合は `ollama pull gemma4:31b`",
                    )
                    ollama_think_cb = gr.Checkbox(
                        value=settings["llm"].get("ollama_think", False),
                        label="思考モード（議事録の質が上がるが時間は数倍）")

                gr.Markdown("## 文字起こし")
                whisper_model_dd = gr.Dropdown(transcriber.MODEL_CHOICES,
                                               value=settings["whisper"]["model"], label="既定モデル")
                lang_default_dd = gr.Dropdown(["ja", "auto"], value=settings["whisper"]["language"],
                                              label="既定の言語")
                red_threshold_slider = gr.Slider(
                    0.1, 0.9, value=settings["postprocess"]["red_threshold"], step=0.05,
                    label="赤字にする確信度のしきい値（低いほど赤字が減る）")

                gr.Markdown("## 話者識別")
                cluster_sim_slider = gr.Slider(
                    2, 20, value=settings["diarization"].get("max_speakers", 12), step=1,
                    label="自動判定する最大人数（人数は声の特徴から自動推定。分かっている時は文字起こし画面で人数を指定）")
                match_sim_slider = gr.Slider(
                    0.3, 0.9, value=settings["diarization"].get("match_similarity", 0.55),
                    step=0.01, label="声紋一致のしきい値（別人に名前が付くなら上げる／付かないなら下げる）")
                hf_token_box = gr.Textbox(
                    value=settings["diarization"].get("hf_token", ""), type="password",
                    label="Hugging Face トークン（pyannote話者分離を使う）",
                    info="pyannote/speaker-diarization-community-1 と pyannote/segmentation-3.0 の利用規約に同意したアカウントのトークン。空欄なら自前の声紋クラスタリング")

                with gr.Row():
                    settings_save_btn = gr.Button("設定を保存", variant="primary")
                    test_btn = gr.Button("LLM接続テスト")
                settings_status = gr.Markdown()

        # ======================== イベント ========================
        item_outputs = [item_no, item_header, item_audio, item_context, item_speaker, item_text, item_state]
        assert len(item_outputs) == ITEM_VIEWS
        view_outputs = [transcript_html, minutes_view, insights_view,
                        dl_transcript, dl_minutes, dl_insights, speaker_table, edit_table,
                        split_dd, *item_outputs, job_notice]
        assert len(view_outputs) == VIEW_COUNT
        control_outputs = [current_job, draft_status, version_dd, restore_btn, discard_btn,
                           resume_btn, rediarize_btn, reflow_btn, proofread_btn, minutes_btn, insights_btn,
                           assign_btn, save_edit_btn, speaker_table, edit_table, history_dd,
                           minutes_hint, insights_hint, review_jump_btn, split_btn]
        feedback_outputs = [edit_status, assign_status, proofread_status, restore_status,
                            minutes_status, insights_status, item_status, replace_status, split_status]
        def clear_feedback():
            return tuple("" for _ in feedback_outputs)

        job_state.change(fn=workflow_controls, inputs=job_state, outputs=control_outputs,
                         queue=False, show_progress="hidden", show_progress_on=[])
        edit_table.input(fn=lambda state: mark_unsaved(state, "text"), inputs=job_state,
                         outputs=job_state, concurrency_id="asr")
        speaker_table.input(fn=lambda state: mark_unsaved(state, "speakers"), inputs=job_state,
                            outputs=job_state, concurrency_id="asr")
        discard_btn.click(fn=discard_edits, inputs=job_state,
                          outputs=[restore_status, job_state] + view_outputs, concurrency_id="asr")
        restore_btn.click(fn=restore_edits, inputs=[job_state, version_dd],
                          outputs=[restore_status, job_state] + view_outputs, concurrency_id="asr")
        noise_use_btn.click(fn=use_reduced_audio, inputs=[noise_reduced, job_state],
                            outputs=[files_input, noise_cb, main_tabs, result_md, source_tabs],
                            concurrency_id="asr", show_progress="hidden", show_progress_on=[])

        noise_preview_btn.click(fn=preview_noise_sample, inputs=[noise_source, noise_start, noise_end],
                                outputs=noise_sample_player)
        noise_apply_btn.click(fn=apply_noise_sample, inputs=[noise_source, noise_start, noise_end, noise_strength],
                              outputs=[noise_status, noise_reduced, noise_removed, noise_download], concurrency_id="asr")

        pause_btn.click(fn=pause_transcription, outputs=pause_status, queue=False)
        files_input.change(fn=lambda files: gr.update(interactive=bool(files)), inputs=files_input,
                           outputs=start_btn, queue=False, show_progress="hidden", show_progress_on=[])
        pause_timer.tick(fn=pause_button_state, outputs=pause_btn, queue=False,
                         show_progress="hidden", show_progress_on=[])
        review_jump_btn.click(fn=lambda: gr.update(selected="edit"), outputs=result_tabs, queue=False,
                              show_progress="hidden", show_progress_on=[])
        start_btn.click(
            fn=run_batch,
            inputs=[files_input, model_dd, speed_radio, lang_dd, num_spk_dd, noise_cb, eq_cb, fillers_cb, diarize_cb,
                    meeting_date_box, memo_box, decoding_radio, silence_guard_cb, job_state],
            outputs=[result_md, job_state] + view_outputs + [history_dd],
            concurrency_id="asr",
        ).then(fn=lambda: ("",) + clear_feedback(), outputs=[pause_status] + feedback_outputs,
               queue=False, show_progress="hidden", show_progress_on=[])

        resume_btn.click(
            fn=resume_transcription,
            inputs=[job_state, files_input, model_dd, speed_radio, lang_dd, num_spk_dd, noise_cb, eq_cb,
                    fillers_cb, diarize_cb, meeting_date_box, memo_box, decoding_radio, silence_guard_cb, job_state],
            outputs=[result_md, job_state] + view_outputs + [history_dd], concurrency_id="asr",
        ).then(fn=lambda: ("",) + clear_feedback(), outputs=[pause_status] + feedback_outputs,
               queue=False, show_progress="hidden", show_progress_on=[])

        speed_radio.change(fn=lambda speed: gr.update(interactive=speed not in transcriber.BATCHED_SPEEDS),
                           inputs=speed_radio, outputs=silence_guard_cb, queue=False)
        speed_radio.change(fn=lambda speed: gr.update(interactive=speed not in transcriber.BATCHED_SPEEDS),
                           inputs=speed_radio, outputs=decoding_radio, queue=False)

        history_dd.input(fn=open_job, inputs=[history_dd, job_state],
                         outputs=[result_md, job_state] + view_outputs, concurrency_id="asr").success(
                             fn=clear_feedback, outputs=feedback_outputs, queue=False,
                             show_progress="hidden", show_progress_on=[])
        history_refresh.click(fn=refresh_history, outputs=history_dd)
        rediarize_btn.click(fn=rediarize_job, inputs=[job_state, rediarize_count_dd],
                            outputs=[result_md, job_state] + view_outputs, concurrency_id="asr")
        reflow_btn.click(fn=reflow_job, inputs=job_state,
                         outputs=[result_md, job_state] + view_outputs, concurrency_id="asr")

        assign_btn.click(fn=assign_speakers, inputs=[speaker_table, save_voice_cb, job_state],
                         outputs=[assign_status, job_state] + view_outputs,
                         concurrency_id="asr").then(fn=_voiceprint_rows, outputs=vp_table)
        split_btn.click(fn=split_speaker_job, inputs=[job_state, split_dd, split_k_dd],
                        outputs=[split_status, job_state] + view_outputs, concurrency_id="asr")
        proofread_btn.click(fn=proofread_job, inputs=[job_state, redo_cb, proofread_scope_radio],
                            outputs=[proofread_status, job_state] + view_outputs, concurrency_id="asr")
        minutes_btn.click(fn=make_minutes, inputs=[job_state, minutes_verify_cb],
                          outputs=[minutes_status, job_state] + view_outputs, concurrency_id="asr").then(
                              fn=workflow_controls, inputs=job_state, outputs=control_outputs, queue=False,
                              show_progress="hidden", show_progress_on=[])
        insights_btn.click(fn=make_insights, inputs=[job_state, insights_verify_cb],
                           outputs=[insights_status, job_state] + view_outputs, concurrency_id="asr").then(
                               fn=workflow_controls, inputs=job_state, outputs=control_outputs, queue=False,
                               show_progress="hidden", show_progress_on=[])
        save_edit_btn.click(fn=save_utterance_edits, inputs=[edit_table, job_state],
                            outputs=[edit_status, job_state] + view_outputs, concurrency_id="asr")

        # 1件ずつの修正欄（移動は画面内だけなので待ち行列に入れない。保存・削除はGPU処理と直列）
        light = dict(queue=False, show_progress="hidden", show_progress_on=[])
        nav_inputs = [job_state, item_no, item_state, item_text, item_speaker]
        item_open_btn.click(fn=open_item, inputs=nav_inputs, outputs=item_outputs, **light)
        item_no.submit(fn=open_item, inputs=nav_inputs, outputs=item_outputs, **light)
        item_prev_btn.click(fn=lambda s, n, o, t, sp: step_item(s, n, -1, o, t, sp), inputs=nav_inputs,
                            outputs=item_outputs, **light)
        item_next_btn.click(fn=lambda s, n, o, t, sp: step_item(s, n, 1, o, t, sp), inputs=nav_inputs,
                            outputs=item_outputs, **light)
        item_review_btn.click(fn=next_review_item, inputs=nav_inputs, outputs=item_outputs, **light)
        # js だけのイベントには .then が続かない（Gradio 6.6 で実確認）ので、値の変化（.change）で受ける
        item_pick_btn.click(fn=None, js="() => [window.stPickedItem || '']", outputs=[item_pick], queue=False)
        item_pick.change(fn=pick_item, inputs=[job_state, item_pick, item_state, item_text, item_speaker],
                         outputs=[result_tabs] + item_outputs, **light)
        item_save_next_btn.click(fn=lambda s, o, sp, t: save_item(s, o, sp, t, True),
                                 inputs=[job_state, item_state, item_speaker, item_text],
                                 outputs=[item_status, job_state] + view_outputs, concurrency_id="asr")
        item_save_btn.click(fn=lambda s, o, sp, t: save_item(s, o, sp, t, False),
                            inputs=[job_state, item_state, item_speaker, item_text],
                            outputs=[item_status, job_state] + view_outputs, concurrency_id="asr")
        item_delete_btn.click(fn=delete_item, inputs=[job_state, item_state],
                              outputs=[item_status, job_state] + view_outputs, concurrency_id="asr")
        replace_preview_btn.click(fn=preview_replace, inputs=[job_state, replace_from, replace_to],
                                  outputs=replace_status, **light)
        replace_btn.click(fn=apply_replace, inputs=[job_state, replace_from, replace_to, replace_learn_cb, item_no],
                          outputs=[replace_status, job_state] + view_outputs, concurrency_id="asr")

        vp_enroll_btn.click(fn=enroll_voice, inputs=[vp_name, vp_audio, vp_file],
                            outputs=[vp_status, vp_table, vp_del_name, people_table, vp_audio, vp_file], concurrency_id="asr")
        vp_test_btn.click(fn=test_voice, inputs=[vp_audio, vp_file], outputs=vp_status, concurrency_id="asr")
        vp_del_btn.click(fn=delete_voice, inputs=vp_del_name,
                         outputs=[vp_del_status, vp_table, vp_del_name])
        people_save_btn.click(fn=save_people_table, inputs=people_table,
                              outputs=[people_status, vp_name])

        search_btn.click(fn=do_search, inputs=search_box, outputs=[search_results, search_status])
        search_box.submit(fn=do_search, inputs=search_box, outputs=[search_results, search_status])
        search_results.select(fn=open_search_result, inputs=[search_results, job_state],
                              outputs=[result_md, job_state] + view_outputs + [main_tabs, result_tabs],
                              concurrency_id="asr", show_progress="hidden", show_progress_on=[]).success(
                                  fn=clear_feedback, outputs=feedback_outputs, queue=False,
                                  show_progress="hidden", show_progress_on=[])
        refresh_btn.click(fn=refresh_jobs, inputs=job_state, outputs=[job_dd, md_dd])
        job_dd.input(fn=on_job_change, inputs=job_dd, outputs=md_dd)
        export_btn.click(fn=do_export, inputs=[job_dd, md_dd, docx_cb, pdf_cb],
                         outputs=[export_status, export_files])
        glossary_save_btn.click(fn=save_glossary_text, inputs=glossary_box, outputs=glossary_status)
        corrections_save_btn.click(fn=save_corrections_table, inputs=corrections_table,
                                   outputs=corrections_status)
        context_examples_save.click(fn=save_context_examples_table, inputs=context_examples_table,
                                    outputs=context_examples_status)
        context_examples_refresh.click(fn=load_context_examples_table, outputs=context_examples_table)
        settings_save_btn.click(
            fn=save_settings_ui,
            inputs=[ollama_url_box, ollama_model_box, ollama_think_cb, whisper_model_dd, lang_default_dd, red_threshold_slider,
                    cluster_sim_slider, match_sim_slider, hf_token_box],
            outputs=settings_status,
        )
        test_btn.click(fn=test_llm, outputs=settings_status, concurrency_id="asr")

        # Gradio 6.6では非表示タブの出力に完了済みの進捗が残るため、軽い画面同期は対象を明示的に空にする。
        demo.load(fn=status_line, outputs=status_md, show_progress="hidden", show_progress_on=[])
        demo.load(fn=lambda url, cur: gr.update(choices=ollama_models(url) or [cur], value=cur),
                  inputs=[ollama_url_box, ollama_model_box], outputs=ollama_model_box,
                  show_progress="hidden", show_progress_on=[])
        export_tab.select(fn=refresh_jobs, inputs=job_state, outputs=[job_dd, md_dd],
                          show_progress="hidden", show_progress_on=[])
        demo.load(fn=refresh_history, outputs=history_dd, show_progress="hidden", show_progress_on=[])
        demo.load(fn=None, js="""() => {
            if (!window.stDraftWarningInstalled) {
                window.addEventListener('beforeunload', event => {
                    const notice = document.getElementById('st-draft-status');
                    if (notice && notice.textContent.includes('未保存の編集があります')) {
                        event.preventDefault();
                        event.returnValue = '';
                    }
                });
                window.stDraftWarningInstalled = true;
            }
        }""")

    return demo


if __name__ == "__main__":
    demo = build_ui()
    print("==========================================================")
    print("Ready. Browser will open automatically.")
    print("==========================================================")
    demo.launch(server_name="127.0.0.1", share=False,
                inbrowser=os.environ.get("ST_NO_BROWSER") != "1",
                allowed_paths=[str(config.OUTPUT_DIR)], css=CSS)
