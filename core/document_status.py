"""議事録・要約に使った入力を記録し、文字起こしとの食い違いを知らせる。"""
import datetime
import hashlib
import html
import json
import threading
from pathlib import Path

from . import minutes, output

DOCUMENTS = ("議事録.md", "要約と考察.md")
INDEX = "documents.json"
_SAVE_LOCK = threading.Lock()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inputs(job: dict) -> dict:
    """生成開始時に値を固定する。校正済みフラグなど、AIに渡さない値は含めない。"""
    transcript = minutes.transcript_for_llm(job["utterances"])
    if job.get("memo"):
        transcript = f"（会議メモ: {job['memo']}）\n\n" + transcript
    return {"transcript": transcript, "source": job["source"], "meeting_date": job.get("meeting_date", "")}


def fingerprint(source: dict) -> str:
    return digest(json.dumps(source, sort_keys=True, ensure_ascii=False))


def companion(job_dir: Path, filename: str, source: dict) -> str:
    """同じ入力で生成された、外部編集のないもう一方の文書だけを比較に使う。"""
    other = next((name for name in DOCUMENTS if name != filename), None)
    if not other or filename not in DOCUMENTS:
        return ""
    try:
        records = output.load_json(job_dir, INDEX, {})
        entry = records.get(other) if isinstance(records, dict) else None
        if not isinstance(entry, dict) or entry.get("input_hash") != fingerprint(source):
            return ""
        content = (job_dir / other).read_text(encoding="utf-8")
        return content if entry.get("content_hash") == digest(content) else ""
    except (OSError, ValueError):
        return ""


def comparison_notice(job: dict, filename: str) -> str:
    """両文書と文字起こしが照合した版のままのときだけ、両タブで該当発言を表示する。"""
    directory = Path(job["job_dir"])
    records = output.load_json(directory, INDEX, {})
    if filename not in DOCUMENTS or not isinstance(records, dict):
        return ""
    for name in DOCUMENTS:
        record = records.get(name)
        if not isinstance(record, dict):
            continue
        report = record.get("verification")
        if not isinstance(report, dict) or not report.get("peer_conflicts"):
            continue
        other = next(x for x in DOCUMENTS if x != name)
        if (records.get(other) is None or status(job, name) != "current" or status(job, other) != "current"
                or report.get("companion_hash") != records[other].get("content_hash")):
            continue
        notes = [html.escape(s) for s in report["peer_conflicts"] if isinstance(s, str)]
        if notes:
            return (f"⚠️ **保存済みの{Path(other).stem}に原文と食い違う可能性があります。** "
                    "照合した発言を示します。保存済みの本文は変更していません。\n\n"
                    + "\n".join(f"- {s}" for s in dict.fromkeys(notes)))
    return ""


def save(job_dir: Path, filename: str, content: str, source: dict, verification: dict | None = None) -> None:
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    # 議事録と要約を並行生成しても、片方の管理情報を消さない。
    with _SAVE_LOCK:
        records = output.load_json(job_dir, INDEX, {})
        records = records if isinstance(records, dict) else {}
        records[filename] = {"input_hash": fingerprint(source), "content_hash": digest(content),
                             "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        if verification is not None:
            records[filename]["verification"] = verification
        output.write_text(job_dir, filename, content)
        # 本文と管理情報の片方だけが更新された場合も、内容ハッシュの不一致で「不明」にする。
        output.save_json(job_dir, INDEX, records)


def status(job: dict, filename: str) -> str:
    path = Path(job["job_dir"]) / filename
    if filename not in DOCUMENTS or not path.exists():
        return "missing"
    records = output.load_json(path.parent, INDEX, {})
    record = records.get(filename, {}) if isinstance(records, dict) else {}
    if not isinstance(record, dict):
        return "unknown"
    if not record.get("input_hash") or record.get("content_hash") != digest(path.read_text(encoding="utf-8")):
        return "unknown"
    return "current" if record["input_hash"] == fingerprint(inputs(job)) else "stale"


def warning(job: dict, filename: str) -> str:
    state = status(job, filename)
    label = Path(filename).stem
    if state == "stale":
        return (f"⚠️ **{label}は更新前の内容です。** 作成後に文字起こし・話者などが変更されています。"
                f"「{label}を作り直す」を押して作り直してください。")
    if state == "unknown":
        return (f"⚠️ **{label}の更新状況を確認できません。** 作成時の記録がないか、文書が外部で変更されています。"
                "現在の文字起こしと一致するとは限りません。必要に応じて作り直してください。")
    return ""
