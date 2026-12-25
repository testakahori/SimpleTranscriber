"""設定の読み書き（settings.yaml）とパス定義"""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "settings.yaml"
OUTPUT_DIR = ROOT / "output"
PROFILES_DIR = ROOT / "profiles"
VOICEPRINTS_DIR = PROFILES_DIR / "voiceprints"
CORRECTIONS_DIR = ROOT / "corrections"
PROMPTS_DIR = ROOT / "prompts"

DEFAULTS = {
    "llm": {
        "ollama_url": "http://localhost:11434",
        # gemma4 最上位（31B dense）の3bit量子化版。16GB VRAMに全部載るので4bit版の約10倍速い
        "ollama_model": "hf.co/unsloth/gemma-4-31B-it-GGUF:UD-IQ3_XXS",
        "ollama_num_gpu": 99,          # 全層をGPUへ（Ollamaの自動見積もりは控えめで一部CPUに逃がすため）
        "ollama_think": False,         # 思考モード（議事録の質↑・時間↑）
        # これを超える長い会議は区間ごとに要約してから議事録化。31B 3bit版は 16GB VRAM で
        # 32768 でも全層GPU・24 tok/s（2026-11-13 実測）。約2時間の会議までメモ圧縮なしで入る
        "ollama_max_ctx": 32768,
        "ollama_fallback_model": "gemma4:12b-it-qat",  # メモリ不足で動かない時の代替
        "verify_documents": True,      # 議事録・要約の作成後に、各項目を文字起こしと照合して直す
        "yomiyasu": True,              # 意味保持を優先した読みやすさの原則を文書生成に組み込む
    },
    "whisper": {
        "model": "auto",  # auto | large-v3 | large-v3-turbo | kotoba-whisper-v2.0 | medium | small
        "language": "ja",  # ja | auto
        "speed": "accurate",  # accurate | hybrid | balanced | fast
        "decoding": "stable",  # stable: 抜け・繰り返し抑制 | context: 従来の文脈・用語優先
        "silence_guard": True,  # 無音付近の誤認識を内部で除外。雑音で停滞する録音ではOFFを試す
    },
    "audio": {
        "asr_eq": True,            # 文字起こし前に低音(80Hz未満)・高域(7kHz超)をカット
        "noise_reduction": True,   # 背景ノイズ除去（弱め。4時間で約1.5分増）
    },
    "postprocess": {
        "red_threshold": 0.5,   # この確信度未満の単語を赤字対象にする
        "proofread": True,      # LLMによる校正・文脈補完
        "remove_fillers": True, # 「えー」「えーっと」「うーん」などを消す
    },
    "diarization": {
        "enabled": True,          # ライブラリ未導入なら自動でスキップ
        "num_speakers": 0,        # 0=自動推定
        "max_speakers": 12,       # 自動推定するときの上限人数
        "hf_token": "",           # 設定するとpyannote（高精度）で話者分離
        "match_similarity": 0.55,    # 声紋DBの人物と判定する類似度
        "auto_learn": True,       # 議事録を取るたびに、確定した話者の声紋を会議の音声から学習する
    },
    "subtitle": {
        "max_chars_line": 20,
        "max_lines": 2,
        "max_duration": 6.0,
        "min_duration": 1.0,
        "pause_split": 0.6,
        "speaker_prefix": False,
        "drop_period": True,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


_LEGACY_LLM_KEYS = ("provider", "anthropic_model", "anthropic_api_key",
                    "openai_model", "openai_api_key")


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for key in _LEGACY_LLM_KEYS:  # 旧版のクラウドAPI設定は読み捨てる（次の保存で消える）
                (data.get("llm") or {}).pop(key, None)
            return _deep_merge(DEFAULTS, data)
        except Exception:
            pass
    return copy.deepcopy(DEFAULTS)


def save_settings(settings: dict) -> None:
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(settings, f, allow_unicode=True, sort_keys=False)


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, PROFILES_DIR, VOICEPRINTS_DIR, CORRECTIONS_DIR, PROMPTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
