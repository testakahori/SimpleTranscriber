"""話者分離と声紋識別

speechbrain (ECAPA-TDNN) + torch が導入されている場合のみ動作する。
未導入の場合 available() が False を返し、アプリは話者分離なしで動く。

方式:
  1. Whisperの単語タイムスタンプから発話区間を作る
  2. 発話区間を 1.5秒窓 / 0.75秒ホップで切り、各窓の声紋ベクトルを抽出（GPU可）
  3. 窓を約3秒ずつ平均 → 固有値ギャップで話者数を自動推定 → スペクトルクラスタリング
  4. 声紋DBと照合して既知の人物名を付与（1人物は1クラスタにのみ対応）
    5. 自前方式は単語中心に最も近い窓、pyannote は単語との重なりが最大の話者を割り当てる
"""
import importlib.util
import logging
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import VOICEPRINTS_DIR

_classifier = None
_classifier_device = None

SAMPLE_RATE = 16000
WIN_SEC = 1.5
HOP_SEC = 0.75
MIN_WIN_SEC = 0.5        # これより短い発話区間は声紋を取らない（前後の窓で補完）
REGION_GAP_SEC = 0.6     # 単語間の隙間がこれ以下なら同じ発話区間とみなす
MIN_CLUSTER_SEC = 3.0    # 合計発話がこれ未満のクラスタは近いクラスタへ吸収（ノイズ対策）
MAX_PROFILE_SAMPLES = 400  # 1人あたり保存する声紋ベクトル数の上限（古い会議の分から捨てる）
LEARN_PER_JOB = 30        # 1会議から1人あたり学習する声紋ベクトル数
WEAK_MATCH_FLOOR = 0.30   # これ未満の類似度では、他と差があっても同じ人物と判定しない
MATCH_MARGIN = 0.08       # しきい値未満の時、2番目に近い候補とこれだけ差があれば確定
STRONG_MATCH_MARGIN = 0.03  # しきい値以上でも僅差の別人を自動確定しない


def available() -> bool:
    return (importlib.util.find_spec("speechbrain") is not None
            and importlib.util.find_spec("torch") is not None)


def device_label() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_classifier():
    global _classifier, _classifier_device
    if _classifier is None:
        from speechbrain.inference.speaker import EncoderClassifier
        _classifier_device = device_label()
        logging.info(f"話者埋め込みモデル (ECAPA-TDNN) をロード中... (device={_classifier_device})")
        _classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path.home() / ".cache" / "speechbrain_ecapa"),
            run_opts={"device": _classifier_device},
        )
    return _classifier


def unload() -> None:
    global _classifier, _pya_pipeline
    _classifier = None
    _pya_pipeline = None
    try:
        import gc
        import sys
        gc.collect()
        # torch をまだ読み込んでいないプロセス（GPU処理は別プロセスで行う今のアプリ本体）で
        # ここから torch を読み込むと、初回のAI校正ボタンが数秒〜数十秒止まるので触らない
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_wav(wav_path: str):
    import soundfile as sf
    data, rate = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        raise ValueError(f"想定外のサンプルレートです: {rate}")
    return data


def _batch_ranges(lengths, limit):
    """短い順の声紋用音声を、ゼロ埋めの合計と呼び出し回数が少ない単位に分ける。"""
    # 1回の固定費を音声約10秒分と見積もる。候補は直前の最大limit件だけ。
    costs = [(0, 0)]
    for end, longest in enumerate(lengths, 1):
        costs.append(min((costs[k][0] + longest * (end - k) + 10 * SAMPLE_RATE, k)
                         for k in range(max(0, end - limit), end)))
    groups = []
    end = len(lengths)
    while end:
        start = costs[end][1]
        groups.append((start, end))
        end = start
    return reversed(groups)


def _embed_chunks(chunks: list, batch_size: int = 64, min_samples: int = 0, pack: bool = False):
    """音声チャンク（np.ndarray の list）→ 正規化済み声紋ベクトル (N, D)"""
    import numpy as np
    import torch

    classifier = _get_classifier()
    out = []
    # 長い区間と短い相づちの混在でゼロ埋めが増えるのを防ぎ、最後に元の順へ戻す。
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    if pack:
        lengths = [len(chunks[i]) for i in order]
        if lengths and _classifier_device == "cuda" and torch.cuda.mem_get_info()[0] >= 4 * 1024 ** 3:
            # 会議内の短い見本は最大64件。最長20秒の登録声紋照合は従来の
            # 16件×20秒のメモリ枠を超えないよう、音声の実長で上限を決める。
            batch_size = min(64, max(batch_size, 320 * SAMPLE_RATE // max(1, lengths[-1])))
        groups = _batch_ranges(lengths, batch_size)
    else:
        groups = ((b, b + batch_size) for b in range(0, len(chunks), batch_size))
    for start, end in groups:
        batch = [chunks[i] for i in order[start:end]]
        max_len = max(min_samples, max(map(len, batch)))
        padded = np.zeros((len(batch), max_len), dtype="float32")
        lens = np.zeros(len(batch), dtype="float32")
        for i, c in enumerate(batch):
            padded[i, :len(c)] = c
            lens[i] = len(c) / max_len
        with torch.inference_mode():
            emb = classifier.encode_batch(
                torch.from_numpy(padded).to(_classifier_device, non_blocking=True),
                torch.from_numpy(lens).to(_classifier_device, non_blocking=True),
            )
        out.append(emb.squeeze(1))
    # バッチごとのGPU同期待ちを避け、全員分を一度だけCPUに戻す。
    vecs = torch.cat(out, dim=0).cpu().numpy()[np.argsort(order)]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


# =====================================================================
# 話者分離
# =====================================================================

def _speech_regions(segments: list[dict]) -> list[tuple[float, float]]:
    """単語タイムスタンプから発話区間 [(start, end)] を作る"""
    spans = []
    for seg in segments:
        words = seg.get("words") or []
        if words:
            spans.extend((w["start"], w["end"]) for w in words if w["end"] > w["start"])
        elif seg["end"] > seg["start"]:
            spans.append((seg["start"], seg["end"]))
    spans.sort()
    regions = []
    for s, e in spans:
        if regions and s - regions[-1][1] <= REGION_GAP_SEC:
            regions[-1][1] = max(regions[-1][1], e)
        else:
            regions.append([s, e])
    return [(s, e) for s, e in regions]


def _make_windows(regions) -> list[tuple[float, float]]:
    windows = []
    for s, e in regions:
        length = e - s
        if length < MIN_WIN_SEC:
            continue
        if length <= WIN_SEC:
            windows.append((s, e))
            continue
        t = s
        while t + WIN_SEC <= e:
            windows.append((t, t + WIN_SEC))
            t += HOP_SEC
        if e - windows[-1][1] > HOP_SEC * 0.5:
            windows.append((e - WIN_SEC, e))
    return windows


def _chunk_windows(vecs, windows, per: int = 3):
    """連続する窓を per 個ずつ平均して約3秒の声紋にする（1.5秒窓単体より安定）。
    Returns: (チャンク声紋 (N, D), 各チャンクに属する窓indexのリスト)"""
    import numpy as np

    groups, cur = [], []
    for i in range(len(windows)):
        if cur and (windows[i][0] - windows[cur[-1]][1] > 0.5 or len(cur) >= per):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    cv = np.stack([vecs[g].mean(axis=0) for g in groups])
    cv /= np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-8)
    return cv, groups


def _pruned_affinity(sim, p: int, neighbors=None):
    """各点の上位 p 近傍だけを残した対称な類似度グラフ"""
    import numpy as np

    n = len(sim)
    aff = np.zeros_like(sim)
    idx = (np.argsort(-sim, axis=1) if neighbors is None else neighbors)[:, :p]
    aff[np.repeat(np.arange(n), p), idx.ravel()] = 1.0
    return (aff + aff.T) / 2.0


def _laplacian_eig(aff, count):
    """人数判定に使う小さい固有値と最大値だけを計算。未収束なら従来の全分解に戻す。"""
    import numpy as np

    lap = np.diag(aff.sum(axis=1)) - aff
    if len(aff) >= 256 and count < len(aff) // 2:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import ArpackError, eigsh

        matrix = csr_matrix(lap, dtype="float64")
        v0 = np.random.default_rng(0).normal(size=len(lap))
        try:
            vals, vecs = eigsh(matrix, k=count, which="SA", v0=v0, tol=1e-6)
            top = eigsh(matrix, k=1, which="LA", v0=v0, tol=1e-6, return_eigenvectors=False)
            return np.concatenate((vals, top)), vecs
        except ArpackError:
            logging.info("話者推定の反復計算が収束しないため全固有値を計算します")
    return np.linalg.eigh(lap)


def _estimate_speakers(emb, max_speakers: int):
    """話者数の自動推定（NME-SC: 近傍数 p を振り、固有値ギャップが最も明確な p を採用）。
    Returns: (話者数, そのときの固有ベクトル)"""
    import numpy as np

    n = len(emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, 1.0)
    k_max = min(max_speakers, n - 1)
    p_min = max(4, int(np.sqrt(n)))
    p_list = sorted({min(n - 1, max(p_min, int(n * r)))
                     for r in (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2)})
    best = None
    neighbors = np.argsort(-sim, axis=1)
    for p in p_list:
        vals, vecs = _laplacian_eig(_pruned_affinity(sim, p, neighbors), k_max + 1)
        gaps = np.diff(vals[:k_max + 1])
        k = int(np.argmax(gaps)) + 1
        ratio = p / (gaps.max() / (vals[-1] + 1e-10) + 1e-10)
        if best is None or ratio < best[0]:
            best = (ratio, k, vecs)
    return best[1], best[2]


def _spectral_cluster(cv, num_speakers: int, max_speakers: int):
    """チャンク声紋 → ラベル。人数未指定なら複数サンプルで推定して中央値を採る。"""
    import numpy as np
    from sklearn.cluster import KMeans

    n = len(cv)
    if n < 2 or (n < 6 and not num_speakers):
        return np.zeros(n, dtype=int)
    max_points = 2500  # 固有値分解のコスト上限（2500点で1回約9秒）
    rng = np.random.default_rng(0)

    def sample():
        return np.sort(rng.choice(n, max_points, replace=False)) if n > max_points else np.arange(n)

    if num_speakers and num_speakers > 0:
        k = min(num_speakers, n)
    else:
        runs = 5 if n > max_points else 1
        k = int(np.median([_estimate_speakers(cv[sample()], max_speakers)[0] for _ in range(runs)]))
    if k <= 1:
        return np.zeros(n, dtype=int)

    sub = sample()
    emb = cv[sub]
    sim = emb @ emb.T
    np.fill_diagonal(sim, 1.0)
    p = min(len(emb), max(4, int(np.sqrt(len(emb))), int(len(emb) * 0.05)))
    _, spec = _laplacian_eig(_pruned_affinity(sim, p), k)
    feats = spec[:, :k]
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-8)
    sub_labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(feats)

    # サンプルで得た重心に全チャンクを割り当て、重心の更新を数回（k-means）
    cents = np.stack([emb[sub_labels == c].mean(axis=0) for c in range(k)])
    for _ in range(10):
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)
        labels = (cv @ cents.T).argmax(axis=1)
        new = np.stack([cv[labels == c].mean(axis=0) if (labels == c).any() else cents[c]
                        for c in range(k)])
        if np.allclose(new, cents):
            break
        cents = new
    return labels


def _merge_tiny(labels, vecs, windows, fixed_count: bool):
    """発話がごく短いクラスタ（咳・雑音・混信など）を最も近い話者へ吸収する"""
    import numpy as np

    if fixed_count:
        return labels
    durations = np.array([e - s for s, e in windows]) * (HOP_SEC / WIN_SEC)
    total = durations.sum()
    limit = max(MIN_CLUSTER_SEC, total * 0.005)
    for _ in range(3):
        cents = {int(c): vecs[labels == c].mean(axis=0) for c in np.unique(labels)}
        small = [c for c in cents if durations[labels == c].sum() < limit]
        big = [c for c in cents if c not in small]
        if not small or not big:
            break
        mat = np.stack([cents[b] / (np.linalg.norm(cents[b]) or 1.0) for b in big], axis=1)
        for c in small:
            idx = np.where(labels == c)[0]
            labels[idx] = np.array(big)[(vecs[idx] @ mat).argmax(axis=1)]
    return labels


def _smooth(labels, min_run: int = 2):
    """1窓だけ話者が飛ぶようなチラつきを前後に合わせて除去"""
    labels = labels.copy()
    n = len(labels)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        run = j - i + 1
        if run < min_run and 0 < i and j < n - 1 and labels[i - 1] == labels[j + 1]:
            labels[i:j + 1] = labels[i - 1]
        i = j + 1
    return labels


def _recheck_long_segments(data, segments, word_speakers, centroids, cluster_names,
                           min_sec: float = 3.0, margin: float = 0.08) -> int:
    """3秒以上の一続きの発言は、発言全体の声紋でもう一度話者を確かめる。
    1.5秒窓より長い音声の声紋のほうが信頼できるため、明確に別の話者に近ければ付け替える。"""
    import numpy as np

    targets, chunks = [], []
    for si, seg in enumerate(segments):
        labels = word_speakers.get(si) or []
        if not labels or seg["end"] - seg["start"] < min_sec:
            continue
        name, count = Counter(labels).most_common(1)[0]
        if count / len(labels) < 0.8:  # 発言の途中で本当に話者が替わっている可能性 → 触らない
            continue
        s, e = seg["start"], min(seg["end"], seg["start"] + 30.0)
        chunk = data[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)]
        if len(chunk) >= int(min_sec * SAMPLE_RATE * 0.8):
            targets.append((si, name))
            chunks.append(chunk)
    if not chunks:
        return 0
    vecs = _embed_chunks(chunks, batch_size=16)
    cids = list(centroids.keys())
    mat = np.stack([centroids[c] for c in cids], axis=1)
    name_to_cid = {cluster_names[c]: c for c in cids}
    changed = 0
    for (si, name), vec in zip(targets, vecs):
        sims = vec @ mat
        best = int(np.argmax(sims))
        cur = cids.index(name_to_cid[name]) if name in name_to_cid else None
        if cur is not None and best != cur and sims[best] - sims[cur] > margin:
            word_speakers[si] = [cluster_names[cids[best]]] * len(word_speakers[si])
            changed += 1
    logging.info(f"長い発言の話者を再確認: {len(targets)}件中 {changed}件を修正")
    return changed


def _name_clusters(centroids: dict, order: list, match_similarity: float):
    """クラスタ → 表示名。声紋DBと照合（類似度の高い組から貪欲に確定し、同じ人物が
    2クラスタに付かないようにする）。未知話者は登場順に 話者A, 話者B...

    別の会議・別の日の録音では同じ人でも類似度が 0.35〜0.7 程度まで下がる（実測）ので、
    match_similarity 以上なら確定、それ未満でも WEAK 以上で「他の人物・他の話者より
    はっきり近い（差 MATCH_MARGIN 以上）」なら確定する。声紋は会議ごとの塊で持ち、
    いちばん近い会議の塊との類似度を使う（同じ部屋・同じマイクの会議ほど近い）。
    Returns: (cluster_names, matched)"""
    groups = load_voiceprint_groups()
    score = {(cid, name): max(float(cent @ g) for g in vecs)
             for cid, cent in centroids.items() for name, vecs in groups.items()}
    weak = max(WEAK_MATCH_FLOOR, match_similarity - 0.2)
    cluster_names, used, matched = {}, set(), {}
    for (cid, name), sim in sorted(score.items(), key=lambda x: -x[1]):
        if sim < weak:
            break
        if cid in cluster_names or name in used:
            continue
        # 他のクラスタに付いた名前も比較に含め、次点への繰り上げを防ぐ。
        others = [v for (c, n), v in score.items() if c == cid and n != name]
        margin = MATCH_MARGIN if sim < match_similarity else STRONG_MATCH_MARGIN
        if others and sim - max(others) < margin:
            continue
        if sim < match_similarity:
            rivals = [v for (c, n), v in score.items()
                      if (c == cid and n != name and n not in used)
                      or (n == name and c != cid and c not in cluster_names)]
            # 比べる相手がいない（登録1人・話者1人）時は、しきい値未満では決めない
            if not rivals or sim - max(rivals) < MATCH_MARGIN:
                continue
            # あいまいな一致は「この話者に一番近い人物」かつ「その人物に一番近い話者」の時だけ。
            # 名前が付いた後の人物・話者も比べる（実例: 未登録の人が、先に名前が付いた石川さんに
            # 0.56 で一番近いのに、残りの岡田さん 0.53 が付いていた）
            if any(v > sim for (c, n), v in score.items()
                   if (c == cid and n != name) or (n == name and c != cid)):
                continue
        cluster_names[cid] = name
        used.add(name)
        matched[name] = round(sim, 3)
    letter = 0
    for cid in order:
        if cid not in cluster_names:
            cluster_names[cid] = f"話者{chr(ord('A') + letter)}" if letter < 26 else f"話者{letter + 1}"
            letter += 1
    return cluster_names, matched


def _assign_words(segments: list[dict], label_at) -> dict:
    """各単語の中心時刻の話者を割り当てる → {seg_idx: [話者名 per word]}"""
    word_speakers = {}
    for si, seg in enumerate(segments):
        words = seg.get("words") or []
        if words:
            word_speakers[si] = [label_at((w["start"] + w["end"]) / 2) for w in words]
        else:
            word_speakers[si] = [label_at((seg["start"] + seg["end"]) / 2)]
    return word_speakers


# ---------------------------------------------------------------------
# 登録済みの声紋で、発言のまとまりごとに話者を見直す
# ---------------------------------------------------------------------
# 話者分離（pyannote・自前の両方）は「声の似た2人」（例: 女性2人）を1つの話者にまとめることがある。
# 1クラスタには1人しか名前を付けられないため、もう1人の発言はその人の名前で出てしまう。
# ここでは 2.5秒以上の発言のまとまりごとに声紋を取り、登録済みの別の人物にはっきり近い
# （しきい値＋0.05 以上、今の人物より 0.10 以上近い）区間が合計6秒・2区間以上あれば付け替える。

REFINE_MIN_SEC = 2.5
REFINE_MARGIN = 0.10
REFINE_MIN_TOTAL_SEC = 6.0
REFINE_MIN_RUNS = 2
REFINE_MAX_CHUNK_SEC = 20.0
LAST_STATS: dict = {}  # 直近の diarize() の付け替え数など（UI表示用）


def _speaker_runs(segments: list[dict], word_speakers: dict) -> list[tuple]:
    """単語ごとの話者ラベル → 同じ話者が続く区間 [(seg_idx, 語lo, 語hi, 開始, 終了, ラベル)]"""
    runs = []
    for si, seg in enumerate(segments):
        labels = word_speakers.get(si) or []
        words = seg.get("words") or []
        if not labels:
            continue
        if not words or len(labels) != len(words):
            runs.append((si, 0, len(labels) - 1, seg["start"], seg["end"], labels[0]))
            continue
        k = 0
        while k < len(labels):
            j = k
            while (j + 1 < len(labels) and labels[j + 1] == labels[k]
                   and words[j + 1]["start"] - words[j]["end"] <= REGION_GAP_SEC
                   and words[j + 1]["end"] - words[k]["start"] <= REFINE_MAX_CHUNK_SEC):
                j += 1
            runs.append((si, k, j, words[k]["start"], words[j]["end"], labels[k]))
            k = j + 1
    return runs


def _refine_with_voiceprints(data, segments: list[dict], word_speakers: dict,
                             match_similarity: float, own_centroids: dict | None = None) -> tuple[int, dict]:
    """登録済み声紋が2人以上ある時、発言のまとまりごとに照合して明確な別人を付け替える。
    own_centroids: {表示名: その話者クラスタの代表声紋}。今のクラスタの代表よりも REFINE_MARGIN 以上
    別人物に近い時だけ付け替える（未登録の話者Aの区間が、似た登録人物に部分的に奪われるのを防ぐ）。
    失敗してもこの見直しだけを諦め、話者分離の結果は保つ。
    Returns: (付け替えた区間数, {人物名: 類似度} 付け替えで一致した人物)"""
    try:
        return _refine_with_voiceprints_impl(data, segments, word_speakers, match_similarity, own_centroids or {})
    except Exception as e:
        logging.warning(f"声紋による話者の見直しに失敗したため、話者分離の結果をそのまま使います: {e}")
        return 0, {}


def _refine_with_voiceprints_impl(data, segments, word_speakers, match_similarity, own_centroids):
    groups = load_voiceprint_groups()
    if len(groups) < 2:
        return 0, {}
    import numpy as np

    runs = [r for r in _speaker_runs(segments, word_speakers) if r[4] - r[3] >= REFINE_MIN_SEC]
    chunks, targets = [], []
    for r in runs:
        a = int(r[3] * SAMPLE_RATE)
        b = min(int(min(r[4], r[3] + REFINE_MAX_CHUNK_SEC) * SAMPLE_RATE), len(data))
        if b - a >= int(REFINE_MIN_SEC * SAMPLE_RATE * 0.8):
            chunks.append(data[a:b])
            targets.append(r)
    if not chunks:
        return 0, {}
    vecs = _embed_chunks(chunks, batch_size=16, pack=True)
    mats = {name: np.stack(v) for name, v in groups.items()}
    owns = {}
    for label, cent in own_centroids.items():
        c = np.asarray(cent, dtype="float32").reshape(-1)
        if len(c) == vecs.shape[1]:
            owns[label] = c / (np.linalg.norm(c) or 1.0)
    proposals: dict = {}
    for r, vec in zip(targets, vecs):
        scores = {name: float((mat @ vec).max()) for name, mat in mats.items()}
        best = max(scores, key=scores.get)
        cur = r[5]
        if best == cur or scores[best] < match_similarity + 0.05:
            continue
        if scores[best] - max(v for name, v in scores.items() if name != best) < REFINE_MARGIN:
            continue
        if cur in owns and scores[best] - float(owns[cur] @ vec) < REFINE_MARGIN:
            continue  # 今のクラスタの代表と同じくらい近い＝その話者本人の声と区別できない
        proposals.setdefault((cur, best), []).append((r, scores[best]))
    changed, matched = 0, {}
    for (cur, best), items in proposals.items():
        total = sum(r[4] - r[3] for r, _ in items)
        if len(items) < REFINE_MIN_RUNS or total < REFINE_MIN_TOTAL_SEC:
            continue
        for r, sim in items:
            labels = word_speakers[r[0]]
            for k in range(r[1], min(r[2], len(labels) - 1) + 1):
                labels[k] = best
            changed += 1
            matched[best] = max(matched.get(best, 0.0), round(sim, 3))
        logging.info(f"声紋で話者を見直し: {cur} → {best}（{len(items)}区間・{total:.0f}秒）")
    return changed, matched


def cluster_candidates(cluster_embeddings: dict, top: int = 3) -> dict:
    """話者ごとの声紋（結果フォルダの speaker_clusters.json）を登録済みの人物と照合し、
    近い順に {話者ラベル: [(人物, 類似度), ...]} を返す。GPU・モデル不要（numpyのみ）。
    「話者に名前を付ける」で、どの登録人物に近いかの目安として表示する。"""
    groups = load_voiceprint_groups()
    if not groups or not cluster_embeddings:
        return {}
    import numpy as np

    out = {}
    for label, vec in cluster_embeddings.items():
        try:
            v = np.asarray(vec, dtype="float32").reshape(-1)
            v = v / (np.linalg.norm(v) or 1.0)
            scores = sorted(((name, float(max(float(v @ g) for g in vecs))) for name, vecs in groups.items()
                             if len(vecs) and len(vecs[0]) == len(v)), key=lambda x: -x[1])
        except Exception:
            continue
        out[label] = [(name, round(s, 2)) for name, s in scores[:top]]
    return out


def split_speaker(wav_path: str, utterances: list[dict], speaker: str, k: int = 2,
                  match_similarity: float = 0.55) -> dict:
    """1つの話者ラベルの発言を、声紋で k 人に分け直す（声の似た2人が1人にまとめられた時用）。
    発言ごとに声紋を取り k-means で分け、いちばん大きい組は元の名前のまま、残りは
    「<名前>（2）」のように番号を付ける。登録済みの人物にしきい値以上で近い組には、その名前を付ける。
    Returns: {"labels": {発言index: 新ラベル}, "names": [ラベル...], "counts": {ラベル: 発言数},
              "candidates": {ラベル: [(人物, 類似度)]}, "separation": 組同士の類似度（高いほど似ていて分けにくい）}"""
    import numpy as np
    from sklearn.cluster import KMeans

    data = _load_wav(wav_path)
    idxs = [i for i, u in enumerate(utterances) if u.get("speaker") == speaker]
    if len(idxs) < k * 2:
        raise ValueError(f"「{speaker}」の発言が {len(idxs)} 件しかなく、{k}人に分けられません")
    chunks, embedded = [], []
    for i in idxs:
        u = utterances[i]
        a = int(u["start"] * SAMPLE_RATE)
        b = min(int(min(u["end"], u["start"] + REFINE_MAX_CHUNK_SEC) * SAMPLE_RATE), len(data))
        if b - a >= int(0.5 * SAMPLE_RATE):
            chunks.append(data[a:b])
            embedded.append(i)
    if len(embedded) < k * 2:
        raise ValueError("0.5秒以上の発言が少なすぎて分けられません")
    vecs = _embed_chunks(chunks, batch_size=16)
    durations = np.array([utterances[i]["end"] - utterances[i]["start"] for i in embedded])
    long_mask = durations >= 1.0
    fit = vecs[long_mask] if long_mask.sum() >= k * 2 else vecs
    labels_fit = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(fit)
    cents = np.stack([_mean_unit(fit[labels_fit == c]) if (labels_fit == c).any() else fit.mean(axis=0)
                      for c in range(k)])
    labels = (vecs @ cents.T).argmax(axis=1)  # 短い発言も含めて重心に割り当て直す
    order = [c for c in sorted(range(k), key=lambda c: -(labels == c).sum()) if (labels == c).any()]  # 空の組は除く
    groups = load_voiceprint_groups()
    cands = {}
    for c in order:
        cands[c] = sorted(((n, float(max(float(cents[c] @ g) for g in vecs_))) for n, vecs_ in groups.items()),
                          key=lambda x: -x[1])[:3] if groups else []
    # 元の名前は、その人物の登録声紋にいちばん近い組に付ける（登録があれば）。無ければいちばん大きい組
    keep = order[0]
    if speaker in groups:
        keep = max(order, key=lambda c: next((sim for n, sim in cands[c] if n == speaker), -1.0))
    taken = {u.get("speaker") for u in utterances if u.get("speaker")}  # 既にある「名前（2）」と重ねない
    names, used, suffix = {}, {speaker}, 2
    for c in [keep] + [c for c in order if c != keep]:
        cand = cands[c]
        matched_name = (cand[0][0] if cand and cand[0][1] >= match_similarity
                        and cand[0][0] not in used and cand[0][0] not in taken else None)
        if c == keep and (speaker in groups or not matched_name):
            name = speaker  # 登録済みの本人の組、または登録人物に近い組が無い時の大きい組
        elif matched_name:
            name = matched_name
        else:
            while f"{speaker}（{suffix}）" in taken or f"{speaker}（{suffix}）" in used:
                suffix += 1
            name = f"{speaker}（{suffix}）"
            suffix += 1
        used.add(name)
        names[c] = (name, [(n, round(sim, 2)) for n, sim in cand])
    result_labels = {i: names[int(c)][0] for i, c in zip(embedded, labels)}
    majority = names[order[0]][0]
    for i in idxs:  # 声紋を取れなかったごく短い発言は、いちばん大きい組へ
        result_labels.setdefault(i, majority)
    counts = {}
    for lab in result_labels.values():
        counts[lab] = counts.get(lab, 0) + 1
    separation = max((float(cents[a] @ cents[b]) for a in order for b in order if a < b), default=0.0)
    return {"labels": result_labels, "names": [names[c][0] for c in order], "counts": counts,
            "candidates": {names[c][0]: names[c][1] for c in order}, "separation": round(separation, 3)}


def diarize(wav_path: str, segments: list[dict], num_speakers: int = 0,
            max_speakers: int = 12, match_similarity: float = 0.55,
            hf_token: str = "", progress_cb=None, review_tracks=None):
    """話者分離＋声紋DB照合を実行する。

    hf_token があり pyannote.audio が入っていれば pyannote（高精度）、
    無ければ（または失敗したら）自前のスペクトルクラスタリングを使う。

    Returns:
        word_speakers: {seg_idx: [話者名 per word]}（単語が無いセグメントは長さ1のリスト）
        cluster_embeddings: {話者名: 声紋ベクトル(ECAPA)} … UIでの割り当て→声紋保存用
        matched: {話者名: 類似度} … 声紋DBと照合できた人物
    失敗・ライブラリ未導入時は ({}, {}, {}) を返す。
    """
    if not available():
        return {}, {}, {}
    LAST_STATS.clear()
    if hf_token and pyannote_available():
        try:
            return _diarize_pyannote(wav_path, segments, num_speakers, max_speakers,
                                     match_similarity, hf_token, review_tracks)
        except Exception as e:
            logging.exception(f"pyannoteでの話者分離に失敗したため自前方式に切り替えます: {e}")
    return _diarize_spectral(wav_path, segments, num_speakers, max_speakers, match_similarity)


def backend_label(hf_token: str) -> str:
    return "pyannote" if hf_token and pyannote_available() else "声紋クラスタリング"


def _diarize_spectral(wav_path, segments, num_speakers, max_speakers, match_similarity):
    import numpy as np

    try:
        data = _load_wav(wav_path)
        audio_end = len(data) / SAMPLE_RATE
        regions = [(s, min(e, audio_end)) for s, e in _speech_regions(segments) if s < audio_end]
        windows = _make_windows(regions)
        if not windows:
            return {}, {}, {}

        chunks = [data[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] for s, e in windows]
        keep = [i for i, c in enumerate(chunks) if len(c) >= int(0.3 * SAMPLE_RATE)]
        windows = [windows[i] for i in keep]
        chunks = [chunks[i] for i in keep]
        if not chunks:
            return {}, {}, {}
        vecs = _embed_chunks(chunks)

        cv, groups = _chunk_windows(vecs, windows)
        chunk_labels = _spectral_cluster(cv, num_speakers, max_speakers)
        labels = np.zeros(len(windows), dtype=int)
        for g, lab in zip(groups, chunk_labels):
            labels[g] = lab
        labels = _merge_tiny(labels, vecs, windows, fixed_count=bool(num_speakers))
        labels = _smooth(labels)
        # 平滑化で消えたクラスタが「幻の話者」として残らないよう、重心は平滑化後に計算する
        centroids = {}
        for c in np.unique(labels):
            m = vecs[labels == c].mean(axis=0)
            centroids[int(c)] = m / (np.linalg.norm(m) or 1.0)

        first_seen = {}
        for i, c in enumerate(labels):
            first_seen.setdefault(int(c), i)
        order = sorted(centroids, key=lambda c: first_seen.get(c, 1 << 30))
        cluster_names, matched = _name_clusters(centroids, order, match_similarity)

        centers = np.array([(s + e) / 2 for s, e in windows])
        idx_sorted = np.argsort(centers)
        centers_sorted = centers[idx_sorted]

        def label_at(t: float) -> str:
            k = int(np.searchsorted(centers_sorted, t))
            cand = [x for x in (k - 1, k) if 0 <= x < len(centers_sorted)]
            best = min(cand, key=lambda x: abs(centers_sorted[x] - t))
            return cluster_names[int(labels[idx_sorted[best]])]

        word_speakers = _assign_words(segments, label_at)
        _recheck_long_segments(data, segments, word_speakers, centroids, cluster_names)
        cluster_embeddings = {cluster_names[cid]: centroids[cid] for cid in centroids}
        refined, extra = _refine_with_voiceprints(data, segments, word_speakers, match_similarity, cluster_embeddings)
        matched.update(extra)
        LAST_STATS.update(refined=refined)
        logging.info(f"話者分離完了(声紋クラスタリング): {len(centroids)}名 / 照合={matched} / 声紋で見直し={refined}区間")
        return word_speakers, cluster_embeddings, matched
    except Exception as e:
        logging.exception(f"話者分離に失敗したためスキップします: {e}")
        return {}, {}, {}


# ---------------------------------------------------------------------
# pyannote.audio（WhisperX / kotoba-whisper-v2.2 と同じ話者分離エンジン）
# ---------------------------------------------------------------------

PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"
_pya_pipeline = None


def pyannote_available() -> bool:
    try:
        return importlib.util.find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:
        return False


def _patch_speechbrain_lazy_modules() -> None:
    """speechbrainの遅延モジュールは inspect から触られた時だけ無視する作りだが、
    判定が "/inspect.py" 固定のため Windows（パスが \\ 区切り）では効かない。
    その結果、pyannote読み込み中の inspect.stack() が未導入の k2 を読みに行って失敗し、
    自前方式へ落ちていた。読み込めない遅延モジュールは「属性なし」として扱わせる。"""
    try:
        from speechbrain.utils import importutils
    except ImportError:
        return
    lazy = getattr(importutils, "LazyModule", None)
    if lazy is None or getattr(lazy, "_st_patched", False):
        return
    original = lazy.__getattr__

    def __getattr__(self, attr):
        try:
            return original(self, attr)
        except ImportError as e:
            raise AttributeError(attr) from e

    lazy.__getattr__ = __getattr__
    lazy._st_patched = True


def prepare_imports(hf_token=""):
    """認識中に分離用の依存モジュール・CPU上の重みを準備。GPU転送は本処理まで待つ。"""
    try:
        _patch_speechbrain_lazy_modules()
        importlib.import_module("pyannote.audio")
        importlib.import_module("speechbrain.inference.speaker")
        if hf_token:
            _load_pyannote(hf_token)
        from . import punctuate
        punctuate._janome()
    except Exception:
        logging.debug("話者分離の事前読み込みを省略", exc_info=True)


def _load_pyannote(hf_token: str):
    global _pya_pipeline
    if _pya_pipeline is None:
        _patch_speechbrain_lazy_modules()
        from pyannote.audio import Pipeline
        logging.info(f"pyannote ({PYANNOTE_MODEL}) をロード中...")
        _pya_pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, token=hf_token)
    return _pya_pipeline


def _get_pyannote(hf_token: str):
    import torch
    pipe = _load_pyannote(hf_token)
    if torch.cuda.is_available() and getattr(getattr(pipe, "device", None), "type", None) != "cuda":
        pipe.to(torch.device("cuda"))
    return pipe


def _solo_turns(turns):
    """重なりを許す検出結果から、一人の声だけがある区間を取り出す。"""
    events = []
    for start, end, speaker in turns:
        if start < end:
            events.extend(((start, 1, speaker), (end, -1, speaker)))
    active, solo = Counter(), []
    prev = 0.0
    for t, delta, speaker in sorted(events):
        if t > prev and len(active) == 1:
            only = next(iter(active))
            if solo and solo[-1][1:] == (prev, only):
                solo[-1] = (solo[-1][0], t, only)
            else:
                solo.append((prev, t, only))
        active[speaker] += delta
        if not active[speaker]:
            del active[speaker]
        prev = t
    return solo


@dataclass
class _ReplyCheck:
    span: list
    start: float
    end: float
    original: tuple
    candidate: str = ""   # 重複区間や直後の発言で既に観測した声
    reason: str = ""
    reference: tuple | None = None


def _reply_checks(words, indices, spans, labels, turns, starts, names, tracks):
    """再照合する範囲だけを選ぶ。字幕の時刻や、発話全体の話者は動かさない。"""
    def who(k):
        i, j = indices[k]
        return labels[i][j]

    def phrase(i, j):
        return "".join(w["word"] for w in words[i:j]).strip(" 、。？！?!，,")

    track_starts = [t[0] for t in tracks]
    covered = 0
    for pos, (i, j) in enumerate(spans):
        if not i or i < covered:
            continue
        a = words[i]["start"]
        gap = a - words[i - 1]["end"]
        head = phrase(i, j)
        # 短い「はい」単体に声が収まらないときは続く返事も使う。
        # 質問者が「はい」と答えた人に続けて話し始めた場合は混ぜない。
        joined = False
        if head == "はい" and pos + 1 < len(spans):
            k, stop = spans[pos + 1]
            if (k == j and words[k]["start"] - words[j - 1]["end"] <= .12
                    and words[stop - 1]["end"] - a <= 1.6
                    and phrase(k, stop) in ("はい", "そうです", "そうですね", "分かりました",
                                             "わかりました", "了解です", "大丈夫です", "お願いします")):
                # 区間中に話者が何度も往復する場合のみ、割れたラベルをまとめて再判定。
                flips = bisect_left(starts, words[stop - 1]["end"]) - bisect_right(starts, a)
                if all(who(t) == who(i) for t in range(i, stop)) or flips >= 4:
                    j, joined, covered = stop, True, stop
        b, cur = words[j - 1]["end"], who(i)
        if not .12 <= b - a <= 1.6:
            continue
        original = tuple(who(k) for k in range(i, j))
        if not joined and len(set(original)) > 1:
            continue
        before = "".join(w["word"] for w in words[max(0, i - 6):i]).rstrip()
        question = re.search(r"(?:[？?]|ですかね?|ますかね?|でしょうか|よ。?ね(?:。?確か)?)[、。]?$", before)
        after = words[j]["start"] if j < len(words) else b + .24
        stop = min(b + .24, after)
        # 本文と次の承諾の間に孤立した「はい」。余白に雑音を入れず、後続者の
        # 見本でも裏付けが取れる場合だけ「分かりました」と同じ人にまとめる。
        if (head == "はい" and gap >= 1 and 1 <= after - b <= 4 and .4 <= b - a <= .7
                and j < len(words) and who(i - 1) == cur != who(j)
                and phrase(j, min(j + 6, len(words))).startswith(("分かりました", "わかりました", "承知しました"))):
            yield _ReplyCheck(indices[i:j], a - .04, b + .04, original, who(j), "onset")
            continue
        # 「そうですね、かしこまりました」などを短い先頭語だけで判定しない。
        if head in ("そうですね", "そうそう") and after - b <= .12 and (gap >= .5 or question):
            for k in range(j + 1, min(len(words), j + 7) + 1):
                end = words[k - 1]["end"]
                if end - a > 1.8 or who(k - 1) != cur or words[k - 1]["start"] - words[k - 2]["end"] > .25:
                    break
                if phrase(j, k) in ("かしこまりました", "そうなんですよ", "分かりました", "わかりました"):
                    if k == len(words) or words[k]["start"] - end >= .3:
                        yield _ReplyCheck(indices[i:k], a, end + .24, (cur,) * (k - i), reason="joined")
                        covered = k
                    break
            if covered > j:
                continue
        # 質問に続く「はい／そうです」の間に無音が長く割り当てられたとき。
        # 後半の発言と声が一致する場合に限り、先頭の「はい」を戻す。
        if (question and head == "はい" and not joined and who(i - 1) == cur and after - b <= .12
                and j < len(words) and who(j) != cur and pos + 1 < len(spans)):
            k, end = spans[pos + 1]
            if (k == j and phrase(k, end) == "そうです" and words[end - 1]["end"] - a <= 2
                    and all(who(t) == who(j) for t in range(k, end))
                    and (end == len(words) or words[end]["start"] - words[end - 1]["end"] >= .3)):
                yield _ReplyCheck(indices[i:j], a, words[end - 1]["end"] + .08, original, who(j), "delayed")
                covered = end
                continue
        # 別々の参加者の挨拶が続き、2人目の時刻が短すぎる場合は直後の空白まで聞く。
        if (head == "お願いします" and .8 <= gap <= 3 and after - b >= 1
                and before.rstrip("、。").endswith(head) and who(i - 1) == cur):
            yield _ReplyCheck(indices[i:j], a, min(after, a + 1.4), original, reason="greeting")
            continue
        # 「〜です。／はい分かりました。／〜」で返事の人がその前の一文も占めた場合。
        if (joined and head == "はい" and .4 <= gap <= 1.5 and after - b >= .6
                and j < len(words) and who(j) != cur and before.endswith(("です。", "ます。"))):
            k = i - 1
            while k and indices[k - 1][0] == indices[i - 1][0]:
                k -= 1
            if (k and words[k]["start"] - words[k - 1]["end"] >= .3
                    and 1.3 <= words[i - 1]["end"] - words[k]["start"] <= 4
                    and all(who(t) == cur for t in range(k, i))):
                yield _ReplyCheck(indices[k:i], words[k]["start"], words[i - 1]["end"],
                                  (cur,) * (i - k), who(j), "sentence")
        # 確認質問に「そうそう」と重なった場合、直前の独立した質問だけを再照合。
        if question and head == "そうそう" and who(i - 1) == cur and gap <= .12:
            active = tracks[bisect_left(track_starts, a):bisect_left(track_starts, b)]
            others = {names[c] for s, e, c in active if c in names and names[c] != cur and e - s >= .35}
            k = i - 1
            while (k and who(k - 1) == cur and a - words[k - 1]["start"] <= 2.5
                   and not words[k - 1]["word"].endswith(("、", "。", "？", "?"))):
                k -= 1
            if (len(others) == 1 and k and k < i - 2 and words[k - 1]["word"].endswith(("、", "。", "？", "?"))
                    and .8 <= a - words[k]["start"] <= 2.5):
                yield _ReplyCheck(indices[k:i], max(words[k]["start"], a - 1.2), a - .1,
                                  (cur,) * (i - k), others.pop(), "question")
        # 排他区間では後から相づちを入れた人が本文まで占めることがある。
        # 直前まで並行して話していた人を候補にし、声紋が合う時だけ本文を戻す。
        if tracks and head == "はい" and joined and gap < .22 and who(i - 1) == cur:
            lo = bisect_left(track_starts, a - 6)
            active = [(s, e, names[c]) for s, e, c in tracks[lo:bisect_left(track_starts, a - .6)]
                      if c in names and a - .12 <= e <= a + .32]
            others = {name for _, _, name in active if name != cur}
            if len(others) == 1 and any(name == cur for _, _, name in active):
                other = others.pop()
                k = i
                while (k and who(k - 1) == cur and a - words[k - 1]["start"] <= 2.0
                       and (k == i or words[k]["start"] - words[k - 1]["end"] < .3)):
                    k -= 1
                if (k and who(k - 1) == other and i - k >= 2 and a - words[k]["start"] >= .6
                        and any(name == other and s <= words[k]["start"] for s, _, name in active)):
                    yield _ReplyCheck(indices[k:i], words[k]["start"], a, (cur,) * (i - k), other, "overlap")
        if who(i - 1) != cur and len(set(original)) == 1:
            continue
        # 質問の語尾を返事の一部に割り当ててしまい、実際の応答が単語間の空白にある場合。
        if head in ("そうですね", "そうです", "なるほど") and gap < .1 and after - b >= 1.0 and j < len(words):
            p = bisect_left(starts, b)
            if (p < len(turns) and b + .2 <= starts[p] <= after - .45 and starts[p] - b <= 1.2
                    and names[turns[p][2]] == who(j) != cur and turns[p][1] >= after):
                # 認識の区切り直前に声が始まり、直後も同じ声なら1秒までのばす。
                end = min(turns[p][1], max(after, starts[p] + 1.), starts[p] + 1.3)
                yield _ReplyCheck(indices[i:j], starts[p], end, original, who(j), "delayed")
                continue
        # 「はい、ありますね」などで「はい」の時刻だけが質問の末尾と無音に
        # ずれた場合、次の音声の立ち上がりから短い肯定文の終わりまでを照合する。
        if question and head in ("はい", "ええ") and gap < .1 and after - b >= .6:
            p = bisect_right(starts, a)
            if (0 < p < len(turns) and turns[p - 1][1] <= a + max(.25, (b - a) / 2)
                    and b + .35 <= starts[p] and abs(starts[p] - after) < .25):
                for k in range(min(j + 6, len(words)), j, -1):
                    if phrase(j, k) not in ("あります", "ありますね", "できます", "できますね",
                                            "ございます", "ございますね", "そうです"):
                        continue
                    finish = words[k - 1]["end"]
                    target = who(k - 1)
                    if (target != cur and .5 <= finish - starts[p] <= 1.6
                            and all(who(t) in (cur, target) for t in range(i, k))):
                        end = min(finish + .12, words[k]["start"]) if k < len(words) else finish
                        if phrase(j, k).startswith("ございます"):
                            end = min(finish + .12, turns[p][1])
                        yield _ReplyCheck(indices[i:k], starts[p], end, tuple(who(t) for t in range(i, k)),
                                          target, "delayed")
                        covered = k
                    break
                if covered > j:
                    continue
        # 認識時刻より遅くまで声が続く相づち。次の話者の声を越えない範囲で
        # 末尾も拾い、短い相づちと次の発話の境界が一致した場合だけ採用する。
        if len(head) >= 4 and b - a < .55 and after - b >= .6 and gap < .1:
            p = bisect_left(starts, b)
            if (0 < p < len(turns) and abs(starts[p] - after) < .25 and turns[p - 1][1] > b + .4
                    and names[turns[p][2]] != cur):
                stop = min(a + 1.5, after, turns[p - 1][1])
                # 閉会時に挨拶が重なり、前の声でも直後の候補でも断定できない場合を区別。
                overlap = (head == "お願いします" and before.endswith("いたします")
                           and any(c in names and names[c] != cur and e - s >= .5
                                   for s, e, c in tracks[bisect_left(track_starts, a):bisect_left(track_starts, b)]))
                yield _ReplyCheck(indices[i:j], a, stop, original, names[turns[p][2]],
                                  "closing" if overlap else "delayed")
                continue
        # 話者切替が返事の末尾に遅れて現れた場合。後続の説明部分は声紋に入れない。
        if question and b - a <= .6 and j < len(words) and after - b <= .2 and who(j) != cur:
            p = bisect_left(starts, b - .12)
            if any(names[c] == who(j) and e - s >= .75
                   for s, e, c in turns[p:bisect_right(starts, b + .15)]):
                yield _ReplyCheck(indices[i:j], a - min(.04, max(0, gap)), stop, original, who(j), "onset")
                continue
        if stop - a < .45 or (gap < .25 and after - b < .22 and not joined):
            continue
        if gap < .22 and before.rstrip("、。").endswith(head):
            continue  # 「そうですそうです」の後半だけを別の人にしない
        candidate, reason = "", "joined" if joined else ""
        # 二人の会話で間を空けて同じ相づちが続いたとき。前後の本文の声と
        # 相づち同士の音色を比較する。短い無音を挟んだ連呼は対象外。
        if (head == "うん" and i >= 2 and j < len(words) and phrase(i - 1, i) == head
                and .8 <= gap <= 4 and after - b >= .35
                and who(i - 2) == who(j) != cur and len(names) == 2):
            yield _ReplyCheck(indices[i:j], a - .04, stop, original, who(j), "repeated",
                              (words[i - 1]["start"], min(a, words[i - 1]["end"] + .24)))
            continue
        # 話し手が説明を続ける間の「はい」。直前に重ねて発言した相手が一人なら
        # その相手の声紋との一致を調べる。発言の順番だけでは話者を変えない。
        if (head == "はい" and not joined and gap <= .1 and after - b >= .3
                and j < len(words) and who(j) == cur and tracks):
            left = bisect_left(track_starts, a - 4)
            active = tracks[left:bisect_left(track_starts, a)]
            other = {names[c] for s, e, c in active if c in names and names[c] != cur
                     and e - s >= .6 and a - 1.5 <= e <= a}
            if len(other) == 1 and any(c in names and names[c] == cur and s < a - 1.5 and a <= e
                                       for s, e, c in active):
                candidate, reason = other.pop(), "backchannel"
        if question and gap >= .25 and after - b >= .25:
            # 質問を挟んで会話を続けている相手が一人なら、ごく短い返事の裏付けに使う。
            lo, hi = bisect_left(starts, a - 25), bisect_right(starts, b + 25)
            nearby = [(s, e, names[c]) for s, e, c in turns[lo:hi] if e - s >= 1 and names[c] != cur]
            left = next((v for s, e, v in reversed(nearby) if e <= a and a - e <= 10), "")
            right = next((v for s, e, v in nearby if s >= b), "")
            if right and (left == right or joined):
                candidate, reason = right, "dialogue" if left == right else "answer"
        # 話者が一人に潰れた可能性だけが高い短い返事。ごく短い重なりや、
        # 間を置いた応答の直後に別の人が会話に戻る場合は、声が弱ければ未確定にする。
        if (not reason and j < len(words) and b - a <= .6 and after - b >= .3
                and head in ("そうです", "そうですね", "なるほど", "そうなんですね")):
            if who(j) == cur and any(c in names and names[c] != cur and e <= b and e > s
                                     for s, e, c in tracks[bisect_left(track_starts, a):bisect_left(track_starts, b)]):
                reason = "interjection"
            elif (who(j) != cur and gap >= .25 and after - b >= 2.5
                  and any(names[c] == who(j) and a - 6 <= e <= a - .5
                          for _, e, c in turns[bisect_left(starts, a - 20):bisect_left(starts, a)])):
                reason = "quiet"
        yield _ReplyCheck(indices[i:j], max(0, a - .04) if gap >= .04 else a, stop, original, candidate, reason)


def _assign_turns(segments, turns, names, reply_windows=None, tracks=()):
    """各単語と発話の重なりを話者別に合算。無音上の単語は最も近い発話に寄せる。"""
    starts = [s for s, _, _ in turns]
    tracks = sorted(tracks)
    # 非排他的な旧版の出力でも、直前の長い発言を見失わない。
    ends, latest = [], []
    for i, (_, end, _) in enumerate(turns):
        latest.append(i if not ends or end >= ends[-1] else latest[-1])
        ends.append(turns[latest[-1]][1])

    def coverage(a, b):
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        scores = Counter()
        for i in range(lo, hi):
            s, e, who = turns[i]
            overlap = min(b, e) - max(a, s)
            if overlap > 0:
                scores[who] += overlap
        return scores

    def speaker(word):
        a, b = word["start"], word["end"]
        pos = bisect_right(starts, a) - 1
        if (pos >= 0 and a < b <= turns[pos][1] and (not pos or ends[pos - 1] <= a)
                and (pos + 1 == len(turns) or b <= starts[pos + 1])):
            return names[turns[pos][2]]
        scores = coverage(a, b)
        if scores:
            return names[max(scores, key=scores.get)]
        # 語の長さが0秒なら時点を含む区間、間に落ちたら左右の近い方。
        mid = (a + b) / 2
        pos = bisect_right(starts, mid)
        choices = ([latest[pos - 1]] if pos else []) + ([pos] if pos < len(turns) else [])
        best = min(choices, key=lambda i: max(0, starts[i] - mid, mid - turns[i][1]))
        return names[turns[best][2]]

    from .utterances import response_spans
    labels = {i: [speaker(w) for w in seg.get("words") or [seg]] for i, seg in enumerate(segments)}
    # Whisperの「は」「い」等で別人になる場合、返事全体に重なる声で決める。
    # 重複発話や音の少ない区間は票が割れるため、時刻の近さだけで一人に寄せない。
    indices = [(i, j) for i, seg in enumerate(segments) for j, w in enumerate(seg.get("words") or [])
               if w.get("word")]
    words = [segments[i]["words"][j] for i, j in indices]
    spans = list(response_spans(words))
    track_starts = [s for s, _, _ in tracks]
    for start, end in spans:
        span = indices[start:end]
        a, b = words[start]["start"], words[end - 1]["end"]
        # 重なって数十msに縮んだ返事。別の話者が同時に話し始めて、
        # 次の十分な長さの発言まで同じ人が続く場合だけ、非排他区間を参照する。
        if (tracks and end < len(indices) and end == start + 1 and b - a < .12
                and words[start]["word"].strip(" 、。") == "そうですね"
                and .2 <= words[end]["start"] - b <= .5):
            i, j = span[0]
            onset = tracks[bisect_left(track_starts, a - .15):bisect_right(track_starts, b)]
            other = {names[k] for _, e, k in onset
                     if k in names and names[k] != labels[i][j] and e >= words[end]["start"] + 1}
            if len(other) == 1:
                labels[i][j] = other.pop()
                continue
        if len({labels[i][j] for i, j in span}) < 2:
            continue
        # 発言頭の音節に前の声や無音が入ったとき、長く伸びた先頭だけを短くして
        # 再集計する。字幕用の単語時刻は変更しない。
        first = words[start]
        if b - a >= .7 and first["end"] - a >= .48:
            a = max(a, first["end"] - max(.24, .12 * len(first["word"].strip())))
        scores = coverage(a, b)
        if scores:
            best = max(scores, key=scores.get)
            if scores[best] >= max(.1, .25 * (b - a), .65 * sum(scores.values())):
                for i, j in span:
                    labels[i][j] = names[best]
    if reply_windows is not None:
        reply_windows.extend(_reply_checks(words, indices, spans, labels, turns, starts, names, tracks))
    return labels


def _speaker_voiceprints(data, turns, max_sec: float = 90.0, samples=None):
    """pyannoteの各話者について、長めの発話から最大90秒分の声紋(ECAPA)を作る。
    （声紋DB・声紋登録はECAPAで統一しているため、照合用にECAPAで計算し直す）"""
    by_spk = {}
    for s, e, spk in turns:
        s, e = max(0.0, s), min(e, len(data) / SAMPLE_RATE)
        if e - s >= 1.5:
            s, e = s + EDGE_SEC, e - EDGE_SEC
        if e > s:
            by_spk.setdefault(spk, []).append((s, e))
    centroids, clips, slices = {}, [], {}
    for spk, spans in by_spk.items():
        spans = sorted(spans, key=lambda x: -(x[1] - x[0]))
        chunks, total = [], 0.0
        for s, e in spans:
            if e - s < 1.0 or total >= max_sec:
                continue
            t = s
            while t + 1.0 <= e and total < max_sec:  # 3秒ずつに区切る
                seg_end = min(t + 3.0, e)
                chunks.append(data[int(t * SAMPLE_RATE):int(seg_end * SAMPLE_RATE)])
                total += seg_end - t
                t = seg_end
        # ごく短い相づちだけで実名を確定しない。分離した話者ラベルは残す。
        if not chunks:
            continue
        slices[spk] = slice(len(clips), len(clips) + len(chunks))
        clips.extend(chunks)
    if not clips:
        return {}
    # 話者ごとにモデルを呼ばず、まとめて長さ順に処理してから元の話者に戻す。
    vectors = _embed_chunks(clips, batch_size=32, pack=True)
    for spk, subset in slices.items():
        vecs = vectors[subset]
        if samples is not None:
            samples[spk] = vecs
        # 重なった声・咳などの外れた切れ端を除いてから代表を作る（声紋DBとの照合が安定する）
        centroids[spk] = _mean_unit(_best_vectors(vecs, len(vecs)))
    return centroids


def _different_hums(data, check):
    """同じ「うん」同士で低域と倍音の比が大きく変わる場合のみ再分離の材料にする。"""
    import numpy as np

    def bands(start, end):
        chunk = data[max(0, int(start * SAMPLE_RATE)):int(end * SAMPLE_RATE)]
        if len(chunk) < 1280:
            return None
        frames = np.lib.stride_tricks.sliding_window_view(chunk, 1280)[::320]
        power = (np.abs(np.fft.rfft(frames * np.hanning(1280), n=1600)) ** 2).sum(axis=0)
        middle = power[16:33].sum()
        if middle < 1e-4:
            return None
        return 10 * np.log10((np.array([power[7:16].sum(), power[35:65].sum()]) + 1e-12) / middle)

    first = bands(*check.reference)
    last = bands(check.start, check.end)
    return first is not None and last is not None and np.linalg.norm(first - last) >= 12


def _recheck_replies(data, windows, labels, centers, samples=None):
    """間を挟んでも同じ話者になった返事を会議内の声だけで比較する。DBへの登録は行わない。"""
    if len(centers) < 2 or not windows:
        return 0
    targets, clips = [], []
    for check in windows:
        if not isinstance(check, _ReplyCheck):
            span, a, b = check
            check = _ReplyCheck(span, a, b, (labels[span[0][0]][span[0][1]],) * len(span))
        if (check.original[0] not in centers or
                any(labels[i][j] != prev for (i, j), prev in zip(check.span, check.original))):
            continue
        clip = data[max(0, int(check.start * SAMPLE_RATE)):int(check.end * SAMPLE_RATE)]
        if len(clip) >= (.18 if check.reason == "onset" else .45) * SAMPLE_RATE:
            targets.append(check)
            clips.append(clip)
    if not clips:
        return 0
    # 全員分の代表と比較。本人の声に近い場合や2人以上が拮抗する場合は維持する。
    changes = 0
    # 同じ返事を単独でも長い会議でも同条件で評価。ゼロ埋め部分は実長に含めない。
    vectors = _embed_chunks(clips, batch_size=32, min_samples=2 * SAMPLE_RATE)
    for check, vector in zip(targets, vectors):
        current = check.original[0]
        scores = {label: float(center @ vector) for label, center in centers.items()}
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        if ((check.reason in ("interjection", "quiet") and scores[first] < .25
             or check.reason == "closing" and first != current and scores[first] < .4)
                and scores[first] - scores[second] < .08):
            for i, j in check.span:
                labels[i][j] = "不明"
            changes += 1
            continue
        if check.reason == "repeated" and first == current and samples and check.candidate in centers:
            # 極短音の平均声紋が僅差でも、上位3断片と前後の会話がすべて同じ人を示すか。
            nearest = sorted(((float(value), label) for label, vectors in samples.items()
                              for value in vectors @ vector), reverse=True)[:3]
            if (scores[first] - scores[second] <= .07 and len(nearest) == 3 and nearest[-1][0] >= .12
                    and all(label == check.candidate for _, label in nearest) and _different_hums(data, check)):
                for i, j in check.span:
                    labels[i][j] = check.candidate
                changes += 1
            continue
        if (first == current and len(set(check.original)) == 1) or (check.candidate and check.candidate != first):
            continue
        score, margin = scores[first], scores[first] - scores[second]
        advantage = score - max((scores.get(v, 1.) for v in check.original if v != first), default=1.)
        strong = score >= .40 and margin >= .12 and advantage >= .16
        if not strong:
            # 短い音声は絶対値が下がる。代表値だけで判断せず、既に計算した
            # 非重複の発話断片でも上位2件が同じ人のときだけ、会話の流れを併用。
            if not samples or check.reason not in ("onset", "joined", "dialogue", "answer", "backchannel", "question"):
                continue
            if check.reason == "question":
                supported = score >= .28 and margin >= .09 and advantage >= .14
            elif check.reason == "backchannel":
                supported = score >= .22 and margin >= .035 and advantage >= .04
            elif check.reason == "joined":
                supported = score >= .32 and margin >= .14 and advantage >= .22
            elif check.reason == "onset":
                supported = score >= .16 and advantage >= .07
            elif check.reason == "dialogue":
                supported = score >= .16 and margin >= .06 and advantage >= .09
            else:
                supported = score >= .24 and margin >= .05 and advantage >= .1
            if not supported:
                continue
            nearest = sorted(((float(value), label) for label, vectors in samples.items()
                              for value in vectors @ vector), reverse=True)[:2]
            if len(nearest) < 2 or any(label != first for _, label in nearest):
                continue
            if check.reason == "backchannel" and nearest[-1][0] < .28:
                continue
        for i, j in check.span:
            labels[i][j] = first
        changes += 1
    return changes


def _uncertain_windows(rows, i):
    """未確定の短い応答のうち、前後から候補を一人に絞れる区間だけを返す。"""
    row, prev = rows[i], rows[i - 1]
    a, b, name = row["start"], row["end"], prev["speaker"]
    text = row["text"].rstrip("。、?!？！")
    following = rows[i + 1] if i + 1 < len(rows) else None
    gap = a - prev["end"]
    space = following["start"] - b if following else float("inf")
    if not .25 <= b - a <= 1.8 or name in ("", "不明") or gap < 0:
        return
    if (text == "お願いします" and prev["text"].rstrip("。、").endswith(("お願いします", "お願いいたします"))
            and gap < .15 and .45 <= b - a <= 1 and following and .9 <= space <= 3
            and following["speaker"] not in (name, "不明", "")
            and "ありがとう" in following["text"][:16]):
        # 連続した挨拶で先行者の語尾が被る。次の人の声が中盤と語尾の両方に残るか。
        return following["speaker"], .20, .08, [(a + .12, b + .25), (a + .24, b + .38)], None
    if text in ("そうです", "そうですね", "そうなんですね", "なるほど") and b - a <= .6 and i >= 2 and following:
        other = rows[i - 2]
        # 語尾が重なっている場合、次の発言の開始を越えない範囲で前半を除く。
        if (gap <= .1 and .4 <= space <= .8 and following["speaker"] == name and i + 2 < len(rows)
                and rows[i + 2]["speaker"] == other["speaker"] != name
                and a - other["end"] <= 25 and rows[i + 2]["start"] - b <= 25):
            return other["speaker"], .17, .07, [(a + .15, b + space), (a + .3, b + space)], None
        # 小声の応答が認識時刻より後にずれ、長い空白が残った場合。
        if (.25 <= gap <= 1 and 2.5 <= space <= 6 and a - other["end"] <= 6
                and following["speaker"] == other["speaker"] != name):
            return other["speaker"], .14, .08, [(b + .32, b + 1.02), (b + .36, b + 1.04)], None
    if not re.fullmatch(r"(?:はい|そうなんですね)[、 ]?(?:分かりました|わかりました|承知しました|.{2,8}ですね?)", text):
        return
    if (.8 <= gap <= 2.5 and space >= .65 and prev["end"] - prev["start"] >= 1.5
            and prev["text"].rstrip("。、").endswith(("ですけど", "ますけど"))):
        # 間を空けて同じ人が応答を続けた可能性。直前の声も別に確認。
        return name, .38, .14, [(a, b), (a, b + .24), (max(prev["start"], prev["end"] - 2), prev["end"])], None
    # 質問→短い応答→質問者の確認。質問と確認は同じ声でも、間の一文まで同一人物とは限らない。
    if .1 <= gap <= .4 and b - a >= 1:
        words = prev["words"]
        for k in range(len(words) - 1, 0, -1):
            t, end = words[k]["start"], words[k - 1]["end"]
            if prev["end"] - t > 2:
                break
            if (t - end >= .8 and words[k - 1]["word"].endswith(("?", "？"))
                    and end - prev["start"] >= 1.5 and prev["end"] - t >= .7):
                return name, .30, .12, [(a, b), (a + .12, b + min(.18, space)),
                                        (max(prev["start"], end - 2), end), (t, prev["end"])], k


def _reply_probes(rows):
    """(行, 開始語, 終了語, 声を調べる範囲, 除外する話者, 期待する話者) を返す。"""
    for i, row in enumerate(rows):
        if not row.get("words") or row.get("human") or row.get("proofread"):
            continue
        prev, words = rows[i - 1] if i else None, row["words"]
        after = rows[i + 1] if i + 1 < len(rows) else None
        s, e = row["start"], row["end"]
        text = row["text"].strip(" 、。!?？！")
        if row["speaker"] == "不明":
            if not prev:
                continue
            # 直前の質問と直後の復唱が同じ人でも、間の返答は会議全体の候補と別途照合する。
            between = (after and prev["speaker"] == after["speaker"] and after.get("speaker_inferred")
                       and prev["text"].endswith(("？", "?")) and .8 <= s - prev["end"] <= 6
                       and .05 <= after["start"] - e <= .5)
            ack = re.fullmatch(r"はい[、 ]?(?:わかりました|分かりました|承知しました|ありがとうございます)", text)
            if .45 <= e - s <= 2 and (between or (ack and 0 <= s - prev["end"] <= 1)):
                end = min(e + .14, after["start"]) if after else e
                yield i, 0, len(words), [(s, e), (s + .04, end)], prev["speaker"], None
            continue
        # 「〜しましょうか／そうですね。お願いします」では、提案が返事に巻き込まれやすい。
        if (prev and prev["speaker"] != row["speaker"] and 0 <= s - prev["end"] < 2
                and re.search(r"ましょうか[。？?、 ]*そうですね[。、 ]*お願いします$", text)):
            for k in range(1, len(words)):
                head = "".join(w["word"] for w in words[:k]).rstrip("。？?、 ")
                if head.endswith("ましょうか"):
                    end = words[k - 1]["end"]
                    if 1 <= end - s <= 3:
                        yield i, 0, k, [(s, end), (s + .3, end)], row["speaker"], prev["speaker"]
                    break
        # 単独の短い返事。直後が空白なら、時刻がずれた声も拾えるよう前後を変えて3回照合。
        for k, word in enumerate(words[1:], 1):
            if word["word"].strip("、。 ") in ("はい", "うん"):
                a, b = word["start"], word["end"]
                stop = words[k + 1]["start"] if k + 1 < len(words) else (after or {}).get("start", b)
                if (.15 <= b - a <= .4 and stop - b >= .85 and 0 <= a - words[k - 1]["end"] <= 1
                        and words[k - 1]["word"].endswith(("。", "?", "？"))):
                    first = max(words[k - 1]["end"], a - .14)
                    yield i, k, k + 1, [(first, b + .52), (a, b + .7), (a + .14, b + .7)], row["speaker"], None
                    continue
            # 質問と復唱の間で「はい」に続く説明だけ遅れて始まる場合。
            if k + 2 >= len(words):
                continue
            if word["word"].strip("、 ") != "はい" or words[k + 1]["start"] - word["end"] < .4:
                continue
            if not re.search(r"(?:ですか|ますか)[?？]?$", "".join(w["word"] for w in words[max(0, k-4):k])):
                continue
            if "".join(w["word"] for w in words[k+1:k+3]).rstrip("、。") not in ("ございますね", "ありますね"):
                continue
            a, b = words[k + 1]["start"], words[k + 2]["end"]
            if .75 <= b - a <= 1.5 and b - word["start"] <= 3:
                yield i, k, k + 3, [(a - .13, b), (a - .03, b - .15)], row["speaker"], None
                break


def _resolve_reply_parts(wav_path, rows, centers, threshold):
    """複数の切り出しで同じ話者が十分な差で勝った発言だけを分ける。"""
    import soundfile as sf
    from .utterances import _finish
    probes = list(_reply_probes(rows))
    if not probes:
        return
    clips = []
    with sf.SoundFile(wav_path) as audio:
        if audio.samplerate != SAMPLE_RATE or audio.channels != 1:
            return
        probes = [p for p in probes if all(0 <= a and b <= len(audio) / SAMPLE_RATE for a, b in p[3])]
        for _, _, _, ranges, _, _ in probes:
            for a, b in ranges:
                audio.seek(round(a * SAMPLE_RATE))
                clips.append(audio.read(round((b - a) * SAMPLE_RATE), dtype="float32"))
    if not clips:
        return
    vectors = iter(_embed_chunks(clips, batch_size=32, min_samples=2 * SAMPLE_RATE))
    changes = {}
    for i, start, stop, ranges, excluded, expected in probes:
        winners = set()
        # 短い音声は絶対値が低くなるので、全3区間で次点に対してより大きな差を求める。
        minimum, margin = (.25, .12) if len(ranges) == 3 else (.29, .09)
        for _ in ranges:
            vector = next(vectors)
            (score, name), (other, _runner) = sorted(
                ((float(c @ vector), label) for label, c in centers.items()), reverse=True)[:2]
            winners.add(name if score >= minimum and score - other >= margin else None)
        if len(winners) == 1 and (name := winners.pop()) and name != excluded and (not expected or name == expected):
            changes.setdefault(i, []).append((start, stop, name))
    for i in sorted(changes, reverse=True):
        row, words = rows[i], rows[i]["words"]
        cursor, parts = 0, []
        for start, stop, name in sorted(changes[i]):
            if start < cursor:
                continue
            if start > cursor:
                parts.append(_finish(dict(row, words=words[cursor:start]), threshold))
            parts.append(_finish(dict(row, words=words[start:stop], speaker=name, speaker_inferred=True), threshold))
            cursor = stop
        if cursor < len(words):
            parts.append(_finish(dict(row, words=words[cursor:]), threshold))
        rows[i:i + 1] = parts


def resolve_uncertain(wav_path, rows, centers, threshold):
    """発話整形で初めて分かれた応答も含めて再照合。短い区間だけを読み、一括で声紋を計算。"""
    if len(centers) < 2:
        return
    _resolve_context(wav_path, rows, centers, threshold)
    _resolve_reply_parts(wav_path, rows, centers, threshold)


def _resolve_context(wav_path, rows, centers, threshold):
    checks = []
    for i, row in enumerate(rows):
        if i and row["speaker"] == "不明":
            spec = _uncertain_windows(rows, i)
            if spec and spec[0] in centers:
                checks.append((i, *spec))
    if not checks:
        return
    import soundfile as sf
    from .utterances import _finish
    clips = []
    with sf.SoundFile(wav_path) as source:
        if source.samplerate != SAMPLE_RATE:
            return
        # 録音末尾に十分な音声がない候補があっても、他の候補の再照合は続ける。
        checks = [check for check in checks if all(
            0 <= a and min(b, len(source) / SAMPLE_RATE) - a >= .3 for a, b in check[4])]
        if not checks:
            return
        for _, _, _, _, windows, _ in checks:
            for start, end in windows:
                source.seek(round(start * SAMPLE_RATE))
                chunk = source.read(round((end - start) * SAMPLE_RATE), dtype="float32")
                clips.append(chunk.mean(axis=1) if chunk.ndim > 1 else chunk)
    vectors = iter(_embed_chunks(clips, batch_size=32, min_samples=2 * SAMPLE_RATE))
    changes = []
    for i, name, minimum, margin, windows, split in checks:
        scores = []
        for _ in windows:
            vector = next(vectors)
            best = float(centers[name] @ vector)
            runner = max(float(c @ vector) for label, c in centers.items() if label != name)
            scores.append((best, best - runner))
        if split:
            middle, _ = scores.pop()
            question, lead = scores.pop()
            if (middle > min(scores[0][0], scores[1][0]) - .14 or question - middle < .14
                    or question < .21 or lead < .12):
                continue
        if all(score >= minimum and delta >= margin for score, delta in scores):
            changes.append((i, name, split))
    for i, name, split in reversed(changes):
        rows[i].update(speaker=name, speaker_inferred=True)
        if split:
            prev = rows[i - 1]
            tail = prev["words"][split:]
            prev["words"] = prev["words"][:split]
            _finish(prev, threshold)
            rows.insert(i, _finish({"speaker": "不明", "words": tail}, threshold))


def _diarize_pyannote(wav_path, segments, num_speakers, max_speakers, match_similarity, hf_token,
                      review_tracks=None):
    import torch

    data = _load_wav(wav_path)
    pipe = _get_pyannote(hf_token)
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers else {"max_speakers": int(max_speakers)}
    out = pipe({"waveform": torch.from_numpy(data)[None, :], "sample_rate": SAMPLE_RATE}, **kwargs)
    ann = getattr(out, "exclusive_speaker_diarization", None) or getattr(out, "speaker_diarization", out)
    turns = sorted((seg.start, seg.end, spk) for seg, _, spk in ann.itertracks(yield_label=True))
    if not turns:
        return {}, {}, {}

    full = getattr(out, "speaker_diarization", None)
    tracks = [(s.start, s.end, spk) for s, _, spk in full.itertracks(yield_label=True)] if full else turns
    order = list(dict.fromkeys(spk for _, _, spk in turns))
    solo = [turn for turn in _solo_turns(tracks) if turn[2] in order]
    samples = {}
    centroids = _speaker_voiceprints(data, solo, samples=samples)
    cluster_names, matched = _name_clusters(centroids, order, match_similarity)
    replies = []
    word_speakers = _assign_turns(segments, turns, cluster_names, replies, tracks)
    cluster_embeddings = {cluster_names[spk]: vec for spk, vec in centroids.items()}
    refined, extra = _refine_with_voiceprints(data, segments, word_speakers, match_similarity, cluster_embeddings)
    try:
        refined += _recheck_replies(data, replies, word_speakers, cluster_embeddings,
                                    {cluster_names[c]: v for c, v in samples.items()})
    except Exception:
        logging.warning("短い応答の照合を省略し、話者区間の判定を維持します", exc_info=True)
    matched.update(extra)
    if review_tracks is not None:
        review_tracks.extend((s, e, cluster_names[k]) for s, e, k in tracks if k in centroids)
    LAST_STATS.update(refined=refined)
    logging.info(f"話者分離完了(pyannote): {len(order)}名 / 発話区間{len(turns)} / 照合={matched} / 声紋で見直し={refined}区間")
    return word_speakers, cluster_embeddings, matched


# =====================================================================
# 声紋DB
# =====================================================================

INVALID_NAME_CHARS = r'\/:*?"<>|'


def validate_name(name: str) -> str | None:
    """声紋名として使えない場合はエラーメッセージを返す（ファイル名と一致させるため）"""
    if not name.strip():
        return "名前が空です"
    bad = [c for c in INVALID_NAME_CHARS if c in name]
    if bad:
        return f"名前に使えない文字が含まれています: {' '.join(bad)}"
    return None


def _safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip() or "unknown"


def _profile_path(name: str) -> Path:
    return VOICEPRINTS_DIR / f"{_safe_filename(name)}.npy"


def _load_profile_matrix(path: Path):
    import numpy as np
    arr = np.load(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.astype("float32")


def _tags_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _load_profile(path: Path):
    """声紋ファイル → (行列, 各行の出どころタグ)。タグ: "enroll"=登録音声 /
    "job:<結果フォルダ名>"=その会議から学習 / "legacy"=タグ導入前の分"""
    import json
    mat = _load_profile_matrix(path)
    tags = []
    tp = _tags_path(path)
    if tp.exists():
        try:
            tags = json.loads(tp.read_text(encoding="utf-8")).get("tags", [])
        except Exception:
            tags = []
    if len(tags) != len(mat):
        tags = ["legacy"] * len(mat)
    return mat, tags


def _save_profile(path: Path, mat, tags: list[str]) -> None:
    import json

    import numpy as np
    VOICEPRINTS_DIR.mkdir(parents=True, exist_ok=True)
    # 上限を超えたら、登録音声以外の古い会議の分から丸ごと捨てる
    while len(mat) > MAX_PROFILE_SAMPLES:
        # 会議から学習した分 → タグ導入前の分（昔の登録音声を含む）の順に捨てる
        old = next((t for t in tags if t.startswith("job:")), None) or             next((t for t in tags if t != "enroll"), None)
        keep = [i for i, t in enumerate(tags) if t != old] if old else []
        if not old or len(keep) < MAX_PROFILE_SAMPLES // 2:  # 1会議分だけで大半を占める時は先頭から削る
            keep = list(range(len(tags)))[-MAX_PROFILE_SAMPLES:]
        mat, tags = mat[keep], [tags[i] for i in keep]
    np.save(path, np.asarray(mat, dtype="float32"))
    _tags_path(path).write_text(json.dumps({"tags": tags}, ensure_ascii=False), encoding="utf-8")


def _normalize_rows(mat):
    import numpy as np
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)


def _mean_unit(mat):
    import numpy as np
    vec = _normalize_rows(mat).mean(axis=0)
    return vec / (np.linalg.norm(vec) or 1.0)


def load_voiceprints() -> dict:
    """profiles/voiceprints/*.npy → {名前: 正規化済み代表ベクトル}"""
    prints = {}
    if VOICEPRINTS_DIR.exists():
        for f in VOICEPRINTS_DIR.glob("*.npy"):
            try:
                prints[f.stem] = _mean_unit(_load_profile_matrix(f))
            except Exception:
                continue
    return prints


def load_voiceprint_groups() -> dict:
    """{名前: [代表ベクトル（全体）, 出どころ（会議・登録音声）ごとの代表ベクトル...]}"""
    groups = {}
    if VOICEPRINTS_DIR.exists():
        for f in VOICEPRINTS_DIR.glob("*.npy"):
            try:
                mat, tags = _load_profile(f)
            except Exception:
                continue
            vecs = [_mean_unit(mat)]
            if len(set(tags)) > 1:
                for tag in dict.fromkeys(tags):
                    vecs.append(_mean_unit(mat[[i for i, t in enumerate(tags) if t == tag]]))
            groups[f.stem] = vecs
    return groups


def list_voiceprints() -> list[tuple[str, int]]:
    """[(名前, 保存サンプル数)]"""
    rows = []
    if VOICEPRINTS_DIR.exists():
        for f in sorted(VOICEPRINTS_DIR.glob("*.npy")):
            try:
                rows.append((f.stem, int(_load_profile_matrix(f).shape[0])))
            except Exception:
                continue
    return rows


def save_voiceprint(name: str, embeddings, tag: str = "enroll") -> int:
    """声紋を追加保存する。tag が "job:..." の時は、その会議から前に学習した分を置き換える
    （同じ会議で何度学習しても重ならない）。保存後のサンプル数を返す。"""
    import numpy as np
    path = _profile_path(name)
    new = np.asarray(embeddings, dtype="float32")
    if new.ndim == 1:
        new = new[None, :]
    mat, tags = np.zeros((0, new.shape[1]), dtype="float32"), []
    if path.exists():
        try:
            mat, tags = _load_profile(path)
        except Exception:
            pass
    if tag.startswith("job:"):
        keep = [i for i, t in enumerate(tags) if t != tag]
        mat, tags = mat[keep], [tags[i] for i in keep]
    if mat.shape[1] != new.shape[1]:  # 声紋モデルが変わった・壊れたファイルは作り直す
        mat, tags = mat[:0].reshape(0, new.shape[1]), []
    mat = np.concatenate([mat, new], axis=0)
    tags = tags + [tag] * len(new)
    _save_profile(path, mat, tags)
    return int(_load_profile_matrix(path).shape[0])


def forget_job(tag: str) -> list[str]:
    """全員の声紋から、その会議から学習した分を消す（話者の付け間違いを直した時用）"""
    names = []
    if VOICEPRINTS_DIR.exists():
        for f in VOICEPRINTS_DIR.glob("*.npy"):
            try:
                mat, tags = _load_profile(f)
            except Exception:
                continue
            keep = [i for i, t in enumerate(tags) if t != tag]
            if len(keep) == len(tags):
                continue
            if keep:
                _save_profile(f, mat[keep], [tags[i] for i in keep])
            else:
                f.unlink()
                _tags_path(f).unlink(missing_ok=True)
            names.append(f.stem)
    return names


def delete_voiceprint(name: str) -> bool:
    path = _profile_path(name)
    if path.exists():
        path.unlink()
        _tags_path(path).unlink(missing_ok=True)
        return True
    return False


# ---------------------------------------------------------------------
# 会議からの声紋学習（議事録を取るたびに、よい音声だけを選んで声紋に足す）
# ---------------------------------------------------------------------

UNNAMED_RE = re.compile(r"^(話者([A-Z]|\d+)(-\d+)?|不明|unknown|)$")
SPLIT_SUFFIX_RE = re.compile(r"(（\d+）|\(\d+\))$")  # 「話者を分ける」が付ける仮の番号（「岡田（2）」も学習しない）
EDGE_SEC = 0.25          # 発言の頭と終わりは前後の人の声・息が混ざりやすいので削る
CLIP_SEC = 3.0           # 声紋を取る1切れの長さ
MIN_CLIP_SEC = 1.5


def is_named(speaker: str) -> bool:
    """「話者A」「岡田（2）」のような仮の名前ではなく、人の名前が付いているか"""
    name = (speaker or "").strip()
    return not UNNAMED_RE.match(name) and not SPLIT_SUFFIX_RE.search(name) and validate_name(name) is None


def _clean_clips(utterances: list[dict], duration: float) -> dict:
    """発言データから、1人だけが続けて話している区間を CLIP_SEC ずつ切り出す
    → {話者名: [(開始, 終了)]}。単語の時刻で言いよどみの無音を避け、
    話者が替わる前後・他の人の発言と重なる所は使わない。"""
    utts = sorted((u for u in utterances if u.get("words")), key=lambda u: u["start"])
    clips = {}
    for k, u in enumerate(utts):
        spk = u.get("speaker", "")
        if not is_named(spk) or u.get("speaker_inferred"):
            continue
        lo = u["start"] + EDGE_SEC
        hi = min(u["end"], duration) - EDGE_SEC
        for j in (k - 1, k + 1):  # 隣の別の人の発言と重なる・接する部分を避ける
            if 0 <= j < len(utts) and utts[j].get("speaker") != spk:
                if j < k:
                    lo = max(lo, utts[j]["end"] + EDGE_SEC)
                else:
                    hi = min(hi, utts[j]["start"] - EDGE_SEC)
        # 単語が続いている区間（間 0.3秒未満）ごとに切る
        runs, cur = [], None
        for w in u["words"]:
            ws, we = max(w["start"], lo), min(w["end"], hi)
            if we <= ws:
                continue
            if cur and ws - cur[1] < 0.3:
                cur[1] = we
            else:
                cur = [ws, we]
                runs.append(cur)
        for rs, run_end in runs:
            t = rs
            while run_end - t >= MIN_CLIP_SEC:
                e = min(t + CLIP_SEC, run_end)
                clips.setdefault(spk, []).append((t, e))
                t = e
    return clips


def _best_vectors(vecs, limit: int):
    """切れ端の声紋のうち、その人らしいもの（代表ベクトルに近い順）を limit 個選ぶ。
    咳・笑い・他人の声が混ざった切れ端は代表から外れるので落ちる。"""
    import numpy as np
    if len(vecs) < 4:
        return vecs
    sims = vecs @ _mean_unit(vecs)
    vecs = vecs[sims >= np.percentile(sims, 30)]
    sims = vecs @ _mean_unit(vecs)  # 外れを除いた代表でもう一度選ぶ
    return vecs[np.argsort(-sims)[:limit]]


def learn_from_utterances(wav_path: str, utterances: list[dict], tag: str,
                          only: set | None = None) -> dict:
    """確定した話者名と音声から声紋を学習して保存する。その会議 (tag) から前に学習した分は
    全員分いったん消してから入れ直す（話者を付け直した時に間違いが残らないように）。
    only を渡すとその人だけ学習する（他の人の前回分は残す）。
    Returns: {名前: 学習したベクトル数}"""
    import numpy as np

    data = _load_wav(wav_path)
    clips = _clean_clips(utterances, len(data) / SAMPLE_RATE)
    if only is not None:
        clips = {n: c for n, c in clips.items() if n in only}
    # 小さすぎる声（遠い席の人の相づち・隣の人の声の回り込み）は使わない
    rms = {n: [float(np.sqrt(np.mean(data[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] ** 2)))
               for s, e in c] for n, c in clips.items()}
    allr = [r for v in rms.values() for r in v]
    ref = float(np.median(allr)) if allr else 0.0
    picked = {}
    for name, spans in clips.items():
        spans = [sp for sp, r in zip(spans, rms[name]) if r >= ref * 0.5]
        if len(spans) > 150:  # 会議全体からまんべんなく
            spans = [spans[int(i * len(spans) / 150)] for i in range(150)]
        if len(spans) >= 3:
            picked[name] = spans
    if only is None:
        forget_job(tag)
    learned = {}
    for name, spans in picked.items():
        chunks = [data[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] for s, e in spans]
        vecs = _best_vectors(_embed_chunks(chunks, batch_size=32), LEARN_PER_JOB)
        save_voiceprint(name, vecs, tag=tag)
        learned[name] = int(len(vecs))
    logging.info(f"声紋を学習 ({tag}): {learned}")
    return learned


def enroll_from_audio(wav_path: str, name: str) -> tuple[int, float]:
    """登録用音声（本人だけが話しているもの）から声紋を登録する。

    Returns: (追加したサンプル数, 有効音声秒数)
    """
    import numpy as np

    data = _load_wav(wav_path)
    win = int(3.0 * SAMPLE_RATE)
    hop = int(1.5 * SAMPLE_RATE)
    chunks = []
    if len(data) < int(3.0 * SAMPLE_RATE):
        raise ValueError("音声が短すぎます（3秒以上、できれば10〜30秒話している音声を使ってください）")

    # 無音窓を除外（全体RMSの30%未満）
    frames = [data[i:i + win] for i in range(0, max(len(data) - win, 0) + 1, hop)] or [data]
    rms = np.array([np.sqrt(np.mean(c ** 2)) if len(c) else 0.0 for c in frames])
    ref = np.percentile(rms, 90) if len(rms) else 0.0
    for c, r in zip(frames, rms):
        if ref > 0 and r >= ref * 0.3:
            chunks.append(c)
    if not chunks:
        raise ValueError("声が検出できませんでした。録音レベルを確認してください。")

    vecs = _embed_chunks(chunks)
    # 外れ値（咳・他人の声など）を除外：代表ベクトルとの類似度下位を捨てる
    if len(vecs) >= 4:
        mean = vecs.mean(axis=0)
        mean /= np.linalg.norm(mean) or 1.0
        sims = vecs @ mean
        vecs = vecs[sims >= np.percentile(sims, 20)]
    save_voiceprint(name, vecs)
    voiced_sec = min(len(data) / SAMPLE_RATE, len(chunks) * 1.5 + 1.5)
    return len(vecs), voiced_sec


def identify(wav_path: str) -> list[tuple[str, float]]:
    """音声1本が誰に近いかを類似度順に返す（登録確認・テスト用）"""
    import numpy as np
    data = _load_wav(wav_path)
    win = int(3.0 * SAMPLE_RATE)
    chunks = [data[i:i + win] for i in range(0, max(len(data) - win, 0) + 1, win // 2)] or [data]
    vecs = _embed_chunks(chunks)
    mean = vecs.mean(axis=0)
    mean /= np.linalg.norm(mean) or 1.0
    scores = [(name, float(mean @ vp)) for name, vp in load_voiceprints().items()]
    return sorted(scores, key=lambda x: -x[1])
