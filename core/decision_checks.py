"""同じ議題の訂正・保留を原文から検索する。もう一方の文書は比較にだけ使う。"""
import re
from collections import defaultdict
from dataclasses import dataclass

from .utterances import format_hms, strip_marks


_LINE = re.compile(r"^\[(\d+:\d\d:\d\d)\]\s*[^:：]+[:：]\s*(.+)")
_CITE = re.compile(r"[（(](?:根拠|引用元|要確認|文字起こし)[^）)]*[）)]")
_WORD = re.compile(r"[一-鿿々ァ-ヺーA-Za-z0-9]{2,}")
_CUE = re.compile(r"撤回|訂正|取り消|やめ|見送|中止|未定|未確定|保留|打診|調整中|決定|確定|変更|違い|不要|"
                  r"しない|しません|できません|できない|ではなく|じゃなく|取りやめ|延期|合意")
_HEDGE = re.compile(r"場合|なら|れば|[？?]|ですか|ますか|かもしれ|可能性|仮に|と仮定|次第|という案|"
                    r"と思|かどうか|しないと|しないわけ|必要はないわけ|しない限り|なければ")
_FINAL = re.compile(r"最終的に|結論として|訂正します|撤回します|取り消します|に変更します|[でに]決定")
_CORRECTION = re.compile(r"(?:先ほどの(?:発言|件)を)?(?:訂正|撤回)します[。！!]?")
_ACTION = r"導入|実施|実装|対応|公開|配布|採用|承認|開催|提供|更新|変更|削除|登録|提出|送信|共有|移行|連携|延期|継続|中止|販売|開発|出荷|依頼"
_DECISION = re.compile(
    rf"(?P<action>{_ACTION})(?:は|を|に|で|することを|することに)?(?:一旦|いったん)?"
    r"(?:(?P<no>しません|しない|見送り(?:ます)?|見送る|中止|取りやめ)"
    r"|(?P<hold>保留|未定|未確定|検討中|決まっていない)"
    r"|(?P<yes>します|する|決定|確定))"
)
_STATE = re.compile(r"(?P<no>不要|必要(?:は|が)?(?:ない|ありません))|(?P<yes>必要|必須)")
_ENDING = re.compile(r"(?:こと)?(?:で|に)?(?:決定|確定|合意)?(?:です|だ|しました|します)?[。！! ]*")
_CREATE = re.compile(r"([一-鿿々ァ-ヺーA-Za-z0-9]{2,24})(?:を|の)?(?:みんなで|皆で|全員で|共同で|一緒に)"
                     r"(?:作ろう|作りましょう|作る|作成しよう|作成しましょう|作成する|作っていこう)")
_ACCEPT = re.compile(r"(?:に|へ)(?:言ったら|伝えたら|提案したら|話したら|伝えて|相談したら)[、 ]*"
                     r"(?:OK|ＯＫ|オーケー|了承|承諾|了解|合意)(?=って|との|と返|を得た|です|された|[。、！!]|$)")
_ASSIGN = re.compile(r"依頼|任せ|委託|発注|頼ん|お願いし|作ってもら|作成してもら")
_DATE_RANGE = re.compile(r"(?<!\d)(?P<month>\d{1,2}月)?(?P<start>\d{1,2}日)(?:から|[～〜])"
                         r"[^。！？?]{0,32}?(?:\d{1,2}月)?(?P<end>\d{1,2}日)まで")
_PENDING = re.compile(r"打診|調整中|交渉中|相談中|検討中|未定|未確定|確定していない")
_PLAN = re.compile(r"(?:一旦|いったん|まずは)?([ァ-ヺーA-Za-z]{3,20})(?:を)?する[、 ]*方向で[、 ]*"
                   r"(?:はい[、 ]*)?(?:変更|対応|実装|修正)(?:させていただきます|します)")
_DONE = re.compile(r"(?:変更|対応|修正|実装|整備)(?:済み?|した|しました|完了)|(?:できる|する)ようにした")
_EXCEPTION = re.compile(r"([^。、？！?⟦⟧]{2,20}(?:ページ|画面|項目|資料)だけは[^。、？！?⟦⟧]{2,45}"
                        r"(?:ことができます|可能です|見られます))(?=。|$)")


def schedule_remainder(body):
    """最初の日程を根拠の引用に置き換えた後も、別の期間を含む文とその出典を残す。"""
    span = _DATE_RANGE.search(body)
    if not span:
        return body
    left = body.rfind("。", 0, span.start()) + 1
    right = body.find("。", span.end())
    rest = body[:left] + (body[right + 1:] if right >= 0 else "")
    return rest if _CITE.sub("", rest).strip(" 。") else ""


def _keys(text):
    return {w.lower() for w in _WORD.findall(_CITE.sub("", text))
            if w not in ("決定", "確認", "必要", "未定", "担当", "対応", "今回", "実施", "予定", "合意")}


def _terms(text):
    return {w[i:i + 2] for w in _keys(text) for i in range(len(w) - 1)}


def _claim(sentence):
    """対象と動作を両方特定できる、単純な断定だけを比較する。"""
    if _HEDGE.search(sentence) or "⟦" in sentence or "「" in sentence:
        return None
    matches = list(_DECISION.finditer(sentence))
    if len(matches) > 1:
        return None
    match = matches[0] if matches else _STATE.search(sentence)
    if not match or not _ENDING.fullmatch(sentence[match.end():]):
        return None
    subject = re.sub(r"^(?:結論として|最終的に|やはり|やっぱり|訂正します)[、, ]*", "", sentence[:match.start()])
    subject = re.sub(r"(?:は|を|が|に|で|の|も|について|に関して)+$", "", subject.strip())
    if not _keys(subject) or len(subject) > 45 or re.search(r"[。、]|不要|必要|必須", subject):
        return None
    return subject, match.groupdict().get("action", ""), match.lastgroup


@dataclass(frozen=True)
class Statement:
    time: int
    text: str
    line: str
    claim: tuple | None
    final: bool

    def quote(self):
        return f"「{self.text}」（根拠 {format_hms(self.time)}）"


class Evidence:
    def __init__(self, lines, peer_lines=()):
        self.claims = defaultdict(list)
        self.cues = defaultdict(list)
        self.by_time = defaultdict(list)
        self.plans = []
        self.peers = [(s, _terms(s)) for s in peer_lines if "要確認" not in s and "確認できず" not in s]
        for sec, line in lines:
            match = _LINE.match(line)
            if not match:
                continue
            self.by_time[match[1]].append(match[2])
            for plan in _PLAN.finditer(match[2]):
                if not re.search(r"否定|取り消|訂正|仮に|[?？]|撤回|しません|できません|中止|なら|予定でした", match[2][plan.start():]):
                    self.plans.append((match[1], plan[1], plan[0]))
            correction = False
            for sentence in re.split(r"(?<=[。？！?!])", match[2]):
                sentence = sentence.strip()
                if not sentence:
                    continue
                claim = _claim(sentence)
                item = Statement(sec, sentence, line, claim, correction or bool(_FINAL.search(sentence)))
                correction = bool(_CORRECTION.fullmatch(sentence))
                if claim:
                    self.claims[claim[:2]].append(item)
                if _CUE.search(sentence) or item.final:
                    for term in _keys(sentence):
                        self.cues[term].append(item)

    def counterpart(self, body):
        if not self.peers:
            return ""
        terms = _terms(body)
        score, peer = max(((len(terms & other) / max(len(terms | other), 1), line)
                           for line, other in self.peers if len(terms & other) >= 3), default=(0, ""))
        return peer[:220] if score >= .14 and peer.strip("- ") != body.strip("- ") else ""

    def status_evidence(self, body):
        """方針を完了と書いた場合や、引用元にある閲覧条件の例外を落とした場合。"""
        clause = _CITE.sub("", body).strip(" 。")
        if (body.lstrip().startswith("|") or "。" in clause or not _DONE.search(clause)
                or re.search(r"予定|方針|場合|なら|要確認|未完|未定|見込み|仮に|[?？]|という案|ではな|していな", clause)):
            return ""
        stamps = set(re.findall(r"(?<!\d)\d+:\d\d:\d\d(?!\d)", body))
        if len(stamps) > 1:
            return ""
        for stamp in stamps:
            for line in self.by_time.get(stamp, ()):
                if ("ログイン" not in clause or "ログイン" not in line
                        or not re.search(r"必須|しないと|のみ", clause)
                        or re.search(r"例外|除く|ただし|以外|だけは|仕方|方法", clause)
                        or not ({"マニュアル", "資料", "画面"} & _keys(clause) & _keys(line))):
                    continue
                exception = _EXCEPTION.search(line)
                if exception and "ログイン" in exception[1] and "前" in exception[1]:
                    # 句読点が欠けた原文で、直前の文末を例外の主語に含めない。
                    quote = re.split(r"しました|です|ます", exception[1].split("だけは")[0])[-1]
                    quote += "だけは" + exception[1].split("だけは", 1)[1]
                    if quote in line and "だけは" in quote and "ログイン" in quote:
                        return f"例外あり。原文では「{quote}」（根拠 {stamp}）"
        hits = []
        for stamp, term, excerpt in self.plans:
            if term not in clause or (stamps and stamp not in stamps):
                continue
            supporting = self.by_time[stamp]
            # 時刻のない古い議事録でも、同じ条件の明示と固有の対象語を両方要求する。
            if not any(term + "必須" in line and term + "必須" in clause and
                       (_terms(line) & _terms(clause)) - _terms(term + "必須変更実装") for line in supporting):
                continue
            if any(term in line and (_DONE.search(line) or re.search(r"撤回|訂正|しない方向|取り消|見送り", line))
                   for key, lines in self.by_time.items() if key >= stamp for line in lines):
                continue
            hits.append(f"「{term}必須」について、この時点では変更する方針。完了は要確認。「{excerpt}」（根拠 {stamp}）")
        return hits[0] if len(hits) == 1 else ""

    def joint_proposal(self, body):
        """共同作成の提案を伝えた相手を、作成の委託先と断定していないか。"""
        if ("作成" not in body or not _ASSIGN.search(body) or body.lstrip().startswith("|")
                or re.search(r"依頼(?:しない|せず|ではな|していない|はしていない|を否定)", body)):
            return ""
        stamps = re.findall(r"(?<!\d)\d+:\d\d:\d\d(?!\d)", body)
        if len(set(stamps)) != 1:
            return ""
        cited = [(stamp, line) for stamp in stamps for line in self.by_time.get(stamp, ())]
        if any(_ASSIGN.search(line) for _, line in cited):
            return ""
        for stamp, line in cited:
            for match in _CREATE.finditer(line):
                if match[1] not in body or not re.search(
                        re.escape(match[1]) + r"[^。？！?]{0,18}作成[^。？！?]{0,30}(?:依頼|委託|任せ|発注)", body):
                    continue
                consent = _ACCEPT.search(line, match.end(), match.end() + 65)
                if not consent:
                    continue
                excerpt = line[match.start():consent.end()]
                if not re.search(r"[。？！?⟦]|撤回|やめ|保留|未定|なかった|反対", excerpt):
                    # 同じ項目の別の条件や期限を消さない。短い原発言なら後続の発言も含める。
                    if len(line) <= 300 and re.search(r"場合|条件|期限|返信|以内|までに", body):
                        excerpt = line[match.start():]
                    return f"共同作成の提案に対する返答は「{excerpt}」（根拠 {stamp}）"
        return ""

    def schedule_evidence(self, body):
        """日程の両端・議題・引用時刻がそろい、打診中の期間を確定扱いした場合。"""
        if body.lstrip().startswith("|") or "「" in body:
            return ""
        span = _DATE_RANGE.search(body)
        if not span:
            return ""
        first = body.rfind("。", 0, span.start()) + 1
        last = body.find("。", span.end())
        clause = body[first:last + 1 if last >= 0 else None]
        topics = set(re.findall(r"工事|展示|設置|開催|休業|閉館|運用|納品|納入|実施|テスト", clause))
        if not topics or re.search(r"場合|と仮定|仮に|なら|見込み|[？?]", clause):
            return ""
        hits = []
        for stamp in set(re.findall(r"(?<!\d)\d+:\d\d:\d\d(?!\d)", body)):
            for line in self.by_time.get(stamp, ()):
                # 支持されていない月を推測しない。相対日付も発言のまま示す。
                start = re.search(r"(?<!\d)(?:来週|再来週|今週|来月|今月|\d{1,2}月)?"
                                  + span["start"] + "から", line)
                if not start:
                    continue
                end = re.search(r"(?<!\d)" + span["end"] + "まで", line[start.end():])
                if not end:
                    continue
                left = line.rfind("。", 0, start.start()) + 1
                right = line.find("。", start.end() + end.end())
                excerpt = line[left:right + 1 if right >= 0 else None]
                if (len(excerpt) > 180 or not any(t in excerpt for t in topics)
                        or re.search(r"承認|決定|確定|了承|合意|打診し(?:な|ていな|てません)|撤回|訂正", line[start.start():])
                        or not _PENDING.search(line[start.end() + end.end():right if right >= 0 else None])):
                    continue
                guessed_month = span["month"] and re.match(r"来週|再来週|今週|来月|今月", start[0])
                if not guessed_month and (_PENDING.search(clause) or "予定" in clause or "候補" in clause):
                    continue
                hits.append(f"この時点では日程を調整中。発言は「{excerpt}」（根拠 {stamp}）")
        return hits[0] if len(hits) == 1 else ""

    def related(self, body):
        """時間窓から離れた話題の訂正も候補にする。時刻の近さだけで結論を採らない。"""
        keys = _keys(body)
        found = {}
        for key in keys:
            for item in self.cues.get(key, ()):
                if item.line in found:
                    continue
                shared = _keys(item.text) & keys
                if len(shared) >= 2 or len(key) >= 4 or item.final:
                    found[item.line] = (item.final, len(shared), item.time)
        return sorted(found, key=found.get, reverse=True)[:2]

    def contradiction(self, body, analysis=False):
        """同一対象の肯否が逆なら根拠の発言を返す。複数意見は明示的な訂正がない限り併記。"""
        text = _CITE.sub("", body).replace("**", "").strip()
        if text.startswith("|") or "\n" in text or text != strip_marks(text):
            return []
        if analysis:
            # 冒頭の引用と、それを前提にした推論は別に扱う。
            text = re.sub("^「[^」]+」[、。 ]*", "", text).strip()
            text = re.split(r"(?:ので|ため|ことから)[、,]", text, maxsplit=1)[0]
        claim = _claim(text)
        if not claim:
            return []
        statements = self.claims.get(claim[:2], [])
        if not statements:
            return []
        last = statements[-1]
        if last.claim[2] == claim[2] and last.final:
            return []
        conflict = next((s for s in reversed(statements) if s.claim[2] != claim[2]), None)
        if not conflict:
            return []
        if last.final:
            return [last]
        different = next((s for s in reversed(statements) if s.claim[2] != last.claim[2]), None)
        return [different, last] if different else [last]
