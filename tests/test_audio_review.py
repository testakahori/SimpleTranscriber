"""短い実音声の再認識に渡す条件と、独立した根拠がないときの保留を検査する。"""
import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from core import audio_review as review, decision_checks, diarization as d, llm, meeting_terms, minutes
from core import utterances as u


def row(speaker, *words):
    return u._finish(dict(speaker=speaker, words=[
        dict(word=w, start=s, end=e, prob=.98) for w, s, e in words]), .5)


def audio():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(20 * 16000), 16000, format="WAV")
    buf.seek(0)
    return buf


class AudioReview(unittest.TestCase):
    def dates(self, middle="ですか？はい。"):
        terms = ["12", "月", "8", "日", middle, "2", "月", "8", "日", "です。"]
        r = row("甲", *((w, n, n + .9) for n, w in enumerate(terms)))
        r["words"][5]["prob"] = .23
        return [r]

    def test_date_requires_both_reads_and_confident_reference(self):
        for heard, count in [("12月8日", 1), ("2月8日", 0), ("12月9日", 0), ("", 0), ("12月8日と2月8日", 0)]:
            rows = self.dates()
            with patch.object(review, "_listen", side_effect=[("12月8日", .9), (heard, .9)]):
                changed, dates, _ = review.review(audio(), rows, [], None, .5, lambda: None)
            self.assertEqual(dates, count)
            self.assertEqual(changed[0]["words"][5]["start"], 5)
            if count:
                self.assertEqual(changed[0]["words"][5]["original_word"], "2")
                self.assertIn(u.RED_OPEN + "12", changed[0]["marked"])
            else:
                self.assertTrue(changed[0]["text"].endswith("。2月8日です。"))

    def test_matching_date_with_low_confidence_is_preserved(self):
        for scores in [(.62, .91), (.91, .62)]:
            rows = self.dates()
            with patch.object(review, "_listen", side_effect=[("12月8日", s) for s in scores]):
                changed, dates, _ = review.review(audio(), rows, [], None, .5, lambda: None)
            self.assertEqual(dates, 0)
            self.assertEqual(changed[0]["words"][5]["word"], "2")

    def test_date_skip_correction_and_list(self):
        for middle in ("ですか？はい、翌年の", "と", "ですか。変更です、はい", "から", "ですか？はい、次の月は"):
            self.assertFalse(list(review.date_candidates(self.dates(middle)[0]["words"])))
        rows = self.dates()
        rows[0]["words"][0]["prob"] = .4
        self.assertFalse(list(review.date_candidates(rows[0]["words"])))

    def test_overlap_preserves_both_sides_and_rejects_fabricated_answers(self):
        tracks = [(1, 5.6, "甲"), (5.1, 5.8, "乙")]
        for second, count in [("なるほど", 1), ("はい", 0), ("", 0)]:
            rows = [row("甲", ("以上です。", 1, 5), ("続きです。", 6.3, 8), ("次。", 8, 9))]
            with patch.object(review, "_listen", side_effect=[("なるほど", .9), (second, .87)]):
                out, _, n = review.review(audio(), rows, tracks, None, .5, lambda: None)
            self.assertEqual(n, count)
            if count:
                self.assertEqual([r["speaker"] for r in out], ["甲", "乙", "甲"])
                self.assertEqual(out[-1]["text"], "続きです。次。")
                self.assertTrue(out[1]["speaker_inferred"])
                self.assertIn(u.RED_OPEN, out[1]["marked"])
                self.assertEqual((out[1]["start"], out[1]["end"]), (5.1, 5.8))
            else:
                self.assertIs(out, rows)

    def test_no_repeat_unmarked_silence_or_multiple_voices(self):
        words = row("甲", ("確かに。", 1, 5), ("次。", 6.3, 8))["words"]
        tracks = [(1, 5.6, "甲"), (5.1, 5.8, "乙")]
        for case in [[], tracks[:1], tracks[1:], tracks + [(5.1, 5.7, "丙")]]:
            self.assertFalse(list(review.overlap_candidates(words, case)))
        with patch.object(review, "_listen", return_value=("確かに", .95)):
            self.assertEqual(review.review(audio(), [{"words": words}], tracks, None, .5, lambda: None)[2], 0)

    def test_overlapping_greeting_needs_a_distinct_following_voice(self):
        for second, name in [([.1, .32], "乙"), ([.2, .19], "不明")]:
            rs = [row("甲", ("お願いします。", 1, 3)), row("不明", ("お願いします。", 3, 3.55)),
                  row("乙", ("ありがとうございます。", 5, 6))]
            with patch.object(d, "_embed_chunks", return_value=np.array([[.12, .35], second])):
                d.resolve_uncertain(audio(), rs, {"甲": np.array([1, 0]), "乙": np.array([0, 1])}, .5)
            self.assertEqual(rs[1]["speaker"], name)

    def test_new_middle_voice_must_win_twice(self):
        for vector, speaker in [([.05, .4], "乙"), ([.1, .12], "不明"), ([.4, .15], "不明")]:
            rs = [row("甲", ("いつですか？", 1, 3)), row("不明", ("出発ですか？", 4, 4.95)),
                  row("甲", ("はい、出発です。", 5.1, 6)) | {"speaker_inferred": True}]
            with patch.object(d, "_embed_chunks", return_value=np.array([[.15, .52], vector])):
                d._resolve_reply_parts(audio(), rs, {"甲": np.array([1, 0]), "乙": np.array([0, 1])}, .5)
            self.assertEqual(rs[1]["speaker"], speaker)

    def test_offer_not_absorbed_by_answer(self):
        rs = [row("甲", ("説明。", 0, 1)),
              row("乙", ("確認し", 2, 2.5), ("ましょうか", 2.5, 3.3),
                  ("そうですね。", 3.3, 4), ("お願いします。", 4, 5))]
        with patch.object(d, "_embed_chunks", return_value=np.array([[.5, .15], [.4, .18]])):
            d._resolve_reply_parts(audio(), rs, {"甲": np.array([1, 0]), "乙": np.array([0, 1])}, .5)
        self.assertEqual([r["speaker"] for r in rs], ["甲", "甲", "乙"])
        self.assertEqual(rs[2]["text"], "そうですね。お願いします。")

    def test_short_answer_requires_consensus_in_three_windows(self):
        for last, speakers in [([.1, .27], ["甲", "乙", "甲"]), ([.4, .01], ["甲"]), ([.18, .28], ["甲"])]:
            rs = [row("甲", ("いいですか。", 1, 2), ("はい。", 2.2, 2.38), ("次です。", 3.5, 4))]
            with patch.object(d, "_embed_chunks", return_value=np.array([[.11, .26], [.08, .28], last])):
                d.resolve_uncertain(audio(), rs, {"甲": np.array([1, 0]), "乙": np.array([0, 1])}, .5)
            self.assertEqual([r["speaker"] for r in rs], speakers)
            self.assertEqual("".join(r["text"] for r in rs), "いいですか。はい。次です。")
            if len(rs) > 1:
                self.assertTrue(rs[1]["speaker_inferred"])

    def test_squeezed_reply_requires_overlapping_voice_continuing_after_it(self):
        words = row("甲", ("です", 1, 2), ("そうですね、", 2, 2.08), ("それは", 2.4, 3))["words"]
        for end, name in [(3.6, "乙"), (2.8, "甲")]:
            tracks = [(1, 2.15, 1), (1.96, end, 2)]
            labels = d._assign_turns([dict(words=words)], [(1, 2.15, 1), (2.15, 4, 2)],
                                     {1: "甲", 2: "乙"}, tracks=tracks)
            self.assertEqual(labels[0], ["甲", name, "乙"])

    def test_context_and_dialect(self):
        self.assertEqual(minutes._apply_proof_edits("大変やとかつ", "大変やとかつ→大変かつ"), "大変やとかつ")
        rows = [row("甲", ("3月5日本当だったら、休日に振り返ることができる。", 1, 8))]
        meeting_terms.correct(rows, [])
        self.assertEqual(rows[0]["text"], "3月5日、本当だったら、休日に振り替えることができる。")


class ReportEvidence(unittest.TestCase):
    def test_plan_is_not_completion_and_later_update_takes_priority(self):
        plan = "[00:00:03] 甲: 会員のアカウントはログイン必須です。一旦ログインする方向で、変更します。"
        claim = "- 会員のアカウントをログイン必須に変更した。"
        index = decision_checks.Evidence([(3, plan)])
        self.assertIn("00:00:03", index.status_evidence(claim))
        self.assertIn("ログイン必須", index.status_evidence(claim))
        self.assertFalse(index.status_evidence(claim.replace("した", "する予定")))
        self.assertFalse(index.status_evidence(claim + "（根拠 00:00:01）"))
        self.assertFalse(decision_checks.Evidence([(3, plan), (6, "[00:00:06] 甲: ログインの変更済みです。")])
                         .status_evidence(claim))

    def test_exception_retains_draft_and_is_reported_to_peer(self):
        source = "[00:00:01] 甲: マニュアルを変更しました。設定画面だけはログイン前にも見られます。"
        claim = "- マニュアルはログイン必須に変更した。（根拠 00:00:01）"
        with patch.object(llm, "generate", return_value="[1] OK"):
            md, report = minutes.verify_document({"llm": {}}, source, claim, companion=claim)
        self.assertIn("マニュアル", md)
        self.assertIn("設定画面だけは", md)
        self.assertEqual(len(report["peer_conflicts"]), 1)
        self.assertEqual(report["checked"], 1)

    def test_text_runtime_requires_matching_weights_and_options(self):
        shared = dict(model_info={"general.architecture": "gemma4"}, parameters="stop")
        blob = "FROM sha256-" + "a" * 64
        src = dict(shared, modelfile=blob + "\nFROM sha256-" + "b"*64, capabilities=["vision"])
        dest = dict(shared, modelfile=blob, renderer="gemma4-large", parser="gemma4")
        self.assertTrue(llm._same_text_weights(src, dest))
        self.assertFalse(llm._same_text_weights(src | dict(system="custom"), dest))
        for wrong in [dict(modelfile=blob + "a"), dict(modelfile=blob + "\nADAPTER x"),
                      dict(parameters="new"), dict(system="custom"), dict(capabilities=["vision"])]:
            self.assertFalse(llm._same_text_weights(src, dest | wrong))
        self.assertEqual(llm._text_runtime("http://example.invalid", "custom"), "custom")
