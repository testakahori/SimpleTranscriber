"""短い応答、同音語、日程照合の回帰テスト。録音・ネットワーク・実モデルに依存しない。"""
import unittest
from unittest.mock import patch

import numpy as np

from core import decision_checks, diarization as d, llm, meeting_terms, minutes, punctuate, utterances as u


def row(speaker, *values):
    words = [dict(word=w, start=a, end=b, prob=1.) for w, a, b in values]
    return u._finish(dict(speaker=speaker, words=words), .5)


class ReplyEvidence(unittest.TestCase):
    def resolve(self, rows, scores):
        with patch("soundfile.SoundFile") as source, patch.object(d, "_embed_chunks", return_value=np.array(scores)):
            f = source.return_value.__enter__.return_value
            f.samplerate = d.SAMPLE_RATE
            f.__len__.return_value = d.SAMPLE_RATE * 12
            f.read.side_effect = lambda n, **kw: np.zeros(n)
            d.resolve_uncertain("unused", rows, {"甲": np.array([1, 0]), "乙": np.array([0, 1])}, .5)

    def test_quiet_reply_needs_both_windows_and_same_person_either_side(self):
        rows = [row("甲", ("説明", 0, 3)), row("乙", ("質問", 3, 5)),
                row("不明", ("なるほど。", 5.5, 5.9)), row("甲", ("続き", 9, 11))]
        self.resolve(rows, [[.22, .08], [.19, .18]])
        self.assertEqual(rows[2]["speaker"], "不明")
        rows[3]["speaker"] = "乙"
        self.resolve(rows, [[.22, .08], [.19, .05]])
        self.assertEqual(rows[2]["speaker"], "不明")
        rows[3]["speaker"] = "甲"
        self.resolve(rows, [[.22, .08], [.19, .05]])
        self.assertEqual(rows[2]["speaker"], "甲")
        self.assertIn("甲（推定）", u.render_html(rows))
        self.assertTrue(rows[2]["speaker_inferred"])
        self.assertEqual(rows[2]["start"], 5.5)

    def test_overlap_only_uses_gap_before_next_word(self):
        rows = [row("甲", ("説明", 0, 3)), row("乙", ("それなら", 3, 5)),
                row("不明", ("そうです", 5, 5.4)), row("乙", ("という", 5.84, 9)),
                row("甲", ("続き", 9, 11))]
        self.assertTrue(all(b <= rows[3]["start"] for _, b in d._uncertain_windows(rows, 2)[3]))
        self.resolve(rows, [[.22, .08], [.19, .05]])
        self.assertEqual(rows[2]["speaker"], "甲")

    def test_middle_voice_not_attributed_to_questioner(self):
        rows = [row("乙", ("いつですか？", 0, 3), ("開始日ですか？", 5, 6)),
                row("不明", ("はい、開始日ですね。", 6.2, 7.4))]
        original = [w for r in rows for w in r["words"]]
        self.resolve(rows, [[.1, .5], [.1, .4], [.08, .48], [.1, .42]])
        self.assertEqual(len(rows), 2)
        self.resolve(rows, [[.1, .5], [.1, .4], [.08, .48], [.1, .11]])
        self.assertEqual([r["speaker"] for r in rows], ["乙", "不明", "乙"])
        self.assertEqual(original, [w for r in rows for w in r["words"]])
        self.assertEqual(rows[1]["text"], "開始日ですか？")

    def test_confirmation_after_pause_checks_the_previous_voice(self):
        rows = [row("乙", ("測れますけど、", 0, 3)), row("不明", ("はい分かりました。", 4, 5))]
        self.resolve(rows, [[.13, .46], [.14, .48], [.4, .13]])
        self.assertEqual(rows[1]["speaker"], "不明")
        self.resolve(rows, [[.13, .46], [.14, .48], [.12, .51]])
        self.assertEqual(rows[1]["speaker"], "乙")
        self.assertEqual(d._clean_clips([row("甲", ("例", 0, 8)) | {"speaker_inferred": True}], 8), {})

    def test_do_not_extract_backchannels_inside_words(self):
        for left, mid, right in [("と", "はい", "え"), ("違", "うん", "で")]:
            words = row("甲", (left, 0, 1), (mid, 1.4, 1.7), (right, 1.7, 2))["words"]
            punctuate.punctuate_segments([{"words": words}])
            self.assertEqual(words[0]["word"], left)
            self.assertEqual(list(u.response_spans(words)), [])
        self.assertEqual(list(u.response_spans(row("甲", ("質問？", 0, 1), ("はい", 1, 1.3))["words"])), [(1, 2)])

    def test_compound_answer_survives_phrase_vote(self):
        first = row("甲", ("予定ですか", 0, 3))
        answer = row("乙", ("はい、", 3, 3.9), ("ございます", 4.6, 5.2), ("ね", 5.2, 5.8))
        last = row("甲", ("説明します", 5.8, 11))
        with patch.object(u, "_vote_phrase_speakers", return_value=["甲"] * 5):
            rows = u.build_utterances([first, answer, last], {0: ["甲"], 1: ["乙"] * 3, 2: ["甲"]})
        self.assertEqual(rows[1]["text"], "はい、ございますね")

    def test_unknown_closing_does_not_spread_to_neighbors(self):
        segments = [row("甲", ("よろしくお願いいたします", 0, 1.3)),
                    row("不明", ("お願いします。", 1.3, 1.84)),
                    row("乙", ("じゃあ", 3.47, 3.9), ("ありがとうございました。", 3.9, 4.4))]
        rows = u.build_utterances(segments, {0: ["甲"], 1: ["不明"], 2: ["乙", "丙"]})
        self.assertEqual([r["text"] for r in rows if r["speaker"] == "不明"], ["お願いします。"])
        self.assertEqual(rows[0]["speaker"], "甲")

    def test_isolated_yes_requires_voice_and_acknowledgment(self):
        words = row("甲", ("以上です。", 0, 2), ("はい。", 4, 4.48), ("分かりました。", 7, 8))["words"]
        checks = list(d._reply_checks(words, [(0, i) for i in range(3)], [(1, 2)], {0: ["甲", "甲", "乙"]},
                                      [], [], {}, []))
        self.assertEqual(checks[0].candidate, "乙")
        self.assertAlmostEqual(checks[0].end, 4.52)
        labels = {0: ["甲", "甲", "乙"]}
        with patch.object(d, "_embed_chunks", return_value=np.ones((1, 1))):
            d._recheck_replies(np.zeros(9 * d.SAMPLE_RATE), checks, labels,
                               {"甲": np.array([.29]), "乙": np.array([.30])})
        self.assertEqual(labels[0][1], "甲")


class ProofAndTerms(unittest.TestCase):
    def test_unloading_resets_reservation_for_next_meeting(self):
        settings = {"llm": {"ollama_model": "local"}}
        with patch.object(llm, "_ctx_in_use", {"local": 32768}), patch.object(llm.httpx, "get") as get:
            get.return_value.json.return_value = {"models": []}
            llm.unload_ollama(settings)
            self.assertEqual(llm._num_ctx(settings, "校正", "会議", compact=True), 12288)

    def test_smaller_context_keeps_the_full_output_allowance_and_grows(self):
        settings = {"llm": {"ollama_max_ctx": 32768, "ollama_model": "test"}}
        with patch.object(llm, "_ctx_in_use", {}):
            for chars, expected in [(5500, 12288), (7900, 16384), (17000, 20480), (12, 20480),
                                    (22000, 24576), (30000, 32768), (12, 32768)]:
                size = llm._num_ctx(settings, "", "あ" * chars, compact=True)
                self.assertEqual(size, expected)
                self.assertGreaterEqual(size, llm.estimate_tokens("あ" * chars) + llm.OUTPUT_RESERVE)

    def test_acknowledgment_is_not_a_blanket_replacement(self):
        rows = [row("甲", ("なるほど。", 0, 1)), row("甲", ("誤", 3, 3.2), ("解です。すみません。", 3.2, 4))]
        self.assertEqual(meeting_terms._reply_correction(rows, 1, rows[1]["text"], set(), {}), rows[1]["text"])
        rows[1]["words"][0]["prob"] = .52
        self.assertTrue(meeting_terms._reply_correction(rows, 1, rows[1]["text"], set(), {}).startswith("了解"))
        rows[0]["speaker"] = "乙"
        self.assertEqual(meeting_terms._reply_correction(rows, 1, rows[1]["text"], set(), {}), rows[1]["text"])

    def test_dialect_and_delivery_need_context(self):
        original = "札の弁を喋る。鹿児島目っぽさ。"
        self.assertEqual(meeting_terms._fix_phrases(original, {}, {}, set())[0], original)
        fixed = meeting_terms._fix_phrases(original, {"鹿児島弁": 2, "薩摩": 1}, {}, set())[0]
        self.assertEqual(fixed, "薩摩弁を喋る。鹿児島弁っぽさ。")
        self.assertEqual(meeting_terms._fix_phrases("ソフトウェアに動画意識も付いてくる", {}, {}, set())[0],
                         "ソフトウェアに動画一式も付いてくる")

    def test_compact_proof_protects_neighbor_and_register(self):
        old = "こんだけ帳表を作る。青空。"
        result = minutes._apply_proof_edits(old, "帳表→帳票｜青空。→青空学園の｜こんだけ→こんなに", "学園です。")
        self.assertEqual(result, "こんだけ帳票を作る。青空。")
        self.assertEqual(minutes._apply_proof_edits("成長能力の伸び", "成長能力→成長力", terms={"能力": 3}),
                         "成長能力の伸び")

    def test_spoken_modifier_is_not_removed_by_proofreading(self):
        data = row("甲", (" 契約", 0, .3), ("の", .3, .45), ("更新", .45, 1))
        edits = "契約の更新→更新"
        self.assertEqual(minutes._apply_proof_edits(data["text"], edits, words=data["words"]), "契約の更新")
        data["words"][0]["prob"] = .22
        self.assertEqual(minutes._apply_proof_edits(data["text"], edits, words=data["words"]), "更新")

    def test_mixed_lengths_still_check_every_line_and_protect_numbers(self):
        long = "".join(f"ここは第{i}項の説明です。" for i in range(15))
        rows = [row("甲", (t, i, i + 1)) for i, t in enumerate([long, "はい", long, "10日"])]
        with patch.object(minutes.llm, "generate", return_value="[1] =\n[2] =\n[3] =\n[4] 10日→11日") as ai:
            self.assertEqual(minutes.proofread_utterances({}, rows), (3, 0))
        self.assertTrue(ai.call_args.args[1].startswith(minutes._load_prompt(minutes.EDIT_PROMPT)))
        self.assertEqual(rows[-1]["text"], "10日")
        self.assertTrue(rows[-1]["proofread_pending"])


class ScheduleChecks(unittest.TestCase):
    transcript = "[00:02:05] 甲: 来週12日から工事です。20日までは工事ができないか先方に打診しています。"
    claim = "工事は6月12日から6月20日まで（根拠 00:02:05）。"

    def test_pending_period_replaces_certainty_in_both_directions(self):
        draft = "【決定事項】\n- " + self.claim
        with patch.object(minutes.llm, "generate") as ai:
            final, rep = minutes.verify_document(config_for_test(), self.transcript, draft, companion=draft)
        ai.assert_not_called()
        self.assertIn("調整中", final)
        self.assertNotIn("6月", final)
        self.assertIn("来週12日", rep["peer_conflicts"][0])
        self.assertEqual(rep["conflicts"], 1)

    def test_unsupported_analysis_paused_but_other_dates_survive_in_minutes(self):
        draft = "【考察】\n- " + self.claim + "したがって納入は遅れる。"
        final, _ = minutes.verify_document(config_for_test(), self.transcript, draft)
        self.assertIn("推論は保留", final)
        self.assertNotIn("遅れる", final)
        draft = "【要約】\n- 工事は6月12日から20日まで。別件は25日に予定（根拠 00:02:05）。"
        with patch.object(minutes.llm, "generate", return_value="[1] OK") as ai:
            final, _ = minutes.verify_document(config_for_test(), self.transcript, draft)
        self.assertIn("25日", ai.call_args.args[2])
        self.assertIn("25日", final)
        self.assertIn("打診", final)

    def test_unrelated_or_confirmed_period_stays(self):
        self.assertEqual(decision_checks.schedule_remainder(self.claim + "試験は3日から4日まで。"),
                         "試験は3日から4日まで。")
        index = decision_checks.Evidence(minutes._transcript_lines(self.transcript))
        for text in [self.claim.replace("工事", "展示"), self.claim.replace("20日", "21日"),
                     self.claim.replace("02:05", "02:06"), self.claim.replace("6月", "").replace("まで", "まで打診中")]:
            self.assertFalse(index.schedule_evidence(text))
        index = decision_checks.Evidence(minutes._transcript_lines(self.transcript + "その後了承を得ました。"))
        self.assertFalse(index.schedule_evidence(self.claim))


def config_for_test():
    return {"llm": {"ollama_max_ctx": 32768}}
