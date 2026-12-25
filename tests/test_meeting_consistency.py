"""短い返答と文書の結論の回帰テスト。実音声・声紋DB・LLMは不要。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core import config, decision_checks, diarization as d, document_status as ds
from core import llm, meeting_terms, minutes, people, utterances as u


def words(*items):
    return [{"word": text, "start": a, "end": b, "prob": 1.} for text, a, b in items]


class ShortReplies(unittest.TestCase):
    def test_previous_overlap_requires_independent_samples(self):
        ws = words(("チェックして", 3, 4), ("はい", 4, 4.32), ("納品", 4.76, 5))
        turns = [(0., 5., 0)]
        tracks = [(0.9, 4.6, 0), (1.6, 2.82, 1)]
        checks = list(d._reply_checks(ws, [(0, i) for i in range(3)], [(1, 2)],
                                      {0: ["A"] * 3}, turns, [0.], {0: "A", 1: "B"}, tracks))
        self.assertEqual(checks[0].reason, "backchannel")
        centers = {"A": np.array([.18]), "B": np.array([.23])}
        for rival, expected in ((.31, "A"), (.15, "B")):
            labels = {0: ["A"] * 3}
            samples = {"A": np.array([[rival]]), "B": np.array([[.32], [.30]])}
            with patch.object(d, "_embed_chunks", return_value=np.ones((1, 1))):
                d._recheck_replies(np.zeros(6 * d.SAMPLE_RATE), checks, labels, centers, samples)
            self.assertEqual(labels[0], ["A", expected, "A"])

    def test_two_hums_need_audible_difference(self):
        check = d._ReplyCheck([(0, 1)], 2., 2.5, ("A",), "B", "repeated", (0., .5))
        centers = {"A": np.array([.12]), "B": np.array([.08])}
        samples = {"A": np.array([[.1]]), "B": np.array([[.18], [.17], [.16]])}
        for different, expected in ((False, "A"), (True, "B")):
            labels = {0: ["A", "A"]}
            with patch.object(d, "_different_hums", return_value=different), \
                    patch.object(d, "_embed_chunks", return_value=np.ones((1, 1))):
                d._recheck_replies(np.zeros(3 * d.SAMPLE_RATE), [check], labels, centers, samples)
            self.assertEqual(labels[0], ["A", expected])
        self.assertFalse(d._different_hums(np.zeros(3 * d.SAMPLE_RATE), check))

    def test_delayed_reply_does_not_change_text_or_timing(self):
        ws = words(("ほしい", 0, 1), ("そうですね。", 1, 1.62), ("次の件", 3.5, 4))
        turns = [(0, 1.65, 0), (2.25, 5, 1)]
        checks = list(d._reply_checks(ws, [(0, i) for i in range(3)], [(1, 2)],
                                      {0: ["A", "A", "B"]}, turns, [0., 2.25], {0: "A", 1: "B"}, []))
        self.assertEqual((checks[0].start, checks[0].candidate), (2.25, "B"))
        self.assertEqual(ws[1]["start"], 1)

    def test_uncertain_overlap_only_flags_a_weak_match(self):
        ws = words(("話になったら", 0, 1), ("そうです", 1, 1.4), ("というふうに", 1.84, 3))
        turns = [(0., 3., 0)]
        tracks = turns + [(1.11, 1.13, 1)]
        for strength, expected in ((.18, "不明"), (.65, "A")):
            labels = {0: ["A"] * 3}
            checks = list(d._reply_checks(ws, [(0, i) for i in range(3)], [(1, 2)], labels,
                                          turns, [0.], {0: "A", 1: "B"}, tracks))
            self.assertEqual(checks[0].reason, "interjection")
            with patch.object(d, "_embed_chunks", return_value=np.ones((1, 1))):
                d._recheck_replies(np.zeros(3 * d.SAMPLE_RATE), checks, labels,
                                   {"A": np.array([strength]), "B": np.array([.16])})
            self.assertEqual(labels[0], ["A", expected, "A"])

    def test_joined_confirmation_separates_without_guessing(self):
        ws = words(("前の話。", 0, 1), ("試せますけど、", 3, 5), ("はい", 6, 6.3),
                   ("分", 6.3, 6.5), ("かりました。", 6.5, 6.9))
        rows = u.build_utterances([{"words": ws}], {0: ["B"] + ["A"] * 4})
        self.assertEqual((rows[-1]["speaker"], rows[-1]["text"]), ("不明", "はい分かりました。"))
        self.assertTrue(u.needs_review(rows[-1]))
        self.assertIn("話者未確定", u.render_html(rows))
        self.assertFalse(d.is_named(rows[-1]["speaker"]))
        for labels in (["A"] * 5, ["B", "A", "B", "B", "B"]):
            rows = u.build_utterances([{"words": ws}], {0: labels})
            self.assertNotIn("不明", [r["speaker"] for r in rows])

    def test_echo_does_not_take_the_final_answer(self):
        ws = words(("入ってないです。", 0, 1), ("入って", 1.08, 1.4), ("ない。", 1.4, 1.6),
                   ("はい。", 1.64, 1.84), ("別の件です。", 4, 5))
        rows = u.build_utterances([{"words": ws}], {0: ["A"] * 4 + ["B"]})
        self.assertEqual([(r["speaker"], r["text"]) for r in rows[:3]],
                         [("A", "入ってないです。"), ("不明", "入ってない。"), ("A", "はい。")])


class MeetingTerms(unittest.TestCase):
    def test_context_and_exclusions(self):
        for before, after in (
                ("担任が授業の出血を変える", "担任が授業の出欠を変える"),
                ("入社、退社、給食、復職", "入社、退社、休職、復職"),
                ("退職処理とリスト。給食中の人も出る", "退職処理とリスト。休職中の人も出る"),
                ("労働者名簿の更新。給食中の人の配膳", None),
                ("上勤の先生", "常勤の先生"),
                ("職員の上金非上金", "職員の常勤・非常勤"),
                ("家事件ではURLを取得", "現時点ではURLを取得"),
                ("約束したノーキーに対して実装", "約束した納期に対して実装"),
                ("認証ではノーキーに対して実装", None),
                ("授業中の怪我で出血を記録", None),
                ("給食を食べてから復職の相談", None),
                ("現事件では裁判日を確認", None),
                ("脳筋に対しての予測", None)):
            with self.subTest(before=before):
                vocab = meeting_terms.phrase_vocabulary([{"text": before}])
                self.assertEqual(meeting_terms._fix_phrases(before, vocab, {}, set())[0], after or before)
                self.assertEqual(meeting_terms._fix_phrases(before, vocab, {}, {"ノーキー"})[0],
                                 before if "ノーキー" in before else after or before)


class DocumentChecks(unittest.TestCase):
    def setUp(self):
        self.settings = config.DEFAULTS
        self.people = patch.object(people, "load_people", return_value=[])
        self.people.start()
        self.addCleanup(self.people.stop)

    def test_late_retraction_overrides_early_decision_in_both_documents(self):
        transcript = ("[00:00:05] 話者A: 資料を公開します。\n"
                      "[00:37:22] 話者B: 訂正します。資料を公開しません。")
        for draft in ("# 決定事項\n- 資料を公開する（根拠 00:00:05）",
                      "# 考察\n- 「資料を公開します」資料を公開するため、問い合わせが増える。（根拠 00:00:05）"):
            with patch.object(llm, "generate") as gen:
                fixed, report = minutes.verify_document(self.settings, transcript, draft)
            gen.assert_not_called()
            self.assertIn("資料を公開しません。", fixed)
            self.assertIn("00:37:22", fixed)
            self.assertNotIn("増える", fixed)
            self.assertEqual(report["conflicts"], 1)
            self.assertNotIn(minutes.INSIGHT_REVIEW, fixed)

    def test_conflicting_opinions_and_hold(self):
        for source, expected in (
                ("[00:00:01] A: 資料は公開します。\n[00:01:10] B: 資料は公開しません。", "結論は未確定"),
                ("[00:00:04] A: 資料の公開は一旦保留です。", "保留")):
            with patch.object(llm, "generate") as gen:
                md, _ = minutes.verify_document(self.settings, source, "# 決定事項\n- 資料を公開する")
            gen.assert_not_called()
            self.assertIn(expected, md)

    def test_questions_modality_and_unrelated_actions_are_not_decisions(self):
        for line in ("資料を公開する必要はありません。", "資料を公開しないと困ります。", "資料を公開しませんか？",
                     "資料は公開する予定です。", "資料を公開することはできません。", "資料を公開すると言っていた。",
                     "資料は⟦公開しない⟧。", "議事録は公開しません。", "資料は共有しません。"):
            evidence = decision_checks.Evidence([(0, "[00:00:00] A: " + line)])
            self.assertFalse(evidence.contradiction("資料を公開します。"), line)
            self.assertFalse(evidence.contradiction("資料を公開しない。"), line)

    def test_cross_check_and_real_quote_required_for_analysis(self):
        source = ("[00:00:03] 話者A: 仕様書をみんなで作ることを先方に伝えました。\n"
                  "[00:10:32] 話者B: 仕様書の作成方法を変更します。")
        peer = "# 決定事項\n- 仕様書の作成方法は先方と調整中（根拠 00:00:03）"
        draft = "# 考察\n- 「全文を先方が書きます」仕様書の作成方法は先方に一任。（根拠 00:00:03）"
        with patch.object(llm, "generate", return_value="[1] OK") as gen:
            result, report = minutes.verify_document(self.settings, source, draft, companion=peer)
        self.assertEqual((report["premises"], report["compared"]), (1, 1))
        self.assertIn(minutes.REVIEW_MARK, result)
        gen.assert_called_once()
        self.assertIn("比較", gen.call_args.args[1])
        self.assertIn("調整中", gen.call_args.args[2])
        self.assertIn("00:10:32", gen.call_args.args[2])

    def test_invalid_rewrite_reverts_to_sourced_speech(self):
        source = "[00:00:03] A: 仕様書をみんなで作ることを先方に伝えました。"
        draft = "# 考察\n- 「みんなで作る」先方だけに仕様書の作成を依頼した。（根拠 00:00:03）"
        with patch.object(llm, "generate", return_value="[1] 修正: 役割は不明"):
            result, _ = minutes.verify_document(self.settings, source, draft)
        self.assertIn("推論は保留", result)
        self.assertNotIn("先方だけ", result)
        self.assertIn("00:00:03", result)

    def test_edited_or_stale_peer_is_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            src = {"transcript": "原文"}
            for name, other in (ds.DOCUMENTS, ds.DOCUMENTS[::-1]):
                ds.save(job, name, "同じ会議の内容", src)
                self.assertEqual(ds.companion(job, other, src), "同じ会議の内容")
                self.assertFalse(ds.companion(job, other, {"transcript": "別の原文"}))
                (job / name).write_text("編集後", encoding="utf-8")
                self.assertFalse(ds.companion(job, other, src))

    def test_both_tabs_show_a_verified_quote_until_either_document_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            job = dict(source="会議", job_dir=folder, utterances=[
                dict(start=1., speaker="話者A", text="資料を公開しません。")])
            source = ds.inputs(job)
            peer = "# 決定事項\n- 資料を公開します。"
            draft = "# 要約\n- 資料の公開を見送る（根拠 00:00:01）"
            ds.save(Path(folder), ds.DOCUMENTS[0], peer, source)
            with patch.object(llm, "generate", return_value="[1] OK"):
                result, report = minutes.verify_document(self.settings, source["transcript"], draft, companion=peer)
            report["companion_hash"] = ds.digest(peer)
            ds.save(Path(folder), ds.DOCUMENTS[1], result, source, report)
            for name in ds.DOCUMENTS:
                self.assertIn("資料を公開しません。", ds.comparison_notice(job, name))
            ds.save(Path(folder), ds.DOCUMENTS[0], "更新", source)
            for name in ds.DOCUMENTS:
                self.assertFalse(ds.comparison_notice(job, name))

    def test_only_actual_quotes_can_flag_a_peer(self):
        source = "[00:00:03] 話者A: 仕様書をみんなで作ることを先方に伝えました。"
        draft = "# 決定事項\n- 仕様書の作成方法を先方と調整（根拠 00:00:03）"
        peer = "# 詳細サマリー\n- 仕様書の作成方法を先方に一任"
        for quote, count in (("仕様書をみんなで作ること", 1), ("仕様書は先方だけで作る", 0)):
            with patch.object(llm, "generate", return_value=f"[1] OK\n[1] 別文書相違: 00:00:03「{quote}」"):
                _, report = minutes.verify_document(self.settings, source, draft, companion=peer)
            self.assertEqual(len(report["peer_conflicts"]), count)

    def test_consent_does_not_establish_delegation(self):
        source = "[00:02:57] A: 仕様書をみんなで作ろうと先方に言ったらOKって返ってきた。返信は2日以内。"
        draft = "# 詳細サマリー\n- 仕様書作成を先方に依頼し、返信は2日以内（根拠 00:02:57）"
        for verdict in ("[1] OK", "[1] 修正: 仕様書を共同作成し先方に依頼した（根拠 00:02:57）"):
            with patch.object(llm, "generate", return_value=verdict):
                result, _ = minutes.verify_document(self.settings, source, draft)
            self.assertIn("仕様書をみんなで作ろう", result)
            self.assertIn("2日以内", result)
            self.assertNotIn("先方に依頼", result)
        for line in (source + "別途、清書は先方に依頼した。", source.replace("OKって", "OKではないと")):
            idx = decision_checks.Evidence(minutes._transcript_lines(line))
            self.assertFalse(idx.joint_proposal(draft))

    def test_duplicate_context_is_sent_once_without_expanding_quote_permissions(self):
        source = "[00:00:01] A: " + "資料の形式について補足。" * 18 + "\n[00:09:55] B: 質問です。"
        draft = ("# 考察\n- 「質問です。」資料の説明。（根拠 00:00:01）\n"
                 "- 「資料の形式」手順を確認。（根拠 00:00:01）\n- 「質問です。」確認の必要。（根拠 00:09:55）")
        with patch.object(llm, "generate", return_value="[1] OK\n[2] OK\n[3] OK") as gen:
            result, _ = minutes.verify_document(self.settings, source, draft)
        prompt = gen.call_args.args[2]
        self.assertEqual(prompt.count("[00:00:01] A:"), 1)
        self.assertIn("対象番号 1,2", prompt)
        self.assertIn(minutes.REVIEW_MARK, result.splitlines()[1])
        self.assertNotIn(minutes.REVIEW_MARK, result.splitlines()[2])
