"""音声や個人の辞書を使わずに会議内の表記補正、短い返事、校正、考察を検証する。"""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from core import diarization, glossary, meeting_terms, minutes, people, punctuate
from core import utterances as U


def word(text, a=0, b=1, prob=.96):
    return dict(word=text, start=a, end=b, prob=prob)


def row(text, prob=.96):
    return dict(text=text, marked=text, words=[word(text, prob=prob)], speaker="話者A")


class MeetingTerms(unittest.TestCase):
    def setUp(self):
        p = patch.object(glossary, "load_glossary", return_value=[])
        self.terms = p.start()
        self.addCleanup(p.stop)

    def test_homophone_requires_context_and_preserves_acoustic_words(self):
        rows = [row("電話で連絡。顧客に家電した。")]
        old = copy.deepcopy(rows[0]["words"])
        self.terms.return_value = ["架電"]
        self.assertEqual(meeting_terms.correct(rows, []), 1)
        self.assertEqual(rows[0]["text"], "電話で連絡。顧客に架電した。")
        self.assertEqual(U.strip_marks(rows[0]["marked"]), rows[0]["text"])
        self.assertIn(U.RED_OPEN, rows[0]["marked"])
        self.assertEqual(rows[0]["words"], old)
        self.assertFalse(U.count_edited(rows))
        self.assertEqual(U.relabel_preserving_edits(rows, {0: ["乙"]})[0]["text"], rows[0]["text"])
        rows[0]["text"] += "追記。"
        self.assertEqual(U.count_edited(rows), 1)

    def test_protected_meaning_user_names_and_manual_edits(self):
        self.terms.return_value = ["架電"]
        for r in (row("家電が好き。"), row("電話で連絡。家電製品を購入する。"),
                  row("電話で連絡。家電さんに聞く。"), dict(row("電話で連絡。家電した。"), human=True),
                  dict(row("電話で連絡。家電した。"), proofread=True)):
            self.assertEqual(meeting_terms.correct([r], []), 0)
        self.assertEqual(meeting_terms.correct([row("電話で連絡。家電です。")],
                                               [{"display_name": "家電"}]), 0)

    def test_missing_kana_needs_repeated_clear_form_and_uncertain_audio(self):
        rows = [row("ガイダンスを開催。"), row("ガイダンスがある。"), row("ガダンスに参加。", .42)]
        self.assertEqual(meeting_terms.correct(rows[1:], []), 0)
        self.assertEqual(meeting_terms.correct(rows, []), 1)
        self.assertEqual(rows[-1]["text"], "ガイダンスに参加。")
        for a, b, p in [("チャネル", "チャンネル", .42), ("ガダンス", "ガイダンス", .99)]:
            self.assertEqual(meeting_terms.correct([row(a, p), row(b), row(b)], []), 0)

    def test_programming_context_and_exclusions(self):
        rows = [
            row("回答箇所、モジュールや設定項目を削除。クリックの倒産もできる。"),
            row("ノーカルネットワーク内で動作確認。"),
            row("本当に、フェリーです。学習したエージェントの回答を確認。"),
        ]
        self.assertEqual(meeting_terms.correct(rows, []), 4)
        self.assertIn("該当箇所", rows[0]["text"])
        self.assertIn("クリックの動作", rows[0]["text"])
        self.assertIn("ローカルネットワーク", rows[1]["text"])
        self.assertIn("便利です", rows[2]["text"])
        safe = [
            row("フォームの回答箇所、コードを削除。倒産も可能性がある。"),
            row("交通はフェリーです。船の予約をエージェントが回答。"),
            row("クラウドの拡張機能。駅はステーション。"),
        ]
        self.assertEqual(meeting_terms.correct(safe, []), 0)

    def test_extension_needs_meeting_evidence_and_keeps_cloud(self):
        r = row("タブにクラウドのステーションを1つ付ける。プロードの拡張機能。")
        self.assertEqual(meeting_terms.correct([r], []), 0)
        cues = row("クロードの機能。クロードを使う。クラウドのバックアップ。")
        meeting_terms.correct([cues, r], [])
        self.assertEqual(r["text"], "タブにクロードのセッションを1つ付ける。クロードの拡張機能。")
        self.assertIn("クラウドのバックアップ", cues["text"])

    def test_duplicate_needs_zero_time_and_low_confidence(self):
        words = [
            word("ネットワーク"),
            word("ノー", 1, 1, 0.1),
            word("カル", 1, 1),
            word("ネットワーク", 1, 1.1),
            word("内", 1.1, 1.2),
        ]
        text = "".join(w["word"] for w in words)
        r = dict(row(text), words=copy.deepcopy(words))
        meeting_terms.correct([r], [])
        self.assertEqual(r["text"], "ネットワーク内")
        self.assertEqual(r["words"], words)
        words[1]["prob"] = 0.9
        self.assertEqual(meeting_terms.correct([dict(row(text), words=words)], []), 0)

    def test_repeated_unspoken_label_and_split_across_speakers(self):
        words = [
            word("お", 0, 0.4, 0.2),
            word("だ", 0.4, 0.45),
            word("しょ", 0.45, 0.45),
            word("ー", 0.45, 0.45),
        ]
        a = dict(row("おだしょー 了解"), words=words + [word(" 了解", 0.45, 1)])
        b = dict(row("質問おだ"), words=[word("質問")] + words[:2])
        c = dict(row("しょー はい"), words=words[2:] + [word(" はい", 0.45, 1)])
        self.assertEqual(meeting_terms.correct([a], []), 0)
        self.assertEqual(meeting_terms.correct([a, b, c], [{"display_name": "おだしょー"}]), 0)
        self.assertEqual(meeting_terms.correct([a, b, c], []), 2)
        self.assertEqual([r["text"] for r in (a, b, c)], ["了解", "質問", "はい"])
        self.assertEqual(meeting_terms.correct([a, b, c], []), 0)

    def test_ascii_word_with_misaligned_prefix(self):
        seg = dict(words=[word("Go", 0, 0.2), word("ogle", 3, 3.2), word(" Drive", 3.2, 4)])
        punctuate.punctuate_segments([seg])
        self.assertIn("Google Drive", seg["text"])
        self.assertFalse(punctuate.inside_word("OK", "Google"))
        self.assertFalse(punctuate.inside_word("go", " ahead"))
        self.assertTrue(punctuate.inside_word("L", "INE"))

    def test_same_pronunciation_needs_matching_local_phrase(self):
        rows = [row("広報の担当者。") for _ in range(6)] + [row("後方の担当者。"), row("後方の車。")]
        self.assertEqual(meeting_terms.correct(rows, []), 1)
        self.assertEqual(rows[-2]["text"], "広報の担当者。")
        self.assertEqual(rows[-1]["text"], "後方の車。")

    def test_permission_deadline_and_distribution_need_appropriate_context(self):
        rows = [row("では初めてもいいですか。応募を占めるときは通知します。合計の打ち分けです。")]
        meeting_terms.correct(rows, [])
        self.assertEqual(rows[0]["text"], "では始めてもいいですか。応募を締めるときは通知します。合計の内訳です。")
        for text in ("初めてでも大丈夫です。", "受付を占める割合は全体の半分。",
                     "球種別の打ち分けの割合です。", "端末のアイディが承認されるまでログインできない。",
                     "学生の出席率を相対評価します。", "欠席時刻を記録して出席率を計算します。"):
            rows = [row(text)]
            self.assertEqual(meeting_terms.correct(rows, []), 0, text)
            self.assertEqual(rows[0]["text"], text)

    def test_attendance_list_retains_raw_words_and_uses_meeting_evidence(self):
        text = "学期の出席率と欠席時刻、相対の打ち分けが出ます。"
        rows = [row(text), row("未打刻です。"), row("授業の出席から外れるのは三田国と対象外。")]
        meeting_terms.correct(rows, [])
        self.assertIn("欠席、遅刻、早退の内訳", rows[0]["text"])
        self.assertEqual(rows[0]["words"][0]["word"], text)
        self.assertIn("未打刻", rows[2]["text"])
        order = row("代理の依頼をアイディが引き受ける。")
        self.terms.return_value = ["アイディ"]
        self.assertEqual(meeting_terms.correct([order], []), 0)
        self.terms.return_value = []
        self.assertEqual(meeting_terms.correct([order], [{"display_name": "アイディ"}]), 0)


class ShortReplies(unittest.TestCase):

    def test_batch_ranges_are_contiguous_and_reduce_padding(self):
        lengths = [16000] * 12 + [48000] * 14
        groups = list(diarization._batch_ranges(lengths, 16))
        self.assertEqual(groups, [(0, 12), (12, 26)])
        self.assertEqual(list(diarization._batch_ranges([], 32)), [])

    def test_answer_and_confirmation_checked_jointly_only_if_not_separate(self):
        segs = [
            dict(
                words=[
                    word("届きますか？", 0, 1),
                    word("はい", 1.5, 1.82),
                    word("そう", 1.82, 2.1),
                    word("です。", 2.1, 2.52),
                    word("続き", 3, 4),
                ]
            )
        ]
        for turns, expect_joint in [([(0, 4, "a")], True), ([(0, 1.82, "a"), (1.82, 4, "b")], False)]:
            checks = []
            diarization._assign_turns(segs, turns, {"a": "甲", "b": "乙"}, checks)
            self.assertEqual(any(c.span == [(0, 1), (0, 2), (0, 3)] for c in checks), expect_joint)
            self.assertTrue(all(c.end <= 3 for c in checks))

    def test_acoustic_support_required_before_short_onset_switch(self):
        words = [word("ですよね。", 0, 1), word("そうですね", 2, 2.35), word("詳細は", 2.35, 3.6)]
        centers = {"甲": np.array([1.0, 0.0]), "乙": np.array([0.0, 1.0])}
        for refs, expected in [([0.3, 0.29], "乙"), ([0.3, 0.01], "甲")]:
            checks = []
            labels = diarization._assign_turns(
                [dict(words=words)], [(0, 2.4, 0), (2.4, 4, 1)], {0: "甲", 1: "乙"}, checks
            )
            samples = {"甲": np.array([[1.0, 0.0]]), "乙": np.array([[0.0, r] for r in refs])}
            with patch.object(diarization, "_embed_chunks", return_value=np.array([[0.06, 0.28]])) as embed:
                diarization._recheck_replies(np.zeros(64000), checks, labels, centers, samples)
                embed.assert_called_once()
            self.assertEqual(labels[0], ["甲", expected, "乙"])

    def test_late_yes_in_silence_uses_actual_answer_audio(self):
        words = [
            word("ありますか", 0, 1),
            word("はい。", 1, 1.7),
            word("あります", 2.9, 3.6),
            word("ね", 3.6, 4),
        ]
        checks = []
        diarization._assign_turns(
            [dict(words=words)], [(0, 1.12, 0), (2.8, 3.2, 0), (3.2, 4, 1)], {0: "甲", 1: "乙"}, checks
        )
        self.assertEqual((checks[0].start, checks[0].end, checks[0].candidate), (2.8, 4, "乙"))

    def test_dialogue_requires_corroboration_and_skips_profile_overrides(self):
        words = [word("同じですか？", 3, 4), word("はい、", 4.5, 4.82), word("次は", 5.5, 6.5)]
        turns = [(0, 2, 1), (3, 5, 0), (5.4, 7, 0), (8, 11, 1)]
        centers = {"甲": np.array([1.0, 0.0]), "乙": np.array([0.0, 1.0])}
        samples = {key: np.stack([value, value]) for key, value in centers.items()}
        for prior, expected in [("甲", "乙"), ("丙", "丙")]:
            checks = []
            labels = diarization._assign_turns([dict(words=words)], turns, {0: "甲", 1: "乙"}, checks)
            self.assertEqual(checks[0].reason, "dialogue")
            labels[0][1] = prior
            with patch.object(diarization, "_embed_chunks", return_value=np.array([[.08, .21]])):
                diarization._recheck_replies(np.zeros(160000), checks, labels, centers, samples)
            self.assertEqual(labels[0], ["甲", expected, "甲"])

    def test_delayed_reply_stops_before_next_turn_and_requires_a_strong_match(self):
        words = [word("でしょうか", 0, 1), word("そうですね。", 1, 1.4), word("次", 2.48, 3)]
        checks = []
        labels = diarization._assign_turns(
            [dict(words=words)], [(0, 2.3, 0), (2.3, 2.5, 1), (2.5, 4, 0)], {0: "甲", 1: "乙"}, checks
        )
        self.assertEqual(checks[0].end, 2.3)
        centers = {"甲": np.array([1., 0.]), "乙": np.array([0., 1.])}
        with patch.object(diarization, "_embed_chunks", return_value=np.array([[.01, .33]])):
            diarization._recheck_replies(np.zeros(64000), checks, labels, centers)
        self.assertEqual(labels[0], ["甲"] * 3)

    def test_overlapping_reply_rechecks_previous_clause_only_with_two_tracks(self):
        words = [
            word("それ", 0, 0.4),
            word("について", 0.4, 0.8),
            word("話も", 0.8, 1.25),
            word("はい", 1.25, 1.95),
            word("はい", 1.95, 2.16),
            word("続き", 2.16, 3),
        ]
        turns = [(0, 0.4, 0), (0.4, 1.3, 1), (1.3, 1.4, 0), (1.7, 3, 1)]
        for tracks, expected in [([], False), ([(0, 1.4, 0), (0.4, 1.3, 1), (1.7, 3, 1)], True)]:
            checks = []
            diarization._assign_turns([dict(words=words)], turns, {0: "甲", 1: "乙"}, checks, tracks)
            self.assertEqual(
                any(c.reason == "overlap" and c.span == [(0, 1), (0, 2)] for c in checks), expected
            )

    def test_compressed_yes_belongs_to_the_answer(self):
        words = [word("大丈夫", 0, .8), word("ですか", .8, 1), word("ね", 1, 1.1),
                 word("はい、", 1.1, 1.14), word("それで", 1.14, 1.7), word("結構です", 1.7, 2.2)]
        rows = U.build_utterances([dict(words=words)], {0: ["甲"] * 3 + ["乙"] * 3})
        self.assertEqual([r["text"] for r in rows], ["大丈夫ですかね", "はい、それで結構です"])

    def test_stretched_first_syllable_does_not_absorb_previous_speaker(self):
        words = [word("して", 0, .4), word("た", .4, .6), word("と思います", .6, 1),
                 word("分", 1, 1.74), word("か", 1.74, 1.82), word("りました。", 1.82, 2.08)]
        saved = copy.deepcopy(words)
        seg = [dict(words=words)]
        labels = diarization._assign_turns(seg, [(0, 1.32, "a"), (1.70, 3, "b")], {"a": "甲", "b": "乙"})
        rows = U.build_utterances(seg, labels)
        self.assertEqual([(r["speaker"], r["text"]) for r in rows],
                         [("甲", "してたと思います"), ("乙", "分かりました。")])
        self.assertEqual(words, saved)

    def test_voice_match_has_to_beat_both_nearest_competitor_and_current_speaker(self):
        sound = np.zeros(32000)
        windows = [([(0, 1)], .5, 1.1)]
        centers = {"甲": np.array([1., 0.]), "乙": np.array([0., 1.])}
        for vector, expected in [([.1, .56], "乙"), ([.4, .55], "甲"), ([.1, .38], "甲")]:
            labels = {0: ["甲", "甲", "甲"]}
            with patch.object(diarization, "_embed_chunks", return_value=np.array([vector])):
                diarization._recheck_replies(sound, windows, labels, centers)
            self.assertEqual(labels[0], ["甲", expected, "甲"])

    def test_batch_does_not_mix_speaker_centroids(self):
        audio = np.zeros(96000)
        with patch.object(diarization, "_embed_chunks", return_value=np.eye(2)) as embed:
            centers = diarization._speaker_voiceprints(audio, [(0, 2, "甲"), (3, 5, "乙")])
        embed.assert_called_once()
        np.testing.assert_allclose(centers["甲"], [1, 0])
        np.testing.assert_allclose(centers["乙"], [0, 1])
    def test_response_crossing_segment_and_speaker_boundary(self):
        segments = [dict(words=[word("よいですか", 0, 1), word("は", 1, 1.07)]),
                    dict(words=[word("い。", 1.07, 1.36), word("次に", 1.36, 2)])]
        labels = diarization._assign_turns(segments, [(0, 1.07, "a"), (1.07, 1.36, "b"), (1.36, 2, "a")],
                                           {"a": "甲", "b": "乙"})
        result = U.build_utterances(segments, labels)
        self.assertEqual([(r["speaker"], r["text"]) for r in result],
                         [("甲", "よいですか"), ("乙", "はい。"), ("甲", "次に")])

    def test_previous_turn_does_not_swallow_spoken_acknowledgement(self):
        words = [word("そうだよね", 0, 2), word("そうそう、", 2, 2.3), word("この", 2.5, 2.7),
                 word("資料", 2.7, 3.2)]
        rows = U.build_utterances([dict(words=words)], {0: ["甲", "乙", "乙", "乙"]})
        self.assertEqual(rows[-1]["text"], "そうそう、この資料")
        self.assertEqual(rows[-1]["speaker"], "乙")

    def test_no_midword_split_or_forced_choice_in_overlap(self):
        words = [word("では", 0, .3), word("は", .3, .46), word("い", .46, .64), word("ったん", .64, 1)]
        self.assertEqual(list(U.response_spans(words)), [])
        segments = [dict(words=[word("は", 0, .17), word("い。", .17, .35)])]
        labels = diarization._assign_turns(segments, [(0, .24, "a"), (.1, .35, "b")], {"a": "甲", "b": "乙"})
        self.assertEqual(labels[0], ["甲", "乙"])


class ProofAndAnalysis(unittest.TestCase):
    def setUp(self):
        for module, function, value in [(people, "load_people", []), (minutes, "_context_block", ""),
                                        (glossary, "load_corrections", []), (glossary, "context_hints", "")]:
            p = patch.object(module, function, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_patch_is_atomic_and_non_cascading(self):
        apply = minutes._apply_proof_edits
        self.assertEqual(apply("前の帳表と後の帳票", "後の帳票→後の別表｜帳表→帳票"), "前の帳票と後の別表")
        self.assertEqual(apply("この帳表とこの本", "この→=｜帳表→帳票"), "この帳票とこの本")
        for bad in ["表→票", "帳表→帳票｜帳表と→帳票と", "帳表→帳票｜末尾→別表", "帳表→", "→帳表"]:
            self.assertIsNone(apply("帳表と別表", bad), bad)

    def test_compact_proof_keeps_marks_and_rejects_missing_ambiguous_or_factual_edits(self):
        rows = [row("明日は帳表を作成。"), row("案と案"), row("10日"), row("回答なし"), row("重複")]
        rows[0]["marked"] = U.RED_OPEN + "明日" + U.RED_CLOSE + "は帳表を作成。"
        reply = "[1] 帳表→帳票\n[2] 案→図\n[3] 10日→11日\n[5] =\n[5] 重複→回答"
        with patch.object(minutes.llm, "generate", return_value=reply):
            self.assertEqual(minutes.proofread_utterances({}, rows), (1, 1))
        self.assertEqual(rows[0]["text"], "明日は帳票を作成。")
        self.assertEqual(rows[0]["marked"].count(U.RED_OPEN), 2)
        self.assertTrue(all(r["proofread_pending"] for r in rows[1:]))

    def test_explanations_still_use_complete_text(self):
        with patch.object(minutes.llm, "generate", return_value="[1] =") as ai:
            minutes.proofread_utterances({}, [row("会議の詳しい説明。" * 24)])
        self.assertEqual(ai.call_args.args[1], minutes._load_prompt(minutes.PROOFREAD_PROMPT))

    def test_rejected_person_changes_stay_pending_but_local_terms_are_recovered(self):
        rows = [row("では初めてもいいですか。10日です。"), dict(row("では初めてもいいですか。"), human=True)]
        with patch.object(minutes.llm, "generate", return_value="[1] では始めてもいいですか。11日です。") as ai:
            minutes.proofread_utterances({}, rows)
        self.assertEqual(rows[0]["text"], "では始めてもいいですか。10日です。")
        self.assertIn(U.RED_OPEN, rows[0]["marked"])
        self.assertTrue(rows[0]["proofread_pending"])
        self.assertNotIn("proofread", rows[0])
        self.assertIn("初めても", rows[1]["text"])
        self.assertNotIn("[2]", ai.call_args.args[2])

    def test_actor_is_not_inferred_from_the_topic(self):
        rows = [row("代理を依頼しますアイディが引き受けるまでは未定です。")]
        with patch.object(minutes.llm, "generate", return_value="[1] 代理を依頼します。先生が引き受けるまでは未定です。"):
            minutes.proofread_utterances({}, rows)
        self.assertEqual(rows[0]["text"], "代理を依頼します。相手が引き受けるまでは未定です。")

    def test_analysis_quotes_must_come_from_cited_utterance(self):
        text = "[00:01:00] 話者A: ⟦予約⟧が必要です。\n[00:02:00] 話者B: 受付は終了。"
        md = ("# 💡 考察・解説（AIの仮説）\n"
              "- 「予約が必要」と「受付は終了」（根拠 00:01:00 / 00:02:00）\n"
              "- 「受付は終了」（根拠 00:01:00）\n"
              "- 「予約が必要」（根拠 00:00:60）\n"
              "- 時刻がない\n# 詳細サマリー\n- 事実")
        result = minutes._check_insight_sources(md, text)
        self.assertEqual([i for i, s in enumerate(result.splitlines()) if minutes.INSIGHT_REVIEW in s], [2, 3, 4])
        self.assertEqual(minutes._check_insight_sources(result, text), result)
        self.assertEqual(minutes.verifiable_items(result), [(6, "- 事実")])

    def test_link_discovery_ignores_speaker_labels_and_uncertain_words(self):
        text = ("[00:00:00] 販売責任者: ⟦交通費⟧は支給。\n"
                "[00:00:30] 販売責任者: 交通費はまだ未定。\n"
                "[00:01:00] 司会: 第一次審査を月曜に行う。\n"
                "[00:03:00] 会長: 第一次審査は金曜に変更。")
        links = minutes._insight_links(text)
        self.assertIn("00:01:00 / 00:03:00", links)
        self.assertNotIn("00:00:00", links)
        self.assertNotIn("交通費", links)

    def test_unique_quote_gets_an_extra_source_without_changing_the_claim(self):
        text = "[00:01:00] 司会: 手順を確認します。\n[00:02:00] 発表者: 申請は自動で更新されません。"
        md = "# 考察\n- 「申請は自動で更新されません」（根拠 00:01:00）"
        checked = minutes._check_insight_sources(md, text)
        self.assertEqual(checked, md + "（引用元 00:02:00）")
        self.assertEqual(minutes._check_insight_sources(checked, text), checked)
        self.assertIn(minutes.INSIGHT_REVIEW, minutes._check_insight_sources(md, text + "\n" + text))
