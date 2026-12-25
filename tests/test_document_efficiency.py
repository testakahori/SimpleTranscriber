"""AIへ渡す量を減らしても、確認印・原文・照合範囲を維持する。"""
import copy
import json
import unittest
from unittest.mock import Mock, patch

from core import config, document_status, glossary, llm, minutes, people
from core import utterances as U


def row(text, start=0):
    return dict(text=U.strip_marks(text), marked=text, start=start, speaker="青山")


class DocumentEfficiency(unittest.TestCase):
    def setUp(self):
        self.settings = copy.deepcopy(config.DEFAULTS)
        self.settings["llm"]["ollama_model"] = "test-local"
        for module, attr in ((people, "load_people"), (glossary, "load_glossary"),
                             (glossary, "load_corrections"), (glossary, "load_context_examples")):
            p = patch.object(module, attr, return_value=[])
            p.start()
            self.addCleanup(p.stop)
        minutes._notes_cache.clear()
        self.addCleanup(minutes._notes_cache.clear)

    def test_keep_hash_and_red_marks_but_skip_intermediate_notes_and_duplicate_memo(self):
        marked = "受付は" + U.RED_OPEN + "朝" + U.RED_CLOSE + "です。"
        job = dict(source="会議", memo="背景メモ固有語", utterances=[row(marked, i) for i in range(700)])
        source = document_status.inputs(job)
        self.assertIn(U.RED_OPEN, source["transcript"])
        self.assertFalse(llm.fits_context(self.settings, "", source["transcript"]))
        for fn in (minutes.generate_minutes, minutes.generate_insights):
            with patch.object(llm, "generate", return_value="受付は⟦朝⟧です。") as generate:
                result = fn(self.settings, source["transcript"], memo=job["memo"])
            generate.assert_called_once()
            _, system, user = generate.call_args.args
            self.assertNotIn(U.RED_OPEN, user)
            self.assertEqual(user.count("⟦朝⟧"), 700)
            self.assertEqual((user + system).count(job["memo"]), 1)
            self.assertIn(marked, result)
            self.assertEqual(source, document_status.inputs(job))

    def test_unchanged_reply_keeps_marks_and_missing_lines_are_pending(self):
        original = U.RED_OPEN + "要確認" + U.RED_CLOSE
        rows = [row(original), row("残す"), row("保留")]
        with patch.object(llm, "generate", return_value="[1] =\n[2] ="):
            self.assertEqual(minutes.proofread_utterances(self.settings, rows), (2, 0))
        self.assertEqual(rows[0]["marked"], original)
        self.assertTrue(rows[0]["proofread"])
        self.assertTrue(rows[2]["proofread_pending"])

    def test_hints_are_relevant_to_target_and_order_of_numbers_is_protected(self):
        rows = [row("10日から12日に見積を変更する")]
        with patch.object(glossary, "load_corrections",
                          return_value=[dict(wrong="家電", right="架電"), dict(wrong="見積", right="見積書")]), \
                patch.object(llm, "generate", return_value="[1] 12日から10日に見積を変更する") as generate:
            self.assertEqual(minutes.proofread_utterances(self.settings, rows), (0, 0))
        self.assertNotIn("家電→架電", generate.call_args.args[1])
        self.assertIn("見積→見積書", generate.call_args.args[1])
        self.assertTrue(rows[0]["proofread_pending"])

    def test_red_marks_do_not_push_evidence_out_or_break_quote_matching(self):
        marked = U.RED_OPEN + "今日" + U.RED_CLOSE
        source = minutes.transcript_for_llm([row("私が資料を" + marked + "送ります。" + marked * 60, 3)])
        quote = json.dumps([dict(time="00:00:03", quote="私が資料を今日送ります。")], ensure_ascii=False)
        draft = "【決定事項】\n- 青山が資料を送る（根拠 00:00:03）"
        with patch.object(llm, "generate", return_value="[1] OK\n[1] 根拠: " + quote) as generate:
            final, report = minutes.verify_document(self.settings, source, draft)
        self.assertNotIn(U.RED_OPEN, generate.call_args.args[2])
        self.assertEqual(final, draft)
        self.assertEqual(report["checked"], 1)
        self.assertEqual(report["pending"], 0)

    def test_placeholder_or_missing_action_fields_never_validate(self):
        for name in ("話者A", "", "不明"):
            self.assertFalse(minutes._quoted_attribution_supported(
                f"| 書類を確認 | {name} | 未定 |", "アクションアイテム", "", [], {}))

    def test_uncited_promises_are_reported_without_adding_tasks(self):
        source = minutes.transcript_for_llm([
            row("資料は共有します。", 30), row("費用は" + U.RED_OPEN + "確認" + U.RED_CLOSE + "します。", 75),
            row("担当は未定です。", 101)])
        md = "【決定事項】\n- 資料を共有する（根拠 00:00:30）"
        times = minutes.uncited_followups(source, md)
        self.assertEqual(times, ["00:01:15"])
        self.assertIn("00:01:15", minutes.verify_summary(dict(checked=1, uncited_followups=times)))

    def test_reuse_chunk_notes_between_minutes_and_summary_only_for_same_context(self):
        transcript = ("[00:00:00] 青山: " + "い" * 500 + "\n") * 80
        with patch.object(llm, "generate", return_value="要点") as generate:
            minutes._shrink_transcript(self.settings, "議事録", transcript)
            count = generate.call_count
            self.assertGreater(count, 1)
            self.assertEqual(generate.call_args.kwargs["max_output_tokens"], minutes.NOTES_OUTPUT_RESERVE)
            minutes._shrink_transcript(self.settings, "要約", transcript)
            self.assertEqual(generate.call_count, count)
            with patch.object(glossary, "load_glossary", return_value=["新用語"]):
                minutes._shrink_transcript(self.settings, "要約", transcript)
            self.assertGreater(generate.call_count, count)

    def test_truncated_generation_is_never_returned_as_complete(self):
        response = Mock(status_code=200)
        response.json.return_value = {"done_reason": "length", "message": {"content": "途中の議事録"}}
        with patch.object(llm.httpx, "post", return_value=response) as post, self.assertRaises(llm.LLMError):
            llm.generate(self.settings, "", "", max_output_tokens=4000)
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_predict"], 4000)

    def test_single_oversize_line_is_losslessly_split(self):
        text = "長い発言" * 100
        chunks = minutes._split_lines_by_chars([text], 100)
        self.assertEqual("".join("".join(c) for c in chunks), text)
        self.assertTrue(all(len("\n".join(c)) <= 100 for c in chunks))
