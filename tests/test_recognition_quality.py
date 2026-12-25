"""実データ・モデルなしで音声の再認識、表記、話者交代を検査する。"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core import diarization as D, glossary, people, pipeline, text_fidelity, transcriber as T
from core import utterances as U


def word(text, start=0, end=1, prob=.95):
    return dict(word=text, start=start, end=end, prob=prob)


def segment(*words):
    return dict(words=list(words), text="".join(w["word"] for w in words),
                start=words[0]["start"], end=words[-1]["end"])


class NamesAndTerms(unittest.TestCase):
    people = [{"display_name": "浜田", "aliases": ["はまだ", "浜田先生"]},
              {"display_name": "青山一郎", "aliases": ["青山", "あおやま", "アオ"]},
              {"display_name": "青木", "aliases": ["アオ"]}]

    def test_short_reading_does_not_create_a_person(self):
        text = "結果はまだ仮です。日程はまだ記録していません。"
        names = text_fidelity.name_map(self.people)
        self.assertEqual(people.apply_aliases(text, self.people), text)
        self.assertEqual(text_fidelity.names_in(text, names), set())
        self.assertEqual(text_fidelity.names_in("はまだ先生です。", names), {"浜田"})
        self.assertEqual(people.apply_aliases("はまだ先生と浜田先生", self.people), "浜田先生と浜田先生")

    def test_ambiguous_names_compounds_and_reapplying(self):
        source = "アオさん。青山一郎と青山さん。青山通り。あおやまが来た。"
        expected = "アオさん。青山一郎と青山一郎さん。青山通り。青山一郎が来た。"
        self.assertEqual(people.apply_aliases(source, self.people), expected)
        self.assertEqual(people.apply_aliases(expected, self.people), expected)

    def test_corrections_cross_marks_read_once_and_do_not_cascade(self):
        pairs = [dict(wrong=a, right=b, count=2) for a, b in (
            ("帳表", "帳票"), ("帳票", "別表"), ("確認", "点検"), ("確認", "確定"), ("見積", "見積書"))]
        rows = [dict(marked="帳" + U.RED_OPEN + "表" + U.RED_CLOSE + "の確認"),
                dict(marked="見積書と見積"), dict(marked="はま" + U.RED_OPEN + "だ" + U.RED_CLOSE + "先生")]
        with patch.object(glossary, "load_corrections", return_value=pairs) as load:
            pipeline._finalize_text(rows, self.people)
        load.assert_called_once()
        self.assertEqual([r["text"] for r in rows], ["帳票の確認", "見積書と見積書", "浜田先生"])
        for r in rows:
            self.assertIn(U.RED_OPEN, r["marked"])
            self.assertEqual(U.strip_marks(r["marked"]), r["text"])


class Recognition(unittest.TestCase):
    def test_batch_vad_reused_only_for_matching_sample_counts(self):
        options = SimpleNamespace(clip_timestamps=[dict(start=16000, end=64000)])
        info = SimpleNamespace(transcription_options=options, duration=5.0, duration_after_vad=3.)
        self.assertEqual(T._batch_speech(info), [(1., 4.)])
        options.clip_timestamps = [dict(start=1., end=4.)]
        self.assertIsNone(T._batch_speech(info))

    def test_hybrid_routes_only_suspicious_segments_to_second_pass(self):
        words = [SimpleNamespace(word=text, start=i, end=i + 1, probability=prob)
                 for i, (text, prob) in enumerate([("これは", .9), ("帳", .2), ("表", .3), ("です", .95)])]
        first = SimpleNamespace(words=words, text="これは帳表です", start=0, end=4,
                                avg_logprob=-.3, no_speech_prob=.1, compression_ratio=1.0)
        batched = Mock()
        batched.transcribe.return_value = (iter([first]), SimpleNamespace(language="ja", duration=4))
        engine = SimpleNamespace(BatchedInferencePipeline=Mock(return_value=batched))
        revised = segment(word("これは帳票です", 0, 4))
        with patch.dict(sys.modules, {"faster_whisper": engine}), \
                patch.object(T, "detect_device", return_value=("cuda", "float16")), \
                patch.object(T, "get_model"), patch.object(people, "load_people", return_value=[]), \
                patch.object(T, "_relisten", return_value=revised) as retry, \
                patch.object(T, "_fill_gaps", return_value=dict(dropped=0, refilled_sec=0, missing_sec=0)) as fill:
            result = T.transcribe("unused", speed="hybrid", hotwords="用語", initial_prompt="人名")
        retry.assert_called_once()
        options = batched.transcribe.call_args.kwargs
        self.assertNotIn("hotwords", options)
        self.assertNotIn("initial_prompt", options)
        self.assertEqual(options["beam_size"], 5)
        self.assertTrue(fill.call_args.kwargs["sensitive"])
        self.assertNotIn("batch_size", fill.call_args.args[-1])
        self.assertEqual(result["rechecked"], 1)
        self.assertEqual(result["revised"], 1)
        self.assertEqual(result["segments"], [revised])
        self.assertIsNone(result["silence_guard"])
        self.assertFalse(T._needs_second_pass(segment(word("これは"), word("帳票", 1, 2), word("です", 2, 3))))

    def test_retry_protects_numbers_names_qualifiers_and_clear_words(self):
        before = [word("青山が", prob=.3), word("10日までに"), word("帳表", prob=.25), word("を作成しない")]
        names = {"青山": "青山", "青木": "青木"}
        self.assertTrue(T._prefer_retry(before, [word("青山が10日までに帳票を作成しない")], names))
        for candidate in ["青山が11日までに帳票を作成しない", "青木が10日までに帳票を作成しない",
                          "青山が10日までに帳票を作成する", "青山が10日までに帳票を送信しない",
                          "青山が10日まで帳票を作成しない"]:
            self.assertFalse(T._prefer_retry(before, [word(candidate)], names), candidate)
        self.assertFalse(T._prefer_retry(before, [word("青山が10日までに帳票を作成しない", prob=.4)], names))

    def test_short_gap_recovery_reuses_speech_and_preserves_order(self):
        parts = [segment(word("前", 0, 1), word("中", 4, 4.1), word("後", 7, 8))]
        with patch.object(T, "_speech_audio", side_effect=AssertionError("VAD called again")):
            self.assertFalse(T._missed_spans("", parts, 8, [(0, 8)]))
            spans = T._missed_spans("", parts, 8, [(0, 8)], sensitive=True)
        self.assertEqual(len(spans), 2)
        self.assertLess(spans[0][1], 4)
        self.assertGreater(spans[1][0], 4.1)
        combined = T._with_insertions(parts, [segment(word("①", 2, 3)), segment(word("②", 5, 6))])
        self.assertEqual([s["text"] for s in combined], ["前", "①", "中", "②", "後"])
        self.assertEqual(parts[0]["text"], "前中後")

    def test_main_pass_restores_original_clock_before_gap_detection(self):
        engine = Mock()
        engine.feature_extractor.sampling_rate = 16000
        engine.transcribe.return_value = (iter([]), SimpleNamespace(duration=2))
        chunks = [dict(start=0, end=16000), dict(start=48000, end=64000)]
        restore = Mock(return_value="mapped")
        module = SimpleNamespace(restore_speech_timestamps=restore)
        with patch.dict(sys.modules, {"faster_whisper.transcribe": module}), \
                patch.object(T, "_speech_audio", return_value=(np.arange(64000), 16000, chunks)):
            segments, _, duration, speech = T._main_pass(engine, "unused", dict(vad_filter=True), True)
        self.assertFalse(engine.transcribe.call_args.kwargs["vad_filter"])
        self.assertEqual(engine.transcribe.call_args.args[0][16000], 48000)
        self.assertEqual((duration, speech), (4.0, [(0., 1.), (3., 4.)]))
        self.assertEqual(segments, "mapped")
        restore.assert_called_once()


class Speakers(unittest.TestCase):
    def test_reuse_learning_only_for_unchanged_audio_speakers_and_existing_profiles(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(D, "VOICEPRINTS_DIR", Path(directory)):
            folder = Path(directory)
            sound = folder / "audio.m4a"
            sound.write_bytes(b"source")
            row = dict(segment(word("帳表")), speaker="青山")
            job = dict(job_dir=directory, audio_path=str(sound), utterances=[row])
            D.save_voiceprint("青山", np.array([1., 0.]), tag=pipeline._voice_tag(directory))
            pipeline._record_learning(job, {"青山": 1})
            row["text"] = "帳票"
            with patch.object(D, "available", return_value=True), patch.object(pipeline.audio, "prepare_audio") as prepare:
                self.assertEqual(pipeline.learn_voices(job), "")
                prepare.assert_not_called()
            row["speaker"] = "青木"
            self.assertFalse(pipeline._already_learned(job))
            row["speaker"] = "青山"
            row["words"][0]["end"] += .5
            self.assertFalse(pipeline._already_learned(job))
            row["words"][0]["end"] -= .5
            self.assertTrue(pipeline._already_learned(job))
            D.forget_job(pipeline._voice_tag(directory))
            self.assertFalse(pipeline._already_learned(job))

    def test_maximum_overlap_instead_of_midpoint_and_nearest_in_silence(self):
        turns = [(0, .45, "A"), (.45, .55, "B"), (.55, 1., "A"), (2., 4., "B")]
        words = [word("長い", 0, 1), word("短い", 1.7, 1.8), word("。", 3., 3.)]
        labels = D._assign_turns([segment(*words)], turns, {"A": "甲", "B": "乙"})
        self.assertEqual(labels[0], ["甲", "乙", "乙"])

    def test_overlapping_voices_do_not_enter_cluster_centroids(self):
        turns = [(0., 4., "A"), (1., 3., "B"), (1.5, 2., "C"), (3., 3.5, "A"), (4., 5., "B")]
        self.assertEqual(D._solo_turns(turns), [(0., 1., "A"), (3., 4., "A"), (4., 5., "B")])
        with patch.object(D, "_embed_chunks") as embed:
            self.assertEqual(D._speaker_voiceprints(np.zeros(16000), [(0, .25, "short")]), {})
            embed.assert_not_called()
        with patch.object(D, "load_voiceprint_groups", return_value={}):
            names, _ = D._name_clusters({}, ["short", "other"], .55)
        self.assertEqual(names, {"short": "話者A", "other": "話者B"})

    def test_short_answer_survives_smoothing_but_midword_flicker_does_not(self):
        words = [word("どう", 0, .6), word("しますか？", .6, 1.5), word("はい。", 1.6, 1.94),
                 word("次の", 2, 2.8), word("件", 2.8, 3), word("です。", 3, 4)]
        rows = U.build_utterances([segment(*words)], {0: ["A", "A", "B", "A", "B", "A"]})
        self.assertEqual([(r["speaker"], r["text"]) for r in rows],
                         [("A", "どうしますか？"), ("B", "はい。"), ("A", "次の件です。")])

    def test_ambiguous_strong_matches_do_not_get_a_real_name(self):
        groups = {"甲": [np.array([.80, .60])], "乙": [np.array([.79, .61])]}
        with patch.object(D, "load_voiceprint_groups", return_value=groups):
            names, matched = D._name_clusters({0: np.array([1, 0])}, [0], .55)
        self.assertEqual(names[0], "話者A")
        self.assertEqual(matched, {})

    def test_fixed_speaker_count_for_short_recording(self):
        labels = D._spectral_cluster(np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]), 2, 12)
        self.assertEqual(len(set(labels)), 2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])

    def test_sparse_laplacian_keeps_the_eigenvalues_used_to_count_speakers(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(size=(260, 16))
        aff = D._pruned_affinity(samples @ samples.T, 20)
        vals, vecs = D._laplacian_eig(aff, 6)
        expected = np.linalg.eigvalsh(np.diag(aff.sum(axis=1)) - aff)
        np.testing.assert_allclose(vals[:6], expected[:6], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(vals[-1], expected[-1], rtol=1e-5)
        self.assertEqual(vecs.shape, (260, 6))
