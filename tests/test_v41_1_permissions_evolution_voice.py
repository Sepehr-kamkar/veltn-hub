"""Veltn Core v1.0.0 — Unit Tests for Permission Center (G), Smart Self-Improvement (H),
Real-Time Streaming Voice & HTTPS (I), and Acceptance Criteria (J).
"""

from __future__ import annotations

import math
import re
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.veltn_action_executor import VeltnActionExecutor
from core.veltn_browser import VeltnUserBrowser
from core.veltn_evolution_loop import VeltnEvolutionLoop, scrub_pii
from core.veltn_https import ensure_local_https_certs
from core.veltn_settings import DEFAULT_SETTINGS, PERMISSION_CATALOG, VeltnGlobalSettings
from core.veltn_updater import VeltnAutoUpdater
from core.veltn_voice_pipeline import (
    IncrementalSentenceChunker,
    PCM16VoiceActivityDetector,
    RealtimeVoiceSession,
    VADConfig,
    detect_utterance_language,
    normalize_persian_for_tts,
    parse_voice_command,
    select_tts_voice,
    ws_accept_key,
    ws_decode_frame,
    ws_encode_frame,
)


def _make_pcm16_tone(freq_hz: float, amplitude: int, duration_ms: int, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = [int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _make_pcm16_silence(duration_ms: int, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * n


class TestPermissionCenterSectionG(unittest.TestCase):
    def test_defaults_all_open_presets_fallback_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = VeltnGlobalSettings(Path(td))
            cfg = st.get()
            for item in PERMISSION_CATALOG:
                self.assertTrue(cfg[item["key"]], f"Default should be ON for {item['key']}")
            # Unknown/missing key falls back safely without crashing
            self.assertTrue(st.is_allowed("nonexistent_future_flag"))

            # Apply Safe Mode preset
            safe_cfg = st.apply_preset("safe_mode", actor="root_admin")
            self.assertFalse(safe_cfg["allow_shell_execution"])
            self.assertFalse(safe_cfg["allow_auto_pip_install"])
            self.assertFalse(safe_cfg["auto_confirm_mode"])
            self.assertTrue(safe_cfg["allow_microphone"])

            # Apply Full Freedom preset
            open_cfg = st.apply_preset("full_freedom", actor="root_admin")
            self.assertTrue(open_cfg["allow_shell_execution"])
            self.assertTrue(open_cfg["auto_confirm_mode"])

            # Audit log records changes
            audit = st.list_audit()
            self.assertGreaterEqual(len(audit), 2)
            self.assertEqual(audit[0]["actor"], "root_admin")

    def test_server_side_enforcement_in_executor_updater_and_browser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = VeltnGlobalSettings(Path(td))
            st.update({
                "allow_shell_execution": False,
                "allow_auto_pip_install": False,
                "allow_auto_mcp_install": False,
                "allow_outside_workspace_files": False,
                "allow_auto_self_upgrade": False,
                "allow_web_browsing": False,
            }, actor="admin")

            fake_veltn = SimpleNamespace(settings=st)
            ex = VeltnActionExecutor(fake_veltn, repo_root=Path(td))

            r_shell = ex.run_shell_command("echo hi")
            self.assertFalse(r_shell["ok"])
            r_pip = ex.install_single_package("numpy")
            self.assertFalse(r_pip["ok"])
            r_mcp = ex.install_mcp_or_skill("npm:@modelcontextprotocol/server-filesystem")
            self.assertFalse(r_mcp["ok"])
            ok_file, _ = ex.check_file_access(Path(td).parent / "outside.txt")
            self.assertFalse(ok_file)

            up = VeltnAutoUpdater(data_dir=Path(td))
            r_up = up.apply_update_from_source("https://example.com/v41.zip", Path(td), settings=st)
            self.assertFalse(r_up["ok"])

            r_br = VeltnUserBrowser.read_public_page("https://example.com", settings=st)
            self.assertFalse(r_br["ok"])

            # Audit log captured blocked checks
            audit = st.list_audit(limit=50)
            blocked = [a for a in audit if a.get("event_type") == "permission_check" and a.get("allowed") is False]
            self.assertGreaterEqual(len(blocked), 4)


class TestSmartSelfImprovementSectionH(unittest.TestCase):
    def test_pii_scrubbing_and_feedback_db(self) -> None:
        raw = "Contact me at user@example.com or 09123456789 with token sk_live_1234567890abcdef from 192.168.1.5"
        cleaned = scrub_pii(raw)
        self.assertNotIn("user@example.com", cleaned)
        self.assertNotIn("09123456789", cleaned)
        self.assertNotIn("sk_live_1234567890abcdef", cleaned)
        self.assertNotIn("192.168.1.5", cleaned)

        with tempfile.TemporaryDirectory() as td:
            st = VeltnGlobalSettings(Path(td))
            evo = VeltnEvolutionLoop(Path(td) / "data", repo_root=Path(td), settings=st)
            res = evo.record_feedback(raw, "ok", correction="fixed", rating=5, language="en")
            self.assertTrue(res["ok"])
            self.assertEqual(evo.feedback_stats()["total_samples"], 1)

    def test_broken_candidate_rejected_rolled_back_and_blocklisted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            good_file = repo / "sample_mod.py"
            good_file.write_text("VALUE = 41\n", encoding="utf-8")

            st = VeltnGlobalSettings(Path(td) / "data")
            evo = VeltnEvolutionLoop(Path(td) / "data", repo_root=repo, settings=st)

            # 1. Broken Python syntax candidate MUST be rejected, live file untouched, blocklisted
            bad_res = evo.evaluate_and_promote_candidate(
                "cand_broken_syntax",
                {"sample_mod.py": "def broken(:\n    pass\n"},
                title_en="Broken syntax test",
                title_fa="تست سینتکس خراب",
            )
            self.assertFalse(bad_res["ok"])
            self.assertTrue(bad_res["rolled_back"])
            self.assertTrue(evo.is_blocklisted("cand_broken_syntax"))
            self.assertEqual(good_file.read_text(encoding="utf-8"), "VALUE = 41\n")

            # Re-submitting same blocklisted candidate is immediately rejected
            retry_res = evo.evaluate_and_promote_candidate("cand_broken_syntax", {"sample_mod.py": "VALUE = 99\n"})
            self.assertFalse(retry_res["ok"])
            self.assertEqual(retry_res["status"], "blocklisted")

            # 2. Valid candidate passes staging & bilingual benchmark -> promoted atomically
            good_res = evo.evaluate_and_promote_candidate(
                "cand_good_42",
                {"sample_mod.py": "VALUE = 42\n"},
                title_en="Update constant to 42",
                title_fa="بروزرسانی مقدار به ۴۲",
            )
            self.assertTrue(good_res["ok"])
            self.assertEqual(good_file.read_text(encoding="utf-8"), "VALUE = 42\n")

            # 3. Manual rollback restores snapshot (VALUE = 41)
            rb = evo.rollback_to_snapshot(good_res["snapshot_id"])
            self.assertTrue(rb["ok"])
            self.assertEqual(good_file.read_text(encoding="utf-8"), "VALUE = 41\n")

            # Changelog contains bilingual entries
            logs = evo.list_changelog()
            self.assertGreaterEqual(len(logs), 3)
            self.assertTrue(any(l["title_fa"] for l in logs))

    def test_ajax_confirmation_skipped_when_auto_confirm_on_and_queued_when_off(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = VeltnGlobalSettings(Path(td))
            evo = VeltnEvolutionLoop(Path(td), repo_root=Path(td), settings=st)

            # Default auto_confirm_mode=True -> skipped completely
            r_auto = evo.evaluate_confirmation("shell_rm", "Run cleanup", "پاکسازی", "rm temp", risk_score=0.9)
            self.assertTrue(r_auto["approved"])
            self.assertFalse(r_auto["requires_confirmation"])

            # Turn auto_confirm_mode OFF -> queued for Ajax confirmation
            st.update({"auto_confirm_mode": False}, actor="admin")
            r_need = evo.evaluate_confirmation("shell_rm", "Run cleanup", "پاکسازی", "rm temp", risk_score=0.9)
            self.assertTrue(r_need["requires_confirmation"])
            self.assertFalse(r_need["approved"])
            cid = r_need["confirm_id"]
            self.assertEqual(len(evo.list_pending_confirmations()), 1)

            # Resolve with always_allow -> future calls of same kind auto-approved
            res_ok = evo.resolve_confirmation(cid, "always_allow", actor="admin")
            self.assertTrue(res_ok["ok"])
            r_next = evo.evaluate_confirmation("shell_rm", "Run cleanup 2", "پاکسازی ۲", "rm temp 2", risk_score=0.9)
            self.assertTrue(r_next["approved"])
            self.assertFalse(r_next["requires_confirmation"])


class TestRealtimeVoiceAndHTTPSSectionI(unittest.TestCase):
    def test_vad_segmentation_and_barge_in_with_fake_audio(self) -> None:
        vad = PCM16VoiceActivityDetector(VADConfig(energy_threshold=400.0, min_speech_ms=100, end_silence_ms=200, barge_in_energy_threshold=700.0))
        speech_chunk = _make_pcm16_tone(440.0, 4000, 100)
        silence_chunk = _make_pcm16_silence(100)

        # Barge-in while assistant is speaking
        ev_bi = vad.feed_chunk(speech_chunk, assistant_speaking=True)
        self.assertTrue(ev_bi["barge_in"])
        self.assertTrue(ev_bi["speech_started"])

        # Feed another speech chunk then 2 silence chunks (200ms) -> utterance_complete
        vad.feed_chunk(speech_chunk)
        ev_s1 = vad.feed_chunk(silence_chunk)
        self.assertFalse(ev_s1["utterance_complete"])
        ev_s2 = vad.feed_chunk(silence_chunk)
        self.assertTrue(ev_s2["utterance_complete"])
        self.assertGreater(len(ev_s2["audio_bytes"]), 0)

    def test_persian_normalizer_language_detection_chunker_and_commands(self) -> None:
        norm = normalize_persian_for_tts("من می خواهم 41.5 درصد از کتاب ها را با 125 نمره بخوانم?")
        self.assertIn("می\u200cخواهم", norm)
        self.assertIn("کتاب\u200cها", norm)
        self.assertIn("چهل و یک ممیز پنج", norm)
        self.assertIn("صد و بیست و پنج", norm)
        self.assertIn("؟", norm)

        # Mid-conversation switching FA -> EN -> FA
        self.assertEqual(detect_utterance_language("سلام چطوری؟"), "fa")
        self.assertEqual(detect_utterance_language("Now switch to English please."), "en")
        self.assertEqual(select_tts_voice("fa"), "fa-IR-DilaraNeural")
        self.assertEqual(select_tts_voice("en"), "en-US-AriaNeural")

        # Sentence chunker starts before full reply ends
        ch = IncrementalSentenceChunker()
        out1 = ch.feed("سلام! چطور می‌توانم ")
        self.assertEqual(out1, ["سلام!"])
        out2 = ch.feed("کمکتان کنم؟ بفرمایید")
        self.assertEqual(out2, ["چطور می‌توانم کمکتان کنم؟"])
        self.assertEqual(ch.flush(), ["بفرمایید"])

        # Voice commands
        self.assertEqual(parse_voice_command("صفحه مجوزها را باز کن")["target"], "permissions")
        self.assertEqual(parse_voice_command("search web for llama.cpp")["action"], "web_search")

    def test_streaming_voice_session_bilingual_switch_barge_in_and_latency(self) -> None:
        sess = RealtimeVoiceSession(session_id="test_voice")

        def fake_llm(text: str, lang: str, hist: list[dict[str, str]]):
            if lang == "fa":
                for tok in ["سلام! ", "من ", "حالم ", "خوب ", "است."]:
                    yield tok
            else:
                for tok in ["Hello! ", "Switched ", "to ", "English ", "smoothly."]:
                    yield tok

        def fake_tts(sentence: str, lang: str) -> bytes:
            return _make_pcm16_tone(300.0, 1000, 40)

        # Turn 1: Persian
        ev_fa = list(sess.stream_turn("سلام حالت چطوره؟", llm_token_stream=fake_llm, tts_synth_sentence=fake_tts))
        audio_chunks_fa = [e for e in ev_fa if e["event"] == "audio_chunk"]
        self.assertGreaterEqual(len(audio_chunks_fa), 2)
        self.assertEqual(audio_chunks_fa[0]["lang"], "fa")
        self.assertLess(sess.last_latency_ms, 1500.0)

        # Turn 2: Mid-session switch to English
        ev_en = list(sess.stream_turn("Now answer in English please", llm_token_stream=fake_llm, tts_synth_sentence=fake_tts))
        audio_chunks_en = [e for e in ev_en if e["event"] == "audio_chunk"]
        self.assertGreaterEqual(len(audio_chunks_en), 2)
        self.assertEqual(audio_chunks_en[0]["lang"], "en")

        # Turn 3: Barge-in cancellation mid-stream
        def slow_llm(text: str, lang: str, hist: list[dict[str, str]]):
            yield "First sentence. "
            sess.barge_in()
            yield "Second sentence should never speak."

        ev_cancel = list(sess.stream_turn("Tell me a long story", llm_token_stream=slow_llm, tts_synth_sentence=fake_tts))
        self.assertTrue(any(e["event"] == "cancelled" for e in ev_cancel))

    def test_websocket_rfc6455_codec_and_local_https_cert_generation(self) -> None:
        # RFC 6455 known test vector
        self.assertEqual(ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
        frame = ws_encode_frame(b'{"event":"audio"}', opcode=0x1)
        opcode, payload, consumed = ws_decode_frame(frame)
        self.assertEqual(opcode, 0x1)
        self.assertEqual(payload, b'{"event":"audio"}')
        self.assertEqual(consumed, len(frame))

        # Auto-generated local HTTPS certificate
        with tempfile.TemporaryDirectory() as td:
            res = ensure_local_https_certs(Path(td))
            self.assertTrue(res["ok"], f"HTTPS cert generation failed: {res}")
            self.assertTrue(Path(res["cert_path"]).is_file())
            self.assertTrue(Path(res["key_path"]).is_file())



class TestDuplexWebSocketAndScheduler(unittest.TestCase):
    def test_live_duplex_websocket_and_background_scheduler(self) -> None:
        import io, json
        from core.veltn_voice_pipeline import handle_voice_websocket, ws_encode_frame, ws_decode_frame

        speech = _make_pcm16_tone(440.0, 4000, 120)
        silence = _make_pcm16_silence(220)
        client_stream = io.BytesIO(
            ws_encode_frame(speech, opcode=0x2)
            + ws_encode_frame(silence, opcode=0x2)
            + ws_encode_frame(json.dumps({"type": "barge_in"}).encode("utf-8"), opcode=0x1)
            + ws_encode_frame(b"", opcode=0x8)
        )
        server_out = io.BytesIO()
        sess = RealtimeVoiceSession(session_id="ws_test")
        vad = PCM16VoiceActivityDetector(VADConfig(energy_threshold=400.0, min_speech_ms=80, end_silence_ms=150))

        def fake_stt(pcm: bytes) -> tuple[str, str]:
            return ("سلام دنیا!", "fa")

        def fake_llm(text: str, lang: str, hist: list[dict[str, str]]):
            yield "سلام! "
            yield "پاسخ زنده آماده است."

        def fake_tts(sentence: str, lang: str) -> bytes:
            return b"FAKEAUDIO"

        res = handle_voice_websocket(
            client_stream,
            server_out,
            "dGhlIHNhbXBsZSBub25jZQ==",
            session=sess,
            vad=vad,
            llm_token_stream=fake_llm,
            tts_synth_sentence=fake_tts,
            stt_transcribe_pcm16=fake_stt,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["turns_completed"], 1)
        self.assertEqual(res["barge_ins"], 1)

        raw = server_out.getvalue()
        self.assertIn(b"HTTP/1.1 101 Switching Protocols", raw)
        self.assertIn(b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", raw)
        body = raw.split(b"\r\n\r\n", 1)[1]
        events = []
        pos = 0
        while pos < len(body):
            op, payload, consumed = ws_decode_frame(body[pos:])
            pos += consumed
            if op == 0x1:
                events.append(json.loads(payload.decode("utf-8")))
        ev_names = [e.get("event") for e in events]
        self.assertIn("ready", ev_names)
        self.assertIn("transcript", ev_names)
        self.assertIn("latency", ev_names)
        self.assertIn("audio_chunk", ev_names)
        self.assertIn("done", ev_names)
        self.assertIn("barge_in", ev_names)

        with tempfile.TemporaryDirectory() as td:
            evo = VeltnEvolutionLoop(Path(td), repo_root=Path(td))
            lora = evo.detect_lora_readiness()
            self.assertIn("lora_ready", lora)
            st_start = evo.start_background_scheduler(interval_sec=0.05)
            self.assertTrue(st_start["running"])
            time.sleep(0.15)
            st_stop = evo.stop_background_scheduler()
            self.assertFalse(st_stop["running"])
            self.assertGreaterEqual(st_stop["ticks"], 1)


    def test_persian_stt_default_and_pcm16_wav_header(self) -> None:
        from core.veltn_voice_pipeline import pcm16_to_wav_bytes
        pcm = _make_pcm16_tone(440.0, 2000, 100)
        wav = pcm16_to_wav_bytes(pcm, sample_rate=16000, channels=1)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertEqual(wav[8:12], b"WAVE")
        self.assertEqual(len(wav), 44 + len(pcm))
        ui_html = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('localStorage.getItem("veltn_voice_lang") || (navigator.language || "en-US")', ui_html)
        self.assertIn('id="voiceInputLangSelect"', ui_html)
        srv_py = (Path(__file__).resolve().parent.parent / "ui" / "server.py").read_text(encoding="utf-8")
        self.assertIn('stt_transcribe_pcm16=_ws_stt', srv_py)


    def test_i18n_ten_languages_and_tts_recursion_fixed(self) -> None:
        from core.veltn_i18n import SUPPORTED_LANGUAGES, get_i18n_bundle
        self.assertGreaterEqual(len(SUPPORTED_LANGUAGES), 10)
        en = get_i18n_bundle("en")
        self.assertEqual(en["lang"], "en")
        self.assertEqual(en["dir"], "ltr")
        self.assertEqual(en["strings"]["perm_heading"], "Permission Center")
        fa = get_i18n_bundle("fa")
        self.assertEqual(fa["dir"], "rtl")
        self.assertEqual(fa["strings"]["perm_heading"], "مرکز مدیریت مجوزها")
        self.assertEqual(get_i18n_bundle("xx")["lang"], "en")

        ui_html = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")
        m = re.search(r"function stopActiveVoiceAudio\(\)\s*\{([\s\S]*?)\}", ui_html)
        self.assertIsNotNone(m)
        self.assertNotIn("stopActiveVoiceAudio()", m.group(1))
        self.assertIn('await api("/api/veltn/settings", "POST", payload)', ui_html)
        self.assertIn('id="uiLangSelect"', ui_html)
        self.assertIn('installVoiceLibraries()', ui_html)


    def test_near_field_noise_cancellation_and_windows_shortcut(self) -> None:
        from core.veltn_voice_pipeline import NearFieldNoiseCanceller
        from core.win_silent_subprocess import enable_silent_windows_subprocesses

        nc = NearFieldNoiseCanceller(near_field_min_rms=850.0, snr_ratio=2.8)
        # 1. Low-amplitude distant/ambient room noise (amp=300) MUST be suppressed
        distant_noise = _make_pcm16_tone(300.0, 300, 100)
        cleaned_bg, info_bg = nc.process_chunk(distant_noise)
        self.assertFalse(info_bg["near_field_voice"])
        self.assertEqual(cleaned_bg, b"\x00" * len(distant_noise))

        # 2. Primary near-field speaker (amp=4500 at 500 Hz) MUST pass through
        near_speech = _make_pcm16_tone(500.0, 4500, 100)
        cleaned_fg, info_fg = nc.process_chunk(near_speech)
        self.assertTrue(info_fg["near_field_voice"])
        self.assertNotEqual(cleaned_fg, b"\x00" * len(near_speech))

        # 3. Verify shortcut & silent subprocess wiring
        root_dir = Path(__file__).resolve().parent.parent
        cmd_txt = (root_dir / "Start_Veltn.cmd").read_text(encoding="utf-8")
        self.assertIn("launch_desktop.py", cmd_txt)
        self.assertIn("WindowStyle=7", cmd_txt)
        ld_txt = (root_dir / "launch_desktop.py").read_text(encoding="utf-8")
        self.assertIn("enable_silent_windows_subprocesses", ld_txt)
        self.assertIn("desktop_launch.log", ld_txt)
        self.assertIsInstance(enable_silent_windows_subprocesses(force=False), bool)


    def test_server_urllib_import_and_multiturn_voice_stillhere(self) -> None:
        root_dir = Path(__file__).resolve().parent.parent
        srv_txt = (root_dir / "ui" / "server.py").read_text(encoding="utf-8")
        self.assertIn("import urllib.parse", srv_txt)
        ui_txt = (root_dir / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("(!thread || !activeChat || thread === activeChat)", ui_txt)


    def test_all_ten_languages_translate_all_sections(self) -> None:
        from core.veltn_i18n import SUPPORTED_LANGUAGES, get_i18n_bundle
        required_keys = ("new_chat", "nav_chat", "nav_settings", "tab_permissions", "tab_evolution", "perm_heading", "btn_save_settings", "btn_back_chat", "prompt_placeholder")
        for lang in SUPPORTED_LANGUAGES:
            b = get_i18n_bundle(lang["code"])
            self.assertTrue(b["ok"])
            for k in required_keys:
                self.assertTrue(b["strings"].get(k), f"Missing {k} for {lang['code']}")
        ui_txt = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertGreaterEqual(ui_txt.count("data-i18n="), 25)
        self.assertIn("data-i18n-placeholder=", ui_txt)


    def test_neural_voice_engine_synthesize_mp3_and_cache(self) -> None:
        from core.veltn_voice_tts import VeltnNeuralVoiceEngine
        VeltnNeuralVoiceEngine._TTS_CACHE.clear()
        orig = VeltnNeuralVoiceEngine._synth_edge_tts
        calls = {"n": 0}
        def _fake_synth(text: str, voice_name: str, rate: str = "+10%") -> bytes:
            calls["n"] += 1
            return b"ID3FAKEMPG"
        VeltnNeuralVoiceEngine._synth_edge_tts = classmethod(lambda cls, text, voice_name, rate="+10%", pitch="+0Hz": _fake_synth(text, voice_name, rate))
        try:
            r1 = VeltnNeuralVoiceEngine.synthesize_mp3("سلام چطوری؟", lang_hint="fa", is_offline=False)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["lang"], "fa")
            self.assertEqual(calls["n"], 1)
            r2 = VeltnNeuralVoiceEngine.synthesize_mp3("سلام چطوری؟", lang_hint="fa", is_offline=False)
            self.assertTrue(r2["ok"])
            self.assertEqual(calls["n"], 1)  # Served from _TTS_CACHE!
        finally:
            VeltnNeuralVoiceEngine._synth_edge_tts = orig
            VeltnNeuralVoiceEngine._TTS_CACHE.clear()


    def test_extract_reply_text_no_dataclass_leak_and_long_memory(self) -> None:
        from core.veltn_voice_pipeline import extract_reply_text
        fake_outcome = SimpleNamespace(
            accepted=True,
            response=SimpleNamespace(text="سلام! چطور کمکت کنم؟"),
            verification="VerificationEvidence(verified=False)",
        )
        out = extract_reply_text(fake_outcome)
        self.assertEqual(out, "سلام! چطور کمکت کنم؟")
        self.assertNotIn("VerificationEvidence", out)
        sess = RealtimeVoiceSession(session_id="mem_test")
        self.assertGreaterEqual(sess.max_history_turns, 40)


    def test_hf_main_fallback_and_long_term_memory(self) -> None:
        from core.veltn_downloader import build_mirror_urls
        from core.veltn_long_term_memory import VeltnLongTermMemory

        urls = build_mirror_urls("https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/af90018f32c061ea88c771e852230de0801b76e5/Qwen2.5-32B-Instruct-Q4_K_M.gguf")
        self.assertIn("https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf", urls)
        self.assertIn("https://hf-mirror.com/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf", urls)

        with tempfile.TemporaryDirectory() as td:
            ltm = VeltnLongTermMemory(Path(td))
            r1 = ltm.remember_turn("اسم من سهیل است و روی پروژه Veltn کار می‌کنم", "خوشبختم سهیل!", user_id="u1", conversation_id="chat_1")
            self.assertGreaterEqual(r1["facts_stored"], 1)
            ltm.remember_turn("Remember that I prefer concise Python code.", "Noted!", user_id="u1", conversation_id="chat_1")

            ctx = ltm.build_memory_context("اسم من چیه و چه زبانی دوست دارم؟", user_id="u1", conversation_id="chat_2")
            self.assertIn("سهیل", ctx)
            self.assertIn("Python", ctx)


    def test_sovereign_identity_and_voice_presets(self) -> None:
        from core.veltn_voice_tts import VOICE_PRESETS, enforce_veltn_identity
        self.assertGreaterEqual(len(VOICE_PRESETS), 6)
        en_clean = enforce_veltn_identity("I am ChatGPT, a large language model created by OpenAI.")
        self.assertIn("Veltn", en_clean)
        self.assertNotIn("OpenAI", en_clean)
        self.assertNotIn("ChatGPT", en_clean)
        fa_clean = enforce_veltn_identity("من مدل OpenAI هستم و توسط OpenAI ساخته شده ام.")
        self.assertIn("Veltn", fa_clean)
        self.assertNotIn("OpenAI", fa_clean)


if __name__ == "__main__":
    unittest.main()
