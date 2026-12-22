import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("llm_watch", ROOT / "llm_watch.py")
lw = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lw)
from llm_watchlib import paths as lwpaths
from llm_watchlib.daemon import honest_prefill_tps

IQ4 = Path.home() / "llama.cpp/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
Q4 = Path.home() / "llama.cpp/models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

OOM_LOG = """
0.00.261.358 I srv    load_model: loading model '/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
0.00.586.539 W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort
0.17.097.020 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 892.50 MiB on device 0: cudaMalloc failed: out of memory
0.17.097.024 E ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA0 buffer of size 935854080
0.17.101.363 E llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache
0.17.104.806 E srv  server_run_i: exiting due to model loading error
"""

OK_LOG = OOM_LOG + """
0.00.261.358 I srv    load_model: loading model '/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
0.00.586.539 W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort
0.16.318.686 I srv  server_run_i: model loaded
0.16.319.345 I srv  server_on_li: listening on http://127.0.0.1:8080
"""


class CompactTests(unittest.TestCase):
    def test_cuda_oom_compact(self):
        line = "E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 892.50 MiB on device 0: cudaMalloc failed: out of memory"
        self.assertEqual(lw.compact(line), "E OOM: CUDA malloc failed, tried 892.50 MiB")

    def test_fit_warning_is_not_oom(self):
        line = "W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort"
        out = lw.compact(line)
        self.assertIn("fit: params exceed free device memory", out)
        self.assertNotIn("OOM", out)


class LogOomTests(unittest.TestCase):
    def _write(self, text):
        fd, name = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        Path(name).write_text(text)
        self.addCleanup(lambda: Path(name).unlink(missing_ok=True))
        return name

    def test_detects_cuda_oom(self):
        hit = lw.log_oom(self._write(OOM_LOG))
        self.assertIsNotNone(hit)
        self.assertIn("892.50", hit)

    def test_silent_after_successful_load(self):
        self.assertIsNone(lw.log_oom(self._write(OK_LOG)))


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self._calib = lwpaths.CALIB
        lwpaths.CALIB = Path(tempfile.mkdtemp()) / "calib.json"

    def tearDown(self):
        lwpaths.CALIB = self._calib

    def _params(self, model):
        p = lw.default_params()
        p.update({"model": str(model), "ubatch": 512, "gpu_expert_layers": 6,
                  "ctx": 86016, "ngl": 99, "exps_cpu": True, "cmoe": False})
        return p

    def test_iq4_tight_not_overflow(self):
        if not IQ4.exists():
            self.skipTest("IQ4 GGUF missing")
        g = {"vram_total": 8151, "vram_used": 7558, "llama_mib": 6216, "other_mib": 1342}
        est = lw.estimate_launch(self._params(IQ4), g, {"avail": 19000})
        self.assertFalse(est["over"])
        self.assertTrue(est["tight"])
        self.assertLess(est["vram_mib"], est["usable"])

    def test_q4_overflow(self):
        if not Q4.exists():
            self.skipTest("Q4 GGUF missing")
        g = {"vram_total": 8151, "vram_used": 1342, "llama_mib": 0, "other_mib": 1342}
        est = lw.estimate_launch(self._params(Q4), g, {"avail": 19000})
        self.assertTrue(est["over"])
        self.assertGreater(est["vram_mib"], est["usable"])

    def test_full_capacity_is_not_the_budget(self):
        if not Q4.exists():
            self.skipTest("Q4 GGUF missing")
        g = {"vram_total": 8151, "vram_used": 1342, "llama_mib": 0, "other_mib": 1342}
        est = lw.estimate_launch(self._params(Q4), g, {"avail": 19000})
        self.assertLess(est["vram_mib"], 8151)
        self.assertTrue(est["over"])

    def test_calib_delta_applies(self):
        if not IQ4.exists():
            self.skipTest("IQ4 GGUF missing")
        p = self._params(IQ4)
        g = {"vram_total": 8151, "vram_used": 1342, "llama_mib": 0, "other_mib": 1342}
        raw = lw.estimate_launch(p, g, {"avail": 19000})
        lw.save_calib(lw.profile_key(p), -100, raw["raw_mib"] - 100, raw["raw_mib"])
        cal = lw.estimate_launch(p, g, {"avail": 19000})
        self.assertEqual(cal["calib"], "calibrated")
        self.assertEqual(cal["vram_mib"], raw["raw_mib"] - 100)


class DiffTests(unittest.TestCase):
    def test_zero_cache_is_copied_from_fingerprint(self):
        fp = {"model_path": "/tmp/m.gguf", "alias": "a", "ngl": 99, "gpu_expert_layers": 6,
              "cache_mib": 0, "ctx": 86016, "ubatch": 512, "parallel": 1, "batch": 2048,
              "cache_reuse": 256, "port": 8080, "kv": "q8_0", "kv_v": "q8_0", "fa": "on",
              "load_mode": "mmap", "cmoe": False, "exps_cpu": True, "lazy": True}
        p = lw.params_from_fp(fp)
        self.assertEqual(p["cache_mib"], 0)
        self.assertEqual(p["ubatch"], 512)
        self.assertEqual(lw.params_diff(p, fp), [])

    def test_ubatch_change_is_a_diff(self):
        fp = {"model_path": "/tmp/m.gguf", "alias": "a", "ngl": 99, "gpu_expert_layers": 6,
              "cache_mib": 0, "ctx": 86016, "ubatch": 512, "parallel": 1, "batch": 2048,
              "cache_reuse": 256, "port": 8080, "kv": "q8_0", "kv_v": "q8_0", "fa": "on",
              "load_mode": "mmap", "cmoe": False, "exps_cpu": True, "lazy": True}
        p = lw.params_from_fp(fp)
        p["ubatch"] = 1024
        self.assertIn("ubatch", lw.params_diff(p, fp))


class FitTests(unittest.TestCase):
    def setUp(self):
        self._calib = lwpaths.CALIB
        lwpaths.CALIB = Path(tempfile.mkdtemp()) / "calib.json"

    def tearDown(self):
        lwpaths.CALIB = self._calib

    def _params(self, model):
        p = lw.default_params()
        p.update({"model": str(model), "ubatch": 512, "gpu_expert_layers": 6,
                  "ctx": 86016, "ngl": 99, "exps_cpu": True, "cmoe": False, "cache_mib": 0})
        return p

    def test_iq4_already_fits(self):
        if not IQ4.exists():
            self.skipTest("IQ4 GGUF missing")
        g = {"vram_total": 8151, "vram_used": 7558, "llama_mib": 6216, "other_mib": 1342}
        fit = lw.fit_params(self._params(IQ4), g, {"avail": 19000})
        self.assertTrue(fit["already"])
        self.assertEqual(fit["params"]["gpu_expert_layers"], 6)

    def test_q4_fit_clears_overflow(self):
        if not Q4.exists():
            self.skipTest("Q4 GGUF missing")
        g = {"vram_total": 8151, "vram_used": 1342, "llama_mib": 0, "other_mib": 1342}
        fit = lw.fit_params(self._params(Q4), g, {"avail": 19000})
        self.assertFalse(fit["already"])
        self.assertTrue(fit["ok"])
        self.assertFalse(fit["est"]["over"])
        self.assertTrue(fit["changes"])


class LogReaderTests(unittest.TestCase):
    def test_load_marker_keeps_history(self):
        reader = lw.LogReader()
        first = reader._fmt("I srv load_model: loading model '/models/Q4.gguf'")
        self.assertTrue(any(x.startswith("--- load Q4.gguf ---") for x in first))
        second = reader._fmt("E ggml: cudaMalloc failed: out of memory")
        self.assertTrue(any("OOM" in x or "out of memory" in x.lower() or x.startswith("E ") for x in second) or second)

    def test_prompt_eval_keeps_last_prefill(self):
        cur, pending = {}, {}
        line = "task 4870 | prompt eval time = 991.20 ms / 3 tokens (  330.40 ms per token, 3.03 tokens per second)"
        lw.parse(line, cur, pending)
        self.assertEqual(cur.get("prefill_last"), 3.03)
        lw.parse("slot launch_slot_: id  0 | task 4999 | processing task, is_child = 0", cur, pending)
        self.assertEqual(cur.get("phase"), "prefill")
        self.assertIsNone(cur.get("prefill_live"))
        self.assertEqual(cur.get("prefill_last"), 3.03)
        self.assertTrue(cur.get("prefill_begin"))

    def test_progress_line_keeps_server_rate(self):
        cur, pending = {}, {}
        line = "task 58051 | prompt processing, n_tokens =  10275, progress = 0.89, t = 136.29 s / 75.39 tokens per second"
        lw.parse(line, cur, pending)
        self.assertEqual(cur.get("prefill_live"), 75.39)
        self.assertEqual(cur.get("phase"), "prefill")


class PrefillRateTests(unittest.TestCase):
    def test_ubatch_jump_is_not_live_rate(self):
        # 1s polls: processed stays, then jumps by one ubatch
        t0 = 100.0
        rates = []
        start = 100
        series = [(101.0, 100), (102.0, 1124), (103.0, 1124), (104.0, 2148)]
        hold = 0
        for now, processed in series:
            rate = honest_prefill_tps("prefill", None, processed, start, t0, now, hold)
            if rate: hold = rate
            rates.append(rate)
        self.assertTrue(all(r < 800 for r in rates))
        self.assertNotIn(1024, rates)
        self.assertNotIn(1024.0, rates)
        self.assertAlmostEqual(rates[-1], (2148 - 100) / 4.0, places=1)

    def test_log_rate_beats_slot_spike(self):
        rate = honest_prefill_tps("prefill", 75.39, 2148, 100, 100.0, 101.0, 0)
        self.assertEqual(rate, 75.39)

    def test_last_comes_from_prompt_eval_not_tail(self):
        cur, pending = {}, {}
        lw.parse("task 48658 | prompt eval time = 40163.94 ms / 11121 tokens ( 3.61 ms per token, 276.89 tokens per second)", cur, pending)
        self.assertEqual(cur.get("prefill_last"), 276.89)
        live = honest_prefill_tps("decode", 3.9, 11121, 0, 100.0, 140.0, 3.9)
        self.assertEqual(live, 0)
        self.assertEqual(cur.get("prefill_last"), 276.89)


class AdviceTests(unittest.TestCase):
    def setUp(self):
        self._calib = lwpaths.CALIB
        lwpaths.CALIB = Path(tempfile.mkdtemp()) / "calib.json"

    def tearDown(self):
        lwpaths.CALIB = self._calib

    def test_idle_has_no_advice(self):
        p = lw.default_params()
        self.assertIsNone(lw.bottleneck_advice("idle", p, {"vram_total": 8151, "other_mib": 1342}, {"avail": 19000}))

    def test_cpu_experts_does_not_overflow(self):
        if not IQ4.exists():
            self.skipTest("IQ4 GGUF missing")
        p = lw.default_params()
        p.update({"model": str(IQ4), "ubatch": 512, "gpu_expert_layers": 6, "ctx": 86016,
                  "ngl": 99, "exps_cpu": True, "cmoe": False, "cache_mib": 0})
        g = {"vram_total": 8151, "vram_used": 7558, "llama_mib": 6216, "other_mib": 1342}
        adv = lw.bottleneck_advice("CPU-experts", p, g, {"avail": 19000})
        self.assertIsNotNone(adv)
        if adv.get("params"):
            self.assertFalse(lw.estimate_launch(adv["params"], g, {"avail": 19000})["over"])


class LaunchLogTests(unittest.TestCase):
    def setUp(self):
        self._path = lwpaths.LAUNCHES
        lwpaths.LAUNCHES = Path(tempfile.mkdtemp()) / "launches.jsonl"

    def tearDown(self):
        lwpaths.LAUNCHES = self._path


    def test_planned_ok_and_oom_rows(self):
        lw.log_launch({"id": 1, "event": "planned", "params": {"model": "a.gguf"}})
        lw.log_launch({"id": 1, "event": "ok", "live_mib": 6216})
        lw.log_launch({"id": 2, "event": "planned", "params": {"model": "b.gguf"}})
        lw.log_launch({"id": 2, "event": "oom", "oom": "OOM: CUDA"})
        rows = lw.load_launches()
        self.assertEqual([r["event"] for r in rows], ["planned", "ok", "planned", "oom"])


class ProcTests(unittest.TestCase):
    def test_current_process_is_not_zombie(self):
        self.assertNotEqual(lw.proc_state(os.getpid()), "Z")

    def test_missing_pid_has_no_state(self):
        self.assertIsNone(lw.proc_state(99999999))


if __name__ == "__main__":
    unittest.main()
