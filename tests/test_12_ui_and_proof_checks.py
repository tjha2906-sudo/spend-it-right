"""Section 12: Streamlit UI helpers/state resilience & proof_checks_report.json integrity."""
import ast
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
UI_PATH = ROOT / "ui" / "app.py"
REPORT_PATH = ROOT / "models" / "proof_checks_report.json"


def _load_fmt_inr():
    """Extract pure function fmt_inr() from ui/app.py via AST without importing Streamlit side-effects."""
    src = UI_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(UI_PATH))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fmt_inr")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {}
    exec(compile(mod, str(UI_PATH), "exec"), ns)
    return ns["fmt_inr"]


class TestFmtInr:
    @pytest.mark.parametrize("val,expected", [
        (0, "₹0"),
        (-500, "-₹500"),
        (-5_000, "-₹5,000"),
        (-100_000, "-₹1,00,000"),
        (-10_000_000, "-₹1,00,00,000"),
        (500, "₹500"),
        (5_000, "₹5,000"),
        (100_000, "₹1,00,000"),
        (1_000_000, "₹10,00,000"),
        (10_000_000, "₹1,00,00,000"),
        (1_234.6, "₹1,235"),
        (-1_234.4, "-₹1,234"),
    ])
    def test_fmt_inr_formatting(self, val, expected):
        fmt_inr = _load_fmt_inr()
        assert fmt_inr(val) == expected


class TestStreamlitUIStates:
    def test_ui_backend_down_shows_warning(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down")))
        at = AppTest.from_file(str(UI_PATH))
        at.run(timeout=15)
        assert not at.exception
        warnings = [w.value for w in at.warning]
        assert any("not reachable" in w.lower() for w in warnings)

    def test_ui_missing_report_renders_info(self, monkeypatch, tmp_path):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)
        # Override Path.exists only for proof_checks_report.json
        orig_exists = Path.exists

        def _fake_exists(self):
            if self.name == "proof_checks_report.json":
                return False
            return orig_exists(self)

        monkeypatch.setattr(Path, "exists", _fake_exists)
        at = AppTest.from_file(str(UI_PATH))
        at.session_state["tour_shown"] = True
        at.run(timeout=15)
        assert not at.exception
        proof_btn = next(b for b in at.button if b.label == "Model Proof")
        proof_btn.click().run(timeout=15)
        assert not at.exception
        infos = [i.value for i in at.info]
        assert any("evaluate_proof_checks" in i for i in infos)

    def test_ui_empty_plan_sections_render_cleanly(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)

        at = AppTest.from_file(str(UI_PATH))
        at.session_state["session_id"] = "test_sess"
        at.session_state["explanation"] = "Empty plan explanation."
        at.session_state["explanation_meta"] = {"source": "template", "number_check": "passed"}
        at.session_state["goal_parsed_by"] = "fallback"
        at.session_state["plan"] = {
            "budget_inr": 10_000,
            "spent_inr": 0,
            "left_inr": 10_000,
            "lines": [],
            "totals": {
                "creators": 0,
                "posts": 0,
                "expected_views_low": 0,
                "expected_views_likely": 0,
                "expected_views_high": 0,
                "inr_per_1000_views_likely": 0.0,
            },
            "trends": [],
            "conflicts": [],
            "given_up": [],
            "biggest_creator_not_picked": [],
            "risks": [],
            "labels": {"prices": "sim", "predictions": "lgbm", "data": "yt"},
            "approved": False,
        }
        at.run(timeout=15)
        assert not at.exception

    def test_ui_interactive_tour_navigation(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)

        at = AppTest.from_file(str(UI_PATH))
        at.run(timeout=15)
        assert not at.exception
        # Pop-up opens once automatically on first load and marks tour_shown=True
        assert at.session_state["tour_shown"] is True
        assert at.session_state["tour_step"] == 0

        next_btn = next(b for b in at.button if b.label == "Next →")
        next_btn.click().run(timeout=15)
        assert not at.exception
        assert at.session_state["tour_step"] == 1

        close_btn = next(b for b in at.button if b.label == "Got it")
        close_btn.click().run(timeout=15)
        assert not at.exception
        assert not any(b.label == "Got it" for b in at.button)

    def test_ui_embedded_backend_mode_works_without_http_server(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("EMBEDDED_BACKEND", "1")
        monkeypatch.setattr(
            requests,
            "get",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("Should not call external HTTP in embedded mode")),
        )
        at = AppTest.from_file(str(UI_PATH))
        at.run(timeout=20)
        assert not at.exception
        warnings = [w.value for w in at.warning]
        assert not any("not reachable" in w.lower() for w in warnings)

    def test_ui_voice_transcription_populates_text_bars(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)

        at = AppTest.from_file(str(UI_PATH))
        at.session_state["session_id"] = "voice_sess"
        at.session_state["plan"] = {
            "budget_inr": 100_000,
            "spent_inr": 0,
            "left_inr": 100_000,
            "lines": [],
            "totals": {
                "creators": 0,
                "posts": 0,
                "expected_views_low": 0,
                "expected_views_likely": 0,
                "expected_views_high": 0,
                "inr_per_1000_views_likely": 0.0,
            },
            "trends": [],
            "conflicts": [],
            "given_up": [],
            "biggest_creator_not_picked": [],
            "risks": [],
            "labels": {"prices": "sim", "predictions": "lgbm", "data": "yt"},
            "approved": False,
        }
        at.session_state["pending_goal_text"] = "Launch sunscreen with ₹10 lakh"
        at.session_state["pending_pushback_text"] = "Cut budget to ₹6 lakh"
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["goal_text_input"] == "Launch sunscreen with ₹10 lakh"
        assert at.session_state["pushback_input"] == "Cut budget to ₹6 lakh"
        assert at.session_state["pending_goal_text"] is None
        assert at.session_state["pending_pushback_text"] is None

    def test_ui_preset_button_fills_input_without_building_plan(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)
        monkeypatch.setattr(
            requests,
            "post",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("Preset button should not call /plan automatically")),
        )

        at = AppTest.from_file(str(UI_PATH))
        at.session_state["tour_shown"] = True
        at.run(timeout=15)
        assert not at.exception

        preset_btn = next(b for b in at.button if b.label == "Sunscreen launch (₹10L)")
        preset_btn.click().run(timeout=15)
        assert not at.exception
        assert at.session_state["goal_text_input"] == "We are launching a sunscreen for college students and we have ₹10 lakh."
        assert at.session_state["plan"] is None

    def test_ui_top_navbar_switches_pages(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        resp_ok = MagicMock(status_code=200)
        monkeypatch.setattr(requests, "get", lambda *a, **k: resp_ok)

        at = AppTest.from_file(str(UI_PATH))
        at.session_state["tour_shown"] = True
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["active_nav"] == "Dashboard"

        for target in ("Creators", "Risks & Audit", "Model Proof", "Dashboard"):
            btn = next(b for b in at.button if b.label == target)
            btn.click().run(timeout=15)
            assert not at.exception
            assert at.session_state["active_nav"] == target


class TestProofChecksReportIntegrity:
    def test_split_sums_and_metrics_beating_baselines(self):
        assert REPORT_PATH.exists(), "models/proof_checks_report.json missing"
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

        # Split sums
        sp = rep["split"]
        assert sp["train_fit_n"] + sp["val_cal_n"] + sp["test_n"] == sp["total_n"]

        # All test & warm creators: LightGBM beats recent_average on all 4 metrics
        for key in ("all_test_lightgbm_vs_recent_avg", "warm_creators_lightgbm_vs_recent_avg"):
            block = rep["proof_check_2_baselines"][key]
            lgb, avg = block["lightgbm"], block["recent_average"]
            assert lgb["rmsle"] < avg["rmsle"]
            assert lgb["mae_log10"] < avg["mae_log10"]
            assert lgb["mdape"] < avg["mdape"]
            assert lgb["spearman"] > avg["spearman"]

        # 40-post sample: LightGBM beats recent_average and gemini_llm (if present)
        s40 = rep["proof_check_2_baselines"]["sample_40_posts_all_three"]
        lgb40, avg40 = s40["lightgbm"], s40["recent_average"]
        assert lgb40["rmsle"] < avg40["rmsle"]
        assert lgb40["mae_log10"] < avg40["mae_log10"]
        assert lgb40["mdape"] < avg40["mdape"]
        assert lgb40["spearman"] > avg40["spearman"]
        if s40.get("gemini_llm"):
            gem = s40["gemini_llm"]
            assert lgb40["rmsle"] < gem["rmsle"]
            assert lgb40["mae_log10"] < gem["mae_log10"]
            assert lgb40["mdape"] < gem["mdape"]
            assert lgb40["spearman"] > gem["spearman"]

        # CQR calibrated coverage near 80%
        pc3 = rep["proof_check_3_calibration_80pct"]
        for seg in ("overall", "shorts", "long_form"):
            cov = pc3[seg]["calibrated_coverage"]
            assert 0.75 <= cov <= 0.85, f"{seg} CQR coverage {cov} out of [0.75, 0.85]"

        # Realized plan lift positive on both median and mean basis
        pc4 = rep["proof_check_4_plan_vs_most_followed"]
        assert pc4["views_per_1000_inr_lift_median_pct"] > 0
        assert pc4["views_per_1000_inr_lift_mean_pct"] > 0
