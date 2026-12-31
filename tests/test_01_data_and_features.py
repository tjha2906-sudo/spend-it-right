"""Section 1: Data layer, privacy/anonymization, and zero-leakage feature invariants."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brain import data, explainer, planner, resolver
from models import features
from tests.conftest import make_synthetic_videos

ROOT = Path(__file__).resolve().parent.parent
CREATOR_CODE_RE = re.compile(r"^C(00[1-9]|0[1-9]\d|1[0-5]\d|16[0-6])$")


class TestAnonymization:
    def test_zero_real_channel_ids_in_files_and_outputs(self, mock_gemini_fact_grounded, sample_goal_spec):
        vids = pd.read_csv(ROOT / "clean_videos.csv", usecols=["channel_id"])
        real_ids = set(vids["channel_id"].dropna().astype(str).unique())
        assert len(real_ids) == 166

        # Companion CSVs and proof-checks report
        for rel_path in ["creator_activity.csv", "recent_dec_titles.csv", "models/proof_checks_report.json"]:
            content = (ROOT / rel_path).read_text(encoding="utf-8")
            leaked = [cid for cid in real_ids if cid in content]
            assert leaked == [], f"Real channel IDs leaked in {rel_path}: {leaked[:5]}"

        # Verify all creator_ids in loaded data are strictly C001-C166
        loaded = data.videos()
        unique_codes = set(loaded["creator_id"].unique())
        assert len(unique_codes) == 166
        bad_codes = [c for c in unique_codes if not CREATOR_CODE_RE.match(c)]
        assert bad_codes == [], f"Unexpected creator codes: {bad_codes}"

        # End-to-end plan JSON, creator cards, conflict logs, explanations
        sid, s = planner.new_session("Launch sunscreen ₹10 lakh", sample_goal_spec, 1_000_000)
        plan = planner.make_plan(s)
        plan_json = json.dumps(plan, default=str)
        explanation_text = explainer.plan_template(plan)
        cards = [planner.creator_card(s, cid) for cid in sorted(unique_codes)[:25]]
        cards_json = json.dumps(cards, default=str)
        conflicts_json = json.dumps(s.conflicts, default=str)

        for label, blob in [
            ("plan_json", plan_json),
            ("explanation", explanation_text),
            ("creator_cards", cards_json),
            ("conflict_logs", conflicts_json),
        ]:
            leaked = [cid for cid in real_ids if cid in blob]
            assert leaked == [], f"Real channel IDs leaked in {label}: {leaked[:5]}"


class TestCompanionCSVs:
    def test_creator_activity_missing_file_fallback(self, tmp_path, monkeypatch, clear_all_caches):
        synth = make_synthetic_videos(n_creators=3, posts_per_creator=5, start_date="2026-10-01", freq_days=20)
        monkeypatch.setattr(data, "videos", lambda: synth)
        monkeypatch.setattr(data, "ACTIVITY_FILE", tmp_path / "does_not_exist.csv")

        act = data.creator_activity()
        assert set(act.index) == {"C001", "C002", "C003"}
        assert {"lifetime_uploads", "last_post_at", "days_since_last_post", "posts_last_30d", "posts_last_7d", "activity_status"} <= set(act.columns)
        assert act["activity_status"].isin(["active", "slowing", "dormant"]).all()

    def test_creator_activity_header_only_csv(self, tmp_path, monkeypatch, clear_all_caches):
        f = tmp_path / "creator_activity.csv"
        f.write_text("creator_id,lifetime_uploads,last_post_at,days_since_last_post,posts_last_30d,posts_last_7d,activity_status\n", encoding="utf-8")
        monkeypatch.setattr(data, "ACTIVITY_FILE", f)
        act = data.creator_activity()
        assert act.empty

    def test_creator_activity_zero_byte_empty_csv(self, tmp_path, monkeypatch, clear_all_caches):
        """A 0-byte creator_activity.csv should degrade gracefully instead of crashing with EmptyDataError."""
        f = tmp_path / "creator_activity.csv"
        f.write_text("", encoding="utf-8")
        monkeypatch.setattr(data, "ACTIVITY_FILE", f)
        act = data.creator_activity()
        assert act.empty

    def test_recent_dec_titles_missing_file_fallback(self, tmp_path, monkeypatch, clear_all_caches):
        monkeypatch.setattr(data, "DEC_TITLES_FILE", tmp_path / "missing_dec.csv")
        dec = data.recent_dec_titles()
        assert dec.empty
        assert list(dec.columns) == ["creator_id", "published_at", "title", "title_l"]

    def test_recent_dec_titles_header_only_csv(self, tmp_path, monkeypatch, clear_all_caches):
        f = tmp_path / "recent_dec_titles.csv"
        f.write_text("creator_id,published_at,title\n", encoding="utf-8")
        monkeypatch.setattr(data, "DEC_TITLES_FILE", f)
        dec = data.recent_dec_titles()
        assert dec.empty
        assert "title_l" in dec.columns

    def test_recent_dec_titles_zero_byte_empty_csv(self, tmp_path, monkeypatch, clear_all_caches):
        """A 0-byte recent_dec_titles.csv should return an empty DataFrame instead of raising EmptyDataError."""
        f = tmp_path / "recent_dec_titles.csv"
        f.write_text("", encoding="utf-8")
        monkeypatch.setattr(data, "DEC_TITLES_FILE", f)
        dec = data.recent_dec_titles()
        assert dec.empty


class TestKeywordMask:
    def test_empty_and_whitespace_keywords(self):
        titles = pd.Series(["spf 50 sunscreen", "acne routine", None])
        assert not data.keyword_mask(titles, []).any()
        assert not data.keyword_mask(titles, ["", "   ", "\t"]).any()

    @pytest.mark.parametrize("kw,match_title,nonmatch_title", [
        ("c++", "vitamin c++ serum", "vitamin c serum"),
        ("100%", "100% mineral sunscreen", "100 mineral sunscreen"),
        ("(spf)", "best (spf) review", "best spf review"),
        ("[acne]", "fix [acne] fast", "fix acne fast"),
        ("a.b", "brand a.b glow", "brand axb glow"),
        ("^test$", "my ^test$ video", "test"),
    ])
    def test_regex_metacharacters_are_escaped(self, kw, match_title, nonmatch_title):
        titles = pd.Series([match_title, nonmatch_title, np.nan])
        res = data.keyword_mask(titles, [kw])
        assert res.tolist() == [True, False, False]

    def test_nan_titles_return_false(self):
        titles = pd.Series([np.nan, None, "spf sunscreen"])
        res = data.keyword_mask(titles, ["spf"])
        assert res.tolist() == [False, False, True]

    def test_mixed_case_titles_match_case_insensitively(self):
        """keyword_mask() should match mixed-case titles case-insensitively even if caller passes raw titles."""
        titles = pd.Series(["SPF 50 Sunscreen", "Best ACNE Serum", "No Match Here"])
        res = data.keyword_mask(titles, ["spf", "acne"])
        assert res.tolist() == [True, True, False]


class TestTierBoundaries:
    @pytest.mark.parametrize("subs,expected", [
        (0, "micro"),
        (-100, "micro"),
        (99_999, "micro"),
        (100_000, "mid"),
        (999_999, "mid"),
        (1_000_000, "macro"),
        (5_000_000, "macro"),
    ])
    def test_tier_boundaries(self, subs, expected):
        assert data.tier(subs) == expected


class TestZeroLeakageAndCausality:
    def test_forbidden_fetch_date_columns_excluded_from_feature_cols(self):
        forbidden = {"subscribers", "lifetime_uploads", "fetched_at", "days_since_publish"}
        overlap = forbidden & set(features.FEATURE_COLS)
        assert overlap == set(), f"Leaky columns found in FEATURE_COLS: {overlap}"

    def test_build_training_frame_strict_causality(self):
        base = make_synthetic_videos(n_creators=2, posts_per_creator=12, start_date="2026-01-01", freq_days=7)
        mutated = base.copy()

        # Mutate the last 4 posts of each creator drastically
        for cid in ["C001", "C002"]:
            idx = mutated[mutated["creator_id"] == cid].sort_values("published_at").index[-4:]
            mutated.loc[idx, "views"] = mutated.loc[idx, "views"] * 500 + 999_999
            mutated.loc[idx, "likes"] = 123_456.0
            mutated.loc[idx, "comments"] = 99_999.0

        f_base = features.build_training_frame(base)
        f_mut = features.build_training_frame(mutated)

        # Every strictly earlier post (first 8 per creator) must have bit-for-bit identical features
        for cid in ["C001", "C002"]:
            eb = f_base[f_base["creator_id"] == cid].iloc[:8][features.FEATURE_COLS].reset_index(drop=True)
            em = f_mut[f_mut["creator_id"] == cid].iloc[:8][features.FEATURE_COLS].reset_index(drop=True)
            pd.testing.assert_frame_equal(eb, em, check_exact=True)

    def test_build_next_post_features_cutoff_and_train_serve_parity(self):
        base = make_synthetic_videos(n_creators=2, posts_per_creator=12, start_date="2026-01-01", freq_days=7)
        c1 = base[base["creator_id"] == "C001"].sort_values("published_at").reset_index(drop=True)
        cutoff = c1.loc[8, "published_at"]  # strictly before index 8 (so indices 0..7 are history)

        # 1. Mutating posts at published_at >= cutoff must not affect inference features at cutoff
        mutated = base.copy()
        after_mask = mutated["published_at"] >= cutoff
        mutated.loc[after_mask, "views"] = 99_999_999.0
        mutated.loc[after_mask, "likes"] = 9_999_999.0
        mutated.loc[after_mask, "comments"] = 999_999.0

        nf_base = features.build_next_post_features(base, keywords=["sunscreen"], cutoff=cutoff)
        nf_mut = features.build_next_post_features(mutated, keywords=["sunscreen"], cutoff=cutoff)
        pd.testing.assert_frame_equal(nf_base, nf_mut, check_exact=True)

        # 2. Train/serve parity on historical features for C001's post at cutoff (index 8)
        tf = features.build_training_frame(base)
        train_row = tf[(tf["creator_id"] == "C001") & (tf["published_at"] == cutoff)].iloc[0]
        serve_row = nf_base.loc["C001"]

        parity_cols = [
            "creator_prior_n",
            "prior_med_log_views",
            "prior_mean_log_views",
            "prior_std_log_views",
            "prior_p10_log_views",
            "prior_p90_log_views",
            "prior_recent5_med_log_views",
            "prior_recent10_med_log_views",
            "prior_recent30_med_log_views",
            "momentum",
            "prior_med_er",
            "creator_iqr",
            "recent_form_5",
            "recent_form_10",
        ]
        for col in parity_cols:
            np.testing.assert_allclose(
                float(serve_row[col]),
                float(train_row[col]),
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"Train/serve mismatch on {col}",
            )

        # Format-specific features must match when train row matches dominant format
        dom_is_short = int(c1.iloc[:8]["is_short"].mean() >= 0.5)
        if int(train_row["is_short"]) == dom_is_short:
            for col in ["prior_format_med_log_views", "prior_format_n", "fmt_rec20_med", "fmt_rec20_std", "fmt_recent_form_5"]:
                np.testing.assert_allclose(
                    float(serve_row[col]),
                    float(train_row[col]),
                    rtol=1e-9,
                    atol=1e-9,
                    err_msg=f"Train/serve format mismatch on {col}",
                )
