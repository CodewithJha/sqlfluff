"""Tests for Step 3: Rust IgnoreMask, templated arena lint/fix, and hybrid arena loop."""

import pytest

from sqlfluff.core import FluffConfig, Linter
from sqlfluff.core.errors import SQLParseError
from sqlfluff.core.linter import linter as linter_mod
from sqlfluff.core.parser import rust_parser
from sqlfluff.core.parser.rust_parser import _HAS_RUST_PARSER, RustParser
from sqlfluff.core.rules import BaseRule, LintFix, LintResult, RuleContext
from sqlfluff.core.rules.crawlers import SegmentSeekerCrawler
from sqlfluff.core.rules.noqa import IgnoreMask

pytestmark = pytest.mark.skipif(
    not _HAS_RUST_PARSER, reason="Rust parser not available"
)

PURE_RUST_RULES = "CP01,CP02,CP03,CP04,CP05,CV02,LT01,LT02,LT05"
# Rust rules that currently handle templated SQL natively (LT02 declines on
# templated segments in `reindent.rs` and runs via hybrid fallback).
PURE_RUST_TEMPLATED_RULES = "CP01,CP02,CP03,CP04,CP05,CV02,LT01,LT05"


def _make_config(
    *,
    use_rust_rules: bool,
    use_rust_parser: bool = True,
    rules: str | None = None,
    dialect: str = "ansi",
    extra_cfg: str = "",
) -> FluffConfig:
    lines = [
        "[sqlfluff]",
        f"dialect = {dialect}",
        f"use_rust_parser = {use_rust_parser}",
        f"use_rust_rules = {use_rust_rules}",
    ]
    if rules is not None:
        lines.append(f"rules = {rules}")
    if extra_cfg:
        lines.append(extra_cfg)
    return FluffConfig.from_string("\n".join(lines) + "\n")


def _assert_parity(
    sql: str,
    *,
    rules: str | None,
    fix: bool,
    dialect: str = "ansi",
    extra_cfg: str = "",
    expect_unmaterialized: bool = False,
    warn_unused_ignores: bool = False,
    user_rules: list[type[BaseRule]] | None = None,
):
    cfg_rs = _make_config(
        use_rust_rules=True,
        use_rust_parser=True,
        rules=rules,
        dialect=dialect,
        extra_cfg=extra_cfg,
    )
    cfg_py = _make_config(
        use_rust_rules=False,
        use_rust_parser=True,
        rules=rules,
        dialect=dialect,
        extra_cfg=extra_cfg,
    )
    rs_res = Linter(config=cfg_rs, user_rules=user_rules).lint_string(sql, fix=fix)
    py_res = Linter(config=cfg_py, user_rules=user_rules).lint_string(sql, fix=fix)

    if expect_unmaterialized:
        assert rs_res.has_unmaterialized_rs_tree(), (
            "Expected pure-Rust run to stay unmaterialized"
        )

    rs_viols = rs_res.get_violations(warn_unused_ignores=warn_unused_ignores)
    py_viols = py_res.get_violations(warn_unused_ignores=warn_unused_ignores)
    assert [v.to_dict() for v in rs_viols] == [v.to_dict() for v in py_viols]
    assert [v.source_signature() for v in rs_viols] == [
        v.source_signature() for v in py_viols
    ]
    assert [v.fixable for v in rs_viols] == [v.fixable for v in py_viols]

    if fix:
        assert rs_res.fix_string() == py_res.fix_string()
        if expect_unmaterialized:
            assert rs_res.has_unmaterialized_rs_tree()

    return rs_res, py_res


# ---------------------------------------------------------------------------
# 1. Rust IgnoreMask (noqa) without materializing Python BaseSegments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.parametrize(
    "sql,dialect,extra_cfg,rules",
    [
        # Single-line bare noqa suppresses all rules & fixes on that line.
        (
            "select a  ,  b from tbl; -- noqa\nselect  c from t2;\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Rule-specific single-line noqa: CP01 ignored, LT01 still fixed (and vice versa).
        (
            "SELECT a FROM t1;\nselect a  ,  b from tbl; -- noqa: CP01\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        (
            "SELECT a FROM t1;\nselect a  ,  b from tbl; -- noqa: LT01\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Disable/enable range for CP01 while LT01 still runs inside the range.
        (
            "SELECT a FROM t0;\n"
            "-- noqa: disable=CP01\n"
            "select a  ,  b from tbl;\n"
            "-- noqa: enable=CP01\n"
            "select c  ,  d from tbl2;\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Block comment noqa (inline and disable/enable).
        (
            "SELECT a FROM t0;\n"
            "/* noqa: disable=all */\n"
            "select a  ,  b from tbl;\n"
            "/* noqa: enable=all */\n"
            "select c  ,  d from tbl2; /* noqa: LT01 */\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Comment text preceding inline -- noqa.
        (
            "SELECT a FROM t0;\n"
            "select a  ,  b from tbl; -- some note -- noqa: CP01, LT01\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Hash comment prefix in MySQL and // comment prefix in Snowflake.
        (
            "SELECT a FROM t0;\nselect a  ,  b from tbl; # noqa: CP01\n",
            "mysql",
            "",
            PURE_RUST_RULES,
        ),
        (
            "SELECT a FROM t0;\nselect a  ,  b from tbl; // noqa: CP01\n",
            "snowflake",
            "",
            PURE_RUST_RULES,
        ),
        # LT05 long-line noqa prevents wrapping that line while wrapping others.
        (
            "SELECT\n"
            "    very_long_column_name_one, very_long_column_name_two -- noqa: LT05\n"
            "FROM very_long_table_name_that_should_be_wrapped_here\n",
            "ansi",
            "max_line_length = 40",
            PURE_RUST_RULES,
        ),
        # disable_noqa = True ignores noqa comments completely.
        (
            "SELECT a FROM t0;\nselect a  ,  b from tbl; -- noqa: CP01\n",
            "ansi",
            "disable_noqa = True",
            PURE_RUST_RULES,
        ),
        # disable_noqa_except allows only specified rule.
        (
            "SELECT a FROM t0;\nselect a  ,  b from tbl; -- noqa: CP01, LT01\n",
            "ansi",
            "disable_noqa = True\ndisable_noqa_except = CP01",
            PURE_RUST_RULES,
        ),
        # Unused noqa directives with warn_unused_ignores.
        (
            "SELECT a FROM tbl; -- noqa: CP01\n"
            "-- noqa: disable=LT05\n"
            "SELECT b FROM tbl2;\n"
            "-- noqa: enable=LT05\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Malformed noqa produces SQLParseError with _ArenaAnchor and stays unmaterialized.
        (
            "SELECT a FROM tbl -- noqa bad_syntax\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        (
            "SELECT a FROM tbl -- noqa: disable\n",
            "ansi",
            "",
            PURE_RUST_RULES,
        ),
        # Templated skipped-source placeholder containing -- noqa.
        (
            "SELECT a FROM t0;\n"
            "{% if false %}\n"
            "-- noqa: disable=CP01\n"
            "{% endif %}\n"
            "select b from t1;\n",
            "ansi",
            "",
            PURE_RUST_TEMPLATED_RULES,
        ),
    ],
)
def test_unmaterialized_noqa_parity(monkeypatch, fix, sql, dialect, extra_cfg, rules):
    """Pure-Rust runs with noqa directives stay unmaterialized with exact parity."""
    mat_calls = 0
    orig_mat = RustParser.materialize_rs_tree

    def spy_mat(self, *args, **kwargs):
        nonlocal mat_calls
        mat_calls += 1
        return orig_mat(self, *args, **kwargs)

    monkeypatch.setattr(RustParser, "materialize_rs_tree", spy_mat)

    rs_res, py_res = _assert_parity(
        sql,
        rules=rules,
        fix=fix,
        dialect=dialect,
        extra_cfg=extra_cfg,
        expect_unmaterialized=True,
        warn_unused_ignores=True,
    )
    assert mat_calls == 0

    # Verify malformed noqa parse errors carry identical serialized positions.
    rs_parse_errs = [v for v in rs_res.violations if isinstance(v, SQLParseError)]
    py_parse_errs = [v for v in py_res.violations if isinstance(v, SQLParseError)]
    assert [v.to_dict() for v in rs_parse_errs] == [v.to_dict() for v in py_parse_errs]


def test_noqa_ignored_line_not_fixed_across_multiple_passes():
    """Verify pass-2+ fixes never modify lines suppressed by noqa."""
    # Line 2 has both LT01 spacing and CP01 casing issues, with CP01 ignored.
    # LT01 fixes spacing on main pass 1; CP01 runs on main pass 1, main pass 2,
    # and post phase — must NEVER uppercase `select` or `from` on line 2.
    sql = (
        "SELECT x FROM t0;\n"
        "select  a  ,  b  from  tbl; -- noqa: CP01\n"
        "select  c  from  tbl2;\n"
    )
    rs_res, py_res = _assert_parity(
        sql,
        rules=PURE_RUST_RULES,
        fix=True,
        expect_unmaterialized=True,
        warn_unused_ignores=True,
    )
    fixed, changed = rs_res.fix_string()
    assert changed is True
    assert "select a, b from tbl; -- noqa: CP01\n" in fixed
    assert "SELECT c FROM tbl2;\n" in fixed
    assert fixed == py_res.fix_string()[0]


def test_ignore_mask_from_rs_tree_direct_parity():
    """IgnoreMask.from_rs_tree matches IgnoreMask.from_tree directly."""
    sql = (
        "SELECT 1; -- noqa: CP01\n"
        "/* noqa: disable=LT01,LT02 */\n"
        "SELECT 2; -- noqa invalid\n"
        "-- noqa: enable=all\n"
    )
    cfg = _make_config(use_rust_rules=True, rules=PURE_RUST_RULES)
    linter = Linter(config=cfg)
    rule_pack = linter.get_rulepack(config=cfg)
    parsed = linter.parse_string(sql, config=cfg)
    variant = parsed.root_variant()
    assert variant is not None and variant._rs_tree is not None

    rs_mask, rs_errs = IgnoreMask.from_rs_tree(
        variant._rs_tree,
        variant.templated_file,
        rule_pack.reference_map,
        dialect=cfg.get("dialect_obj"),
    )
    assert variant._tree is None  # Did not materialize!

    py_mask, py_errs = IgnoreMask.from_tree(
        variant.tree,
        rule_pack.reference_map,
        dialect=cfg.get("dialect_obj"),
    )
    assert rs_mask._ignore_list == py_mask._ignore_list
    assert [e.to_dict() for e in rs_errs] == [e.to_dict() for e in py_errs]


# ---------------------------------------------------------------------------
# 2. Templated-file unmaterialized dirty lint & fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.parametrize(
    "sql,extra_cfg,rules,expect_unmat",
    [
        # Jinja variables + set + dirty casing/spacing/coalesce/long-lines (unmaterialized).
        (
            "{% set tbl = 'users' %}\n"
            "{% set col = 'email' %}\n"
            "with cte as (select  ifnull(a,  0) as a_col, {{ col }} from {{ tbl }} "
            "where flag=true and x=1 and y=2)\n"
            "select a_col  ,  {{ col }} from cte\n",
            "max_line_length = 60",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Same Jinja query with LT02 included (hybrid fallback for LT02, exact parity).
        (
            "{% set tbl = 'users' %}\n"
            "{% set col = 'email' %}\n"
            "with cte as (select  ifnull(a,  0) as a_col, {{ col }} from {{ tbl }} "
            "where flag=true and x=1 and y=2)\n"
            "select a_col  ,  {{ col }} from cte\n",
            "max_line_length = 60",
            PURE_RUST_RULES,
            False,
        ),
        # Jinja if/else + for loop with dirty formatting.
        (
            "select\n"
            "{% for c in ['a', 'b'] %}\n"
            "  {{ c }}  ,\n"
            "{% endfor %}\n"
            "  coalesce(x,  1) as z\n"
            "from tbl\n"
            "{% if true %}\n"
            "where x=1\n"
            "{% endif %}\n",
            "",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Jinja empty placeholder (issue #6261).
        (
            "select  {{ '' }} a  ,  b from tbl\n",
            "",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Templated keyword with ignore_templated_areas = True vs False.
        (
            "SELECT 1 FROM tbl;\n{{ 'select' }}  a  from  tbl2;\n",
            "ignore_templated_areas = True",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        (
            "SELECT 1 FROM tbl;\n{{ 'select' }}  a  from  tbl2;\n",
            "ignore_templated_areas = False",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Jinja + noqa together staying completely unmaterialized!
        (
            "{% set col = 'x' %}\n"
            "SELECT 1 FROM t0;\n"
            "select  {{ col }}  ,  a from tbl; -- noqa: CP01\n",
            "",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Placeholder templater (colon style) dirty lint & fix staying unmaterialized.
        (
            "select  a  ,  b from tbl where id = :user_id and name = :name\n",
            "templater = placeholder\n"
            "[sqlfluff:templater:placeholder]\n"
            "param_style = colon\n"
            "user_id = 42\n"
            "name = 'alice'\n",
            PURE_RUST_TEMPLATED_RULES,
            True,
        ),
        # Partly templated identifier triggers CP02 SourceFix fallback cleanly
        # with exact Python parity.
        (
            "{% set env = 'prod' %}\nselect a  ,  b from {{ env }}_MY_TBL\n",
            "",
            PURE_RUST_TEMPLATED_RULES,
            False,
        ),
    ],
)
def test_unmaterialized_templated_dirty_lint_and_fix_parity(
    monkeypatch, fix, sql, extra_cfg, rules, expect_unmat
):
    """Templated dirty lint & fix stay unmaterialized with exact Python parity."""
    mat_calls = 0
    orig_mat = RustParser.materialize_rs_tree

    def spy_mat(self, *args, **kwargs):
        nonlocal mat_calls
        mat_calls += 1
        return orig_mat(self, *args, **kwargs)

    monkeypatch.setattr(RustParser, "materialize_rs_tree", spy_mat)

    _assert_parity(
        sql,
        rules=rules,
        fix=fix,
        extra_cfg=extra_cfg,
        expect_unmaterialized=expect_unmat,
        warn_unused_ignores=True,
    )
    if expect_unmat:
        assert mat_calls == 0


# ---------------------------------------------------------------------------
# 3. Hybrid Arena-First Execution (_RustArenaSession) in _lint_fix_parsed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.parametrize(
    "sql,extra_cfg",
    [
        # Plain dirty SQL with full 81-rule default ruleset.
        (
            "with\n"
            "  cte_0 as (select a_0  ,  b_0, ifnull(a_0, b_0) as c_0 "
            "from tbl_0 where x_0=1 and y_0=2 and z_0=3),\n"
            "  cte_1 as (select a_1  ,  b_1, nvl(a_1, b_1) as c_1 "
            "from tbl_1 where x_1=1 and y_1=2 and z_1=3)\n"
            "select a_1 , b_1 from cte_1\n",
            "",
        ),
        # Full 81-rule default ruleset with noqa directives.
        (
            "with\n"
            "  -- noqa: disable=CP01\n"
            "  cte_0 as (select a_0  ,  b_0 from tbl_0 where x_0=1),\n"
            "  -- noqa: enable=CP01\n"
            "  cte_1 as (select a_1  ,  b_1 from tbl_1 where x_1=1) -- noqa: LT05\n"
            "select a_1 , b_1 from cte_1\n",
            "max_line_length = 45",
        ),
        # Full 81-rule default ruleset with Jinja templates.
        (
            "{% set tbl = 'base_tbl' %}\n"
            "with\n"
            "  cte_0 as (select a_0  ,  b_0, ifnull(a_0, 0) as c_0 "
            "from {{ tbl }} where x_0=1)\n"
            "select a_0 , c_0 from cte_0\n",
            "",
        ),
        # Hybrid CP02 snake_case (length-changing leaf edit) + Python rule AL01.
        (
            "select camelCaseCol, otherCol from myTable t\n",
            "rules = AL01,CP01,CP02\n"
            "[sqlfluff:rules:capitalisation.identifiers]\n"
            "extended_capitalisation_policy = snake",
        ),
    ],
)
def test_hybrid_81_rule_parity(fix, sql, extra_cfg):
    """Hybrid arena-first execution matches pure Python across all 81 rules."""
    _assert_parity(
        sql,
        rules=None,
        fix=fix,
        extra_cfg=extra_cfg,
        expect_unmaterialized=False,
        warn_unused_ignores=True,
    )


def test_hybrid_chains_consecutive_rust_rules_into_single_flush(monkeypatch):
    """Consecutive LT01->LT02 chain on arena and flush once before Python rule."""
    # LT01 + LT02 (both Rust arena) followed by LT03 (Python) in rule order.
    sql = "select  a  ,  b\nfrom tbl\nwhere  x=1\n  and y=2\n"

    mat_calls = 0
    apply_fixes_rust_calls = 0
    apply_arena_calls = 0
    orig_mat = RustParser.materialize_rs_tree
    orig_apply_fixes = rust_parser.apply_fixes_rust
    orig_apply_arena = rust_parser.apply_arena_fixes_rust

    def spy_mat(self, *args, **kwargs):
        nonlocal mat_calls
        mat_calls += 1
        return orig_mat(self, *args, **kwargs)

    def spy_apply_fixes(*args, **kwargs):
        nonlocal apply_fixes_rust_calls
        apply_fixes_rust_calls += 1
        return orig_apply_fixes(*args, **kwargs)

    def spy_apply_arena(*args, **kwargs):
        nonlocal apply_arena_calls
        apply_arena_calls += 1
        return orig_apply_arena(*args, **kwargs)

    monkeypatch.setattr(RustParser, "materialize_rs_tree", spy_mat)
    monkeypatch.setattr(rust_parser, "apply_fixes_rust", spy_apply_fixes)
    monkeypatch.setattr(rust_parser, "apply_arena_fixes_rust", spy_apply_arena)

    # First compare parity without spies affecting py run.
    cfg_rs = _make_config(use_rust_rules=True, rules="LT01,LT02,LT03")
    cfg_py = _make_config(use_rust_rules=False, rules="LT01,LT02,LT03")
    py_res = Linter(config=cfg_py).lint_string(sql, fix=True)

    mat_calls = 0
    apply_fixes_rust_calls = 0
    apply_arena_calls = 0
    rs_res = Linter(config=cfg_rs).lint_string(sql, fix=True)

    assert rs_res.fix_string() == py_res.fix_string()
    assert [v.to_dict() for v in rs_res.get_violations()] == [
        v.to_dict() for v in py_res.get_violations()
    ]
    # LT01 and LT02 both ran via apply_arena_fixes_rust, NOT apply_fixes_rust!
    assert apply_arena_calls >= 2
    assert apply_fixes_rust_calls == 0
    # 1 initial parse materialization + 1 flush after LT01+LT02 before LT03
    # (instead of materializing after BOTH LT01 and LT02).
    assert mat_calls == 2


def test_hybrid_custom_python_plugin_rule_order_and_noqa_batching(monkeypatch):
    """Custom Python plugin rule + Rust rules with noqa preserve order & batching."""

    class Rule_ZZ01(BaseRule):
        """Custom plugin rule replacing foo_col with bar_col."""

        groups = ("all",)
        crawl_behaviour = SegmentSeekerCrawler({"naked_identifier"})
        is_fix_compatible = True

        def _eval(self, context: RuleContext):
            if context.segment.raw == "foo_col":
                return LintResult(
                    anchor=context.segment,
                    fixes=[
                        LintFix.replace(
                            context.segment,
                            [context.segment.edit("bar_col")],
                        )
                    ],
                    description="Rename foo_col to bar_col.",
                )
            return None

    sql = (
        "SELECT a FROM t0;\n"
        "select  foo_col  ,  b  from tbl; -- noqa: LT01\n"
        "select  c  ,  d from tbl2;\n"
    )
    leaf_flushes = 0
    orig_leaf_flush = linter_mod._apply_leaf_text_edits

    def spy_leaf_flush(*args, **kwargs):
        nonlocal leaf_flushes
        leaf_flushes += 1
        return orig_leaf_flush(*args, **kwargs)

    monkeypatch.setattr(linter_mod, "_apply_leaf_text_edits", spy_leaf_flush)

    rs_res, py_res = _assert_parity(
        sql,
        rules="CP01,CP02,LT01,ZZ01",
        fix=True,
        user_rules=[Rule_ZZ01],
        warn_unused_ignores=True,
    )
    fixed = rs_res.fix_string()[0]
    assert "SELECT  bar_col  ,  b  FROM tbl; -- noqa: LT01\n" in fixed
    assert "SELECT c, d FROM tbl2;\n" in fixed
    # CP01->LT01 stayed on the arena and flushed once via materialize_rs_tree
    # before ZZ01 (no intermediate leaf flush needed).
    assert leaf_flushes == 0

    # Pure leaf-edit Rust rules + custom plugin rule WITH noqa still use the
    # fast _apply_leaf_text_edits flush.
    _assert_parity(
        sql,
        rules="CP01,CP02,ZZ01",
        fix=True,
        user_rules=[Rule_ZZ01],
        warn_unused_ignores=True,
    )
    assert leaf_flushes >= 1


def test_hybrid_rebuilt_arena_has_full_metadata_false_preserves_kwargs():
    """Rebuilt arena (has_full_metadata=False) safely declines arena materialization."""
    sql = 'SELECT "Quoted_Col"  ,  b from tbl -- note\n'
    cfg = _make_config(use_rust_rules=True, rules="CP01,LT01,AL01")
    linter = Linter(config=cfg)
    parsed = linter.parse_string(sql, config=cfg)
    tree = parsed.tree
    assert tree is not None and tree._rs_tree is not None
    assert tree._rs_tree.has_full_metadata is True

    rebuilt = rust_parser.rebuild_rs_tree(tree, parsed.root_variant().templated_file)
    assert rebuilt is not None
    assert rebuilt.has_full_metadata is False

    # IgnoreMask.from_rs_tree rejects lossy rebuilt arenas explicitly.
    rule_pack = linter.get_rulepack(config=cfg)
    with pytest.raises(ValueError, match="full metadata"):
        IgnoreMask.from_rs_tree(
            rebuilt,
            parsed.root_variant().templated_file,
            rule_pack.reference_map,
            dialect=cfg.get("dialect_obj"),
        )

    # Attach the lossy rebuilt arena and run hybrid lint_fix_parsed: must NOT
    # lose quoted_value or trim_start on the resulting tree.
    tree._rs_tree = rebuilt
    fixed_tree, _, _, _ = Linter.lint_fix_parsed(
        tree,
        config=cfg,
        rule_pack=rule_pack,
        fix=True,
        templated_file=parsed.root_variant().templated_file,
    )
    assert fixed_tree.raw == 'SELECT "Quoted_Col", b FROM tbl -- note\n'
    quoted = next(s for s in fixed_tree.raw_segments if s.raw == '"Quoted_Col"')
    assert quoted.quoted_value is not None
    comment = next(s for s in fixed_tree.raw_segments if s.is_type("inline_comment"))
    assert comment.trim_start == ("--", "#")


def test_hybrid_runaway_limit_rollback(monkeypatch):
    """Hybrid loop honors runaway_limit and rolls back without corrupting SQL."""
    from sqlfluff.rules.capitalisation.CP01 import Rule_CP01

    step = 0

    def endless_edits(self, rs_tree, dialect, config):
        nonlocal step
        step += 1
        vals = ["sELECT", "seLECT", "selECT", "seleCT"]
        return [(0, vals[step % len(vals)], "endless")]

    cfg = _make_config(
        use_rust_rules=True,
        rules="AL01,CP01",
        extra_cfg="runaway_limit = 2",
    )
    with monkeypatch.context() as mp:
        mp.setattr(Rule_CP01, "_eval_rust_leaf_edits", endless_edits)
        res = Linter(config=cfg).lint_string("SELECT 1\n", fix=True)
        assert res.fix_string() == ("SELECT 1\n", False)
        assert res.violations and all(not v.fixable for v in res.violations)
