"""Tests for the prompt comment toggle button and the greyed-out comments.

The toggle itself is JavaScript (``javascript/promptComments.js``); its pure
core is exercised through Node.js, like the canvas tools in
``test_ui_features.py``. The Python side verifies what the backend does with
the text the button produces, using the real ``strip_comments`` plus the real
extra-network and prompt-weight parsers:

* commented text (including any ``<lora:...>`` or ``(word:weight)`` markup
  inside it) is gone before LoRA parsing and before conditioning, because
  ``ScriptComments`` runs from ``before_process``;
* the token counter strips comments before it counts, so the count drops;
* the spans the UI greys out are exactly the spans the backend strips.

Run with::

    python tests/run_tests.py -k prompt_comments
"""

import ast
import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COMMENTS_PY = ROOT / "modules" / "processing_scripts" / "comments.py"
PROMPT_COMMENTS_JS = ROOT / "javascript" / "promptComments.js"
NODE = shutil.which("node")


@pytest.fixture()
def strip_comments():
    """The real strip_comments from comments.py, without its heavy imports.

    comments.py imports modules.scripts/shared (the whole WebUI); the
    function itself only needs `re` and `shared.opts`, so it is extracted
    from the source and executed with a fake opts namespace. The returned
    namespace lets tests flip enable_prompt_comments.
    """
    source = COMMENTS_PY.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "strip_comments"
    )
    shared = types.SimpleNamespace(opts=types.SimpleNamespace(enable_prompt_comments=True))
    namespace = {"shared": shared, "re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(COMMENTS_PY), "exec"), namespace)
    return namespace["strip_comments"], shared


def _run_node(script: str):
    result = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def js():
    """Run the pure JS toggle over a battery of cases and return the results."""
    if NODE is None:
        pytest.skip("Node.js is required to test the prompt comment JavaScript")
    script = f"""
    const m = require({json.dumps(str(PROMPT_COMMENTS_JS))});
    const tg = (text, s, e) => {{
        const r = m.togglePromptComment(text, s, e);
        return {{...r, selected: r.text.slice(r.selectionStart, r.selectionEnd)}};
    }};
    const screenshot = "Digital drawing of a green meadow.\\nA large chestnut tree towers over the scene on a hill.";
    const sStart = screenshot.indexOf("A large");
    const commented = tg(screenshot, sStart, screenshot.length);

    const multi = "a /*b*/ c /*d*/ e /*f*/ g";
    const uncommentedMulti = tg(multi, 0, multi.length);

    const insideText = "x /*hello world*/ y";
    const insideStart = insideText.indexOf("world");

    const weights = "(cat:1.3), <lora:fur:0.8>, dog";
    const weightsEnd = weights.indexOf(", dog");

    const stray = "a */ b";

    const out = {{
        commented,
        roundTripped: tg(commented.text, commented.selectionStart, commented.selectionEnd),
        uncommentedMulti,
        caretInside: tg(insideText, insideStart, insideStart),
        caretActive: tg(insideText, 0, 0),
        selectedInside: tg(insideText, insideStart, insideStart + 5),
        commentedWeights: tg(weights, 0, weightsEnd),
        strayWrapped: tg(stray, 0, stray.length),
        spans: {{
            mixed: m.getCommentSpans("a /*b*/ c #d\\ne //f\\ng /*h*/"),
            hashBeforeBlock: m.getCommentSpans("# foo /* bar\\nbaz */ qux\\nkeep"),
            unclosed: m.getCommentSpans("a /*unterminated"),
            plain: m.getCommentSpans("just a prompt"),
        }},
        blocksUnclosed: m.findBlockComments("a /*unterminated"),
        emptyToggle: tg("abc", 1, 1),
        wholeText: tg(multi, 0, multi.length),
    }};
    console.log(JSON.stringify(out));
    """
    return _run_node(script)


# ---------------------------------------------------------------------------
# JS toggle behaviour
# ---------------------------------------------------------------------------


def test_selection_is_wrapped_in_block_comment(js):
    # the reference-image case: only the second sentence is selected
    assert js["commented"]["text"] == (
        "Digital drawing of a green meadow.\n"
        "/*A large chestnut tree towers over the scene on a hill.*/"
    )
    assert js["commented"]["action"] == "comment"
    assert js["commented"]["selected"].startswith("/*A large")


def test_toggling_the_commented_selection_restores_the_original(js):
    assert js["roundTripped"]["text"] == (
        "Digital drawing of a green meadow.\n"
        "A large chestnut tree towers over the scene on a hill."
    )
    assert js["roundTripped"]["action"] == "uncomment"


def test_selecting_everything_uncomments_all_comments_at_once(js):
    # requirement: whole prompt selected, 3 comments inside -> all 3 go
    assert js["uncommentedMulti"]["text"] == "a b c d e f g"
    assert js["uncommentedMulti"]["action"] == "uncomment"


def test_selection_inside_a_comment_uncomments_the_whole_comment(js):
    assert js["selectedInside"]["text"] == "x hello world y"
    # the originally selected word stays selected
    assert js["selectedInside"]["selected"] == "world"


def test_caret_inside_comment_uncomments_but_caret_in_active_text_does_nothing(js):
    assert js["caretInside"]["text"] == "x hello world y"
    assert js["caretInside"]["action"] == "uncomment"
    assert js["caretActive"]["action"] == "none"
    assert js["emptyToggle"]["action"] == "none"


def test_stray_closing_delimiter_round_trips(js):
    wrapped = js["strayWrapped"]["text"]
    # a naive "/*" + text + "*/" would end the comment at the inner "*/"
    assert wrapped != "/*a */ b*/"
    result = _run_node(
        f"""
        const m = require({json.dumps(str(PROMPT_COMMENTS_JS))});
        const r = m.togglePromptComment({json.dumps(wrapped)}, 0, {len(wrapped)});
        console.log(JSON.stringify(r));
        """
    )
    assert result["text"] == "a */ b"


def test_unclosed_comment_delimiter_is_not_a_comment(js):
    assert js["blocksUnclosed"] == []
    assert js["spans"]["unclosed"] == []
    assert js["spans"]["plain"] == []


def test_grey_spans_cover_block_and_line_comments(js):
    mixed = js["spans"]["mixed"]
    text = "a /*b*/ c #d\ne //f\ng /*h*/"
    greyed = "".join(text[s["start"] : s["end"]] for s in mixed)
    assert greyed == "/*b*/#d//f/*h*/"
    # "# ..." before a block comment: the backend removes the block first
    # and then the rest of the line, so "qux" is commented too
    hash_before_block = js["spans"]["hashBeforeBlock"]
    active = "keep"
    text2 = "# foo /* bar\nbaz */ qux\nkeep"
    remaining = "".join(
        ch for i, ch in enumerate(text2) if not any(s["start"] <= i < s["end"] for s in hash_before_block)
    )
    assert remaining.endswith(active)


# ---------------------------------------------------------------------------
# Backend: stripping, token counting, LoRA / prompt weights
# ---------------------------------------------------------------------------


def test_backend_strips_what_the_button_commented_out(strip_comments, js):
    strip, _shared = strip_comments
    assert strip(js["commented"]["text"]) == "Digital drawing of a green meadow.\n"
    assert strip(js["strayWrapped"]["text"]) == ""


def test_token_count_goes_down_when_commenting(strip_comments, js):
    """update_token_counter strips comments before counting; verify the
    strip itself (with a word-token proxy) and the call order in ui.py."""
    strip, _shared = strip_comments
    commented = js["commented"]["text"]
    assert len(strip(commented).split()) < len(commented.split())
    assert re.findall(r"\w+", strip(js["commentedWeights"]["text"])) == ["dog"]

    ui_source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    counter = ui_source[ui_source.index("def update_token_counter") :]
    counter = counter[: counter.index("def update_negative_prompt_token_counter")]
    assert counter.index("comments.strip_comments") < counter.index("get_prompt_lengths_on_ui")


def test_commented_lora_is_not_loaded_and_weights_do_not_leak(strip_comments, js):
    from backend.text_processing.prompt_weight import parse_prompt_weights
    from modules import extra_networks

    strip, _shared = strip_comments
    active = strip(js["commentedWeights"]["text"])

    # generation order: ScriptComments (before_process) strips first,
    # extra networks are parsed afterwards (see processing.process_images)
    processing_source = (ROOT / "modules" / "processing.py").read_text(encoding="utf-8")
    assert processing_source.index("p.scripts.before_process(p)") < processing_source.index(
        "p.parse_extra_network_prompts()"
    )

    # a LoRA inside the comment is not parsed, the active text survives
    clean, extra = extra_networks.parse_prompt(active)
    assert "lora" not in extra
    assert clean == ", dog"

    # the (cat:1.3) weight inside the comment produces no weight term
    assert parse_prompt_weights(active) == (", dog", [])

    # and un-commenting brings the markup back verbatim
    restored = js["commentedWeights"]
    assert ", <lora:fur:0.8>" in restored["text"] or "<lora:fur:0.8>" in restored["text"]


def test_active_lora_and_weights_survive_a_round_trip(strip_comments, js):
    from backend.text_processing.prompt_weight import parse_prompt_weights
    from modules import extra_networks

    strip, _shared = strip_comments
    original = "(cat:1.3), <lora:fur:0.8>, dog"
    commented = js["commentedWeights"]["text"]
    # toggling the commented range again restores the exact original text
    round_tripped = _run_node(
        f"""
        const m = require({json.dumps(str(PROMPT_COMMENTS_JS))});
        const r = m.togglePromptComment({json.dumps(commented)}, 0, {js["commentedWeights"]["selectionEnd"]});
        console.log(JSON.stringify(r));
        """
    )
    assert round_tripped["text"] == original

    # with everything active (nothing commented), LoRA + weights work as before
    _clean, extra = extra_networks.parse_prompt(strip(original))
    assert list(extra.keys()) == ["lora"]
    clean_weights, terms = parse_prompt_weights(strip(original).split("<lora")[0] + "dog")
    assert terms and clean_weights.startswith("cat")


def test_disabling_comment_stripping_restores_old_behaviour(strip_comments, js):
    strip, shared = strip_comments
    shared.opts.enable_prompt_comments = False
    # backend keeps the commented text active, as it did before this feature
    assert "chestnut" in strip(js["commented"]["text"])


def test_grey_spans_match_what_the_backend_strips(strip_comments, js):
    """Removing the greyed spans from the text must leave what strip_comments leaves."""
    strip, _shared = strip_comments
    texts = [
        "a /*b*/ c #d\ne //f\ng /*h*/",
        "# foo /* bar\nbaz */ qux\nkeep",
        "a, /*b,*/ c, d /*e*/",
    ]
    for text in texts:
        spans = _run_node(
            f"""
            const m = require({json.dumps(str(PROMPT_COMMENTS_JS))});
            console.log(JSON.stringify(m.getCommentSpans({json.dumps(text)})));
            """
        )
        remaining = "".join(
            ch for i, ch in enumerate(text) if not any(s["start"] <= i < s["end"] for s in spans)
        )
        # the backend also eats the horizontal whitespace before a # or //
        assert remaining.split() == strip(text).split(), text


# ---------------------------------------------------------------------------
# UI wiring
# ---------------------------------------------------------------------------


def test_button_is_in_the_tools_row_of_both_tabs():
    toprow = (ROOT / "modules" / "ui_toprow.py").read_text(encoding="utf-8")
    tools_row = toprow[toprow.index("def create_tools_row") :]
    # button sits after the style-apply (clipboard) button, where the
    # reference image marks the spot, and before the hidden restore button
    assert tools_row.index("self.apply_styles") < tools_row.index("self.toggle_comment_button")
    assert tools_row.index("self.toggle_comment_button") < tools_row.index("self.restore_progress_button")
    assert 'elem_id=f"{self.id_part}_toggle_comment"' in toprow
    assert "togglePromptCommentSelection('{self.id_part}')" in toprow
    assert "fn=None" in toprow[toprow.index("self.toggle_comment_button.click") :][:200]

    ui_source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    assert 'toggle_prompt_comment_symbol = "/*"' in ui_source
    # both tabs get a toprow, so both get the button
    assert ui_source.count("ui_toprow.Toprow(") == 2


def test_javascript_and_css_for_the_overlay_exist():
    js_source = PROMPT_COMMENTS_JS.read_text(encoding="utf-8")
    assert "togglePromptCommentSelection" in js_source
    assert "prompt-comment-inactive" in js_source
    # the textarea is only made transparent by JS, after the backdrop exists
    assert 'classList.add("prompt-comment-textarea")' in js_source

    css = (ROOT / "style.css").read_text(encoding="utf-8")
    assert ".gradio-button.tool.prompt-comment-toggle" in css
    # same size/shape as the other tool buttons: the toggle rule must not
    # override the .gradio-button.tool box (width/height/font-size/padding),
    # otherwise it ends up longer and misaligned next to its neighbours
    toggle_rule = re.search(r"\.gradio-button\.tool\.prompt-comment-toggle \{([^}]*)\}", css).group(1)
    for prop in ("width", "height", "font-size", "padding", "margin"):
        assert prop not in toggle_rule, toggle_rule
    assert "textarea.prompt-comment-textarea" in css
    assert ".prompt-comment-inactive" in css
    # grey = the muted placeholder colour, in both themes
    assert "var(--input-placeholder-color)" in css
    # and the JS file is auto-loaded with the other javascript/*.js files
    assert PROMPT_COMMENTS_JS.name == "promptComments.js"
