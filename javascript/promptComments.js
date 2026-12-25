// Toggle /* ... */ prompt comments from the selection, and render commented
// parts of a prompt in a muted colour.
//
// The backend already understands multi-line comments: modules/
// processing_scripts/comments.py strips /* ... */ (and # / // line comments)
// before extra networks are parsed and before conditioning, and modules/ui.py
// strips them before counting prompt tokens. This file only adds the editor
// affordance on top of that syntax:
//
//   * the /* */ tool button wraps the current selection in /* ... */, or
//     removes the delimiters of every block comment intersecting the
//     selection. Selecting the whole prompt therefore un-comments every
//     comment inside it at once, and selecting a commented part again and
//     clicking the button makes it active again.
//   * a backdrop element behind the (transparent) textarea renders the
//     commented spans in the placeholder colour, i.e. greyed out. A plain
//     <textarea> cannot colour substrings, so the textarea text itself is
//     made transparent (only after the backdrop exists) and the backdrop
//     mirrors the textarea's fontmetrics, wrapping and scroll position.
//
// Everything degrades safely: if the backdrop cannot be created the textarea
// keeps its normal styling and the button still toggles the /* */ syntax.
(function () {
    "use strict";

    // ------------------------------------------------------------------
    // Pure comment logic (also exported for the Node.js tests)
    // ------------------------------------------------------------------

    /**
     * All complete block comments in `text`, mirroring the backend regex
     * /\*.*?\*\// with DOTALL: leftmost opener, first closer after it.
     * An unclosed "/*" is not a comment (the backend leaves it active),
     * so it is not returned either.
     */
    function findBlockComments(text) {
        const res = [];
        let pos = 0;
        while (true) {
            const start = text.indexOf("/*", pos);
            if (start === -1) break;
            const close = text.indexOf("*/", start + 2);
            if (close === -1) break;
            const end = close + 2;
            res.push({ start: start, end: end, innerStart: start + 2, innerEnd: close });
            pos = end;
        }
        return res;
    }

    /**
     * Comment spans to render grey: block comments plus the # and //
     * line comments the backend strips after the block pass
     * (re "[^\S\n]*(\#|\/\/).*"). The line pass runs on the text with the
     * block comments removed, exactly like strip_comments() in Python, so
     * the union of the returned spans is precisely what the backend drops.
     * Spans are sorted, non-overlapping [start, end) pairs.
     */
    function getCommentSpans(text) {
        const blocks = findBlockComments(text);
        const spans = blocks.map(function (c) {
            return { start: c.start, end: c.end };
        });

        if (blocks.length === 0 && text.indexOf("#") === -1 && text.indexOf("//") === -1) {
            return spans;
        }

        // Build the block-stripped text together with a map back to the
        // offsets in the original text.
        let stripped = "";
        const indexMap = [];
        let pos = 0;
        for (const c of blocks) {
            for (let i = pos; i < c.start; i++) {
                stripped += text[i];
                indexMap.push(i);
            }
            pos = c.end;
        }
        for (let i = pos; i < text.length; i++) {
            stripped += text[i];
            indexMap.push(i);
        }

        let i = 0;
        while (i < stripped.length) {
            const hash = stripped.indexOf("#", i);
            const slashes = stripped.indexOf("//", i);
            let start;
            if (hash === -1) start = slashes;
            else if (slashes === -1) start = hash;
            else start = Math.min(hash, slashes);
            if (start === -1) break;

            let end = stripped.indexOf("\n", start);
            if (end === -1) end = stripped.length;

            // Translate the stripped range back to original ranges,
            // coalescing consecutive original offsets.
            let runStart = null;
            let prev = null;
            for (let j = start; j < end; j++) {
                const original = indexMap[j];
                if (runStart === null) {
                    runStart = original;
                } else if (original !== prev + 1) {
                    spans.push({ start: runStart, end: prev + 1 });
                    runStart = original;
                }
                prev = original;
            }
            if (runStart !== null) spans.push({ start: runStart, end: prev + 1 });

            i = end + 1;
        }

        spans.sort(function (a, b) {
            return a.start - b.start || a.end - b.end;
        });

        const merged = [];
        for (const span of spans) {
            const last = merged[merged.length - 1];
            if (last && span.start <= last.end) {
                last.end = Math.max(last.end, span.end);
            } else {
                merged.push({ start: span.start, end: span.end });
            }
        }
        return merged;
    }

    /**
     * Wrap text in a block comment. A closing delimiter inside the text
     * would terminate the comment early for the backend's non-greedy
     * regex, so such text is split between the "*" and the "/" of each
     * inner closing delimiter and wrapped in adjacent comments.
     * Removing the delimiters of all of them (what un-commenting does)
     * reproduces the original text exactly, and the backend strips
     * every segment.
     */
    function wrapComment(content) {
        if (content === "") return "/**/";
        const parts = content.split("*/");
        if (parts.length === 1) return "/*" + content + "*/";
        return parts
            .map(function (part, index) {
                let segment = part;
                if (index > 0) segment = "/" + segment;
                if (index < parts.length - 1) segment = segment + "*";
                return "/*" + segment + "*/";
            })
            .join("");
    }

    // Map an offset in the original text to its offset after deleting the
    // given sorted [start, end) ranges. Offsets inside a deleted range are
    // clamped to the start of the range.
    function mapThroughDeletions(offset, deletions) {
        let shift = 0;
        for (const d of deletions) {
            if (offset <= d.start) break;
            if (offset < d.end) return d.start - shift;
            shift += d.end - d.start;
        }
        return offset - shift;
    }

    /**
     * Toggle the block commenting of a selection.
     *
     * - If the selection intersects any complete block comment, the
     *   delimiters of every intersecting comment are removed (the rest of
     *   the selection is left alone), so selecting the whole prompt
     *   un-comments all comments inside it.
     * - Otherwise the selected text is wrapped in a block comment.
     * - With a caret (empty selection) inside a block comment, that
     *   comment is un-commented. A caret in active text does nothing.
     *
     * Returns { text, selectionStart, selectionEnd, action } where action
     * is "comment", "uncomment" or "none" (text unchanged).
     */
    function togglePromptComment(text, selectionStart, selectionEnd) {
        const start = Math.max(0, Math.min(selectionStart, text.length));
        const end = Math.max(start, Math.min(selectionEnd, text.length));
        const comments = findBlockComments(text);

        if (start === end) {
            const inside = comments.find(function (c) {
                return c.start < start && start < c.end;
            });
            if (!inside) {
                return { text: text, selectionStart: start, selectionEnd: end, action: "none" };
            }
            return uncommentComments(text, [inside], start, end);
        }

        const intersecting = comments.filter(function (c) {
            return c.end > start && c.start < end;
        });

        if (intersecting.length > 0) {
            return uncommentComments(text, intersecting, start, end);
        }

        const wrapped = wrapComment(text.slice(start, end));
        return {
            text: text.slice(0, start) + wrapped + text.slice(end),
            selectionStart: start,
            selectionEnd: start + wrapped.length,
            action: "comment",
        };
    }

    function uncommentComments(text, toUncomment, selectionStart, selectionEnd) {
        const deletions = [];
        for (const c of toUncomment) {
            deletions.push({ start: c.start, end: c.innerStart });
            deletions.push({ start: c.innerEnd, end: c.end });
        }
        deletions.sort(function (a, b) {
            return a.start - b.start;
        });

        let result = "";
        let pos = 0;
        for (const d of deletions) {
            result += text.slice(pos, d.start);
            pos = d.end;
        }
        result += text.slice(pos);

        return {
            text: result,
            selectionStart: mapThroughDeletions(selectionStart, deletions),
            selectionEnd: mapThroughDeletions(selectionEnd, deletions),
            action: "uncomment",
        };
    }

    // ------------------------------------------------------------------
    // Browser integration
    // ------------------------------------------------------------------

    const isBrowser = typeof document !== "undefined";

    if (typeof module !== "undefined" && module.exports) {
        module.exports = {
            findBlockComments: findBlockComments,
            getCommentSpans: getCommentSpans,
            wrapComment: wrapComment,
            togglePromptComment: togglePromptComment,
        };
    }

    if (!isBrowser) return;

    const KNOWN_PROMPT_IDS = [
        "txt2img_prompt",
        "txt2img_neg_prompt",
        "hires_prompt",
        "hires_neg_prompt",
        "img2img_prompt",
        "img2img_neg_prompt",
    ];

    const TAB_PROMPT_IDS = {
        txt2img: ["txt2img_prompt", "txt2img_neg_prompt", "hires_prompt", "hires_neg_prompt"],
        img2img: ["img2img_prompt", "img2img_neg_prompt"],
    };

    const overlays = new Map(); // textarea -> overlay record
    const lastSelection = new WeakMap(); // textarea -> {start, end, value}
    let lastInteractedTextarea = null;

    function appRoot() {
        return typeof gradioApp === "function" ? gradioApp() : document;
    }

    function commentsEnabled() {
        // The "Remove Comments from Prompts" option (default on). Grey text
        // would be a lie with it off, because the backend then keeps the
        // commented text active.
        return !(typeof opts !== "undefined" && opts && opts.enable_prompt_comments === false);
    }

    function containerIdOf(textarea) {
        // The elem_id lives on the outer container div, not the textarea.
        const host = textarea.parentElement && textarea.parentElement.closest ? textarea.parentElement.closest("[id]") : null;
        return host ? host.id : "";
    }

    function rememberSelection(textarea) {
        if (textarea.selectionStart === null || textarea.selectionEnd === null) return;
        lastSelection.set(textarea, {
            start: textarea.selectionStart,
            end: textarea.selectionEnd,
            value: textarea.value,
        });
    }

    function rememberInteraction(textarea) {
        lastInteractedTextarea = textarea;
        rememberSelection(textarea);
    }

    function effectiveSelection(textarea) {
        const stored = lastSelection.get(textarea);
        const storedValid = stored && stored.value === textarea.value ? stored : null;
        if (textarea.selectionStart !== null && textarea.selectionEnd !== null) {
            const live = { start: textarea.selectionStart, end: textarea.selectionEnd, value: textarea.value };
            if (live.start !== live.end) return live;
            // Clicking the tool button blurs the textarea first; some
            // browsers drop the live selection at that point, so fall back
            // to the last selection the user actually made here.
            if (storedValid && stored.start !== stored.end) return storedValid;
            return live;
        }
        return storedValid;
    }

    function notifyGradioInput(textarea) {
        // Same helper edit-attention.js uses: a plain Event("input") so
        // Gradio's binding picks the new value up, without tripping the
        // prompt debounce watcher (which ignores events without inputType).
        if (typeof updateInput === "function") {
            updateInput(textarea);
        } else {
            const event = new Event("input", { bubbles: true });
            Object.defineProperty(event, "target", { value: textarea });
            textarea.dispatchEvent(event);
        }
    }

    function syncOverlay(record) {
        const textarea = record.textarea;
        const backdrop = record.backdrop;
        const inner = record.inner;

        if (!textarea.isConnected || textarea.offsetWidth === 0) return;

        backdrop.style.left = textarea.offsetLeft + "px";
        backdrop.style.top = textarea.offsetTop + "px";
        backdrop.style.width = textarea.offsetWidth + "px";
        backdrop.style.height = textarea.offsetHeight + "px";

        const cs = window.getComputedStyle(textarea);
        const signature = [
            cs.fontFamily, cs.fontSize, cs.fontWeight, cs.fontStyle, cs.lineHeight,
            cs.letterSpacing, cs.paddingTop, cs.paddingRight, cs.paddingBottom, cs.paddingLeft,
            cs.borderTopWidth, cs.borderRightWidth, cs.borderBottomWidth, cs.borderLeftWidth,
            cs.borderRadius, cs.tabSize, cs.direction,
        ].join("|");
        if (signature !== record.styleSignature) {
            record.styleSignature = signature;
            backdrop.style.fontFamily = cs.fontFamily;
            backdrop.style.fontSize = cs.fontSize;
            backdrop.style.fontWeight = cs.fontWeight;
            backdrop.style.fontStyle = cs.fontStyle;
            backdrop.style.lineHeight = cs.lineHeight;
            backdrop.style.letterSpacing = cs.letterSpacing;
            backdrop.style.paddingTop = cs.paddingTop;
            backdrop.style.paddingRight = cs.paddingRight;
            backdrop.style.paddingBottom = cs.paddingBottom;
            backdrop.style.paddingLeft = cs.paddingLeft;
            backdrop.style.borderTopWidth = cs.borderTopWidth;
            backdrop.style.borderRightWidth = cs.borderRightWidth;
            backdrop.style.borderBottomWidth = cs.borderBottomWidth;
            backdrop.style.borderLeftWidth = cs.borderLeftWidth;
            backdrop.style.borderRadius = cs.borderRadius;
            backdrop.style.direction = cs.direction;
            inner.style.whiteSpace = cs.whiteSpace;
            inner.style.overflowWrap = cs.overflowWrap;
            inner.style.wordBreak = cs.wordBreak;
            inner.style.tabSize = cs.tabSize;
            inner.style.textIndent = cs.textIndent;
        }

        // The textarea wraps at clientWidth minus its padding (its own
        // scrollbar is outside that width), so give the backdrop content
        // exactly that width instead of letting its hidden overflow wrap
        // a word later than the textarea does.
        const padLeft = parseFloat(cs.paddingLeft) || 0;
        const padRight = parseFloat(cs.paddingRight) || 0;
        const contentWidth = textarea.clientWidth - padLeft - padRight;
        if (contentWidth > 0) {
            inner.style.width = contentWidth + "px";
        }

        const placeholderMode = textarea.value === "" && !!textarea.placeholder;
        const renderKey = (placeholderMode ? "P:" + textarea.placeholder : "V:" + textarea.value) + "|" + (commentsEnabled() ? "1" : "0");
        if (renderKey !== record.renderKey) {
            record.renderKey = renderKey;
            renderBackdrop(record, placeholderMode);
        }

        inner.style.transform = "translate(" + -textarea.scrollLeft + "px," + -textarea.scrollTop + "px)";
        record.lastValue = textarea.value;
        record.lastScrollTop = textarea.scrollTop;
        record.lastScrollLeft = textarea.scrollLeft;
        record.lastWidth = textarea.offsetWidth;
        record.lastHeight = textarea.offsetHeight;
        backdrop.classList.toggle("is-disabled", !!textarea.disabled);
    }

    function renderBackdrop(record, placeholderMode) {
        const textarea = record.textarea;
        const inner = record.inner;
        inner.textContent = "";

        if (placeholderMode) {
            const span = document.createElement("span");
            span.className = "prompt-comment-placeholder";
            span.textContent = textarea.placeholder;
            inner.appendChild(span);
        } else {
            const value = textarea.value;
            const spans = commentsEnabled() ? getCommentSpans(value) : [];
            let pos = 0;
            for (const spanRange of spans) {
                if (spanRange.start > pos) {
                    inner.appendChild(document.createTextNode(value.slice(pos, spanRange.start)));
                }
                const span = document.createElement("span");
                span.className = "prompt-comment-inactive";
                span.textContent = value.slice(spanRange.start, spanRange.end);
                inner.appendChild(span);
                pos = spanRange.end;
            }
            if (pos < value.length) {
                inner.appendChild(document.createTextNode(value.slice(pos)));
            }
        }

        // A trailing <br> gives a text ending in "\n" the height of its
        // final (empty) line, like the textarea itself shows.
        inner.appendChild(document.createElement("br"));
    }

    function setupOverlay(textarea) {
        if (overlays.has(textarea)) return;
        const label = textarea.parentElement;
        if (!label) return;

        const record = { textarea: textarea, renderKey: null, styleSignature: null, lastValue: null, lastWidth: 0, lastHeight: 0, lastScrollTop: 0, lastScrollLeft: 0 };

        try {
            // Capture the real text colour for the caret before the
            // textarea text becomes transparent.
            const caretColor = window.getComputedStyle(textarea).color;

            const backdrop = document.createElement("div");
            backdrop.className = "prompt-comment-backdrop";
            backdrop.setAttribute("aria-hidden", "true");
            const inner = document.createElement("div");
            inner.className = "prompt-comment-backdrop-inner";
            backdrop.appendChild(inner);

            label.classList.add("prompt-comment-host");
            if (window.getComputedStyle(label).position === "static") {
                label.style.position = "relative";
            }
            label.insertBefore(backdrop, textarea);

            record.backdrop = backdrop;
            record.inner = inner;
            overlays.set(textarea, record);

            if (caretColor && caretColor !== "rgba(0, 0, 0, 0)" && caretColor !== "transparent") {
                textarea.style.caretColor = caretColor;
            }
            // Only now that the backdrop exists is it safe to hide the
            // textarea's own text.
            textarea.classList.add("prompt-comment-textarea");
        } catch (err) {
            overlays.delete(textarea);
            textarea.classList.remove("prompt-comment-textarea");
            console.error("prompt comment overlay setup failed", err);
            return;
        }

        textarea.addEventListener("input", function () {
            rememberInteraction(textarea);
            syncOverlay(record);
        });
        textarea.addEventListener("scroll", function () {
            syncOverlay(record);
        }, { passive: true });
        textarea.addEventListener("select", function () {
            rememberInteraction(textarea);
        });
        textarea.addEventListener("focus", function () {
            rememberInteraction(textarea);
        });
        textarea.addEventListener("keyup", function () {
            rememberInteraction(textarea);
        });
        textarea.addEventListener("mouseup", function () {
            rememberInteraction(textarea);
        });
        textarea.addEventListener("blur", function () {
            rememberSelection(textarea);
        });

        if (typeof ResizeObserver !== "undefined") {
            record.resizeObserver = new ResizeObserver(function () {
                syncOverlay(record);
            });
            record.resizeObserver.observe(textarea);
        }

        syncOverlay(record);
    }

    function setupAllOverlays() {
        try {
            const root = appRoot();
            root.querySelectorAll(".prompt textarea").forEach(setupOverlay);
            for (const id of KNOWN_PROMPT_IDS) {
                const host = root.getElementById ? root.getElementById(id) : document.getElementById(id);
                const textarea = host ? host.querySelector("textarea") : null;
                if (textarea) setupOverlay(textarea);
            }
        } catch (err) {
            console.error("prompt comment overlay setup failed", err);
        }
    }

    if (typeof onUiLoaded === "function") onUiLoaded(setupAllOverlays);
    if (typeof onAfterUiUpdate === "function") onAfterUiUpdate(setupAllOverlays);
    if (typeof onOptionsChanged === "function") {
        onOptionsChanged(function () {
            overlays.forEach(function (record) {
                record.renderKey = null;
                syncOverlay(record);
            });
        });
    }

    document.addEventListener("selectionchange", function () {
        const active = document.activeElement;
        if (active && overlays.has(active)) rememberInteraction(active);
    });

    // Gradio sets prompt values programmatically (paste, styles, restore)
    // without firing "input", so watch for value/geometry changes. This
    // also picks overlays up when their tab becomes visible.
    setInterval(function () {
        overlays.forEach(function (record) {
            const textarea = record.textarea;
            if (
                textarea.value !== record.lastValue ||
                textarea.offsetWidth !== record.lastWidth ||
                textarea.offsetHeight !== record.lastHeight ||
                textarea.scrollTop !== record.lastScrollTop ||
                textarea.scrollLeft !== record.lastScrollLeft
            ) {
                // renderKey is derived from the value, so clearing it is
                // not needed; syncOverlay re-renders when it changed.
                record.lastValue = textarea.value;
                syncOverlay(record);
            }
        });
    }, 250);

    function textareasForTab(tabId) {
        const ids = TAB_PROMPT_IDS[tabId] || KNOWN_PROMPT_IDS;
        const root = appRoot();
        const result = [];
        for (const id of ids) {
            const host = root.getElementById ? root.getElementById(id) : document.getElementById(id);
            const textarea = host ? host.querySelector("textarea") : null;
            if (textarea && !result.includes(textarea)) result.push(textarea);
        }
        // Prompt fields this tab does not know by id (e.g. a future field):
        // accept any prompt textarea whose container id starts with the tab.
        root.querySelectorAll(".prompt textarea").forEach(function (textarea) {
            if ((containerIdOf(textarea) || "").indexOf(tabId + "_") === 0 && !result.includes(textarea)) {
                result.push(textarea);
            }
        });
        return result;
    }

    function togglePromptCommentSelection(tabId) {
        if (!commentsEnabled()) return false;

        const candidates = textareasForTab(tabId);
        if (candidates.length === 0) return false;

        // Prefer the field the user last interacted with in this tab, then
        // the focused one, then any field holding a selection.
        const ordered = [];
        const pushUnique = function (ta) {
            if (ta && candidates.includes(ta) && !ordered.includes(ta)) ordered.push(ta);
        };
        pushUnique(lastInteractedTextarea);
        pushUnique(document.activeElement);
        candidates.forEach(pushUnique);

        let target = null;
        let selection = null;
        for (const ta of ordered) {
            const sel = effectiveSelection(ta);
            if (sel && sel.start !== sel.end) {
                target = ta;
                selection = sel;
                break;
            }
        }
        if (!target) {
            // No selection anywhere: a caret inside a comment un-comments
            // it; anything else is a no-op.
            for (const ta of ordered) {
                const sel = effectiveSelection(ta);
                if (sel && findBlockComments(ta.value).some(function (c) { return c.start < sel.start && sel.start < c.end; })) {
                    target = ta;
                    selection = sel;
                    break;
                }
            }
        }
        if (!target || !selection) return false;

        const result = togglePromptComment(target.value, selection.start, selection.end);
        if (result.action === "none") return false;

        target.value = result.text;
        target.focus({ preventScroll: true });
        try {
            target.setSelectionRange(result.selectionStart, result.selectionEnd);
        } catch (err) {
            // Selection could not be restored (e.g. readonly field); the
            // text change itself still stands.
        }
        lastSelection.set(target, { start: result.selectionStart, end: result.selectionEnd, value: result.text });
        lastInteractedTextarea = target;
        notifyGradioInput(target);

        const record = overlays.get(target);
        if (record) syncOverlay(record);

        // Refresh the token counter for this field (the backend strips
        // comments before counting, so it drops accordingly).
        const hostId = containerIdOf(target);
        if (hostId && typeof recalculatePromptTokens === "function") {
            recalculatePromptTokens(hostId);
        }
        return false;
    }

    globalThis.togglePromptCommentSelection = togglePromptCommentSelection;
})();
