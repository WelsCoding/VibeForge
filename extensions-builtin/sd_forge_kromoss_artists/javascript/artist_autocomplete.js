/* Live @artist autocomplete for the built-in Kromoss Artists extension. */
(function () {
    "use strict";

    const TABS = ["txt2img", "img2img"];
    const AUTO_VOCAB = "Auto (embedded / matching JSON)";

    function activeArtistToken(text, caret) {
        caret = Math.max(0, Math.min(text.length, caret));
        let segmentStart = caret;
        while (segmentStart > 0 && text[segmentStart - 1] !== "," && text[segmentStart - 1] !== "\n") {
            segmentStart--;
        }
        let segmentEnd = caret;
        while (segmentEnd < text.length && text[segmentEnd] !== "," && text[segmentEnd] !== "\n") {
            segmentEnd++;
        }

        const leading = text.slice(segmentStart, caret).match(/^\s*/)[0].length;
        const tokenStart = segmentStart + leading;
        let beforeCaret = text.slice(tokenStart, caret);
        const openParen = /^\(\s*/.test(beforeCaret);
        beforeCaret = beforeCaret.replace(/^\(\s*/, "");
        if (!beforeCaret.startsWith("@")) return null;

        const query = beforeCaret.slice(1);
        // Once the user reaches a weight suffix, leave their editing alone.
        if (query.includes(":")) return null;

        const segment = text.slice(tokenStart, segmentEnd);
        const outerWeight = segment.match(/^\(\s*@.+:\s*([0-9]*\.?[0-9]+)\s*\)\s*$/);
        const trailingWeight = segment.match(/^@.+:\s*([0-9]*\.?[0-9]+)\s*$/);
        const weight = outerWeight?.[1] || trailingWeight?.[1] || null;

        return {
            start: tokenStart,
            end: segmentEnd,
            query,
            hasOpenParen: openParen || Boolean(outerWeight),
            weight,
        };
    }

    function insertArtistSuggestion(text, token, artistName) {
        const before = text.slice(0, token.start);
        const after = text.slice(token.end);
        const separator = after === "" ? ", " : "";
        let inserted;
        if (token.hasOpenParen) {
            inserted = `(@${artistName}:${token.weight || "1.0"})${separator}`;
        } else {
            inserted = `@${artistName}${token.weight ? `:${token.weight}` : ""}${separator}`;
        }
        return {
            text: before + inserted + after,
            caret: before.length + inserted.length,
        };
    }

    // Export only the pure parser helpers for hermetic Node tests.
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { activeArtistToken, insertArtistSuggestion };
        return;
    }

    const controllers = new Set();

    function element(id) {
        return gradioApp().querySelector(`#${id}`);
    }

    function dropdownValue(tab, name) {
        const root = element(`script_${tab}_kromoss_artists_${name}`);
        return root?.querySelector("input")?.value?.trim() || "";
    }

    function setTextareaValue(textarea, value, caret) {
        const descriptor = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
        if (descriptor?.set) descriptor.set.call(textarea, value);
        else textarea.value = value;
        textarea.setSelectionRange(caret, caret);
        if (typeof updateInput === "function") updateInput(textarea);
        else textarea.dispatchEvent(new Event("input", { bubbles: true }));
    }

    function createPopup() {
        const popup = document.createElement("div");
        popup.className = "kromoss-artist-autocomplete";
        popup.setAttribute("role", "listbox");
        popup.style.display = "none";
        document.body.appendChild(popup);
        return popup;
    }

    function bind(tab, textarea) {
        if (controllers.has(textarea)) return;
        controllers.add(textarea);

        const popup = createPopup();
        let items = [];
        let total = 0;
        let activeIndex = 0;
        let token = null;
        let timer = null;
        let abortController = null;
        let serial = 0;

        function hide() {
            popup.style.display = "none";
            items = [];
            token = null;
        }

        function cancel() {
            clearTimeout(timer);
            abortController?.abort();
            serial++;
            hide();
        }

        function position() {
            const rect = textarea.getBoundingClientRect();
            const width = Math.min(420, Math.max(260, rect.width));
            const left = Math.max(8, Math.min(rect.left, window.innerWidth - width - 8));
            const below = window.innerHeight - rect.bottom - 8;
            popup.style.width = `${width}px`;
            popup.style.left = `${left}px`;
            if (below >= 140 || below >= rect.top) {
                popup.style.top = `${Math.min(window.innerHeight - 40, rect.bottom + 4)}px`;
                popup.style.bottom = "";
                popup.style.maxHeight = `${Math.max(120, Math.min(260, below))}px`;
            } else {
                popup.style.top = "";
                popup.style.bottom = `${Math.max(8, window.innerHeight - rect.top + 4)}px`;
                popup.style.maxHeight = `${Math.max(120, Math.min(260, rect.top - 12))}px`;
            }
        }

        function highlight() {
            popup.querySelectorAll(".kromoss-artist-option").forEach((row, index) => {
                const selected = index === activeIndex;
                row.classList.toggle("active", selected);
                row.setAttribute("aria-selected", String(selected));
                if (selected) row.scrollIntoView({ block: "nearest" });
            });
        }

        function accept(index) {
            if (!token || !items[index]) return;
            const next = insertArtistSuggestion(textarea.value, token, items[index].name);
            setTextareaValue(textarea, next.text, next.caret);
            textarea.focus();
            hide();
        }

        function render() {
            popup.replaceChildren();
            if (!items.length) {
                hide();
                return;
            }
            items.forEach((item, index) => {
                const row = document.createElement("div");
                row.className = "kromoss-artist-option";
                row.setAttribute("role", "option");
                const name = document.createElement("span");
                name.className = "kromoss-artist-name";
                name.textContent = `@${item.name}`;
                const count = document.createElement("span");
                count.className = "kromoss-artist-count";
                count.textContent = item.count ? Number(item.count).toLocaleString() : "";
                row.append(name, count);
                row.addEventListener("mouseenter", () => {
                    activeIndex = index;
                    highlight();
                });
                row.addEventListener("mousedown", (event) => {
                    event.preventDefault();
                    accept(index);
                });
                popup.appendChild(row);
            });
            const footer = document.createElement("div");
            footer.className = "kromoss-artist-footer";
            footer.textContent = `${total.toLocaleString()} artists · ↑↓ navigate · Tab/Enter insert · Esc close`;
            popup.appendChild(footer);
            activeIndex = 0;
            highlight();
            position();
            popup.style.display = "block";
        }

        async function queryArtists(requestToken, requestSerial) {
            const params = new URLSearchParams({ q: requestToken.query, limit: "25" });
            const file = dropdownValue(tab, "embedding");
            const vocab = dropdownValue(tab, "vocabulary") || AUTO_VOCAB;
            if (file) params.set("file", file);
            params.set("vocab", vocab);

            abortController?.abort();
            abortController = new AbortController();
            try {
                const response = await fetch(`/internal/kromoss_artists/search?${params}`, {
                    signal: abortController.signal,
                });
                if (requestSerial !== serial) return;
                if (!response.ok) {
                    hide();
                    return;
                }
                const data = await response.json();
                if (requestSerial !== serial || !Array.isArray(data.artists) || !data.artists.length) {
                    hide();
                    return;
                }
                token = requestToken;
                items = data.artists;
                total = Number(data.total || items.length);
                render();
            } catch (error) {
                if (error?.name !== "AbortError") hide();
            }
        }

        function schedule() {
            const nextToken = activeArtistToken(textarea.value, textarea.selectionStart ?? textarea.value.length);
            if (!nextToken) {
                cancel();
                return;
            }
            token = nextToken;
            clearTimeout(timer);
            const requestSerial = ++serial;
            timer = setTimeout(() => queryArtists(nextToken, requestSerial), 60);
        }

        textarea.addEventListener("input", schedule);
        textarea.addEventListener("click", schedule);
        textarea.addEventListener("keyup", (event) => {
            if (!["ArrowDown", "ArrowUp", "Enter", "Tab", "Escape"].includes(event.key)) schedule();
        });
        textarea.addEventListener("keydown", (event) => {
            if (popup.style.display !== "block" || !items.length) return;
            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault();
                event.stopPropagation();
                const delta = event.key === "ArrowDown" ? 1 : -1;
                activeIndex = (activeIndex + delta + items.length) % items.length;
                highlight();
            } else if (event.key === "Enter" || event.key === "Tab") {
                event.preventDefault();
                event.stopPropagation();
                accept(activeIndex);
            } else if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                cancel();
            }
        });
        textarea.addEventListener("blur", () => setTimeout(hide, 120));

        for (const name of ["embedding", "vocabulary"]) {
            element(`script_${tab}_kromoss_artists_${name}`)?.addEventListener("change", cancel);
        }
        textarea.kromossCleanup = () => {
            cancel();
            popup.remove();
            controllers.delete(textarea);
        };
    }

    function bindAll() {
        for (const controller of [...controllers]) {
            if (!controller.isConnected) controller.kromossCleanup?.();
        }
        for (const tab of TABS) {
            const textarea = element(`script_${tab}_kromoss_artists_artists`)?.querySelector("textarea");
            if (textarea) bind(tab, textarea);
        }
    }

    onUiLoaded(bindAll);
    onUiUpdate(bindAll);
})();
