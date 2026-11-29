class GradioTextAreaBind {
    constructor(id, className) {
        this.target = document.querySelector(`#${id}.${className} textarea`);
        this.sync_lock = false;
        this.previousValue = "";
    }

    set_value(value) {
        if (this.sync_lock) return;
        this.sync_lock = true;
        this.target.value = value;
        this.previousValue = value;
        const event = new Event("input", { bubbles: true });
        Object.defineProperty(event, "target", { value: this.target });
        this.target.dispatchEvent(event);
        this.previousValue = value;
        this.sync_lock = false;
    }

    listen(callback) {
        setInterval(() => {
            if (this.target.value !== this.previousValue) {
                this.previousValue = this.target.value;
                if (this.sync_lock) return;
                this.sync_lock = true;
                callback(this.target.value);
                this.sync_lock = false;
            }
        }, 100);
    }
}

const HISTORY_LIMIT = 16;

const DEFORM_TOOLS = ["clone", "move", "grow", "shrink"];

/**
 * How much a single Grow/Shrink dab scales the content around the brush center.
 *
 * The displacement of a dab is ``(pixel - center) * DEFORM_DAB_AMOUNT * weight * strength``.
 * Because the stroke accumulates these displacements, the value is chosen so that a normal
 * short stroke deforms about as far as a single dab used to, while holding or scrubbing the
 * brush keeps deforming further, like the liquify brushes do.
 */
const DEFORM_DAB_AMOUNT = 0.05;

/**
 * How far one dab pushes a pixel of the Distort Grow/Shrink tools.
 *
 * This is the displacement vector of Krita's deform scale brush: the sample point of a dab is
 * ``center + (pixel - center) / factor`` with a factor > 1 for grow and < 1 for shrink, so the
 * pixel moves by ``(pixel - center) * (1 - 1 / factor)``. Returning the vector (instead of the
 * sample point) lets the stroke accumulate it per pixel, exactly like the move tool, which is
 * what keeps repeated dabs from stacking ghost copies of the content on top of each other.
 *
 * @param {string} tool "grow" | "shrink"
 * @param {number} px destination pixel (canvas space)
 * @param {number} py destination pixel (canvas space)
 * @param {number} centerX brush center (canvas space)
 * @param {number} centerY brush center (canvas space)
 * @param {number} weight 0..1 falloff weight at this pixel
 * @param {number} strength 0..1 brush opacity
 * @returns {[number, number]} the displacement of this dab
 */
function forgeDeformDelta(tool, px, py, centerX, centerY, weight, strength) {
    // grow pushes the content outwards, shrink pulls it inwards
    const sign = tool === "grow" ? 1.0 : -1.0;
    const scale = sign * DEFORM_DAB_AMOUNT * weight * strength;
    return [(px - centerX) * scale, (py - centerY) * scale];
}

/**
 * Where a pixel under the brush is sampled from for a single dab.
 *
 * @param {string} tool one of "clone" | "grow" | "shrink"
 * @param {number} px destination pixel (canvas space)
 * @param {number} py destination pixel (canvas space)
 * @param {number} centerX brush center (canvas space)
 * @param {number} centerY brush center (canvas space)
 * @param {number} weight 0..1 falloff weight at this pixel
 * @param {number} strength 0..1 brush opacity
 * @param {[number, number]} offset clone offset
 * @returns {[number, number]} the source pixel
 *
 * The move tool is not handled here: it accumulates a displacement per pixel for the whole
 * stroke, see ``forgeMoveDisplacement``.
 */
function forgeDeformSamplePoint(tool, px, py, centerX, centerY, weight, strength, offset) {
    if (tool === "clone") {
        return [px - offset[0], py - offset[1]];
    }

    const [deltaX, deltaY] = forgeDeformDelta(tool, px, py, centerX, centerY, weight, strength);
    return [px - deltaX, py - deltaY];
}

/**
 * Accumulated displacement of one pixel for the Distort Move tool.
 *
 * Every dab adds ``dabDelta * weight * strength`` to the displacement that the pixel already
 * has, so a full strength brush drag moves the pixels exactly with the cursor, and the effects
 * of a stroke add up instead of only smearing the sampled area once. Because the new
 * displacement is read through the inverse of the old one, the result stays a bijective
 * mapping: pixels are moved, not blurred.
 *
 * @param {number} accumulated current displacement of the pixel (canvas space)
 * @param {number} dabDelta movement of the cursor during this dab
 * @param {number} weight 0..1 falloff weight at this pixel
 * @param {number} strength 0..1 brush opacity
 * @returns {number} the new displacement
 */
function forgeMoveDisplacement(accumulated, dabDelta, weight, strength) {
    return accumulated + dabDelta * weight * strength;
}

/**
 * Writes the bilinearly interpolated snapshot pixel at (sourceX, sourceY) into ``target`` at
 * ``targetIndex``. Distort Move samples this way, otherwise a moving edge produces jagged,
 * aliased pixels. Returns ``false`` when the source pixel is outside of the canvas.
 */
function bilinearSample(data, baseWidth, baseHeight, sourceX, sourceY, target, targetIndex) {
    if (sourceX < 0 || sourceY < 0 || sourceX > baseWidth - 1 || sourceY > baseHeight - 1) return false;

    const x0 = Math.floor(sourceX);
    const y0 = Math.floor(sourceY);
    const x1 = Math.min(baseWidth - 1, x0 + 1);
    const y1 = Math.min(baseHeight - 1, y0 + 1);
    const fx = sourceX - x0;
    const fy = sourceY - y0;

    const index00 = (y0 * baseWidth + x0) * 4;
    const index10 = (y0 * baseWidth + x1) * 4;
    const index01 = (y1 * baseWidth + x0) * 4;
    const index11 = (y1 * baseWidth + x1) * 4;

    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;

    for (let channel = 0; channel < 4; channel++) {
        target[targetIndex + channel] = Math.round(data[index00 + channel] * w00 + data[index10 + channel] * w10 + data[index01 + channel] * w01 + data[index11 + channel] * w11);
    }

    return true;
}

/** Falloff curve for the tools; brush softness (0..100) flattens it. */
function forgeBrushFalloff(distance, softness) {
    const exponent = 1.0 + Math.min(100, Math.max(0, softness)) / 12.0;
    return Math.pow(1.0 - Math.min(1.0, Math.max(0.0, distance)), exponent);
}

/** How strongly a tool modifies the pixels, driven by the Brush Opacity slider. */
function forgeBrushStrength(opacity) {
    return Math.min(1.0, Math.max(0.0, opacity / 100.0));
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {forgeDeformSamplePoint, forgeDeformDelta, forgeMoveDisplacement, forgeBrushFalloff, forgeBrushStrength, DEFORM_TOOLS};
}


class ForgeCanvas {
    constructor(
        uuid,
        no_upload = false,
        no_scribbles = false,
        contrast_scribbles = false,
        initial_height = 512,
        scribbleColor = "#000000",
        scribbleColorFixed = false,
        scribbleWidth = 20,
        scribbleWidthFixed = false,
        scribbleWidthConsistent = false,
        scribbleAlpha = 100,
        scribbleAlphaFixed = false,
        scribbleSoftness = 0,
        scribbleSoftnessFixed = false,
        tools = false,
    ) {
        this.gradio_config = gradio_config;
        this.uuid = uuid;

        this.no_upload = no_upload;
        this.no_scribbles = no_scribbles;
        this.contrast_scribbles = contrast_scribbles;

        this.img = null;
        this.imgX = 0;
        this.imgY = 0;
        this.orgWidth = 0;
        this.orgHeight = 0;
        this.imgScale = 1.0;
        this.initial_height = initial_height;

        this.dragging = false;
        this.dragged_just_now = false;
        this.drawing = false;
        this.contrast_pattern = null;

        this.scribbleColor = scribbleColor;
        this.scribbleColorFixed = scribbleColorFixed;
        this.scribbleWidth = scribbleWidth;
        this.scribbleWidthFixed = scribbleWidthFixed;
        this.scribbleWidthConsistent = scribbleWidthConsistent;
        this.scribbleAlpha = scribbleAlpha;
        this.scribbleAlphaFixed = scribbleAlphaFixed;
        this.scribbleSoftness = scribbleSoftness;
        this.scribbleSoftnessFixed = scribbleSoftnessFixed;

        this.tools = tools;
        this.active_tool = "brush";
        this.clone_source = null;
        this.clone_offset = null;
        this.clone_stroke_origin = null;
        this.clone_stroke_counter = 0;
        this.deform_stroke_base = null;
        this.deform_last_point = null;
        this.move_displacement = null;
        this.toolHintTimeout_ = null;

        this.history = [];
        this.historyIndex = -1;
        this.maximized = false;
        this.originalState = {};
        this.pointerInsideContainer = false;
        this.temp_canvas = document.createElement("canvas");
        this.temp_draw_points = [];
        this.temp_draw_bg = null;

        this.background_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_background");
        this.foreground_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_foreground");
        this.init();

        this._held_W = false;
        this._held_A = false;
        this._held_S = false;

        this._original_alpha = null;
    }

    init() {
        const self = this;

        const container = document.getElementById(`container_${self.uuid}`);
        const imageContainer = document.getElementById(`imageContainer_${self.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${self.uuid}`);
        const toolbar = document.getElementById(`toolbar_${self.uuid}`);

        const maxButton = document.getElementById(`maxButton_${self.uuid}`);
        const minButton = document.getElementById(`minButton_${self.uuid}`);
        const uploadButton = document.getElementById(`uploadButton_${self.uuid}`);
        const removeButton = document.getElementById(`removeButton_${self.uuid}`);
        const centerButton = document.getElementById(`centerButton_${self.uuid}`);
        const resetButton = document.getElementById(`resetButton_${self.uuid}`);
        const undoButton = document.getElementById(`undoButton_${self.uuid}`);
        const redoButton = document.getElementById(`redoButton_${self.uuid}`);

        const uploadHint = document.getElementById(`uploadHint_${self.uuid}`);
        const scribbleIndicator = document.getElementById(`scribbleIndicator_${self.uuid}`);
        const cloneSourceIndicator = document.getElementById(`cloneSourceIndicator_${self.uuid}`);
        const toolHint = document.getElementById(`toolHint_${self.uuid}`);
        const toolGroup = document.getElementById(`toolGroup_${self.uuid}`);

        minButton.style.display = "none";
        this.maximized = false;

        const scribbleColorBlock = document.getElementById(`scribbleColorBlock_${self.uuid}`);
        if (self.scribbleColorFixed) scribbleColorBlock.style.display = "none";
        const scribbleColor = document.getElementById(`scribbleColor_${self.uuid}`);
        scribbleColor.value = self.scribbleColor;

        const scribbleWidthBlock = document.getElementById(`scribbleWidthBlock_${self.uuid}`);
        if (self.scribbleWidthFixed) scribbleWidthBlock.style.display = "none";
        const scribbleWidth = document.getElementById(`scribbleWidth_${self.uuid}`);
        const scribbleWidthLabel = document.getElementById(`widthLabel_${self.uuid}`);
        scribbleWidth.value = self.scribbleWidth;
        scribbleWidthLabel.textContent = `Brush Width (${self.scribbleWidth})`;

        const scribbleAlphaBlock = document.getElementById(`scribbleAlphaBlock_${self.uuid}`);
        if (self.scribbleAlphaFixed) scribbleAlphaBlock.style.display = "none";
        const scribbleAlpha = document.getElementById(`scribbleAlpha_${self.uuid}`);
        const scribbleAlphaLabel = document.getElementById(`alphaLabel_${self.uuid}`);
        scribbleAlpha.value = self.scribbleAlpha;
        scribbleAlphaLabel.textContent = `Brush Opacity (${self.scribbleAlpha})`;

        const scribbleSoftnessBlock = document.getElementById(`scribbleSoftnessBlock_${self.uuid}`);
        if (self.scribbleSoftnessFixed) scribbleSoftnessBlock.style.display = "none";
        const scribbleSoftness = document.getElementById(`scribbleSoftness_${self.uuid}`);
        const scribbleSoftnessLabel = document.getElementById(`softnessLabel_${self.uuid}`);
        scribbleSoftness.value = self.scribbleSoftness;
        scribbleSoftnessLabel.textContent = `Brush Softness (${self.scribbleSoftness})`;

        const indicatorSize = self.scribbleWidth * 4;
        scribbleIndicator.style.width = `${indicatorSize}px`;
        scribbleIndicator.style.height = `${indicatorSize}px`;

        container.style.height = `${self.initial_height}px`;
        drawingCanvas.width = imageContainer.clientWidth;
        drawingCanvas.height = imageContainer.clientHeight;

        const drawContext = drawingCanvas.getContext("2d", { willReadFrequently: true });
        self.drawingCanvas_ = drawingCanvas;

        self.cloneIndicator_ = cloneSourceIndicator;
        self.toolHint_ = toolHint;
        self.imageContainer_ = imageContainer;

        if (self.tools) {
            self.initTools(toolGroup, toolHint, cloneSourceIndicator);
        }

        if (self.no_scribbles) {
            toolbar.querySelector(".forge-toolbar-box-b").style.display = "none";
            toolbar.removeAttribute("title");
            resetButton.style.display = "none";
            undoButton.style.display = "none";
            redoButton.style.display = "none";
        }

        if (self.no_upload) {
            uploadButton.style.display = "none";
            uploadHint.style.display = "none";
        }

        if (self.contrast_scribbles) {
            const size = 10;
            const tempCanvas = self.temp_canvas;
            tempCanvas.width = size * 2;
            tempCanvas.height = size * 2;
            const tempCtx = tempCanvas.getContext("2d");
            tempCtx.fillStyle = "#ffffff";
            tempCtx.fillRect(0, 0, size, size);
            tempCtx.fillRect(size, size, size, size);
            tempCtx.fillStyle = "#000000";
            tempCtx.fillRect(size, 0, size, size);
            tempCtx.fillRect(0, size, size, size);
            self.contrast_pattern = drawContext.createPattern(tempCanvas, "repeat");
            drawingCanvas.style.opacity = "0.5";
        }

        function resetScribble(e, rect) {
            const indicatorSize = self.scribbleWidth * (self.scribbleWidthConsistent ? 1.0 : self.imgScale) * 4;
            scribbleIndicator.style.width = `${indicatorSize}px`;
            scribbleIndicator.style.height = `${indicatorSize}px`;
            scribbleIndicator.style.left = `${e.clientX - rect.left - indicatorSize / 2}px`;
            scribbleIndicator.style.top = `${e.clientY - rect.top - indicatorSize / 2}px`;
        }

        function endStroke() {
            if (!self.drawing) return;
            self.drawing = false;
            drawingCanvas.style.cursor = "";
            scribbleIndicator.style.display = "none";
            self.deform_stroke_base = null;
            self.deform_last_point = null;

            self.move_displacement = null;

            self.updateToolHint();
            self.saveState();
        }

        const resizeObserver = new ResizeObserver(() => {
            self.adjustInitialPositionAndScale();
            self.drawImage();
        });
        resizeObserver.observe(container);

        document.getElementById(`imageInput_${self.uuid}`).addEventListener("change", (e) => {
            self.handleFileUpload(e.target.files[0]);
        });

        uploadButton.addEventListener("click", () => {
            if (self.no_upload) return;
            document.getElementById(`imageInput_${self.uuid}`).click();
        });

        removeButton.addEventListener("click", () => {
            self.resetImage();
            self.removeImage();
        });

        centerButton.addEventListener("click", () => {
            self.adjustInitialPositionAndScale();
            self.drawImage();
        });

        resetButton.addEventListener("click", () => {
            self.resetImage();
        });

        undoButton.addEventListener("click", () => {
            self.undo();
        });

        redoButton.addEventListener("click", () => {
            self.redo();
        });

        scribbleColor.addEventListener("input", (e) => {
            self.scribbleColor = e.target.value;
            scribbleIndicator.style.borderColor = self.scribbleColor;
        });

        scribbleWidth.addEventListener("input", (e) => {
            self.scribbleWidth = e.target.value;
            scribbleWidthLabel.textContent = `Brush Width (${self.scribbleWidth})`;
            const indicatorSize = self.scribbleWidth * (self.scribbleWidthConsistent ? 1.0 : self.imgScale) * 4;
            scribbleIndicator.style.width = `${indicatorSize}px`;
            scribbleIndicator.style.height = `${indicatorSize}px`;
        });

        scribbleAlpha.addEventListener("input", (e) => {
            self.scribbleAlpha = e.target.value;
            scribbleAlphaLabel.textContent = `Brush Opacity (${self.scribbleAlpha})`;
        });

        scribbleSoftness.addEventListener("input", (e) => {
            self.scribbleSoftness = e.target.value;
            scribbleSoftnessLabel.textContent = `Brush Softness (${self.scribbleSoftness})`;
        });

        drawingCanvas.addEventListener("pointerdown", (e) => {
            if (!self.img || e.button !== 0 || self.no_scribbles) return;

            if (self.tools && self.active_tool === "clone") {
                if (e.ctrlKey) {
                    // like Krita: [Ctrl] + Click sets the clone source
                    e.preventDefault();
                    self.setCloneSource(e);
                    return;
                }
                if (!self.clone_source) {
                    e.preventDefault();
                    self.flashToolHint("Clone: [Ctrl] + Click to pick the clone source first");
                    return;
                }
            }

            e.preventDefault();
            drawingCanvas.setPointerCapture(e.pointerId);
            self.drawing = true;
            drawingCanvas.style.cursor = "crosshair";
            scribbleIndicator.style.display = "none";
            self.temp_draw_points = [];
            self.temp_draw_bg = drawContext.getImageData(0, 0, drawingCanvas.width, drawingCanvas.height);
            self.beginToolStroke(e);
            self.handleDraw(e);
        });

        drawingCanvas.addEventListener("pointermove", (e) => {
            if (self.drawing) self.handleDraw(e);
            if (self.img && !self.drawing && !self.dragging && !self.no_scribbles) {
                const rect = container.getBoundingClientRect();
                resetScribble(e, rect);
                scribbleIndicator.style.display = "inline-block";
            }
        });

        toolbar.addEventListener("pointerdown", (e) => {
            e.stopPropagation();
        });

        drawingCanvas.addEventListener("pointerup", (e) => {
            if (drawingCanvas.hasPointerCapture(e.pointerId)) drawingCanvas.releasePointerCapture(e.pointerId);
            endStroke();
        });

        drawingCanvas.addEventListener("pointercancel", (e) => {
            if (drawingCanvas.hasPointerCapture(e.pointerId)) drawingCanvas.releasePointerCapture(e.pointerId);
            endStroke();
        });

        drawingCanvas.addEventListener("pointerout", (e) => {
            scribbleIndicator.style.display = "none";
            if (!drawingCanvas.hasPointerCapture(e.pointerId)) return;
            endStroke();
        });

        container.addEventListener("pointerdown", (e) => {
            const rect = container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            if (e.button === 2 && self.isInsideImage(x, y)) {
                self.dragging = true;
                self.offsetX = x - self.imgX;
                self.offsetY = y - self.imgY;
                imageContainer.style.cursor = "grabbing";
                drawingCanvas.style.cursor = "grabbing";
                scribbleIndicator.style.display = "none";
            } else if (e.button === 0 && !self.img && !self.no_upload) {
                document.getElementById(`imageInput_${self.uuid}`).click();
            }
        });

        container.addEventListener("pointermove", (e) => {
            if (self.dragging) {
                const rect = container.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const y = e.clientY - rect.top;
                self.imgX = x - self.offsetX;
                self.imgY = y - self.offsetY;
                self.drawImage();
                self.dragged_just_now = true;
            }
        });

        container.addEventListener("pointerup", (e) => {
            if (self.dragging) self.handleDragEnd(e, false);
        });

        container.addEventListener("pointerout", (e) => {
            if (self.dragging) self.handleDragEnd(e, true);
        });

        container.addEventListener("wheel", (e) => {
            if (!self.img) return;
            e.preventDefault();
            const delta = e.deltaY * -0.001;
            let scale = true;

            if (this._held_W) {
                // Width
                scribbleWidth.value = parseInt(scribbleWidth.value) - Math.sign(e.deltaY) * 3;
                updateInput(scribbleWidth);
                const rect = container.getBoundingClientRect();
                resetScribble(e, rect);
                scale = false;
            }
            if (this._held_A) {
                // Alpha (Opacity)
                scribbleAlpha.value = parseInt(scribbleAlpha.value) - Math.sign(e.deltaY) * 5;
                updateInput(scribbleAlpha);
                scale = false;
            }
            if (this._held_S) {
                // Softness
                scribbleSoftness.value = parseInt(scribbleSoftness.value) - Math.sign(e.deltaY) * 5;
                updateInput(scribbleSoftness);
                scale = false;
            }

            if (!scale) return;

            const rect = container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const oldScale = self.imgScale;
            self.imgScale += delta;
            self.imgScale = Math.max(0.1, self.imgScale);
            const newScale = self.imgScale / oldScale;
            self.imgX = x - (x - self.imgX) * newScale;
            self.imgY = y - (y - self.imgY) * newScale;
            self.drawImage();
            self.updateCloneIndicator();
            resetScribble(e, rect);
        });

        container.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            self.dragged_just_now = false;
            return false;
        });

        container.addEventListener("dragleave", () => {
            toolbar.style.opacity = "0";
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
            container.style.cursor = "";
            scribbleIndicator.style.display = "none";
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        for (const e of ["dragenter", "dragover", "dragleave", "drop"]) {
            container.addEventListener(e, preventDefaults, false);
        }

        container.addEventListener("dragenter", () => {
            imageContainer.style.cursor = "copy";
            drawingCanvas.style.cursor = "copy";
        });

        container.addEventListener("dragleave", () => {
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
        });

        container.addEventListener("drop", (e) => {
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) self.handleFileUpload(files[0]);
        });

        container.addEventListener("pointerenter", () => {
            self.pointerInsideContainer = true;
            toolbar.style.opacity = "1";
            if (!self.img && !self.no_upload) container.style.cursor = "pointer";
        });

        container.addEventListener("pointerleave", () => {
            self.pointerInsideContainer = false;
            toolbar.style.opacity = "0";
        });

        document.addEventListener("paste", (e) => {
            if (self.pointerInsideContainer) self.handlePaste(e);
        });

        document.addEventListener("keydown", (e) => {
            if (!self.pointerInsideContainer) return;
            if (e.shiftKey && self.active_tool === "brush") {
                e.preventDefault();
                if (this._original_alpha === null) this._original_alpha = scribbleAlpha.value;
                scribbleAlpha.value = 0.0;
                updateInput(scribbleAlpha);
                scribbleIndicator.style.border = "2px dotted";
                return;
            }
            if (e.ctrlKey && e.key === "z") {
                e.preventDefault();
                this.undo();
            }
            if (e.ctrlKey && e.key === "y") {
                e.preventDefault();
                this.redo();
            }
            if (e.ctrlKey && e.key === "x") {
                e.preventDefault();
                this.resetImage();
            }
            if (e.key === "e") {
                scribbleColor.click();
            }
            if (e.key === "r") {
                centerButton.click();
            }
            if (e.key === "f") {
                if (maxButton.style.display === "none") minButton.click();
                else maxButton.click();
            }

            if (e.key === "w") this._held_W = true;
            if (e.key === "a") this._held_A = true;
            if (e.key === "s") this._held_S = true;
        });

        document.addEventListener("keyup", () => {
            this._held_W = false;
            this._held_A = false;
            this._held_S = false;

            if (this._original_alpha !== null) {
                scribbleAlpha.value = this._original_alpha;
                this._original_alpha = null;
                updateInput(scribbleAlpha);
                scribbleIndicator.style.border = "1px solid";
            }
        });

        maxButton.addEventListener("click", () => {
            self.maximize();
        });

        minButton.addEventListener("click", () => {
            self.minimize();
        });

        self.updateUndoRedoButtons();

        self.background_gradio_bind.listen((value) => {
            self.loadImage(value);
        });

        self.foreground_gradio_bind.listen((value) => {
            self.loadDrawing(value);
        });
    }

    // ------------------------------------------------------------------
    // tools (only created for canvases that opted into the extra tools)
    // ------------------------------------------------------------------

    initTools(toolGroup, toolHint, cloneSourceIndicator) {
        const self = this;
        self.toolButtons_ = {};

        if (toolGroup) {
            toolGroup.style.display = "inline-flex";
            toolGroup.querySelectorAll(".forge-tool-btn").forEach((button) => {
                const tool = button.dataset.tool;
                self.toolButtons_[tool] = button;
                button.addEventListener("click", () => {
                    self.setTool(tool);
                });
            });
        }

        self.updateCloneIndicator();
        self.updateToolHint();
    }

    setTool(tool) {
        if (!this.tools) return;
        if (!["brush", "clone", "move", "grow", "shrink"].includes(tool)) return;

        this.active_tool = tool;
        this.drawing = false;
        this.deform_stroke_base = null;
        this.deform_last_point = null;
        this.move_displacement = null;

        for (const [name, button] of Object.entries(this.toolButtons_ || {})) {
            button.classList.toggle("forge-tool-active", name === tool);
        }

        const canvas = this.drawingCanvas_;
        if (canvas) canvas.style.cursor = "";

        this.updateCloneIndicator();
        this.updateToolHint();
    }

    updateToolHint() {
        const hint = this.toolHint_;
        if (!hint) return;

        const hints = {
            clone: this.clone_source
                ? "Clone: Ctrl + Click to set a new source"
                : "Clone: Ctrl + Click to set the clone source",
            move: "Distort Move: drag to push the pixels",
            grow: "Distort Grow: drag to bubble up the pixels",
            shrink: "Distort Shrink: drag to pinch the pixels",
        };

        const text = hints[this.active_tool];
        if (!text) {
            hint.style.display = "none";
            hint.textContent = "";
            return;
        }

        hint.textContent = text;
        hint.style.display = "block";
    }

    flashToolHint(text, timeout = 2200) {
        const hint = this.toolHint_;
        if (!hint) return;
        hint.textContent = text;
        hint.style.display = "block";
        clearTimeout(this.toolHintTimeout_);
        this.toolHintTimeout_ = setTimeout(() => {
            this.updateToolHint();
        }, timeout);
    }

    getBrushRadius() {
        // same size as the visual brush indicator, in canvas pixels
        return (this.scribbleWidth / (this.scribbleWidthConsistent ? this.imgScale : 1.0)) * 2;
    }

    getBrushStrength() {
        // Brush Opacity drives the strength of the deform / clone tools
        return forgeBrushStrength(this.scribbleAlpha);
    }

    canvasPointToContainer(point) {
        return { x: this.imgX + point[0] * this.imgScale, y: this.imgY + point[1] * this.imgScale };
    }

    eventToImagePoint(e) {
        const canvas = this.drawingCanvas_;
        const rect = canvas.getBoundingClientRect();
        return { x: (e.clientX - rect.left) / this.imgScale, y: (e.clientY - rect.top) / this.imgScale };
    }

    updateCloneIndicator() {
        const indicator = this.cloneIndicator_;
        if (!indicator) return;

        if (!this.tools || this.active_tool !== "clone" || !this.clone_source || !this.img) {
            indicator.style.display = "none";
            return;
        }

        const size = Math.max(8, this.getBrushRadius() * 2 * this.imgScale);
        const position = this.canvasPointToContainer(this.clone_source);

        indicator.style.width = `${size}px`;
        indicator.style.height = `${size}px`;
        indicator.style.left = `${position.x - size / 2}px`;
        indicator.style.top = `${position.y - size / 2}px`;
        indicator.style.display = "block";

        const cross = indicator.querySelector(".forge-clone-source-cross");
        if (cross) {
            const crossSize = Math.max(5, Math.min(11, size / 4));
            cross.style.width = `${crossSize}px`;
            cross.style.height = `${crossSize}px`;
        }
    }

    setCloneSource(e) {
        const point = this.eventToImagePoint(e);
        this.clone_source = [point.x, point.y];
        this.clone_offset = null;
        this.updateCloneIndicator();
        this.updateToolHint();
    }

    beginToolStroke(e) {
        if (!this.tools) return;

        const point = this.eventToImagePoint(e);

        if (this.active_tool === "clone") {
            if (!this.clone_offset) {
                this.clone_offset = [point.x - this.clone_source[0], point.y - this.clone_source[1]];
            }
            this.clone_stroke_origin = [point.x, point.y];
            this.clone_stroke_counter = 0;
            return;
        }

        if (this.active_tool === "move" || this.active_tool === "grow" || this.active_tool === "shrink") {
            this.deform_stroke_base = this.captureStrokeBase();
            this.deform_last_point = point;

            if (this.active_tool === "move") {
                // one entry per touched canvas pixel: the accumulated displacement of the stroke,
                // which keeps the pixels moving with the cursor instead of being resampled again
                this.move_displacement = new Map();
            }
        }
    }

    captureStrokeBase() {
        // The clone/deform tools always work on the pixels from the beginning of the stroke.
        // Like Krita's "clone from all visible layers", the visible image is sampled, while the
        // resulting pixels are written into the drawing layer (only inside the current brush).
        const canvas = this.drawingCanvas_;

        if (!this.composite_canvas_) {
            this.composite_canvas_ = document.createElement("canvas");
            this.composite_ctx_ = this.composite_canvas_.getContext("2d", { willReadFrequently: true });
        }

        const compositeCanvas = this.composite_canvas_;
        const compositeCtx = this.composite_ctx_;

        if (compositeCanvas.width !== canvas.width || compositeCanvas.height !== canvas.height) {
            compositeCanvas.width = canvas.width;
            compositeCanvas.height = canvas.height;
        }

        compositeCtx.clearRect(0, 0, compositeCanvas.width, compositeCanvas.height);

        const image = document.getElementById(`image_${this.uuid}`);
        if (this.img && image) {
            compositeCtx.drawImage(image, 0, 0, compositeCanvas.width, compositeCanvas.height);
        }

        compositeCtx.drawImage(canvas, 0, 0);

        return compositeCtx.getImageData(0, 0, compositeCanvas.width, compositeCanvas.height);
    }

    deformAt(e) {
        const canvas = this.drawingCanvas_;
        const ctx = canvas.getContext("2d");
        const base = this.deform_stroke_base || this.captureStrokeBase();
        const point = this.eventToImagePoint(e);
        const radius = Math.max(2, this.getBrushRadius());
        const strength = this.getBrushStrength();
        const tool = this.active_tool;

        if (strength <= 0) {
            this.deform_last_point = point;
            return;
        }

        const aperture = radius + 1;

        const bounds = {
            x0: Math.max(0, Math.floor(point.x - aperture)),
            y0: Math.max(0, Math.floor(point.y - aperture)),
            x1: Math.min(canvas.width, Math.ceil(point.x + aperture)),
            y1: Math.min(canvas.height, Math.ceil(point.y + aperture)),
        };

        if (bounds.x1 <= bounds.x0 || bounds.y1 <= bounds.y0) return;

        const width = bounds.x1 - bounds.x0;
        const height = bounds.y1 - bounds.y0;
        const baseWidth = canvas.width;
        const baseHeight = canvas.height;
        const composite = base.data;
        const offset = this.clone_offset || [0, 0];

        let dx = 0;
        let dy = 0;
        if (tool === "move" && this.deform_last_point) {
            dx = point.x - this.deform_last_point.x;
            dy = point.y - this.deform_last_point.y;
        }

        const isMove = tool === "move";
        // Move, Grow and Shrink all move pixels instead of blending copies of them, so they use
        // the same per-pixel displacement map and always sample the snapshot of the stroke start
        const isDisplace = isMove || tool === "grow" || tool === "shrink";
        if (isDisplace && !this.move_displacement) this.move_displacement = new Map();
        const displacement = isDisplace ? this.move_displacement : null;

        // collect the new pixel values for the area under the brush
        const overlay = ctx.createImageData(width, height);
        const overlayData = overlay.data;
        // "touched" only counts the pixels that are written into the drawing layer
        let touched = false;
        // "filled" counts the pixels written by the clone/deform blending below
        let filled = false;
        // "moved" counts the pixels written by the displacement tools
        let moved = false;
        // the displacement tools also have to write transparent pixels, see below
        const writeMask = isDisplace ? new Uint8Array(width * height) : null;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const px = bounds.x0 + x;
                const py = bounds.y0 + y;
                const localX = px - point.x;
                const localY = py - point.y;
                const distance = Math.sqrt(localX * localX + localY * localY) / radius;

                // never paint outside of the brush, just like a Krita deform dab
                if (distance > 1.0) continue;

                // softness controls how quickly the effect fades towards the edge of the brush
                const weight = forgeBrushFalloff(distance, this.scribbleSoftness);
                if (weight <= 0.001) continue;

                const currentIndex = (py * baseWidth + px) * 4;
                const currentAlpha = composite[currentIndex + 3] / 255;

                const outIndex = (y * width + x) * 4;
                // Brush Opacity limits the strength of a single dab, exactly like the opacity of
                // a Krita deform/clone dab: the edges of the brush fade out instead of leaving a
                // hard ring where the content starts to move
                const alpha = weight * strength;

                let sourceRed;
                let sourceGreen;
                let sourceBlue;
                let sourceAlpha;

                // keyed by the absolute pixel position: the sampled area follows the cursor, so a
                // brush-local index would point at a different pixel on every dab
                const cell = py * baseWidth + px;

                if (isDisplace) {
                    // Distort Move/Grow/Shrink work like the liquify brushes of Krita: every dab
                    // adds a displacement to the pixels under it and the result is always sampled
                    // from the snapshot taken at the start of the stroke. Accumulating the
                    // displacement (instead of alpha blending a shifted copy of the layer) is what
                    // keeps a long stroke from leaving halos: the content is moved, never stacked.
                    const previous = displacement.get(cell);

                    const [dabX, dabY] = isMove
                        ? [forgeMoveDisplacement(0, dx, weight, strength), forgeMoveDisplacement(0, dy, weight, strength)]
                        : forgeDeformDelta(tool, px, py, point.x, point.y, weight, strength);

                    let accumulatedX = (previous ? previous.dx : 0) + dabX;
                    let accumulatedY = (previous ? previous.dy : 0) + dabY;

                    // a pixel never samples further away than one brush radius, otherwise a long
                    // stroke would drag content from arbitrarily far away into the brush
                    const length = Math.sqrt(accumulatedX * accumulatedX + accumulatedY * accumulatedY);
                    if (length > radius) {
                        accumulatedX *= radius / length;
                        accumulatedY *= radius / length;
                    }

                    // the brush edge falls off to weight 0, so the moved content merges into the
                    // untouched surroundings without a hard seam
                    if (accumulatedX === 0 && accumulatedY === 0) continue;

                    const sourceX = px - accumulatedX;
                    const sourceY = py - accumulatedY;

                    // the content that was under the brush replaces whatever the pixel shows, so
                    // the result is a translation of the pixels instead of a translucent overlay
                    bilinearSample(composite, baseWidth, baseHeight, sourceX, sourceY, overlayData, outIndex);
                    displacement.set(cell, { dx: accumulatedX, dy: accumulatedY });
                    // transparent sources must be written as well, otherwise the content the
                    // move vacated would stay behind
                    writeMask[y * width + x] = 1;
                    moved = true;

                    continue;
                } else {
                    const [srcX, srcY] = forgeDeformSamplePoint(tool, px, py, point.x, point.y, weight, strength, offset);
                    const sampleX = Math.round(srcX);
                    const sampleY = Math.round(srcY);

                    // samples outside of the canvas are treated as transparent
                    if (sampleX < 0 || sampleY < 0 || sampleX >= baseWidth || sampleY >= baseHeight) continue;

                    const sourceIndex = (sampleY * baseWidth + sampleX) * 4;
                    sourceRed = composite[sourceIndex] / 255;
                    sourceGreen = composite[sourceIndex + 1] / 255;
                    sourceBlue = composite[sourceIndex + 2] / 255;
                    sourceAlpha = composite[sourceIndex + 3] / 255;
                }

                const outAlpha = sourceAlpha * alpha + currentAlpha * (1.0 - alpha);

                if (outAlpha <= 0.001) continue;

                const currentRed = composite[currentIndex] / 255;
                const currentGreen = composite[currentIndex + 1] / 255;
                const currentBlue = composite[currentIndex + 2] / 255;

                const sources = [sourceRed, sourceGreen, sourceBlue];
                const currents = [currentRed, currentGreen, currentBlue];

                for (let channel = 0; channel < 3; channel++) {
                    const blended = (sources[channel] * sourceAlpha * alpha + currents[channel] * currentAlpha * (1.0 - alpha)) / outAlpha;
                    overlayData[outIndex + channel] = Math.round(Math.min(1.0, blended) * 255);
                }
                overlayData[outIndex + 3] = Math.round(outAlpha * 255);
                filled = true;
            }
        }

        if (!touched && !filled && !moved) return;

        // write the touched pixels into the drawing layer (replacing the old ones)
        const existing = ctx.getImageData(bounds.x0, bounds.y0, width, height);
        const existingData = existing.data;
        for (let i = 3; i < overlayData.length; i += 4) {
            if (overlayData[i] <= 0 && !(writeMask && writeMask[(i - 3) / 4])) continue;
            existingData[i - 3] = overlayData[i - 3];
            existingData[i - 2] = overlayData[i - 2];
            existingData[i - 1] = overlayData[i - 1];
            existingData[i] = overlayData[i];
        }

        ctx.putImageData(existing, bounds.x0, bounds.y0);

        if (this.contrast_scribbles) {
            this.applyContrastPattern(bounds);
        }

        this.deform_last_point = point;
    }

    applyContrastPattern(bounds) {
        const canvas = this.drawingCanvas_;
        const ctx = canvas.getContext("2d");
        const data = ctx.getImageData(bounds.x0, bounds.y0, bounds.x1 - bounds.x0, bounds.y1 - bounds.y0);
        const pixels = data.data;
        for (let i = 0; i < pixels.length; i += 4) {
            if (pixels[i + 3] > 0) {
                pixels[i] = 0;
                pixels[i + 1] = 0;
                pixels[i + 2] = 0;
                pixels[i + 3] = 255;
            }
        }
        ctx.putImageData(data, bounds.x0, bounds.y0);
    }

    handleDraw(e) {
        const canvas = this.drawingCanvas_;
        const ctx = canvas.getContext("2d");
        const rect = canvas.getBoundingClientRect();
        const x = (e.clientX - rect.left) / this.imgScale;
        const y = (e.clientY - rect.top) / this.imgScale;

        if (this.tools && this.active_tool !== "brush") {
            this.deformAt(e);
            return;
        }

        this.temp_draw_points.push([x, y]);
        ctx.putImageData(this.temp_draw_bg, 0, 0);
        ctx.beginPath();
        ctx.moveTo(this.temp_draw_points[0][0], this.temp_draw_points[0][1]);
        if (this.temp_draw_points.length === 1) ctx.arc(x, y, 1, 0, Math.PI * 2);

        for (let i = 1; i < this.temp_draw_points.length; i++) {
            ctx.lineTo(this.temp_draw_points[i][0], this.temp_draw_points[i][1]);
        }

        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = (this.scribbleWidth / (this.scribbleWidthConsistent ? this.imgScale : 1.0)) * 4;

        if (this.scribbleAlpha <= 0) {
            ctx.globalCompositeOperation = "destination-out";
            ctx.globalAlpha = 1.0;
            ctx.stroke();
            return;
        }

        ctx.globalCompositeOperation = "source-over";

        if (this.contrast_scribbles) {
            ctx.strokeStyle = this.contrast_pattern;
            ctx.stroke();
            return;
        }

        ctx.strokeStyle = this.scribbleColor;

        canvas.style.opacity = 1.0;
        let drawingAlpha = this.scribbleAlpha;

        if (this.scribbleAlphaFixed) {
            canvas.style.opacity = this.scribbleAlpha / 100.0;
            drawingAlpha = 100.0;
        }

        if (this.scribbleSoftness <= 0) {
            ctx.save();
            ctx.globalCompositeOperation = "destination-out";
            ctx.globalAlpha = 1.0;
            ctx.stroke();
            ctx.restore();

            ctx.globalCompositeOperation = "source-over";
            ctx.globalAlpha = drawingAlpha / 100.0;
            ctx.stroke();
            return;
        }

        const innerWidth = ctx.lineWidth * (1 - this.scribbleSoftness / 96);
        const outerWidth = ctx.lineWidth * (1 + this.scribbleSoftness / 96);
        const steps = Math.round(5 + this.scribbleSoftness / 5);
        const stepWidth = (outerWidth - innerWidth) / (steps - 1);

        ctx.globalAlpha = 1.0 - Math.pow(1.0 - Math.min(drawingAlpha / 100, 0.95), 1.0 / steps);

        for (let i = 0; i < steps; i++) {
            ctx.lineWidth = innerWidth + stepWidth * i;
            ctx.stroke();
        }
    }

    handleFileUpload(file) {
        if (file && !this.no_upload) {
            const reader = new FileReader();
            reader.onload = (e) => {
                this.loadImage(e.target.result);
            };
            reader.readAsDataURL(file);
        }
    }

    handlePaste(e) {
        const items = e.clipboardData.items;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (item.type.indexOf("image") !== -1) {
                const file = item.getAsFile();
                this.handleFileUpload(file);
                break;
            }
        }
    }

    loadImage(base64) {
        if (typeof this.gradio_config !== "undefined") {
            if (!this.gradio_config.version.startsWith("4.")) return;
        } else {
            return;
        }

        const image = new Image();
        image.onload = () => {
            this.img = base64;
            this.orgWidth = image.width;
            this.orgHeight = image.height;
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            if (canvas.width !== image.width || canvas.height !== image.height) {
                canvas.width = image.width;
                canvas.height = image.height;
            }
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.updateBackgroundImageData();
            this.saveState();
            this.updateUndoRedoButtons();
            document.getElementById(`imageInput_${this.uuid}`).value = null;
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "none";
        };

        if (base64) {
            image.src = base64;
        } else {
            this.img = null;
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            canvas.width = 1;
            canvas.height = 1;
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.saveState();
            this.updateUndoRedoButtons();
        }
    }

    loadDrawing(base64) {
        const image = new Image();
        image.onload = () => {
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(image, 0, 0);
            this.saveState();
        };
        if (base64) {
            image.src = base64;
        } else {
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            this.saveState();
        }
    }

    isInsideImage(x, y) {
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        return x > this.imgX && x < this.imgX + scaledWidth && y > this.imgY && y < this.imgY + scaledHeight;
    }

    drawImage() {
        const image = document.getElementById(`image_${this.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        if (this.img) {
            const scaledWidth = this.orgWidth * this.imgScale;
            const scaledHeight = this.orgHeight * this.imgScale;
            image.src = this.img;
            image.style.width = `${scaledWidth}px`;
            image.style.height = `${scaledHeight}px`;
            image.style.left = `${this.imgX}px`;
            image.style.top = `${this.imgY}px`;
            image.style.display = "block";
            drawingCanvas.style.width = `${scaledWidth}px`;
            drawingCanvas.style.height = `${scaledHeight}px`;
            drawingCanvas.style.left = `${this.imgX}px`;
            drawingCanvas.style.top = `${this.imgY}px`;
        } else {
            image.src = "";
            image.style.display = "none";
        }

        if (this.tools) this.updateCloneIndicator();
    }

    adjustInitialPositionAndScale() {
        const container = document.getElementById(`container_${this.uuid}`);
        const containerWidth = container.clientWidth - 20;
        const containerHeight = container.clientHeight - 20;
        const scaleX = containerWidth / this.orgWidth;
        const scaleY = containerHeight / this.orgHeight;
        this.imgScale = Math.min(scaleX, scaleY);
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        this.imgX = (container.clientWidth - scaledWidth) / 2;
        this.imgY = (container.clientHeight - scaledHeight) / 2;
    }

    resetImage() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        this.adjustInitialPositionAndScale();
        this.drawImage();
        this.saveState();
    }

    removeImage() {
        this.img = null;
        const image = document.getElementById(`image_${this.uuid}`);
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        image.src = "";
        image.style.width = "0";
        image.style.height = "0";
        this.saveState();
        if (!this.no_upload) {
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "inline-block";
        }
        this.loadImage(null);
    }

    saveState() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        this.history = this.history.slice(0, this.historyIndex + 1);
        this.history.push(imageData);
        this.historyIndex++;
        if (this.history.length > HISTORY_LIMIT) {
            this.history.shift();
            this.historyIndex--;
        }
        this.updateUndoRedoButtons();
        this.updateDrawingData();
    }

    undo() {
        if (this.historyIndex > 0) {
            this.historyIndex--;
            this.restoreState();
            this.updateUndoRedoButtons();
        }
    }

    redo() {
        if (this.historyIndex < this.history.length - 1) {
            this.historyIndex++;
            this.restoreState();
            this.updateUndoRedoButtons();
        }
    }

    restoreState() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        const imageData = this.history[this.historyIndex];
        ctx.putImageData(imageData, 0, 0);
        this.updateDrawingData();
    }

    updateUndoRedoButtons() {
        const undoButton = document.getElementById(`undoButton_${this.uuid}`);
        const redoButton = document.getElementById(`redoButton_${this.uuid}`);
        undoButton.disabled = this.historyIndex <= 0;
        redoButton.disabled = this.historyIndex >= this.history.length - 1;
        undoButton.style.opacity = undoButton.disabled ? "0.5" : "1";
        redoButton.style.opacity = redoButton.disabled ? "0.5" : "1";
    }

    updateBackgroundImageData() {
        if (!this.img) {
            this.background_gradio_bind.set_value("");
            return;
        }
        const image = document.getElementById(`image_${this.uuid}`);
        const tempCanvas = this.temp_canvas;
        const tempCtx = tempCanvas.getContext("2d");
        tempCanvas.width = this.orgWidth;
        tempCanvas.height = this.orgHeight;
        tempCtx.drawImage(image, 0, 0, this.orgWidth, this.orgHeight);
        const dataUrl = tempCanvas.toDataURL("image/png");
        this.background_gradio_bind.set_value(dataUrl);
    }

    updateDrawingData() {
        if (!this.img) {
            this.foreground_gradio_bind.set_value("");
            return;
        }
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const dataUrl = canvas.toDataURL("image/png");
        this.foreground_gradio_bind.set_value(dataUrl);
    }

    maximize() {
        if (this.maximized) return;
        const container = document.getElementById(`container_${this.uuid}`);
        const maxButton = document.getElementById(`maxButton_${this.uuid}`);
        const minButton = document.getElementById(`minButton_${this.uuid}`);

        this.originalState = {
            width: container.style.width,
            height: container.style.height,
            top: container.style.top,
            left: container.style.left,
            position: container.style.position,
            zIndex: container.style.zIndex,
        };

        container.style.width = "100vw";
        container.style.height = "100vh";
        container.style.top = "0";
        container.style.left = "0";
        container.style.position = "fixed";
        container.style.zIndex = "1000";
        maxButton.style.display = "none";
        minButton.style.display = "inline-block";
        this.maximized = true;
    }

    minimize() {
        if (!this.maximized) return;
        const container = document.getElementById(`container_${this.uuid}`);
        const maxButton = document.getElementById(`maxButton_${this.uuid}`);
        const minButton = document.getElementById(`minButton_${this.uuid}`);

        container.style.width = this.originalState.width;
        container.style.height = this.originalState.height;
        container.style.top = this.originalState.top;
        container.style.left = this.originalState.left;
        container.style.position = this.originalState.position;
        container.style.zIndex = this.originalState.zIndex;
        maxButton.style.display = "inline-block";
        minButton.style.display = "none";
        this.maximized = false;
    }

    handleDragEnd(e, isPointerOut) {
        const image = document.getElementById(`image_${this.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        this.dragging = false;
        image.style.cursor = "grab";
        drawingCanvas.style.cursor = "grab";
    }
}

const True = true;
const False = false;
