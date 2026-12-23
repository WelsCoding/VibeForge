// A full size 'lightbox' preview modal shown when left clicking on gallery previews
function closeModal() {
    gradioApp().getElementById("lightboxModal").style.display = "none";
}

function showModal(event) {
    const source = event.target || event.srcElement;
    const modalImage = gradioApp().getElementById("modalImage");
    const modalToggleLivePreviewBtn = gradioApp().getElementById("modal_toggle_live_preview");
    modalToggleLivePreviewBtn.innerHTML = opts.js_live_preview_in_modal_lightbox ? "&#x1F5C7;" : "&#x1F5C6;";
    const lb = gradioApp().getElementById("lightboxModal");
    modalImage.src = source.src;
    if (modalImage.style.display === "none") {
        lb.style.setProperty("background-image", "url(" + source.src + ")");
    }
    lb.style.display = "flex";
    lb.focus();
    updateModalCounter();

    const tabTxt2Img = gradioApp().getElementById("tab_txt2img");
    const tabImg2Img = gradioApp().getElementById("tab_img2img");
    // show the save button in modal only on txt2img or img2img tabs
    if (tabTxt2Img.style.display != "none" || tabImg2Img.style.display != "none") {
        gradioApp().getElementById("modal_save").style.display = "inline";
    } else {
        gradioApp().getElementById("modal_save").style.display = "none";
    }
    event.stopPropagation();
}

// For the txt2img/img2img galleries: whether each item is a generated image, as opposed to a grid, mask, detected map, etc.
const galleryGenerated = {};

function setGalleryInfo(tabname, generationInfo) {
    try {
        galleryGenerated[tabname] = JSON.parse(generationInfo).gallery_generated;
    } catch (e) {
        delete galleryGenerated[tabname];
    }
    updateModalCounter();
}

// Shows "x/y" for the displayed image. Counts what is actually in the gallery, never the requested batch count.
// Empty when the displayed image is not one of the generated images (e.g. a grid or a live preview).
function updateModalCounter(index = selected_gallery_index()) {
    const counter = gradioApp().getElementById("modalCounter");
    const modalImage = gradioApp().getElementById("modalImage");
    if (!counter || !modalImage) return;

    const buttons = all_gallery_buttons();
    const isDisplayed = (button) => button?.children[0]?.src === modalImage.src;
    // the selection may lag behind the displayed image
    if (!isDisplayed(buttons[index])) index = buttons.findIndex(isDisplayed);

    const tabname = buttons[0]?.closest(".gradio-gallery")?.id.replace("_gallery", "");
    let generated = galleryGenerated[tabname];
    // no info about these images (e.g. Extras tab): all of them count
    if (generated?.length !== buttons.length) generated = buttons.map(() => true);

    const text = generated[index]
        ? `${generated.slice(0, index + 1).filter(Boolean).length}/${generated.filter(Boolean).length}`
        : "";
    // only touch the DOM on change, as this is called from a mutation observer
    if (counter.textContent !== text) counter.textContent = text;
}

function negmod(n, m) {
    return ((n % m) + m) % m;
}

function updateOnBackgroundChange() {
    const modalImage = gradioApp().getElementById("modalImage");
    if (modalImage && modalImage.offsetParent) {
        let currentButton = selected_gallery_button();
        let preview = gradioApp().querySelectorAll(".livePreview > img");
        if (opts.js_live_preview_in_modal_lightbox && preview.length > 0) {
            // show preview image if available
            modalImage.src = preview[preview.length - 1].src;
        } else if (currentButton?.children?.length > 0 && modalImage.src != currentButton.children[0].src) {
            modalImage.src = currentButton.children[0].src;
            if (modalImage.style.display === "none") {
                const modal = gradioApp().getElementById("lightboxModal");
                modal.style.setProperty("background-image", `url(${modalImage.src})`);
            }
        }
        updateModalCounter();
    }
}

function modalImageSwitch(offset) {
    let galleryButtons = all_gallery_buttons();

    if (galleryButtons.length > 1) {
        let result = selected_gallery_index();

        if (result != -1) {
            const nextIndex = negmod(result + offset, galleryButtons.length);
            let nextButton = galleryButtons[nextIndex];
            nextButton.click();
            const modalImage = gradioApp().getElementById("modalImage");
            const modal = gradioApp().getElementById("lightboxModal");
            modalImage.src = nextButton.children[0].src;
            if (modalImage.style.display === "none") {
                modal.style.setProperty("background-image", `url(${modalImage.src})`);
            }
            updateModalCounter(nextIndex);
            setTimeout(function () {
                modal.focus();
            }, 10);
        }
    }
}

// Snapshot the displayed image, not merely a possibly stale gallery selection.
function workspaceQuickSaveArgs(gallery) {
    const folder = gradioApp().querySelector("#workspace_folder textarea, #workspace_folder input")?.value || "";
    const image = gradioApp().getElementById("modalImage");
    const selected = selected_gallery_button();
    const matches = selected?.querySelector("img")?.src === image?.src;
    return [gallery, folder, matches ? selected_gallery_index() : -1];
}

function saveImage() {
    const modal = gradioApp().getElementById("lightboxModal");
    if (!modal || modal.style.display === "none") return;
    const folder = gradioApp().querySelector("#workspace_folder textarea, #workspace_folder input")?.value.trim();
    if (!folder) {
        console.warn("Workspace quick-save skipped: no workspace folder selected.");
    }
    for (const tab of ["txt2img", "img2img"]) {
        if (gradioApp().getElementById(`tab_${tab}`).style.display !== "none") {
            gradioApp().getElementById(`${tab}_workspace_save`).click();
            return;
        }
    }
}

function modalSaveImage(event) {
    saveImage();
    event.stopPropagation();
}

function modalNextImage(event) {
    modalImageSwitch(1);
    event.stopPropagation();
}

function modalPrevImage(event) {
    modalImageSwitch(-1);
    event.stopPropagation();
}

function modalKeyHandler(event) {
    switch (event.key) {
        case "s":
        case "S":
            if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
            event.preventDefault();
            event.stopPropagation();
            saveImage();
            break;
        case "ArrowLeft":
            modalPrevImage(event);
            break;
        case "ArrowRight":
            modalNextImage(event);
            break;
        case "Escape":
            closeModal();
            break;
    }
}

function setupImageForLightbox(e) {
    if (e.dataset.modded) {
        return;
    }

    e.dataset.modded = true;
    e.style.cursor = "pointer";
    e.style.userSelect = "none";

    e.addEventListener(
        "mousedown",
        function (evt) {
            if (evt.button == 1) {
                open(evt.target.src);
                evt.preventDefault();
                return;
            }
        },
        true,
    );

    e.addEventListener(
        "click",
        function (evt) {
            if (!opts.js_modal_lightbox || evt.button != 0) return;

            modalZoomSet(gradioApp().getElementById("modalImage"), opts.js_modal_lightbox_initially_zoomed);
            evt.preventDefault();
            showModal(evt);
        },
        true,
    );
}

function modalZoomSet(modalImage, enable) {
    if (modalImage) modalImage.classList.toggle("modalImageFullscreen", !!enable);
}

function modalZoomToggle(event) {
    let modalImage = gradioApp().getElementById("modalImage");
    modalZoomSet(modalImage, !modalImage.classList.contains("modalImageFullscreen"));
    event.stopPropagation();
}

function modalLivePreviewToggle(event) {
    const modalToggleLivePreview = gradioApp().getElementById("modal_toggle_live_preview");
    opts.js_live_preview_in_modal_lightbox = !opts.js_live_preview_in_modal_lightbox;
    modalToggleLivePreview.innerHTML = opts.js_live_preview_in_modal_lightbox ? "&#x1F5C7;" : "&#x1F5C6;";
    event.stopPropagation();
}

function modalTileImageToggle(event) {
    const modalImage = gradioApp().getElementById("modalImage");
    const modal = gradioApp().getElementById("lightboxModal");
    const isTiling = modalImage.style.display === "none";
    if (isTiling) {
        modalImage.style.display = "block";
        modal.style.setProperty("background-image", "none");
    } else {
        modalImage.style.display = "none";
        modal.style.setProperty("background-image", `url(${modalImage.src})`);
    }

    event.stopPropagation();
}

onAfterUiUpdate(function () {
    let fullImg_preview = gradioApp().querySelectorAll(
        ".gradio-gallery > button > button > img, .gradio-gallery > .livePreview",
    );
    if (fullImg_preview != null) {
        fullImg_preview.forEach(setupImageForLightbox);
    }
    updateOnBackgroundChange();
});

document.addEventListener("DOMContentLoaded", function () {
    //const modalFragment = document.createDocumentFragment();
    const modal = document.createElement("div");
    modal.onclick = closeModal;
    modal.id = "lightboxModal";
    modal.tabIndex = 0;
    modal.addEventListener("keydown", modalKeyHandler, true);

    const modalControls = document.createElement("div");
    modalControls.className = "modalControls gradio-container";
    modal.append(modalControls);

    const modalZoom = document.createElement("span");
    modalZoom.className = "modalZoom cursor";
    modalZoom.innerHTML = "&#10529;";
    modalZoom.addEventListener("click", modalZoomToggle, true);
    modalZoom.title = "Toggle zoomed view";
    modalControls.appendChild(modalZoom);

    const modalTileImage = document.createElement("span");
    modalTileImage.className = "modalTileImage cursor";
    modalTileImage.innerHTML = "&#8862;";
    modalTileImage.addEventListener("click", modalTileImageToggle, true);
    modalTileImage.title = "Preview tiling";
    modalControls.appendChild(modalTileImage);

    const modalSave = document.createElement("span");
    modalSave.className = "modalSave cursor";
    modalSave.id = "modal_save";
    modalSave.innerHTML = "&#x1F5AB;";
    modalSave.addEventListener("click", modalSaveImage, true);
    modalSave.title = "Quick-save current image to workspace (S)";
    modalControls.appendChild(modalSave);

    const modalToggleLivePreview = document.createElement("span");
    modalToggleLivePreview.className = "modalToggleLivePreview cursor";
    modalToggleLivePreview.id = "modal_toggle_live_preview";
    modalToggleLivePreview.innerHTML = "&#x1F5C6;";
    modalToggleLivePreview.onclick = modalLivePreviewToggle;
    modalToggleLivePreview.title = "Toggle live preview";
    modalControls.appendChild(modalToggleLivePreview);

    const modalCounter = document.createElement("div");
    modalCounter.id = "modalCounter";
    modalControls.appendChild(modalCounter);

    const modalClose = document.createElement("span");
    modalClose.className = "modalClose cursor";
    modalClose.innerHTML = "&times;";
    modalClose.onclick = closeModal;
    modalClose.title = "Close image viewer";
    modalControls.appendChild(modalClose);

    const modalImage = document.createElement("img");
    modalImage.id = "modalImage";
    modalImage.onclick = closeModal;
    modalImage.tabIndex = 0;
    modalImage.addEventListener("keydown", modalKeyHandler, true);
    modal.appendChild(modalImage);

    const modalPrev = document.createElement("a");
    modalPrev.className = "modalPrev";
    modalPrev.innerHTML = "&#10094;";
    modalPrev.tabIndex = 0;
    modalPrev.addEventListener("click", modalPrevImage, true);
    modalPrev.addEventListener("keydown", modalKeyHandler, true);
    modal.appendChild(modalPrev);

    const modalNext = document.createElement("a");
    modalNext.className = "modalNext";
    modalNext.innerHTML = "&#10095;";
    modalNext.tabIndex = 0;
    modalNext.addEventListener("click", modalNextImage, true);
    modalNext.addEventListener("keydown", modalKeyHandler, true);

    modal.appendChild(modalNext);

    try {
        gradioApp().appendChild(modal);
    } catch (e) {
        gradioApp().body.appendChild(modal);
    }

    document.body.appendChild(modal);
});
