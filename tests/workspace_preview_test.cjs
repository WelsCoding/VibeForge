const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
let clicked = [];
const images = [{src: 'http://preview/file=red.png'}, {src: 'http://preview/file=blue.png'}];
let index = 0;
const modalImage = {src: images[0].src, style: {}};
const elements = {
    lightboxModal: {style: {display: 'flex'}, focus() {}},
    modalImage,
    tab_txt2img: {style: {display: 'block'}},
    tab_img2img: {style: {display: 'none'}},
    txt2img_workspace_save: {click() {clicked.push(context.workspaceQuickSaveArgs(['red', 'blue']));}},
    img2img_workspace_save: {click() {clicked.push('img2img');}},
};
const folderListeners = {};
const folder = {
    value: '/workspace',
    addEventListener(name, fn) { folderListeners[name] = fn; },
    dispatchEvent() { folderListeners.input?.(); },
};
const storedValues = new Map();
const afterUpdateCallbacks = [];
const buttons = images.map((img, i) => ({children: [img], querySelector: () => img, click() {index = i;}}));
const context = {
    console, setTimeout: fn => fn(),
    document: {addEventListener() {}},
    Event: class {},
    localStorage: {
        getItem: key => storedValues.get(key) ?? null,
        setItem: (key, value) => storedValues.set(key, value),
    },
    onAfterUiUpdate(callback) { afterUpdateCallbacks.push(callback); },
    gradioApp: () => ({getElementById: id => elements[id], querySelector: () => folder}),
    selected_gallery_button: () => buttons[index],
    selected_gallery_index: () => index,
    all_gallery_buttons: () => buttons,
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('javascript/imageviewer.js', 'utf8'), context);
const event = key => ({key, stopPropagation() {this.stopped = true;}, preventDefault() {}});
context.modalSaveImage(event());
assert.equal(clicked[0][2], 0);
context.modalKeyHandler(event('ArrowRight'));
assert.equal(modalImage.src, images[1].src);
const key = event('S');
context.modalKeyHandler(key);
assert.equal(clicked[1][2], 1);
assert.equal(key.stopped, true); // prevents duplicate handling on ancestor modal
context.modalKeyHandler(event('ArrowLeft'));
context.modalKeyHandler(event('s'));
assert.equal(clicked[2][2], 0);
modalImage.src = 'http://preview/file=live-preview.png';
assert.equal(context.workspaceQuickSaveArgs([])[2], -1); // never save a different image
const count = clicked.length;
context.modalKeyHandler({...event('s'), ctrlKey: true});
context.modalKeyHandler({...event('s'), repeat: true});
assert.equal(clicked.length, count);
elements.lightboxModal.style.display = 'none';
context.saveImage();
assert.equal(clicked.length, count);

// The workspace path is saved as typed and restored into a fresh UI instance.
afterUpdateCallbacks[0]();
folderListeners.input();
assert.equal(storedValues.get('forge_workspace_folder'), '/workspace');
const restoredInput = {
    value: '',
    addEventListener(name, fn) { this[`on${name}`] = fn; },
    dispatchEvent() { this.oninput?.(); },
};
const restoredCallbacks = [];
const restoredContext = {
    console,
    document: {addEventListener() {}},
    Event: class {},
    localStorage: context.localStorage,
    onAfterUiUpdate(callback) { restoredCallbacks.push(callback); },
    gradioApp: () => ({querySelector: () => restoredInput}),
};
vm.createContext(restoredContext);
vm.runInContext(fs.readFileSync('javascript/imageviewer.js', 'utf8'), restoredContext);
restoredCallbacks[0]();
assert.equal(restoredInput.value, '/workspace');
console.log('Preview navigation, quick-save, and workspace path persistence: passed');
