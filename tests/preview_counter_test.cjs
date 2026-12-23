const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

let index = 0;
let buttons = [];
const modalImage = {src: '', style: {}, offsetParent: {}};
const elements = {
    lightboxModal: {style: {display: 'flex'}, focus() {}},
    modalImage,
    modalCounter: {textContent: ''},
};
const context = {
    console, opts: {}, setTimeout: fn => fn(),
    document: {addEventListener() {}},
    onAfterUiUpdate() {},
    gradioApp: () => ({getElementById: id => elements[id], querySelectorAll: () => []}),
    selected_gallery_button: () => buttons[index] ?? null,
    selected_gallery_index: () => index,
    all_gallery_buttons: () => buttons,
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('javascript/imageviewer.js', 'utf8'), context);

function gallery(tabname, names, generated) {
    buttons = names.map((name, i) => ({
        children: [{src: `http://preview/file=${name}.png`}],
        closest: () => ({id: `${tabname}_gallery`}),
        click() { index = i; },
    }));
    index = 0;
    modalImage.src = buttons[0].children[0].src;
    context.setGalleryInfo(tabname, generated ? JSON.stringify({gallery_generated: generated}) : '');
}
const counter = () => elements.modalCounter.textContent;
const next = () => { context.modalImageSwitch(1); return counter(); };

// 20 images without a grid; the third one shows 3/20; wraps around
gallery('txt2img', [...Array(20).keys()], Array(20).fill(true));
assert.equal(counter(), '1/20');
next();
assert.equal(next(), '3/20');
context.modalImageSwitch(-3);
assert.equal(counter(), '20/20');

// stopped early: the total is what is in the gallery; the grid does not count
gallery('txt2img', ['grid', 'a', 'b', 'c'], [false, true, true, true]);
assert.deepEqual([counter(), next(), next(), next(), next()], ['', '1/3', '2/3', '3/3', '']);

// masks in between and a detected map at the end
gallery('img2img', ['a', 'maskA', 'b', 'maskB', 'map'], [true, false, true, false, false]);
assert.deepEqual([counter(), next(), next(), next(), next()], ['1/2', '', '2/2', '', '']);

// the counter follows the displayed image, not a selection that is ahead of it
gallery('txt2img', ['a', 'b', 'c'], [true, true, true]);
index = 2;
context.updateModalCounter();
assert.equal(counter(), '1/3');

// live preview is not part of the batch
modalImage.src = 'data:image/png;base64,AAAA';
context.updateModalCounter();
assert.equal(counter(), '');

// no info, e.g. Extras tab: count everything
gallery('extras', ['a', 'b']);
assert.deepEqual([counter(), next()], ['1/2', '2/2']);

// nothing generated
buttons = [];
context.updateModalCounter();
assert.equal(counter(), '');
console.log('Preview counter: passed');
