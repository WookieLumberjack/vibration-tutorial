// The notes' widgets (#950 B8): loads vib-widgets' WebAssembly once, then mounts each figure marked
// data-widget="name" from ./name.js in place of its static SVG. Anything that fails leaves the static figure.
import init, * as rust from "./vib_widgets.js";

const marked = [...document.querySelectorAll("svg[data-widget]")];
if (marked.length) {
  try {
    await init();
    document.documentElement.dataset.widgets = rust.version();
    for (const figure of marked) {
      try {
        const { mount } = await import(`./${figure.dataset.widget}.js`);
        mount(figure, rust);
      } catch (e) {
        console.warn(`widget ${figure.dataset.widget}:`, e);
      }
    }
  } catch (e) {
    console.warn("the notes' widgets didn't load; the static figures stay", e);
  }
}
