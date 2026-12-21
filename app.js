// Dedilha web demo: open a MusicXML score, finger it in the browser and engrave the result.
//
// Python (Pyodide) reads the score, computes the network's features, decodes the fingering with
// the ergonomic rules and writes it into the MusicXML, reusing dedilha.py unchanged; the network
// itself runs in ONNX Runtime Web; Verovio engraves the fingered score.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const VEROVIO = "https://cdn.jsdelivr.net/npm/verovio@6.5.0/dist/";
// The dedilha package and config.json are copies kept in dedilha/, so that all code the page
// runs comes from this repository. model.onnx is loaded from dedilha/ when present (see
// sync-model.sh) and from the model's Hugging Face repository otherwise, and is accepted only if
// its SHA-256 matches.
const MODEL = "dedilha/";
const MODEL_URLS = [`${MODEL}model.onnx`, "https://huggingface.co/Mapalmeira/dedilha/resolve/main/model.onnx"];
const MODEL_SHA256 = "b3872e3db146dccd6771ed5d9c9e2aeda8516f5fe9c6f406505cfb525841bfb1";
const SUGGESTED_ID = "#dedilha-suggested-"; // score.SUGGESTED_ID: notes fingered by Dedilha

const $ = (id) => document.getElementById(id);
const TITLE = document.title;
const status = $("status");

let tools = null; // {web, network, toolkit} once loaded
let file = null; // {name, data} of the open score
let hands = null; // [right part id, left part id] chosen by the user, or null
let result = null; // the last result of web.process

// ------------------------------------------------------------------------------ loading

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
  return response;
}

async function sha256(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// Hugging Face serves model.onnx through a redirect that browsers may not cache, so the page
// keeps the file itself, under a key named after its hash; a new model gets a new key.
const MODEL_CACHE = "dedilha-model";
const MODEL_KEY = `${MODEL}${MODEL_SHA256}.onnx`;

async function modelCache() {
  return globalThis.caches ? caches.open(MODEL_CACHE).catch(() => null) : null; // none in some private modes
}

async function keptModel() {
  const cache = await modelCache();
  return (cache && (await cache.match(MODEL_KEY))) || null;
}

// The kept copy, or else the first source that serves model.onnx; either is rejected unless its
// hash is MODEL_SHA256.
async function fetchModel() {
  const kept = await (await keptModel())?.arrayBuffer();
  if (kept && (await sha256(kept)) === MODEL_SHA256) return kept;
  for (const url of MODEL_URLS) {
    const response = await fetch(url).catch(() => null);
    if (!response || !response.ok) continue;
    const buffer = await response.arrayBuffer();
    if ((await sha256(buffer)) !== MODEL_SHA256) throw new Error(`${url}: unexpected model file (SHA-256 mismatch)`);
    const cache = await modelCache();
    if (cache) {
      for (const old of await cache.keys()) await cache.delete(old);
      await cache.put(MODEL_KEY, new Response(buffer.slice(0))).catch(() => {}); // e.g. storage full
    }
    return buffer;
  }
  throw new Error("model.onnx could not be downloaded");
}

async function loadPython() {
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy"]);
  // the parts of the dedilha package that the page uses (MIDI, and with it mido, is not needed),
  // and the page's own modules, all into /home/pyodide
  const sources = ["dedilha/__init__.py", "dedilha/model.py", "dedilha/formats/__init__.py",
    "dedilha/formats/musicxml.py", "python/score.py", "python/web.py"];
  py.FS.mkdirTree("/home/pyodide/dedilha/formats");
  for (const path of sources) {
    const target = path.startsWith("python/") ? path.slice("python/".length) : path;
    py.FS.writeFile(`/home/pyodide/${target}`, await (await fetchOk(path)).text());
  }
  py.runPython(`
import sys, types
sys.path.insert(0, "/home/pyodide")
# dedilha/model.py imports onnxruntime for its Dedilha class, which the demo does not use: the network
# runs in ONNX Runtime Web instead
sys.modules.setdefault("onnxruntime", types.ModuleType("onnxruntime"))
`);
  return py.pyimport("web");
}

async function loadNetwork() {
  const ort = await import(`${ORT}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = ORT;
  const [config, session] = await Promise.all([
    fetchOk(`${MODEL}config.json`).then((r) => r.json()),
    fetchModel().then((model) => ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] })),
  ]);

  // Called from Python with one window of features, a flat int64 NumPy array (n * 8); returns
  // the finger probabilities as a Float32Array (n * 5).
  async function run(array) {
    const buffer = array.getBuffer("i64"); // copy now: Pyodide releases the array on return
    const features = buffer.data.slice();
    buffer.release();
    const input = new ort.Tensor("int64", features, [1, features.length / 8, 8]);
    const output = await session.run({ [session.inputNames[0]]: input });
    return output[session.outputNames[0]].data;
  }
  return { config, run };
}

async function loadToolkit() {
  const [{ default: createModule }, { VerovioToolkit }] = await Promise.all([
    import(`${VEROVIO}verovio-module.mjs`),
    import(`${VEROVIO}verovio.mjs`),
  ]);
  return new VerovioToolkit(await createModule());
}

const loading = (async () => {
  const size = (await keptModel()) ? "" : " (about 60 MB on the first visit)";
  status.textContent = `Loading Python, the model and the score engraver${size}…`;
  const [web, network, toolkit] = await Promise.all([loadPython(), loadNetwork(), loadToolkit()]);
  tools = { web, network, toolkit };
  if (!file) status.textContent = "Ready. Open a MusicXML score.";
})();
loading.catch((error) => fail(`Dedilha could not load: ${error.message}`));

// ------------------------------------------------------------------------------ fingering

function fail(message) {
  $("score").replaceChildren();
  status.textContent = message;
  status.classList.add("error");
}

function setBusy(busy) {
  document.body.classList.toggle("busy", busy);
  const outputs = [$("download"), $("print")];
  for (const el of [$("file"), $("replace"), ...outputs]) el.disabled = busy;
  if (!busy) for (const el of outputs) el.disabled = !result || !!result.error;
}

async function openFile(chosen) {
  file = { name: chosen.name, data: new Uint8Array(await chosen.arrayBuffer()) };
  hands = null;
  $("hands").hidden = true;
  await finger();
}

async function finger() {
  if (!file) return;
  status.classList.remove("error");
  result = null;
  document.body.classList.remove("printable");
  setBusy(true);
  try {
    if (!tools) {
      status.textContent = "Still loading Dedilha; your score will be fingered as soon as it is ready…";
      await loading;
    }
    status.textContent = `Fingering ${file.name}…`;
    const started = performance.now();
    const proxy = await tools.web.process(
      file.data, tools.network.run, tools.network.config, $("replace").checked,
      hands ? hands[0] : null, hands ? hands[1] : null,
    );
    result = proxy.toJs({ dict_converter: Object.fromEntries });
    proxy.destroy();
    if (result.parts) {
      askHands(result.parts);
      fail(`${file.name}: ${result.error}.`);
      return;
    }
    if (result.error) {
      fail(`${file.name}: ${result.error}.`);
      return;
    }
    render();
    document.body.classList.add("printable");
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    status.replaceChildren(...summary(result, seconds));
  } catch (error) {
    console.error(error);
    fail(`${file.name}: ${error.message}`);
  } finally {
    setBusy(false);
  }
}

// The status after fingering, which also tells the colours of the fingers apart.
function summary(r, seconds) {
  const n = (x) => x.toLocaleString("en");
  const orange = document.createElement("span");
  orange.className = "suggested";
  orange.textContent = "orange";
  const kept = r.kept ? `, and ${n(r.kept)} kept from the score, in black` : "";
  return [`${file.name}: ${n(r.notes)} notes; ${n(r.suggested)} fingers suggested, in `, orange, `${kept} (${seconds} s).`];
}

function askHands(parts) {
  for (const [select, index] of [[$("right-part"), 0], [$("left-part"), 1]]) {
    select.replaceChildren(...parts.map(([id, name]) => new Option(`${name} (${id})`, id)));
    select.selectedIndex = Math.min(index, parts.length - 1);
  }
  $("hands").hidden = false;
}

// ------------------------------------------------------------------------------ engraving

// Engrave the fingered score into `container`, one <svg> per page, and return the pages. The
// fingers Dedilha suggested get the class "suggested": Verovio keeps the id of each fingering's
// note, and score.py gives those notes ids starting with SUGGESTED_ID.
function engrave(container, options) {
  const toolkit = tools.toolkit;
  toolkit.setOptions({ breaks: "auto", ...options });
  toolkit.loadData(result.display);
  const pages = [];
  for (let page = 1; page <= toolkit.getPageCount(); page++) pages.push(toolkit.renderToSVG(page));
  container.innerHTML = pages.join("");
  for (const fing of container.querySelectorAll("g.fing")) {
    if (toolkit.getElementAttr(fing.id).startid?.startsWith(SUGGESTED_ID)) fing.classList.add("suggested");
  }
  return [...container.querySelectorAll(":scope > svg")];
}

// The score on the page: one long page as wide as the window.
function render() {
  const container = $("score");
  const zoom = container.clientWidth < 700 ? 30 : 40;
  engrave(container, {
    scale: zoom,
    pageWidth: Math.round((container.clientWidth * 100) / zoom),
    pageHeight: 60000,
    adjustPageHeight: true,
    footer: "none",
    pageMarginTop: 50, pageMarginBottom: 50, pageMarginLeft: 50, pageMarginRight: 50, // reset after printing
    svgViewBox: false,
    svgTextAsPaths: false,
  });
}

// The score for printing, engraved on pages when the browser prints (the print button or Ctrl+P),
// so that the user chooses the paper and can save a PDF. The browser does not tell the page the
// paper size, so the pages have the proportions of the printable area of Letter paper, the shortest
// common size, and the print rules in style.css scale each one to fit the paper.
// The score on screen is set aside meanwhile: its glyph definitions share their ids with those of
// the printed pages, and Firefox would draw the printed glyphs from the hidden copy, that is, not at all.
let onScreen = null;

function engravePrint() {
  if (!result || result.error || !tools) return;
  onScreen = document.createDocumentFragment();
  onScreen.append(...$("score").childNodes);
  engrave($("pages"), {
    scale: 100, pageWidth: 1920, pageHeight: 2550, adjustPageHeight: false, footer: "auto", svgViewBox: true,
    pageMarginTop: 0, pageMarginBottom: 0, pageMarginLeft: 0, pageMarginRight: 0, svgTextAsPaths: false,
  });
  for (const page of $("pages").children) inlineGlyphs(page);
  document.title = `${baseName()}.fingered`; // the default name of a saved PDF
}

// Verovio draws each glyph (noteheads, clefs, accidentals…) once in <defs> and places it with
// <use>, which Firefox does not print; so the printed pages get a copy of each glyph instead.
function inlineGlyphs(page) {
  const XLINK = "http://www.w3.org/1999/xlink";
  for (const use of page.querySelectorAll("use")) {
    const href = use.getAttribute("href") || use.getAttributeNS(XLINK, "href") || "";
    const glyph = href.startsWith("#") && page.querySelector(`[id="${CSS.escape(href.slice(1))}"]`);
    if (!glyph) continue;
    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const x = use.getAttribute("x") || 0, y = use.getAttribute("y") || 0;
    group.setAttribute("transform", `translate(${x}, ${y}) ${use.getAttribute("transform") || ""}`);
    for (const name of ["class", "fill", "color"]) if (use.hasAttribute(name)) group.setAttribute(name, use.getAttribute(name));
    const copy = glyph.cloneNode(true);
    copy.removeAttribute("id");
    group.append(copy);
    use.replaceWith(group);
  }
}

window.addEventListener("beforeprint", engravePrint);
window.addEventListener("afterprint", () => {
  $("pages").replaceChildren();
  if (onScreen) $("score").append(onScreen);
  onScreen = null;
  document.title = TITLE;
});

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => result && !result.error && render(), 250);
});

// ------------------------------------------------------------------------------ controls

$("file").addEventListener("change", (event) => {
  if (event.target.files.length) openFile(event.target.files[0]);
  event.target.value = ""; // so that choosing the same file again reloads it
});

$("replace").addEventListener("change", () => finger());

$("hands").addEventListener("submit", (event) => {
  event.preventDefault();
  hands = [$("right-part").value, $("left-part").value];
  if (hands[0] === hands[1]) {
    fail("Choose a different part for each hand.");
    return;
  }
  $("hands").hidden = true;
  finger();
});

function baseName() {
  return file.name.replace(/\.(musicxml|xml|mxl)$/i, "");
}

$("print").addEventListener("click", () => window.print());

$("download").addEventListener("click", () => {
  const blob = new Blob([result.download], { type: "application/vnd.recordare.musicxml+xml" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = baseName() + ".fingered.musicxml";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
});
