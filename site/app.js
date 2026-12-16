// The demo page. Asks /v1/ask/stream and shows which filings were read and cited.
// While the API is asleep, the example questions show answers recorded from the real
// pipeline (examples.json, written by scripts/record_examples.py).

const $ = (id) => document.getElementById(id);
const ITEMS = { 1: "Business", "1A": "Risk factors", 7: "Management’s discussion" };
const CITATION = /\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]/g;

const state = { filings: new Map(), names: new Map(), live: false, busy: false, requestId: null };
const key = (ticker, year) => `${ticker}-${year}`;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// --- The ledger ---

function drawLedger(companies) {
  const years = companies[0].filings.map((f) => f.year);
  for (const year of years) $("years").append(el("th", { scope: "col", textContent: year }));
  for (const c of companies) {
    state.names.set(c.ticker, c.name);
    const row = el("tr", {}, el("th", { scope: "row", textContent: c.name }));
    for (const f of c.filings) {
      const end = new Date(`${f.period_end}T00:00:00Z`);
      const text = end.toLocaleDateString("en-US", { month: "short", year: "numeric", timeZone: "UTC" });
      const link = el("a", { href: f.url, target: "_blank", rel: "noopener", textContent: text });
      const cell = el("td", {}, link);
      link.setAttribute("aria-label", `${c.name}, fiscal ${f.year}, year ended ${text}`);
      state.filings.set(key(c.ticker, f.year), { ...f, cell, link, label: link.getAttribute("aria-label") });
      row.append(cell);
    }
    $("companies").append(row);
  }
}

function markLedger(passages = [], cited = []) {
  for (const f of state.filings.values()) {
    f.cell.className = "";
    f.link.setAttribute("aria-label", f.label);
  }
  for (const p of passages) {
    const f = state.filings.get(key(p.ticker, p.fiscal_year));
    if (!f) continue;
    if (cited.includes(p.n)) f.cell.className = "cited";
    else if (!f.cell.className) f.cell.className = "read";
    f.link.setAttribute("aria-label", `${f.label} (${f.cell.className})`);
  }
}

// --- The answer ---

function numbersIn(marker) {
  const out = [];
  for (const part of marker.slice(1, -1).split(",")) {
    const [from, to = from] = part.split(/[–-]/).map((x) => parseInt(x, 10));
    for (let n = from; n <= to && out.length < 20; n++) out.push(n);
  }
  return out;
}

// [2] becomes a link to source 2. Text is only ever added as text, never as HTML.
function showText(text, valid) {
  const nodes = [];
  let last = 0;
  for (const m of text.matchAll(CITATION)) {
    const numbers = numbersIn(m[0]).filter((n) => valid.has(n));
    if (!numbers.length) continue;
    nodes.push(text.slice(last, m.index));
    for (const n of numbers) {
      const link = el("a", { href: `#source-${n}`, textContent: n });
      link.setAttribute("aria-label", `Source ${n}`);
      nodes.push(link);
    }
    last = m.index + m[0].length;
  }
  $("answer").replaceChildren(...nodes, text.slice(last));
}

// Opens the filing at the quoted sentence, highlighted, in browsers that support text
// fragments. Elsewhere, or if the sentence isn't found, it opens at the top.
function filingLink(f, quote) {
  if (!quote) return f.url;
  const text = quote.replace(/[\s.;:,]+$/, "");
  return `${f.url}#:~:text=${encodeURIComponent(text).replace(/-/g, "%2D")}`;
}

// The sentence or table row behind a citation, copied from the filing by the server.
function excerpt(e) {
  if (e.quote) {
    return el("blockquote", {}, e.before ? `${e.before} ` : "", el("mark", { textContent: e.quote }), e.after ? ` ${e.after}` : "");
  }
  const row = (cells, cell) => el("tr", {}, ...cells.map((c) => el(cell, { textContent: c })));
  const marked = row(e.row, "td");
  marked.className = "marked";
  return el("div", { className: "scroll", tabIndex: 0 },
    el("table", {}, el("thead", {}, ...e.heading.map((h) => row(h, "th"))), el("tbody", {}, marked)));
}

function sourceRow(p) {
  const f = state.filings.get(key(p.ticker, p.fiscal_year));
  const title = `${state.names.get(p.ticker) ?? p.ticker}, fiscal ${p.fiscal_year}`;
  const excerpts = p.excerpts ?? [];
  const href = f && filingLink(f, excerpts.find((e) => e.quote)?.quote);
  const name = f ? el("a", { href, target: "_blank", rel: "noopener", textContent: title }) : title;
  const section = p.item ? `Item ${p.item}, ${ITEMS[p.item] ?? ""}`.replace(/, $/, "") : "";
  const where = [section, p.heading].filter(Boolean).join(": ");
  return el("li", { id: `source-${p.n}` },
    el("span", { className: "n", textContent: p.n }),
    el("div", {}, name, el("span", { className: "where", textContent: where }), ...excerpts.map(excerpt)));
}

function showSources(passages, cited) {
  const used = passages.filter((p) => cited.includes(p.n));
  const rest = passages.filter((p) => !cited.includes(p.n));
  $("cited").replaceChildren(...used.map(sourceRow));
  $("read").replaceChildren(...rest.map(sourceRow));
  $("sources").querySelector("h3").hidden = !used.length;
  $("also").hidden = !rest.length;
  $("also").querySelector("summary").textContent =
    `${rest.length} ${used.length ? "more " : ""}passage${rest.length === 1 ? "" : "s"} read${used.length ? " but not cited" : ""}`;
  $("sources").hidden = !passages.length;
}

const REFUSALS = {
  no_passages: "No filing here covers that. The collection holds fiscal years 2023 to 2025 for the ten companies listed.",
  uncited: "It wrote an answer but couldn’t tie it to a filing, so the answer was withheld.",
};
const REFUSAL = "It read the closest passages and none of them contains the answer, so it didn’t guess.";

function showFinal(answer, note) {
  const passages = answer.passages ?? [];
  const cited = answer.refused ? [] : answer.cited ?? [];
  $("progress").textContent = "";
  $("answer").classList.toggle("refused", answer.refused);
  showText(answer.text, new Set(passages.map((p) => p.n)));
  if (answer.refused) explain(REFUSALS[answer.reason] ?? REFUSAL);
  showSources(passages, cited);
  markLedger(passages, cited);
  $("meta").textContent = note;
  $("meta").hidden = !note;
}

function explain(text, isError = false) {
  $("explain").textContent = text;
  $("explain").classList.toggle("error", isError);
  $("explain").hidden = false;
}

function start(question) {
  $("result").hidden = false;
  $("asked").textContent = question;
  $("answer").replaceChildren();
  $("answer").classList.remove("refused");
  for (const id of ["explain", "sources", "meta", "feedback"]) $(id).hidden = true;
  $("thanks").textContent = "";
  for (const b of $("feedback").querySelectorAll("button")) {
    b.disabled = false;
    b.removeAttribute("aria-pressed");
  }
  markLedger();
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  $("result").scrollIntoView({ block: "nearest", behavior: still ? "auto" : "smooth" });
}

function fail(message) {
  $("progress").textContent = "";
  $("answer").replaceChildren();
  $("sources").hidden = true;
  markLedger();
  explain(message, true);
}

// --- Asking ---

async function* serverEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (event && data) yield [event, JSON.parse(data)];
    }
  }
}

async function refusedRequest(response) {
  const seconds = parseInt(response.headers.get("Retry-After"), 10) || 60;
  const detail = await response.json().then((b) => b.detail, () => "");
  if (response.status === 429 && String(detail).includes("daily")) {
    const reset = new Date(Date.now() + (seconds + 59) * 1000); // rounded up to the minute
    const at = reset.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    return `The demo has used up its questions for today. New questions work again after ${at}. Questions someone has already asked still work.`;
  }
  if (response.status === 429) return `That was a lot of questions at once. Ask again in ${seconds} seconds.`;
  if (response.status === 422) return "Questions need between 3 and 1,000 characters.";
  return "The demo isn’t responding right now. Try again in a few minutes.";
}

async function ask(question) {
  if (state.busy) return;
  setBusy(true);
  start(question);
  $("progress").textContent = "Searching the filings";
  const started = performance.now();
  let finished = false;
  try {
    const response = await fetch("/v1/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) return fail(await refusedRequest(response));

    let text = "";
    let cached = false;
    let valid = new Set();
    for await (const [event, data] of serverEvents(response)) {
      if (event === "meta") {
        state.requestId = data.request_id;
        cached = data.cached;
      } else if (event === "sources") {
        valid = new Set(data.passages.map((p) => p.n));
        markLedger(data.passages);
        const n = data.passages.length;
        if (n) $("progress").textContent = `Reading ${n} passage${n === 1 ? "" : "s"}`;
      } else if (event === "delta") {
        $("progress").textContent = "";
        text += data.text;
        showText(text, valid);
      } else if (event === "done") {
        finished = true;
        const seconds = ((performance.now() - started) / 1000).toFixed(1);
        showFinal(data, cached ? "Someone asked this before, so the saved answer is shown." : `Answered in ${seconds} seconds.`);
        $("feedback").hidden = false;
      } else if (event === "error") {
        finished = true;
        fail("The answer was interrupted. Ask again.");
      }
    }
    if (!finished) fail("The answer was interrupted. Ask again.");
  } catch (error) {
    console.error(error);
    if (!finished) fail("The connection dropped. Check your network and ask again.");
  } finally {
    setBusy(false);
  }
}

function showRecorded(example) {
  start(example.question);
  const day = new Date(`${example.recorded_on}T00:00:00Z`)
    .toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" });
  showFinal(example.answer, `Recorded from the live system on ${day}.`);
}

function setBusy(busy) {
  state.busy = busy;
  $("result").setAttribute("aria-busy", busy);
  refreshControls();
}

function refreshControls() {
  $("submit").disabled = !state.live || state.busy;
  $("question").disabled = !state.live;
  for (const b of $("examples").querySelectorAll("button")) {
    b.disabled = state.busy || !(state.live || b.example.answer);
  }
}

function drawExamples(examples) {
  for (const example of examples) {
    const button = el("button", { type: "button", textContent: example.question });
    button.example = example;
    button.addEventListener("click", () => {
      if (!state.live) return showRecorded(example);
      $("question").value = example.question;
      ask(example.question);
    });
    const item = el("li", {}, button);
    if (example.note) item.append(" ", el("small", { textContent: `(${example.note})` }));
    $("examples").append(item);
  }
}

// Asleep, /readyz is not routed to the API and the page's own storage answers instead.
async function isLive() {
  try {
    const response = await fetch("/readyz", { cache: "no-store" });
    return response.ok && (await response.json()).status === "ready";
  } catch {
    return false;
  }
}

$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (question.length >= 3) ask(question);
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("ask").requestSubmit();
  }
});
$("answer").addEventListener("click", (e) => {
  const link = e.target.closest("a");
  if (!link) return;
  e.preventDefault(); // keeps the address bar clean and works for every click
  const row = document.querySelector(link.hash);
  row?.closest("details")?.setAttribute("open", "");
  row?.scrollIntoView({ block: "nearest" });
  row?.querySelector("a")?.focus({ preventScroll: true });
  row?.classList.add("flash");
  setTimeout(() => row?.classList.remove("flash"), 1500);
});
$("feedback").addEventListener("click", async (e) => {
  const button = e.target.closest("button");
  if (!button) return;
  const buttons = $("feedback").querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  const sent = await fetch("/v1/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request_id: state.requestId, rating: Number(button.dataset.rating) }),
  }).then((r) => r.ok, () => false);
  if (sent) button.setAttribute("aria-pressed", "true");
  else buttons.forEach((b) => (b.disabled = false));
  $("thanks").textContent = sent ? "Thanks, saved." : "That didn’t save. Try again.";
});

async function main() {
  const load = (name) => fetch(name).then((r) => r.json());
  const [companies, examples, live] = await Promise.all([load("filings.json"), load("examples.json"), isLive()]);
  state.live = live;
  drawLedger(companies);
  drawExamples(examples);
  refreshControls();
  if (!live) {
    const recorded = examples.some((e) => e.answer);
    document.querySelector(".examples").hidden = !recorded;
    $("status").textContent = recorded
      ? "The live demo is switched off at the moment to save cost. The questions below show answers recorded from it."
      : "The live demo is switched off at the moment to save cost. The filings are still linked here.";
    $("status").hidden = false;
    $("examples-title").textContent = "Recorded questions";
  }
}
main();
