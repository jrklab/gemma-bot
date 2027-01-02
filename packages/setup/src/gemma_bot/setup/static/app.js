"use strict";
/* The setup page. Text from the computer (port names, errors) only ever goes in as text, never as HTML. */

const TOKEN = document.querySelector('meta[name="setup-token"]').content;
const STEPS = {
  computer: ["Check this computer", "Memory and disk"],
  models: ["Download Gemma 4", "Runs in the background"],
  board: ["Print the calibration sheet", "Printer, ruler, glue"],
  connect: ["Connect the arm", "Power and USB"],
  motors: ["Check the motors", "All six, each in its place"],
  camera: ["Find the wrist camera", "Pick its picture"],
  gemma: ["Start Gemma", "And ask it something"],
  robot: ["Start the arm", "Its motors hold; nothing moves yet"],
  calibrate: ["Calibrate", "The arm moves by itself, 6 to 9 min"],
  pick: ["First pick", "One brick, up and down"],
  place: ["Pick and place", "A brick into a bowl"],
};
const ORDER = Object.keys(STEPS);
let state = null;
let current = null;
let visit = 0; // goes up at every step change: an old step's timers see it and stop

const main = document.getElementById("main");

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "onclick") e.addEventListener("click", v);
    else if (k in e && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter((k) => k !== null && k !== undefined));
  return e;
}
const say = (kind, text) => el("p", { className: `say ${kind}`, role: kind === "bad" ? "alert" : "status" }, text);
const gb = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;

async function call(path, body) {
  const get = body === undefined;
  let r;
  try {
    r = await fetch(path, get ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Setup-Token": TOKEN },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The setup program isn't answering. Is its Terminal window still open? Start it again there, then reload this page.");
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the numbers above: one is missing or isn't a number.");
  return data;
}

/* A button that runs something: off while it runs, its error shown in `out`. */
function button(text, run, out, cls = "btn main") {
  const b = el("button", { className: cls, type: "button" }, text);
  b.addEventListener("click", async () => {
    b.disabled = true;
    out.replaceChildren();
    try { await run(); } catch (e) { out.replaceChildren(say("bad", e.message)); } finally { b.disabled = false; }
  });
  return b;
}

function drawNav() {
  const ol = document.getElementById("steps");
  const focused = document.activeElement?.dataset?.step;
  ol.replaceChildren(...ORDER.map((id, i) => {
    const p = state.passed[id];
    let sub = p ? p.summary : STEPS[id][1];
    const d = state.download;
    if (id === "models" && d.state === "running" && d.total) sub = `${Math.floor((100 * d.done) / d.total)}% downloaded`;
    const b = el("button", { type: "button", onclick: () => show(id) },
      el("span", { className: "mark" }, p ? "✓" : String(i + 1)),
      el("span", {}, STEPS[id][0], el("span", { className: "sub" }, sub)));
    b.dataset.step = id;
    if (id === current) b.setAttribute("aria-current", "step");
    return el("li", { className: p ? "passed" : "" }, b);
  }));
  if (focused) ol.querySelector(`[data-step="${focused}"]`)?.focus();
}

/* STOP, and what the arm is doing: shown whenever its program runs, whatever the step. */
let robot = null;
async function lookAtRobot() {
  try { robot = await call("/api/robot"); } catch { return robot; } // STOP stays as it was
  const t = robot.task;
  document.getElementById("stopbar").hidden = !robot.up;
  document.getElementById("doing").textContent = t.state === "running" ? `The arm is moving${t.stage ? ` (${t.stage})` : ""}. Keep clear. Esc also stops it.` : "The arm isn't moving by itself.";
  return robot;
}
async function stopArm() {
  const doing = document.getElementById("doing");
  doing.textContent = "Stopping…";
  try { await call("/api/robot/stop", {}); await lookAtRobot(); } catch (e) { doing.textContent = `${e.message} If the arm is still moving, switch off its power.`; }
}
document.getElementById("stop").addEventListener("click", stopArm);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && robot?.up) stopArm(); });
setInterval(lookAtRobot, 1000);

/* After a step passes: what happened, and the way on. */
function passedBox(id) {
  const next = ORDER.slice(ORDER.indexOf(id) + 1).find((s) => !state.passed[s]) || ORDER.find((s) => !state.passed[s]);
  return el("div", {}, say("ok", `✓ ${state.passed[id].summary}`),
    next ? el("button", { className: "btn main", type: "button", onclick: () => show(next) }, `Next: ${STEPS[next][0]}`)
      : el("button", { className: "btn main", type: "button", onclick: () => show("done") }, "All checks passed: what's next"));
}

async function refresh() { state = await call("/api/state"); drawNav(); }

function show(id) {
  if (current === "motors" && id !== "motors") call("/api/motors/stop", {}).catch(() => {});
  current = id;
  visit += 1;
  drawNav();
  main.replaceChildren();
  PAGES[id](visit);
  main.scrollIntoView({ block: "nearest" });
}

/* Runs fn now and every ms while the step that asked is still shown. */
function every(ms, mine, fn) {
  const go = async () => {
    if (mine !== visit) return;
    let more = true;
    try { more = await fn(); } catch { /* the next go may work */ }
    if (mine === visit && more !== false) setTimeout(go, ms);
  };
  go();
}

const SVG = {
  ruler: `<svg viewBox="0 0 420 150" class="pic" role="img" aria-label="A ruler along four squares of the sheet reads 100 mm">
    ${[0, 1, 2, 3, 4].map((i) => [0, 1].map((j) => `<rect x="${30 + i * 70}" y="${10 + j * 35}" width="70" height="35" fill="${(i + j) % 2 ? "#fff" : "#222"}" stroke="#222"/>`).join("")).join("")}
    <rect x="30" y="92" width="360" height="30" fill="#fde68a" stroke="#92400e"/>
    ${[...Array(13)].map((_, i) => `<line x1="${30 + i * 28}" x2="${30 + i * 28}" y1="92" y2="${i % 5 ? 101 : 107}" stroke="#92400e"/>`).join("")}
    <text x="34" y="118" font-size="12" fill="#92400e">0</text><text x="290" y="118" font-size="12" fill="#92400e">100 mm</text>
    <path d="M30 84H310M30 78v12M310 78v12" stroke="#1d4ed8" stroke-width="2.5" fill="none"/>
    <text x="30" y="142" font-size="13" fill="#1b1f27">Four squares side by side = 100 mm</text></svg>`,
  wires: `<svg viewBox="0 0 560 210" class="pic" role="img" aria-label="The power supply and the computer both connect to the servo board, which connects to motor 1. The camera connects to the computer.">
    <g fill="#eef2ff" stroke="#1d4ed8" stroke-width="1.5"><rect x="15" y="20" width="130" height="50" rx="8"/><rect x="215" y="20" width="130" height="50" rx="8"/><rect x="415" y="20" width="130" height="50" rx="8"/><rect x="215" y="140" width="130" height="50" rx="8"/><rect x="415" y="140" width="130" height="50" rx="8"/></g>
    <g stroke="#1b1f27" stroke-width="2.5" fill="none"><path d="M145 45H215M345 45H415M280 140V70M345 165H415"/><path d="M480 70V140" stroke-dasharray="4 4"/><path d="M380 78V50" stroke-width="1" stroke="#5c6575"/></g>
    <g font-size="13" text-anchor="middle" fill="#1b1f27"><text x="80" y="42">Power supply</text><text x="80" y="59">7.4 V or 12 V</text><text x="280" y="49">Servo board</text><text x="480" y="42">Arm</text><text x="480" y="59">motor 1 first</text><text x="280" y="169">Your computer</text><text x="480" y="169">Wrist camera</text></g>
    <g font-size="12" fill="#5c6575"><text x="288" y="109">USB</text><text x="365" y="158">USB</text><text x="380" y="92" text-anchor="middle">motor cable</text><text x="472" y="109" text-anchor="end">on the gripper</text></g></svg>`,
};
function svg(name) { const d = el("figure"); d.innerHTML = SVG[name]; return d; } // our own drawings only

/* A box that keeps what was typed in it, between steps and visits (this browser's); emptied, its first value again. */
function kept(id, first, props) {
  const box = el("input", { id, autocomplete: "off", ...props });
  try { box.value = localStorage.getItem(`setup.${id}`) || first; } catch { box.value = first; } // storage may be off
  box.addEventListener("input", () => { try { localStorage.setItem(`setup.${id}`, box.value.trim()); } catch { /* kept for this step only */ } });
  return box;
}
const text = (id, first) => kept(id, first, { type: "text", maxLength: 40 });

/* A step that moves the arm: the user's word that it's clear, the button, what the arm sees, how it went. */
function mover(mine, name, label, body) {
  const clear = el("input", { type: "checkbox" }), err = el("div"), live = el("div"), wrist = el("figure");
  const go = button(label, async () => {
    await call(`/api/robot/${name}`, { clear: clear.checked, ...body() });
    clear.checked = false; // each move asks again
    await refresh();
    await lookAtRobot();
  }, err);
  const box = el("div", {}, el("label", { className: "check" }, clear, state.sim ? "Ready (nothing real moves)" : "The table is clear and my hands are away; I can reach STOP or the power plug"), el("div", { className: "row" }, go));
  main.append(box, err, live, wrist);
  let shown = "";
  every(1000, mine, async () => {
    await lookAtRobot();
    const t = robot?.task || {}, running = t.state === "running";
    if (!running && !state.passed[name] && t.name === name && t.ok) await refresh();
    const key = JSON.stringify([t, robot?.up, state.passed[name]]);
    if (mine === visit && key !== shown) {
      shown = key;
      box.hidden = running || !robot?.up;
      live.replaceChildren();
      if (!robot?.up) live.append(say("warn", "The arm's program isn't running."), el("button", { className: "btn main", type: "button", onclick: () => show("robot") }, "Go to: Start the arm"));
      if (running && t.name === name) live.append(say("warn", t.stage || "The arm is working. Keep clear."));
      if (t.name === name && t.state === "done" && !t.ok) live.append(say("bad", t.text), el("details", {}, el("summary", {}, "Show details"), el("pre", {}, t.log)));
      if (t.state === "done" && !t.ok && robot?.calibration === "calibrated") {
        live.append(el("div", { className: "row" }, button("Fold the arm", async () => { await call("/api/robot/fold", { clear: true }); await lookAtRobot(); }, err, "btn")));
      }
      if (t.state === "done" && !t.ok && robot?.up && robot.calibration !== "calibrated") {
        live.append(say("warn", "The arm can't fold by itself until it's calibrated. Hold it, press “Motors off”, lay it folded on the table, then start it again."),
          el("button", { className: "btn", type: "button", onclick: () => show("robot") }, "Go to: Start the arm"));
      }
      const failed = t.name === name && t.state === "done" && !t.ok;
      if (state.passed[name] && !running && !failed) live.append(passedBox(name)); // not an earlier pass beside this try
      if (running && !wrist.childElementCount) wrist.append(el("img", { id: "wrist", alt: "What the wrist camera sees now" }), el("figcaption", {}, "What the wrist camera sees"));
      if (!running) wrist.replaceChildren();
    }
    const img = document.getElementById("wrist");
    if (img) img.src = `/api/robot/wrist.jpg?${Date.now()}`;
    return true;
  });
}

const PAGES = {
  computer(mine) {
    const out = el("div");
    main.append(el("h2", {}, "Check this computer"),
      el("p", {}, "Gemma 4, the AI that sees and plans, runs on your own computer. This checks how much of it fits."), out);
    call("/api/computer", {}).then((r) => {
      if (mine !== visit) return;
      const f = r.facts;
      out.append(el("p", {}, `${f.system === "Darwin" ? "Mac" : f.system}, ${f.memory_gib.toFixed(0)} GB of memory`
        + (f.gpu_gib ? `, ${f.gpu_gib.toFixed(0)} GB graphics card` : "") + `, ${f.disk_free_gib.toFixed(0)} GB of free disk.`));
      r.problems.forEach((p) => out.append(say("bad", p)));
      r.notes.forEach((n) => out.append(say("warn", n)));
      if (r.problems.length) return;
      const err = el("div");
      const card = (v, title, text) => {
        const c = el("button", { className: "card", type: "button", disabled: v === "both" && r.models !== "both" },
          el("strong", {}, title), el("small", {}, text));
        c.setAttribute("aria-pressed", String(state.answers.models === v));
        c.addEventListener("click", async () => {
          err.replaceChildren();
          try { state = await call("/api/computer/choose", { value: v }); drawNav(); if (mine === visit) show("computer"); }
          catch (e) { err.replaceChildren(say("bad", e.message)); }
        });
        return c;
      };
      out.append(el("h3", {}, "Choose how much of Gemma to use"), el("div", { className: "cards" },
        card("both", `Both models${r.models === "both" ? " (recommended)" : ""}`,
          `${gb(state.sizes.both)} to download, needs a 32 GB Mac. Put a brick in a bowl 28 of 30 times in simulation.`),
        card("small", `Small model only${r.models === "small" ? " (recommended)" : ""}`,
          `${gb(state.sizes.small)} to download. The same test: 21 of 30.`)), err);
      if (state.passed.computer) out.append(passedBox("computer"));
    }).catch((e) => mine === visit && out.append(say("bad", e.message)));
  },

  models(mine) {
    const live = el("div"), err = el("div"), row = el("div", { className: "row" });
    const go = button("Download", async () => { state = await call("/api/models/download", {}); draw(); watch(); }, err);
    const pause = button("Pause", async () => { await call("/api/models/pause", {}); }, err, "btn");
    main.append(el("h2", {}, "Download Gemma 4"),
      el("p", {}, "The files come from Hugging Face and are checked against the ones we tested. You can go on to the next steps while this runs."),
      live, row, err);
    let watching = false;
    function draw() {
      const d = state.download;
      live.replaceChildren();
      if (!state.answers.models) { live.append(say("warn", "Do step 1 first: it decides which files you need.")); row.replaceChildren(); return; }
      if (d.state === "running" || d.state === "paused") {
        if (d.total) {
          const left = d.per_s && d.what === "download" ? Math.ceil((d.total - d.done) / d.per_s / 60) : null;
          live.append(el("progress", { max: d.total, value: d.done }),
            el("p", {}, d.what === "check" ? `Checking file ${d.number} of ${d.of}…`
              : `${gb(d.done)} of ${gb(d.total)}` + (left && d.state === "running" ? `, about ${left} min left` : "")));
        } else live.append(el("p", {}, "Starting…"));
      }
      if (d.state === "paused") live.append(say("warn", "Paused. Download carries on where it stopped."));
      if (d.state === "failed") live.append(say("bad", d.error));
      if (state.passed.models) live.append(passedBox("models"));
      else if (d.state === "idle") live.append(el("p", {}, state.left_bytes ? `${gb(state.left_bytes)} to download.` : "The files are here already. Press Download to check them."));
      row.replaceChildren(...(d.state === "running" ? [pause] : state.passed.models ? [] : [go]));
    }
    function watch() {
      if (watching) return;
      watching = true;
      every(1000, mine, async () => { await refresh(); draw(); watching = state.download.state === "running"; return watching; });
    }
    draw();
    watch();
  },

  board(mine) {
    const a = state.answers, err = el("div");
    const pdf = el("a", { className: "btn main", target: "_blank" }, "Open the sheet to print");
    const paper = el("select", { id: "paper" }, el("option", { value: "a4" }, "A4"), el("option", { value: "letter" }, "US Letter"));
    paper.value = a.paper || (/-(US|CA|MX)$/.test(navigator.language) ? "letter" : "a4");
    const link = () => { pdf.href = `/api/board/${paper.value}.pdf`; };
    paper.addEventListener("change", link);
    link();
    const four = el("input", { type: "number", id: "four", step: "0.5", min: "0" });
    const thick = el("input", { type: "number", id: "thick", step: "0.05", min: "0", value: a.board_thickness_mm ?? "" });
    const flat = el("input", { type: "checkbox", id: "flat" });
    main.append(el("h2", {}, "Print the calibration sheet"),
      el("p", {}, "The arm looks at this sheet to learn where its camera points, so its size must be exact."),
      el("figure", {}, el("img", { src: "/api/board.png", alt: "The sheet: a checkerboard of 10 by 7 squares with small black and white markers", width: 360 })),
      el("h3", {}, "1. Print it at 100%"),
      el("label", { htmlFor: "paper" }, "Paper"), paper,
      el("p", {}, "In the print window choose Scale 100% or “Actual size”, not “Fit to page”."),
      el("div", { className: "row" }, pdf),
      el("h3", {}, "2. Measure four squares"), svg("ruler"),
      el("label", { htmlFor: "four" }, "Four squares measure (mm)"), four,
      el("h3", {}, "3. Glue it flat onto stiff card"),
      el("p", {}, "Then measure the thickness of card and paper together, for example 1.25 mm."),
      el("label", { htmlFor: "thick" }, "Thickness (mm)"), thick,
      el("label", { className: "check" }, flat, "It is glued down and lies flat"),
      el("div", { className: "row" }, button("Check", async () => {
        state = await call("/api/board", { paper: paper.value, four_squares_mm: four.valueAsNumber, thickness_mm: thick.valueAsNumber, flat: flat.checked });
        drawNav();
        if (mine === visit) err.replaceChildren(passedBox("board"));
      }, err)), err);
    if (state.passed.board) err.append(passedBox("board"));
  },

  connect(mine) {
    const list = el("div"), err = el("div"), done = el("div");
    main.append(el("h2", {}, "Connect the arm"), svg("wires"),
      el("ol", {}, el("li", {}, "Clamp the arm's base to the table with two clamps, with a clear, flat area in front."),
        el("li", {}, "Fold the arm so it rests on the table."),
        el("li", {}, "Plug in the arm's own power supply, then the servo board's USB cable and the camera's USB cable.")),
      say("warn", "The SO-101 comes with 7.4 V or 12 V motors, and 12 V burns 7.4 V motors. Check the label on a motor or your order. "
        + "Not sure? Use a 7.4 V supply first: it is safe for both, and this page then tells you which motors you have."),
      el("h3", {}, "Choose the arm's USB port"), list, err, done);
    if (state.passed.connect) done.append(passedBox("connect"));
    let before = null, seen = "";
    every(1500, mine, async () => {
      const r = await call("/api/ports");
      if (mine !== visit) return false;
      const key = JSON.stringify(r);
      if (key === seen) return true;
      seen = key;
      const fresh = before ? r.ports.filter((p) => !before.includes(p.device)) : [];
      before = r.ports.map((p) => p.device);
      list.replaceChildren(r.ports.length ? el("p", {}, r.ports.length > 1
        ? "Not sure which? Unplug the arm's USB cable, plug it in again, and choose the one marked “just plugged in”."
        : "One USB port found.") : say("warn", "No USB port found yet. Plug in the servo board: it appears here by itself."),
        el("div", { className: "cards" }, ...r.ports.map((p) => {
          const c = el("button", { className: "card", type: "button" }, el("strong", {}, fresh.includes(p) ? `${p.about} (just plugged in)` : p.about), el("small", {}, p.device));
          c.setAttribute("aria-pressed", String(p.device === r.chosen));
          c.addEventListener("click", async () => {
            err.replaceChildren(el("p", {}, "Asking the motors…"));
            done.replaceChildren();
            try {
              const r = await call("/api/ports/choose", { value: p.device });
              state = r;
              drawNav();
              if (mine !== visit) return;
              seen = "";
              list.querySelectorAll(".card").forEach((x) => x.setAttribute("aria-pressed", String(x === c)));
              err.replaceChildren(...(r.warn ? [say("warn", r.warn)] : []));
              done.replaceChildren(passedBox("connect"));
            } catch (e) { err.replaceChildren(say("bad", e.message)); refresh().catch(() => {}); }
          });
          return c;
        })));
      return true;
    });
  },

  motors(mine) {
    const live = el("div"), err = el("div"), done = el("div");
    const start = button("Start the check", async () => { done.replaceChildren(); draw(await call("/api/motors/start", {})); watch(); }, err);
    main.append(el("h2", {}, "Check the motors"),
      el("p", {}, "This only reads the motors; it doesn't move them. You'll turn each joint a little by hand, so we know every motor is in its place before the arm ever moves by itself."),
      el("figure", {}, el("img", { src: "/static/motors.jpg", alt: "The arm with its six motors numbered from the base, 1, to the gripper, 6" })),
      el("div", { className: "row" }, start), err, live, done);
    if (state.passed.motors) done.append(passedBox("motors"));
    function draw(r) {
      if (mine !== visit) return;
      const ask = r.turn && r.motors.find((m) => m.id === r.turn);
      live.replaceChildren();
      if (r.danger) live.append(say("bad", r.danger));
      if (r.hint) live.append(say(r.found === 6 ? "warn" : "bad", r.hint));
      if (r.wrong) live.append(say("bad", r.wrong));
      if (ask) live.append(say("warn", `Gently turn joint ${ask.id} by hand: ${ask.label}. A small turn is enough.`));
      live.append(el("ul", { className: "motors" }, ...r.motors.map((m) => el("li", { className: r.turn === m.id ? "ask" : "" },
        el("span", { className: m.found ? "lamp on" : "lamp", role: "img", "aria-label": m.found ? "answering" : "not answering" }),
        el("strong", {}, String(m.id)), el("span", {}, m.label),
        el("span", { className: "data" }, m.found ? `${m.deg}°  ${m.volts.toFixed(1)} V  ${m.temp} °C  ${m.moved ? "✓ turned" : ""}` : "not answering")))));
    }
    let watching = false;
    function watch() {
      if (watching) return;
      watching = true;
      every(500, mine, async () => {
        let r;
        try { r = await call("/api/motors/read", {}); } catch (e) { err.replaceChildren(say("bad", e.message)); watching = false; return false; }
        draw(r);
        if (!r.done) return true;
        watching = false;
        await call("/api/motors/stop", {});
        await refresh();
        if (mine === visit) done.replaceChildren(passedBox("motors"));
        return false;
      });
    }
  },

  camera(mine) {
    const out = el("div"), err = el("div"), done = el("div");
    main.append(el("h2", {}, "Find the wrist camera"),
      el("p", {}, "This takes one picture with every camera on this computer. It takes a few seconds, and your Mac may ask whether Terminal may use the camera: allow it."),
      el("div", { className: "row" }, button("Take the pictures", async () => {
        out.replaceChildren(el("p", {}, "Looking…"));
        let r;
        try { r = await call("/api/cameras", {}); } catch (e) { out.replaceChildren(); throw e; }
        if (mine !== visit) return;
        out.replaceChildren();
        if (!r.cameras.length) {
          out.append(say("bad", "No camera gave a picture. Check its USB cable. On a Mac, also open System Settings, Privacy & Security, Camera, and allow Terminal; then close Terminal and start this page again."));
          if (r.log) out.append(el("details", {}, el("summary", {}, "Show details"), el("pre", {}, r.log)));
          return;
        }
        out.append(el("p", {}, "Click the picture from the camera on the arm's gripper."), el("div", { className: "cards" }, ...r.cameras.map((c) => {
          const b = el("button", { className: "card", type: "button" },
            el("img", { src: `/api/cameras/${c.picture}?${Date.now()}`, alt: `Picture from ${c.called}` }), el("small", {}, c.dark ? `${c.called}: black picture` : c.called));
          b.addEventListener("click", async () => {
            err.replaceChildren();
            try {
              state = await call("/api/cameras/choose", { value: c.camera });
              drawNav();
              if (mine !== visit) return;
              out.querySelectorAll(".card").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
              done.replaceChildren(passedBox("camera"));
            } catch (e) { err.replaceChildren(say("bad", e.message)); }
          });
          return b;
        })));
      }, err)), err, out, done);
    if (state.passed.camera) done.append(passedBox("camera"));
  },

  gemma(mine) {
    const live = el("div"), err = el("div"), row = el("div", { className: "row" });
    let others = [];
    const start = button("Start and test Gemma", async () => {
      try { state = await call("/api/gemma/start", { stop: others.map((o) => o.pid) }); } catch (e) { await look(); throw e; }
      draw();
      watch();
    }, err);
    /* What else is on Gemma's ports: the button names it, and pressing it ends it. */
    async function look() {
      others = (await call("/api/gemma/others")).others;
      if (mine !== visit) return;
      const names = [...new Set(others.map((o) => o.name))].join(" and ");
      start.textContent = others.length ? `Stop ${names}, then start Gemma` : "Start and test Gemma";
      inWay.replaceChildren(...(others.length ? [say("warn", `Gemma needs the place where ${names} ${others.length > 1 ? "are" : "is"} running now `
        + `(port ${others.map((o) => o.port).join(", ")}). The button stops ${others.length > 1 ? "them" : "it"} first; an app that uses ${others.length > 1 ? "them" : "it"} will stop working until you start ${others.length > 1 ? "them" : "it"} again.`)] : []));
    }
    const inWay = el("div");
    const stop = button("Stop Gemma", async () => { state = await call("/api/gemma/stop", {}); draw(); }, err, "btn");
    main.append(el("h2", {}, "Start Gemma"),
      el("p", {}, "This starts Gemma on your computer, then shows it a red square and asks for the colour. Close other large apps first if you chose both models: they use about 26 GB of memory."),
      live, inWay, row, err);
    let watching = false;
    function draw() {
      const s = state.servers;
      live.replaceChildren();
      if (s.state === "starting") live.append(say("warn", "Starting… The first time can take a minute or two."));
      if (s.state === "asking") live.append(say("warn", "Running. Asking it about a picture…"));
      if (s.state === "failed") { live.append(say("bad", s.error)); if (s.log) live.append(el("details", {}, el("summary", {}, "Show details"), el("pre", {}, s.log))); }
      if (s.state === "ready") live.append(el("p", {}, s.ours ? "Gemma is running. It stops when you close the setup program."
        : "Gemma was running already, so this page uses it and won't stop it."));
      if (state.passed.gemma) live.append(passedBox("gemma"));
      const busy = s.state === "starting" || s.state === "asking";
      row.replaceChildren(...(busy ? [] : s.state === "ready" && s.ours ? [stop] : s.state === "ready" ? [] : [start]));
    }
    function watch() {
      if (watching) return;
      watching = true;
      every(1000, mine, async () => { await refresh(); draw(); watching = ["starting", "asking"].includes(state.servers.state); if (!watching) await look(); return watching; });
    }
    draw();
    watch();
  },

  robot(mine) {
    const live = el("div"), err = el("div"), row = el("div", { className: "row" });
    main.append(el("h2", {}, "Start the arm"),
      el("p", {}, state.sim ? "This is practice: a simulated new arm. Nothing real moves." : "This starts the program that drives the arm. The motors switch on and hold the arm where it is."),
      el("ol", {}, el("li", {}, "Fold the arm so it rests on the table, as in the picture."),
        el("figure", {}, el("img", { src: "/static/folded.jpg", alt: "The folded arm from the side: the upper arm laid back over the base, the forearm folded on top of it, the gripper hanging down in front with its tip at the table, the wrist camera on its mount ahead of it" }),
          el("figcaption", {}, "Folded, from the side: the upper arm laid back, the forearm on top of it, the closed gripper pointing down to the table in front, the wrist camera on the far side of it from the base")),
        el("li", {}, "Check that nothing else touches it and no cable is tight.")), row, err, live);
    const start = button("Start the arm's program", async () => { await call("/api/robot/start", {}); await refresh(); await lookAtRobot(); draw(); }, err);
    const off = button("Motors off", async () => { await call("/api/robot/off", {}); await refresh(); await lookAtRobot(); draw(); }, err, "btn");
    const fold = button("Fold the arm", async () => { await call("/api/robot/fold", { clear: true }); }, err, "btn");
    let shown = "";
    function draw() {
      const key = JSON.stringify([robot?.up, robot?.task?.state, robot?.task?.name, robot?.calibration, state.passed.robot]);
      if (mine !== visit || key === shown) return;
      shown = key;
      const t = robot?.task || {};
      row.replaceChildren(...(robot?.up ? (t.state === "running" ? [] : [off, ...(robot.calibration === "calibrated" ? [fold] : [])]) : [start]));
      live.replaceChildren();
      if (robot?.up) {
        live.append(el("figure", {}, el("img", { id: "wrist", src: `/api/robot/wrist.jpg?${Date.now()}`, alt: "What the wrist camera sees now" }), el("figcaption", {}, "What the wrist camera sees")));
        live.append(el("p", {}, "“Motors off” lets the arm go limp: hold it first unless it is folded on the table."));
        if (t.name === "fold" && t.state === "done" && !t.ok) live.append(say("bad", t.text));
        if (state.passed.robot) live.append(passedBox("robot"));
      }
    }
    every(1000, mine, async () => { await lookAtRobot(); if (robot?.up && !state.passed.robot) await call("/api/robot/start", {}).then(refresh); draw(); const w = document.getElementById("wrist"); if (w) w.src = `/api/robot/wrist.jpg?${Date.now()}`; return true; });
  },

  calibrate(mine) {
    const keep = el("div"), power = el("div", { className: "row" }), perr = el("div"), check = el("div"), now = el("figure");
    const picture = (src, alt, caption) => el("figure", {}, el("img", { src: `/static/${src}`, alt }), el("figcaption", {}, caption));
    main.append(el("h2", {}, "Calibrate the arm"),
      el("p", {}, "The arm finds out how far its joints turn and where its camera points. It moves by itself for 6 to 9 minutes."),
      el("details", {}, el("summary", {}, "The three parts of it"),
        el("ol", {}, el("li", {}, "Joint ends: each of the six motors turns gently until it meets its stop, both ways. For the shoulder's forward end the arm opens its elbow and stretches out low over the table."),
          el("li", {}, "Camera: the arm looks at the sheet from about 20 places. That tells where the camera sits, and corrects the shoulder, elbow and wrist. It repeats this up to four times."),
          el("li", {}, "Table: three gentle touches on the sheet check the height the camera measured."))), keep,
      el("h3", {}, "1. Put the sheet under the gripper"),
      el("ol", {}, el("li", {}, "Fold the arm on the table and press “Motors off”, so you can lift it."),
        el("li", {}, "Lift the gripper a little and slide the sheet under it, printed side up, its long side from left to right."),
        el("li", {}, "Set the gripper tip down on the sheet's middle line, 4 cm in from the nearest edge of the squares. Tape the sheet flat."),
        el("li", {}, "Press “Motors on”.")),
      el("div", { className: "pair" },
        picture("sheet_side.jpg", "The folded arm from the side, its gripper tip resting on the sheet in the second row of squares", "From the side"),
        picture("sheet_top.jpg", "From above, the arm see-through: the gripper tip on the sheet's middle line, 4 cm in from the nearest edge of the squares", "From above, the arm drawn see-through")),
      power, perr,
      el("h3", {}, "2. Check it through the camera"),
      el("div", { className: "pair" }, now, picture("sheet_camera.jpg", "The sheet's squares and markers fill the picture, the two jaws reaching in from below", "What it should look like, roughly")),
      check,
      el("h3", {}, "3. Clear the table and start"),
      el("p", {}, "Take everything else out of the arm's reach, 60 cm in front, 50 cm around it and above it. Avoid a lamp's reflection on the sheet."));
    const off = button("Motors off", async () => { await call("/api/robot/off", {}); await lookAtRobot(); }, perr, "btn");
    const on = button("Motors on", async () => { await call("/api/robot/start", {}); await refresh(); await lookAtRobot(); }, perr);
    const put = button("Put the sheet down (simulated)", async () => { await call("/api/robot/sim-sheet", {}); }, perr, "btn");
    const anyway = el("input", { type: "checkbox" });
    const skip = el("details", {}, el("summary", {}, "The sheet is right, but the check says it isn't"),
      el("label", { className: "check" }, anyway, "Start without this check. If the camera can't find the sheet, the calibration stops by itself."));
    mover(mine, "calibrate", "Start calibrating", () => ({ anyway: anyway.checked }));
    let shown = "";
    every(1000, mine, async () => {
      const up = robot?.up, running = robot?.task?.state === "running";
      if (up && !running) {
        if (!now.querySelector("img")) now.replaceChildren(el("img", { alt: "What the wrist camera sees now" }), el("figcaption", {}, "What your camera sees now"));
        now.querySelector("img").src = `/api/robot/wrist.jpg?${Date.now()}`;
      } else now.replaceChildren(el("div", { className: "nopic" }, running ? "The live picture is at the bottom while the arm moves" : "Your camera's live picture comes here once the motors are on"));
      let sheet = { state: "off" };
      if (up && !running) {
        try { sheet = await call("/api/robot/sheet"); } catch { sheet.text = "The sheet can't be checked. If gemma-bot was updated since you opened this page, stop its program with Ctrl-C and start it again."; }
        if (mine !== visit) return true;
      }
      const key = JSON.stringify([up, running, sheet.state, sheet.text, robot?.usable, state.passed.calibrate]);
      if (key === shown) return true;
      shown = key;
      power.replaceChildren(...(running ? [] : [up ? off : on, ...(state.sim && up ? [put] : [])]));
      check.replaceChildren();
      if (!up) check.append(say("", "Press “Motors on” to see the sheet through the arm's camera."));
      else if (sheet.state === "ok") { anyway.checked = false; check.append(say("ok", sheet.text)); }
      else if (!running) check.append(say("warn", sheet.text || "The wrist camera gives no picture."), skip);
      keep.replaceChildren();
      if (robot?.usable && !state.passed.calibrate && !running) {
        const err = el("div");
        keep.append(say("ok", "This arm is calibrated already. You can keep that, or calibrate again below."),
          el("div", { className: "row" }, button("Keep this calibration", async () => { state = await call("/api/robot/keep", {}); show("calibrate"); }, err)), err);
      }
      return true;
    });
  },

  pick(mine) {
    const what = text("what", "red brick");
    main.append(el("h2", {}, "First pick"),
      el("p", {}, "The arm looks for a brick, picks it up, puts it back down and folds. This takes about a minute."),
      el("ol", {}, el("li", {}, "Take the sheet off the table."),
        el("li", {}, "Put one LEGO brick (2 × 4) about 20 cm in front of the arm's base, studs up. Nothing else near it.")),
      el("label", { htmlFor: "what" }, "What is it? Use its true colour"), what);
    mover(mine, "pick", "Pick it up", () => ({ what: what.value }));
  },

  place(mine) {
    const what = text("what", "red brick"), into = text("into", "grey paper bowl");
    const height = kept("height", "25", { type: "number", min: "5", max: "60" });
    main.append(el("h2", {}, "Pick and place"),
      el("p", {}, "Gemma reads the task, makes a plan, and the arm carries it out."),
      el("ol", {}, el("li", {}, "Put the brick about 20 cm in front of the arm, a little to the left."),
        el("li", {}, "Put a low bowl or box lid about 17 cm in front and 9 cm to the right.")),
      el("label", { htmlFor: "what" }, "Pick up"), what, el("label", { htmlFor: "into" }, "Put it in"), into,
      el("label", { htmlFor: "height" }, "How tall is that? (mm)"), height);
    mover(mine, "place", "Do it", () => ({ what: what.value, into: into.value, height_mm: height.valueAsNumber }));
  },

  done() {
    const small = state.answers.models === "small" ? " --small" : "";
    main.append(el("h2", {}, "Your arm works"),
      el("p", {}, "Keep this page's program running: it holds the arm's program and Gemma. In another terminal, in the gemma-bot folder, give it other tasks:"),
      el("pre", {}, `GEMMA_BOT_ROBOT=so101_desk uv run plan-brain "put the red brick next to the yellow brick"${small}`),
      el("p", {}, "When you finish: fold the arm in the step “Start the arm”, press “Motors off”, then Ctrl-C in this program's window."),
      el("p", {}, el("a", { href: "https://github.com/jrklab/gemma-bot/blob/main/docs/setup/so101_desk.md#part-b-every-session", target: "_blank", rel: "noopener" }, "The desk arm guide: more tasks, and voice")));
  },
};

lookAtRobot().then(refresh).then(() => show(ORDER.find((s) => !state.passed[s]) || "done"))
  .catch((e) => main.replaceChildren(say("bad", e.message)));
setInterval(() => { if (state && state.download.state === "running" && current !== "models") refresh().catch(() => {}); }, 3000);
