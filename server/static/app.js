/* Apollon web app. Talks to /api/meta and /api/predict; renders with d3 (map, ring) and plain DOM. */
"use strict";

const $ = (s) => document.querySelector(s);
const CONTINENTS = ["Europe", "Asia", "Africa", "North America", "South America", "Oceania", "Other"]; // fixed color order
const RACE_NAMES = { Latino_Hispanic: "Latino / Hispanic" };
const MODE_HINT = { faceonly: "Hair, clothing and background are ignored.", full: "Also uses hair, clothing and background." };
const W = 960, H = 470; // map viewBox

let META = null, WORLD = null, RES = null, face = 0, mode = "faceonly", zoomed = true;
const map = {};

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const contColor = (c) => css(`--c${CONTINENTS.indexOf(c) + 1}`);
const pct = (p) => (p >= 0.995 ? ">99%" : p < 0.001 ? "<0.1%" : p < 0.1 ? (100 * p).toFixed(1) + "%" : Math.round(100 * p) + "%");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/* ------------------------------------------------------------------ boot */
async function init() {
  const [m, w] = await Promise.all([fetch("/api/meta", { cache: "no-cache" }).then((r) => r.json()),
    fetch("/static/data/world.json").then((r) => r.json())]);
  if (!m.countries) throw new Error("the server is running an older version. Restart it and reload the page.");
  META = m; WORLD = w; mode = META.default_geo_mode || "faceonly";
  const t = META.test_metrics || {};
  if (t["wiki_faceonly/continent/acc"]) {
    $("#acc").textContent = `On people it never saw during training (face only), it names the right continent for ` +
      `${pct(t["wiki_faceonly/continent/acc"])} of faces. The exact country is hard: it is the top guess for ` +
      `${pct(t["wiki_faceonly/country/acc"])} and among the top five for ${pct(t["wiki_faceonly/country/top5"])}.`;
  }
  $("#model-line").textContent = `Model ${META.model.name} · trained on FairFace and Wikidata (${META.model.wiki_dataset}) · ` +
    `${META.classes.country.length - 1} countries.`;
  setupMap();
}

/* ------------------------------------------------------------------ upload flow */
function show(id) { for (const v of ["landing", "loading", "result"]) $("#" + v).hidden = v !== id; window.scrollTo({ top: 0 }); }
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 5000); }

const drop = $("#drop"), file = $("#file");
file.onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
for (const el of [drop, document.body]) {
  el.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  el.addEventListener("dragleave", () => drop.classList.remove("over"));
  el.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) upload(f); });
}
$("#again").onclick = () => { file.value = ""; show("landing"); file.click(); };

async function shrink(f, max = 1600) {
  const bmp = await createImageBitmap(f); // applies EXIF orientation
  const s = Math.min(1, max / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return { url: c.toDataURL("image/jpeg", 0.8), blob: await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92)) };
}

function progress() {
  const items = [...document.querySelectorAll("#progress li")];
  items.forEach((li) => (li.className = ""));
  let i = 0;
  const step = () => { items.forEach((li, j) => (li.className = j < i ? "done" : j === i ? "active" : "")); };
  step();
  const timers = [700, 1700, 3000].map((t, k) => setTimeout(() => { i = k + 1; step(); }, t));
  return () => { timers.forEach(clearTimeout); i = items.length; step(); };
}

async function upload(f) {
  if (!f.type.startsWith("image/")) return toast("Please choose an image file.");
  let img;
  try { img = await shrink(f); } catch { return toast("This image format can't be read here. Try a JPEG or PNG."); }
  $("#scan-img").src = img.url;
  show("loading");
  const finish = progress();
  try {
    const fd = new FormData(); fd.append("image", img.blob, "photo.jpg");
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `Server error (${r.status})`);
    finish();
    if (!j.faces.length) { show("landing"); return toast("No face found. Try a photo where the face is clearly visible and facing the camera."); }
    RES = j; face = 0; zoomed = true;
    await new Promise((res) => setTimeout(res, 300));
    show("result");
    render();
  } catch (e) { finish(); show("landing"); toast(e.message); }
}

/* ------------------------------------------------------------------ data */
function hierarchy(geo) {
  const p = geo.country.p, cls = META.classes.country, info = META.countries;
  const conts = new Map(CONTINENTS.map((c) => [c, { name: c, p: 0, subs: new Map() }]));
  cls.forEach((iso, i) => {
    const ci = info[iso] || {};
    const c = CONTINENTS.includes(ci.continent) ? ci.continent : "Other";
    const sname = c === "Other" ? "Other countries" : ci.subregion;
    const cont = conts.get(c);
    if (!cont.subs.has(sname)) cont.subs.set(sname, { name: sname, p: 0, countries: [] });
    const sub = cont.subs.get(sname);
    const name = iso === "OTHER" ? "Countries rare in the data" : ci.name || iso;
    sub.countries.push({ iso, name, p: p[i] });
    sub.p += p[i]; cont.p += p[i];
  });
  const out = [...conts.values()].map((c) => ({
    ...c, subs: [...c.subs.values()].map((s) => ({ ...s, countries: s.countries.sort((a, b) => b.p - a.p) })).sort((a, b) => b.p - a.p),
  }));
  return { fixed: out, sorted: [...out].sort((a, b) => b.p - a.p) };
}

/* ------------------------------------------------------------------ render */
function render() {
  const f = RES.faces[face], geo = f.geo[mode];
  const h = hierarchy(geo);
  renderFaces();
  renderHero(f, geo, h);
  paintMap(geo);
  renderTree(h);
  renderTraits(f);
}

function renderFaces() {
  const el = $("#faces");
  el.hidden = RES.faces.length < 2;
  el.innerHTML = `<span>${RES.faces.length} faces found</span>` + RES.faces.map((ff, i) =>
    `<button class="${i === face ? "on" : ""}" data-i="${i}" aria-label="Face ${i + 1}"><img src="${ff.avatar}" alt=""></button>`).join("");
  el.querySelectorAll("button").forEach((b) => (b.onclick = () => { face = +b.dataset.i; zoomed = true; render(); }));
}

function renderHero(f, geo, h) {
  // ring: continents in fixed order (colors follow the continent, never the rank)
  const svg = d3.select("#ring");
  const R = 120, ro = 116, ri = 101;
  if (svg.select("g.root").empty()) {
    const g = svg.append("g").attr("class", "root").attr("transform", `translate(${R},${R})`);
    svg.append("defs").append("clipPath").attr("id", "avatar-clip").append("circle").attr("cx", R).attr("cy", R).attr("r", 90);
    g.append("circle").attr("r", (ro + ri) / 2).attr("fill", "none").attr("stroke", css("--surface-2")).attr("stroke-width", ro - ri);
    g.append("g").attr("class", "arcs");
    svg.append("image").attr("x", R - 90).attr("y", R - 90).attr("width", 180).attr("height", 180)
      .attr("clip-path", "url(#avatar-clip)").attr("preserveAspectRatio", "xMidYMid slice");
  }
  svg.select("image").attr("href", f.avatar);
  const pie = d3.pie().sort(null).value((d) => d.p).padAngle(0.03)(h.fixed);
  const arc = d3.arc().innerRadius(ri).outerRadius(ro).cornerRadius(3);
  const sel = svg.select("g.arcs").selectAll("path").data(pie, (d) => d.data.name);
  sel.join("path").attr("class", "seg-arc").attr("fill", (d) => contColor(d.data.name))
    .transition().duration(700).ease(d3.easeCubicOut)
    .attrTween("d", function (d) {
      const prev = this._old || { startAngle: 0, endAngle: 0, padAngle: d.padAngle };
      const it = d3.interpolate(prev, d); this._old = d;
      return (t) => arc(it(t));
    });
  svg.select("g.arcs").selectAll("path").selectAll("title").data((d) => [d]).join("title").text((d) => `${d.data.name}: ${pct(d.data.p)}`);

  // headline: the top region if it clearly leads, else its continent when that holds most of the mass
  const subs = h.fixed.flatMap((c) => (c.name === "Other" ? [] : c.subs)).sort((a, b) => b.p - a.p);
  const cont = h.sorted.find((c) => c.name !== "Other");
  const broad = subs[0].p < 0.35 && cont.p >= 0.5;
  $("#headline").textContent = broad ? cont.name : subs[0].name;
  const strong = (broad ? cont.subs : []).filter((s) => s.p >= 0.12).slice(0, 2);
  $("#strong").hidden = !strong.length;
  $("#strong").innerHTML = "Strongest in " + strong.map((s) => `<b>${esc(s.name)}</b> ${pct(s.p)}`).join(" and ");
  const top = h.fixed.flatMap((c) => c.subs.flatMap((s) => s.countries)).filter((c) => c.iso !== "OTHER").sort((a, b) => b.p - a.p);
  $("#matches").innerHTML = "Closest matches: " + top.slice(0, 3).map((c) => `<b>${esc(c.name)}</b> ${pct(c.p)}`).join(" · ");
  $("#legend").innerHTML = h.sorted.filter((c) => c.p >= 0.01).map((c) =>
    `<li><i style="background:${contColor(c.name)}"></i>${esc(c.name)} <b>${pct(c.p)}</b></li>`).join("");
  document.querySelectorAll("#mode button").forEach((b) => {
    b.classList.toggle("on", b.dataset.m === mode); b.setAttribute("aria-selected", b.dataset.m === mode);
    b.onclick = () => { if (mode !== b.dataset.m) { mode = b.dataset.m; render(); } };
  });
  $("#mode-hint").textContent = MODE_HINT[mode];
  const n = geo.country.set.length;
  $("#conf").textContent = `Shaded: the ${n} countries that, together, contain the true birthplace for 90% of faces like this.`;
}

/* ------------------------------------------------------------------ map */
function setupMap() {
  map.proj = d3.geoEqualEarth().fitExtent([[4, 4], [W - 4, H - 4]], WORLD);
  map.path = d3.geoPath(map.proj);
  map.svg = d3.select("#map").insert("svg", ".tip").attr("viewBox", `0 0 ${W} ${H}`).attr("role", "img").attr("aria-label", "Similarity map");
  map.g = map.svg.append("g");
  map.countries = map.g.selectAll("path").data(WORLD.features).join("path").attr("class", "country").attr("d", map.path).attr("fill", css("--land"));
  map.pins = map.svg.append("g").attr("class", "pins");
  const tip = $("#tip");
  map.countries.on("mousemove", (e, d) => {
    const v = map.p ? map.p.get(d.id) : undefined;
    tip.innerHTML = `<b>${esc(d.properties.name)}</b> · ${v === undefined ? "no data" : pct(v)}`;
    const r = $("#map").getBoundingClientRect();
    tip.style.left = `${e.clientX - r.left}px`; tip.style.top = `${e.clientY - r.top}px`; tip.hidden = false;
  }).on("mouseleave", () => (tip.hidden = true));
  $("#zoom").onclick = () => { zoomed = !zoomed; applyZoom(true); };
  let t; window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(() => RES && drawPins(), 150); });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => RES && render());
}

function paintMap(geo) {
  const cls = META.classes.country, p = geo.country.p;
  map.p = new Map(cls.map((iso, i) => [iso, p[i]]));
  map.inSet = new Set(geo.country.set.map((i) => cls[i]));
  const pmax = Math.max(...cls.map((iso, i) => (iso === "OTHER" ? 0 : p[i])));
  const ramp = d3.interpolateLab(css("--ramp-lo"), css("--ramp-hi")), land = css("--land");
  map.countries.attr("fill", (d) => {
    const v = map.p.get(d.id);
    if (v === undefined || !map.inSet.has(d.id) || v < 0.001) return land;
    return ramp(Math.pow(v / pmax, 0.7)); // < 1: mid-sized matches stay visible, small ones recede
  });
  map.top = cls.map((iso, i) => ({ iso, p: p[i] })).filter((c) => c.iso !== "OTHER").sort((a, b) => b.p - a.p);
  map.frame = matchesFrame();
  applyZoom(false);
}

function matchesFrame() {
  // frame the strong matches: countries with at least 30% of the top country's share (at most 8)
  const pmax = map.top[0].p, pts = [];
  for (const c of map.top.slice(0, 8)) {
    if (c.p < Math.max(0.3 * pmax, 0.02) && pts.length) break;
    const info = META.countries[c.iso]; if (!info) continue;
    const xy = map.proj([info.lon, info.lat]); if (xy) pts.push(xy);
  }
  if (!pts.length) return { k: 1, x: 0, y: 0 };
  let [x0, x1] = d3.extent(pts, (d) => d[0]), [y0, y1] = d3.extent(pts, (d) => d[1]);
  const pad = 70, minW = 340;
  let bw = Math.max(x1 - x0 + 2 * pad, minW), bh = Math.max(y1 - y0 + 2 * pad, minW * H / W);
  if (bw / bh > W / H) bh = bw * H / W; else bw = bh * W / H;
  const k = Math.min(W / bw, 3.2);
  if (k < 1.25) return { k: 1, x: 0, y: 0 };
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const x = Math.min(0, Math.max(W - W * k, W / 2 - k * cx)), y = Math.min(0, Math.max(H - H * k, H / 2 - k * cy));
  return { k, x, y };
}

function applyZoom(animate) {
  map.t = zoomed ? map.frame : { k: 1, x: 0, y: 0 };
  const tr = `translate(${map.t.x},${map.t.y}) scale(${map.t.k})`;
  $("#zoom").textContent = zoomed ? "Show whole world" : "Zoom to matches";
  $("#zoom").hidden = map.frame.k === 1; // matches already span the world
  if (animate) {
    map.pins.transition().duration(150).style("opacity", 0);
    map.g.transition().duration(750).ease(d3.easeCubicInOut).attr("transform", tr).on("end", drawPins);
  } else { map.g.attr("transform", tr); drawPins(); }
}

function drawPins() {
  const { k, x, y } = map.t;
  const scale = W / $("#map").getBoundingClientRect().width; // keep labels ~12.5px on screen
  const fs = 12.5 * scale;
  const pins = map.top.filter((c) => c.p >= 0.03).slice(0, 4).map((c) => {
    const info = META.countries[c.iso], xy = map.proj([info.lon, info.lat]);
    return { ...c, name: info.name, px: xy[0] * k + x, py: xy[1] * k + y };
  }).filter((c) => c.px > 0 && c.px < W && c.py > 0 && c.py < H);
  const r0 = 7 * scale, placed = pins.map((c) => ({ x: c.px - r0, y: c.py - r0, w: 2 * r0, h: 2 * r0 })); // dots are obstacles too
  for (const c of pins) {
    const tw = (c.name.length + pct(c.p).length + 1) * fs * 0.58, th = fs * 1.3, gap = 8 * scale;
    const cands = [[gap, -th / 2], [-gap - tw, -th / 2], [-tw / 2, -gap - th], [-tw / 2, gap],
      [gap, -th - gap / 2], [gap, gap / 2], [-gap - tw, -th - gap / 2], [-gap - tw, gap / 2]];
    let best = cands[0];
    for (const [dx, dy] of cands) {
      const b = { x: c.px + dx, y: c.py + dy, w: tw, h: th };
      const fits = b.x > 0 && b.x + tw < W && b.y > 0 && b.y + th < H;
      if (fits && !placed.some((o) => b.x < o.x + o.w && b.x + b.w > o.x && b.y < o.y + o.h && b.y + b.h > o.y)) { best = [dx, dy]; break; }
    }
    c.lx = c.px + best[0]; c.ly = c.py + best[1] + th * 0.78;
    placed.push({ x: c.px + best[0], y: c.py + best[1], w: tw, h: th });
  }
  const g = map.pins.selectAll("g.pin").data(pins, (d) => d.iso).join((e) => {
    const p = e.append("g").attr("class", "pin");
    p.append("circle"); p.append("text").call((t) => { t.append("tspan").attr("class", "n"); t.append("tspan").attr("class", "v"); });
    return p;
  });
  g.select("circle").attr("cx", (d) => d.px).attr("cy", (d) => d.py).attr("r", 4.5 * scale).style("stroke-width", 2 * scale);
  g.select("text").attr("x", (d) => d.lx).attr("y", (d) => d.ly).style("font-size", `${fs}px`).style("stroke-width", `${4 * scale}px`);
  g.select("tspan.n").text((d) => d.name + " ");
  g.select("tspan.v").text((d) => pct(d.p));
  map.pins.interrupt().style("opacity", 0).transition().duration(300).style("opacity", 1);
}

/* ------------------------------------------------------------------ breakdown */
const CHEV = `<svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

function renderTree(h) {
  const max = h.sorted[0].p;
  const row = (name, p, color, leaf, scaleMax) => `<div class="row">${leaf ? "<span></span>" : CHEV}<span class="name">${esc(name)}</span>` +
    `<span class="val">${pct(p)}</span><span class="bar"><span style="width:${(100 * p / scaleMax).toFixed(1)}%;background:${color}"></span></span></div>`;
  let html = "", hidden = 0;
  h.sorted.forEach((c, ci) => {
    if (c.p < 0.005) { hidden += c.p; return; }
    const col = contColor(c.name), light = `color-mix(in oklab, ${col} 55%, var(--surface))`;
    html += `<div class="node${ci === 0 ? " open" : ""}">` + row(c.name, c.p, col, false, max) + `<div class="kids">`;
    for (const s of c.subs) {
      if (s.p < 0.003) continue;
      const kids = s.countries.filter((x) => x.p >= 0.002), shown = kids.slice(0, 5), rest = s.countries.slice(shown.length);
      html += `<div class="node${kids.length ? "" : " leaf"}">` + row(s.name, s.p, light, !kids.length, max) + `<div class="kids">`;
      for (const x of shown) html += `<div class="node leaf">` + row(x.name, x.p, light, true, max) + `</div>`;
      const restP = rest.reduce((a, x) => a + x.p, 0);
      if (rest.length && restP >= 0.001) html += `<p class="more">${rest.length} more ${rest.length === 1 ? "country" : "countries"} · ${pct(restP)}</p>`;
      html += `</div></div>`;
    }
    html += `</div></div>`;
  });
  if (hidden > 0.0005) html += `<p class="more">Other continents together: ${pct(hidden)}</p>`;
  const tree = $("#tree");
  tree.innerHTML = html;
  tree.querySelectorAll(".node:not(.leaf) > .row").forEach((r) => (r.onclick = () => r.parentElement.classList.toggle("open")));
  // open the top subregion of the top continent too
  tree.querySelector(".node.open > .kids > .node:not(.leaf)")?.classList.add("open");
}

/* ------------------------------------------------------------------ traits */
function renderTraits(f) {
  const C = META.classes;
  const order = (h) => h.p.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const race = order(f.race), rset = new Set(f.race.set), rn = (i) => RACE_NAMES[C.race[i]] || C.race[i];
  const raceHtml = race.map(([p, i]) => `<div class="hbar${rset.has(i) ? "" : " dim"}"><span>${esc(rn(i))}</span>` +
    `<span class="t"><span style="width:${(100 * p).toFixed(1)}%"></span></span><span class="v">${pct(p)}</span></div>`).join("");
  const [gTop, gi] = order(f.gender)[0];
  const ageTop = order(f.age)[0][1], amax = Math.max(...f.age.p), aset = [...f.age.set].sort((a, b) => a - b);
  const ageLab = (i) => C.age[i].replace("-", "–");
  const range = aset.length > 1 ? `${C.age[aset[0]].split("-")[0]}–${C.age[aset.at(-1)].split("-").at(-1).replace("+", "")}${C.age[aset.at(-1)].endsWith("+") ? "+" : ""}` : ageLab(aset[0]);
  $("#traits").innerHTML =
    `<div class="trait"><div class="trait-head"><h4>Perceived ethnicity</h4><strong>${esc(rn(race[0][1]))}</strong></div>${raceHtml}` +
    `<p class="set">90% set: ${f.race.set.map((i) => esc(rn(i))).join(", ")}</p></div>` +
    `<div class="trait"><div class="trait-head"><h4>Perceived gender</h4><strong>${esc(C.gender[gi])} · ${pct(gTop)}</strong></div>` +
    `<div class="split">${C.gender.map((_, i) => `<span style="flex:${Math.max(f.gender.p[i], 0.004)}"></span>`).join("")}</div>` +
    `<div class="split-labels">${C.gender.map((g, i) => `<span>${esc(g)} ${pct(f.gender.p[i])}</span>`).join("")}</div></div>` +
    `<div class="trait"><div class="trait-head"><h4>Perceived age</h4><strong>${ageLab(ageTop)} years</strong></div>` +
    `<div class="ages">${f.age.p.map((p, i) => `<div class="${i === ageTop ? "peak" : ""}" title="${ageLab(i)}: ${pct(p)}"><span style="height:${(100 * p / amax).toFixed(1)}%"></span></div>`).join("")}</div>` +
    `<div class="age-labels">${C.age.map((a) => `<span>${a.split("-")[0]}</span>`).join("")}</div>` +
    `<p class="set">90% range: ${range} years</p></div>`;
}

document.addEventListener("DOMContentLoaded", () => init().catch((e) => toast("Could not load the app: " + e.message)));
