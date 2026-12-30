"use strict";

const el = id => document.getElementById(id);
const pageSize = 50;
const attempts = [];
const files = new Map();
const fmt = n => n.toLocaleString("en-US");
const number = n => "#" + String(n).padStart(4, "0");
let statusFilter = "all", matches = [], page = 0, current = null;
let poses = [], time = 0, animation = 0, previous = 0;
let generation = 0;

async function fetchData(path, type) {
  const response = await fetch("./data/" + path);
  if (!response.ok) throw Error(path + " unavailable");
  return response[type]();
}

function showError(error) {
  console.error(error);
  el("message").hidden = false;
  el("message").textContent = "Replay unavailable. Serve the docs folder over HTTP and reload.";
}

function loadIndex(groups) {
  for (const group of groups) {
    const grid = group.split === "grid";
    const offset = grid ? 0 : Number(group.split.slice(4)) * 1024;
    let byte = 0;
    group.lengths.forEach((signed, i) => {
      const length = Math.abs(signed);
      attempts.push({
        suite: grid ? "grid" : "test", goal: offset + i + 1, key: group.key,
        id: group.key + "/" + (i + 1), fit: group.fit, seed: group.seed,
        length, success: signed > 0, byte
      });
      // Five signed 16-bit numbers per pose. Goal, start, then one pose per command.
      byte += 10 * (length + 2);
    });
  }
  const lengths = new Set(attempts.map(a => a.length));
  for (const n of [...lengths].sort((a,b) => a - b)) {
    el("length").add(new Option(n + " steps", String(n)));
  }
}

async function readPoses(a) {
  if (!files.has(a.key)) files.set(a.key, fetchData(a.key + ".bin", "arrayBuffer"));
  const data = new DataView(await files.get(a.key), a.byte, 10 * (a.length + 2));
  return Array.from({length: a.length + 2}, (_, i) =>
    [8,8,8,8,8192].map((scale, j) => data.getInt16(10*i + 2*j, true) / scale));
}

function place(piece, circle, [x, y, tx, ty, angle]) {
  piece.setAttribute("transform", "translate(" + tx + " " + ty + ") rotate(" + angle * 180 / Math.PI + ")");
  circle.setAttribute("cx", x);
  circle.setAttribute("cy", y);
}

const points = frames => frames.map(p => p[0] + "," + p[1]).join(" ");

function draw(t) {
  if (!poses.length) return;
  time = Math.max(0, Math.min(current.length, t));
  const tick = Math.floor(time);
  const a = poses[tick], b = poses[tick+1] || a;
  const pose = a.map((v, i) => {
    const diff = b[i] - v;
    const delta = i === 4 ? Math.atan2(Math.sin(diff), Math.cos(diff)) : diff;
    return v + (time - tick) * delta;
  });
  place(el("piece"), el("pusher"), pose);
  el("travelled").setAttribute("points", points([...poses.slice(0, tick+1), pose]));
  el("step").textContent = tick + " / " + current.length;
  el("phase").textContent = tick > current.length-5 ? "Idle" : "Step";
  el("scrub").value = tick;
  el("back").disabled = time === 0;
  el("forward").disabled = time === current.length;
}

function pause() {
  cancelAnimationFrame(animation);
  animation = 0;
  el("symbol").setAttribute("d", "M7 4v16l13-8Z");
  el("play").setAttribute("aria-label", "Play");
}

function animate(now) {
  // The simulator runs at 10 commands per second.
  draw(time + Math.max(0, now - previous) * Number(el("speed").value) / 100);
  previous = now;
  if (time === current.length) pause();
  else animation = requestAnimationFrame(animate);
}

function toggle() {
  if (!poses.length) return;
  if (animation) return pause();
  if (time === current.length) draw(0);
  el("symbol").setAttribute("d", "M6 5h3v14H6ZM15 5h3v14h-3Z");
  el("play").setAttribute("aria-label", "Pause");
  previous = performance.now();
  animation = requestAnimationFrame(animate);
}

function seek(t) {
  pause();
  draw(t);
}

function rows() {
  const start = page * pageSize, end = Math.min(start + pageSize, matches.length);
  el("count").textContent = end ? fmt(start+1) + "–" + fmt(end) + " of " + fmt(matches.length) : "0 matches";
  el("older").disabled = !page;
  el("newer").disabled = end >= matches.length;
  const list = el("rows");
  list.replaceChildren();
  if (!end) {
    const note = document.createElement("p");
    note.textContent = "No matches. Try another goal, length or result.";
    list.append(note);
  }
  for (let index = start; index < end; index++) {
    const a = matches[index];
    const button = document.createElement("button");
    button.className = "row";
    button.dataset.id = a.id;
    const prefix = el("suite").value === "all" ? (a.suite === "grid" ? "D" : "F") : "";
    button.innerHTML = "<b>" + prefix + number(a.goal) + "</b><span>" + a.fit + " / " + a.seed +
      "</span><span>" + a.length + "</span>" +
      (a.success ? "<span>Success</span>" : '<span class="miss">Failure</span>');
    button.addEventListener("click", () => {
      select(a);
      if (matchMedia("(max-width: 760px)").matches) {
        document.querySelector(".player").scrollIntoView({block: "nearest"});
      }
    });
    list.append(button);
  }
  list.scrollTop = 0;
  highlight();
}

function highlight() {
  for (const row of el("rows").querySelectorAll("button")) {
    row.setAttribute("aria-current", String(row.dataset.id === current?.id));
  }
}

async function select(a) {
  pause();
  const request = ++generation;
  current = a;
  poses = [];
  const index = matches.indexOf(a);
  el("prev").disabled = index <= 0;
  el("next").disabled = index === -1 || index === matches.length - 1;
  el("objects").setAttribute("visibility", "hidden");
  el("message").hidden = false;
  for (const key of ["play", "reset", "back", "forward", "scrub"]) el(key).disabled = true;
  if (!a) {
    el("message").textContent = "No matching replay";
    el("name").textContent = "Replays";
    el("details").textContent = el("result").textContent = "";
    el("step").textContent = "0 / 0";
    el("scrub").value = 0;
    return;
  }
  if (Math.floor(index / pageSize) !== page) {
    page = Math.floor(index / pageSize);
    rows();
  } else highlight();
  const selected = el("rows").querySelector('[aria-current="true"]');
  if (selected) {
    const list = el("rows"), top = selected.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (top < 0 || top + selected.offsetHeight > list.clientHeight) list.scrollTop += top;
  }
  history.replaceState(null, "", "#" + a.id);
  el("name").textContent = "Goal " + number(a.goal);
  el("details").textContent = "Fit " + a.fit + " · Seed " + a.seed;
  el("result").textContent = a.success ? "Success" : "Failure";
  el("result").classList.toggle("fail", !a.success);
  el("message").textContent = "Loading replay…";
  try {
    const [goal, ...path] = await readPoses(a);
    if (request !== generation) return;
    poses = path;
    place(el("target").firstElementChild, el("target").lastElementChild, goal);
    el("plan").setAttribute("points", points(poses));
    el("objects").setAttribute("visibility", "visible");
    el("message").hidden = true;
    el("scrub").max = a.length;
    for (const key of ["play", "reset", "scrub"]) el(key).disabled = false;
    draw(0);
  } catch (error) {
    if (request === generation) showError(error);
  }
}

function filter(preferred) {
  const suite = el("suite").value, length = Number(el("length").value);
  const goal = el("find").value.trim().replace(/^#/, "");
  const order = el("order").value;
  matches = attempts.filter(a =>
    (suite === "all" || suite === a.suite) &&
    (statusFilter === "all" || a.success === (statusFilter === "success")) &&
    (!length || length === a.length) && (!goal || Number(goal) === a.goal));
  matches.sort((a,b) =>
    (order === "long" ? b.length-a.length : order === "short" ? a.length-b.length : 0) ||
    b.suite.localeCompare(a.suite) || a.goal-b.goal || a.fit-b.fit || a.seed-b.seed);
  const selected = matches.includes(preferred) ? preferred : matches[0];
  page = selected ? Math.floor(matches.indexOf(selected) / pageSize) : 0;
  rows();
  select(selected);
}

function openHash() {
  const section = location.hash.slice(1);
  if (section === "method" || section === "how-we-used-ai") {
    if (!current) filter();
    history.replaceState(null, "", "#" + section);
    el(section).scrollIntoView();
    return;
  }
  const linked = attempts.find(a => "#" + a.id === location.hash);
  if (linked) {
    el("suite").value = linked.suite;
    el("find").value = el("length").value = "";
    setStatus("all");
  }
  filter(linked);
}

function setStatus(value) {
  statusFilter = value;
  for (const item of el("status").children) item.setAttribute("aria-pressed", String(item.dataset.value === value));
}

function start(groups) {
  loadIndex(groups);
  for (const option of el("suite").options) {
    if (option.value !== "all") option.disabled = !attempts.some(a => a.suite === option.value);
  }
  if (el("suite").selectedOptions[0].disabled) el("suite").value = attempts[0].suite;
  for (const item of el("status").children) {
    item.onclick = () => { setStatus(item.dataset.value); filter(); };
  }
  for (const key of ["length", "suite", "order", "find"]) el(key).oninput = () => filter();
  el("older").onclick = () => { page--; rows(); };
  el("newer").onclick = () => { page++; rows(); };
  el("prev").onclick = () => select(matches[matches.indexOf(current)-1]);
  el("next").onclick = () => select(matches[matches.indexOf(current)+1]);
  el("back").onclick = () => seek(Math.ceil(time)-1);
  el("forward").onclick = () => seek(Math.floor(time)+1);
  el("reset").onclick = () => seek(0);
  el("play").onclick = toggle;
  el("scrub").oninput = () => seek(Number(el("scrub").value));
  document.addEventListener("keydown", event => {
    if (event.ctrlKey || event.altKey || event.metaKey || event.target.matches("input, select")) return;
    if (event.code === "Space" && event.target.matches("button")) return;
    const command = {Space:"play", ArrowLeft:"back", ArrowRight:"forward", KeyJ:"next", KeyK:"prev", KeyR:"reset"}[event.code];
    if (command) { event.preventDefault(); el(command).click(); }
  });
  window.addEventListener("hashchange", openHash);
  openHash();
}

fetchData("index.json", "json").then(start).catch(showError);
