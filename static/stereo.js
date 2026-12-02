// Front-end for Parts 1 and 3: upload -> rectified left image on a canvas -> click points -> /api/measure.
const S = {};
const $ = id => document.getElementById(id);

function setup(p) {
  const c = $(p + "-canvas");
  S[p] = { sid: null, img: null, pts: [] };
  c.addEventListener("click", e => {
    if (!S[p].img) return;
    if (S[p].demoActive) { S[p].pts = []; S[p].demoActive = false; }
    const r = c.getBoundingClientRect();
    S[p].pts.push([(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height]);
    draw(p);
  });
  $(p + "-undo").onclick = () => { S[p].pts.pop(); draw(p); };
  $(p + "-clear").onclick = () => { S[p].pts = []; draw(p); $(p + "-out").textContent = ""; };
  $(p + "-measure").onclick = () => measure(p);
}

async function load(p, url, fd) {
  $(p + "-out").textContent = "Working...";
  const j = await (await fetch(url, { method: "POST", body: fd })).json();
  if (j.error) { $(p + "-out").textContent = "Error: " + j.error; return false; }
  S[p].sid = j.sid; S[p].pts = []; S[p].demoActive = false;
  S[p].status = `Rectified (${j.info}). f = ${j.f.toFixed(1)} px, baseline = ${j.baseline.toFixed(1)} mm.`;
  const img = new Image();
  await new Promise(res => { img.onload = res; img.src = j.left; });
  S[p].img = img; const c = $(p + "-canvas"); c.width = img.width; c.height = img.height; draw(p);
  $(p + "-right-img").src = j.right;
  $(p + "-out").textContent = S[p].status + " Click points on the left image.";
  return true;
}

function draw(p) {
  const st = S[p], c = $(p + "-canvas"), x = c.getContext("2d");
  if (!st.img) return;
  x.drawImage(st.img, 0, 0);
  const mode = $(p + "-mode").value, pts = st.pts;
  x.lineWidth = 2; x.strokeStyle = "#ff3b30"; x.fillStyle = "#ffd60a"; x.font = "16px sans-serif";
  if (mode === "segments" || mode === "wall_segments") {
    for (let i = 0; i + 1 < pts.length; i += 2) { x.beginPath(); x.moveTo(...pts[i]); x.lineTo(...pts[i + 1]); x.stroke(); }
  } else {
    x.beginPath(); pts.forEach((q, i) => i ? x.lineTo(...q) : x.moveTo(...q));
    if (mode !== "circle" && pts.length > 2) x.closePath();
    x.stroke();
  }
  pts.forEach((q, i) => { x.beginPath(); x.arc(q[0], q[1], 4, 0, 7); x.fill(); x.fillText(i + 1, q[0] + 6, q[1] - 6); });
}

async function measure(p) {
  if (!S[p].sid) return;
  const r = await fetch("/api/measure", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid: S[p].sid, mode: $(p + "-mode").value, points: S[p].pts, ref_mm: $(p + "-ref") ? $(p + "-ref").value : "" }) });
  const j = await r.json();
  $(p + "-out").textContent = j.error ? "Error: " + j.error : (S[p].status ? S[p].status + "\n\n" : "") + j.report;
}

setup("p1"); setup("p3");
$("p1-mode").onchange = () => draw("p1");
$("p1-go").onclick = () => {
  S.p1.sampleId = null; $("p1-note").textContent = "";
  const fd = new FormData(); fd.append("left", $("p1-left").files[0]); fd.append("right", $("p1-right").files[0]); fd.append("baseline", $("p1-base").value); fd.append("board", $("p1-board").checked ? "1" : "0"); fd.append("square", $("p1-sq").value);
  load("p1", "/api/p1/rectify", fd);
};
$("p3-go").onclick = () => {
  const fd = new FormData();
  fd.append("left", $("p3-left").files[0]);
  if ($("p3-right").files[0]) fd.append("right", $("p3-right").files[0]);
  fd.append("sbs", $("p3-sbs").checked ? "1" : "0"); fd.append("t", $("p3-t").value); fd.append("offset", $("p3-off").value); fd.append("baseline", $("p3-base").value); fd.append("board", $("p3-board").checked ? "1" : "0"); fd.append("square", $("p3-sq").value);
  load("p3", "/api/p3/frame", fd);
};
$("p3-auto").onclick = async () => {
  if (!S.p3.sid) return;
  $("p3-out").textContent = "Computing disparity + RANSAC planes (can take ~20 s)...";
  const j = await (await fetch("/api/room_auto", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid: S.p3.sid }) })).json();
  if (j.error) { $("p3-out").textContent = "Error: " + j.error; return; }
  $("p3-out").textContent = j.report; $("p3-disp").src = j.disp;
};

// Sample gallery for Part 1: clicking a thumbnail loads that stereo pair; the user then clicks points and presses Measure.
async function loadSample(m, fig) {
  S.p1.sampleId = m.id;
  document.querySelectorAll("#p1-samples figure").forEach(f => f.classList.remove("sel"));
  if (fig) fig.classList.add("sel");
  $("p1-note").textContent = m.title + " - " + m.note + (m.demo && m.demo.truth ? "  " + m.demo.truth : "");
  const fd = new FormData(); fd.append("name", m.id);
  await load("p1", "/api/p1/sample", fd);
}

(async () => {
  const list = await (await fetch("/api/samples")).json();
  const box = $("p1-samples");
  list.forEach(m => {
    const f = document.createElement("figure");
    f.innerHTML = `<img src="${m.thumb}" alt="${m.title}"><figcaption>${m.title}</figcaption>`;
    f.onclick = () => loadSample(m, f);
    box.appendChild(f);
  });
})();
