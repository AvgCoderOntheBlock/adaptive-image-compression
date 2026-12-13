const $ = (id) => document.getElementById(id);
const target = () => document.querySelector(":checked").value;
const size = (n) =>
  n < 1000
    ? n + " B"
    : n < 1e6
      ? (n / 1000).toFixed(1) + " KB"
      : (n / 1e6).toFixed(2) + " MB";
const url64 = (s) => "data:image/png;base64," + s;
let file,
  url,
  download,
  busy = false;
function reset() {
  for (const id of ["after", "tags", "line", "slider", "result"])
    $(id).hidden = true;
  $("empty").hidden = false;
  $("status").textContent = "";
  $("run").textContent = "Compress image";
  $("hint").textContent =
    "Or drop a JPEG, PNG, WebP or AVIF here. Up to 20 MB.";
  $("before").src = url;
  URL.revokeObjectURL(download);
  $("save").removeAttribute("href");
}
function select(f, sample = false) {
  if (!f || busy) return;
  if (f.size > 20 * 1024 * 1024 || !f.size) {
    $("status").textContent = "Choose a nonempty file up to 20 MB.";
    return;
  }
  file = f;
  URL.revokeObjectURL(url);
  url = URL.createObjectURL(f);
  reset();
  $("filename").textContent = sample ? "Alpine lake · Sample" : f.name;
  $("info").textContent = size(f.size);
  $("before").onload = () => {
    if ($("before").src === url)
      $("info").textContent =
        $("before").naturalWidth +
        " × " +
        $("before").naturalHeight +
        " · " +
        size(f.size);
  };
  $("before").onerror = () => {
    $("status").textContent =
      "Preview unavailable. Choose a JPEG, PNG, WebP or AVIF still image.";
  };
}
$("choose").onclick = () => $("upload").click();
$("upload").onchange = (e) => {
  select(e.target.files[0]);
  e.target.value = "";
};
document.querySelector("fieldset").onchange = reset;
$("about").onclick = () => document.querySelector("dialog").showModal();
$("close").onclick = () => document.querySelector("dialog").close();
$("slider").oninput = () =>
  $("stage").style.setProperty("--split", $("slider").value + "%");
window.ondragover = (e) => {
  e.preventDefault();
  $("stage").classList.add("drag");
};
window.ondragleave = () => $("stage").classList.remove("drag");
window.ondrop = (e) => {
  e.preventDefault();
  $("stage").classList.remove("drag");
  select(e.dataTransfer.files[0]);
};
function show(r) {
  const delta = 100 * (1 - r.size / file.size);
  $("before").src = url64(r.reference);
  $("after").src = url64(r.preview);
  for (const id of ["after", "tags", "line", "slider", "result"])
    $(id).hidden = false;
  $("empty").hidden = true;
  $("slider").value = 50;
  $("slider").oninput();
  $("hint").textContent =
    "Drag to compare at " +
    r.dimensions.join(" × ") +
    ". " +
    (r.dimensions.join() != r.original.join()
      ? "Size change includes resizing."
      : "");
  $("change").textContent =
    Math.abs(delta) < 0.05
      ? "Same size"
      : Math.abs(delta).toFixed(1) + "% " + (delta > 0 ? "smaller" : "larger");
  $("bytes").textContent = size(file.size) + " → " + size(r.size);
  $("codec").textContent = r.png
    ? "PNG · Lossless fallback"
    : r.codec + " · Q" + r.quality;
  $("score").textContent = r.ssim.toFixed(4) + " ≥ " + target();
  $("timing").textContent = Math.round(r.total_ms) + " ms";
  $("attempts").textContent =
    r.attempts.length === 1
      ? "1 encoding attempt"
      : r.attempts.length + " encoding attempts";
  $("history").replaceChildren(
    ...r.attempts.map((a) => {
      let p = document.createElement("p");
      p.textContent =
        a.codec +
        (a.q ? " Q" + a.q : "") +
        " · " +
        a.ssim.toFixed(5) +
        " SSIM · " +
        size(a.size) +
        (a.ssim >= r.threshold ? " · Accepted" : " · Retry");
      return p;
    }),
  );
  const buf = Uint8Array.from(atob(r.file), (v) => v.charCodeAt(0));
  download = URL.createObjectURL(
    new Blob([buf], { type: "image/" + r.codec.toLowerCase() }),
  );
  $("save").href = download;
  $("save").download =
    file.name.replace(/\.[^.]*$/, "") + "-compressed." + r.codec.toLowerCase();
  $("run").textContent = "Compress again";
}
$("run").onclick = async () => {
  if (!file || busy) return;
  busy = true;
  reset();
  const controls = [
    $("run"),
    $("choose"),
    $("reset"),
    document.querySelector("fieldset"),
  ];
  controls.forEach((c) => (c.disabled = true));
  $("run").textContent = "Compressing…";
  try {
    const res = await fetch("/compress", {
      method: "POST",
      body: file,
      headers: { "X-SSIM": target() },
    });
    const r = await res.json();
    if (!res.ok) throw Error(r.error);
    show(r);
  } catch (e) {
    $("status").textContent = e.message;
    $("run").textContent = "Try again";
  } finally {
    busy = false;
    controls.forEach((c) => (c.disabled = false));
  }
};
landscape().then((f) => {
  $("reset").onclick = () => select(f, true);
  if (!file) select(f, true);
});
