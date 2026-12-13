// A deterministic landscape for an offline demo, rendered at reference size.
function landscape() {
  const canvas = document.createElement("canvas"),
    c = canvas.getContext("2d");
  canvas.width = 1024;
  canvas.height = 640;
  let seed = 70;
  const rnd = () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  function poly(fill, ...points) {
    c.fillStyle = fill;
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.closePath();
    c.fill();
  }
  function gradient(y, end, a, b) {
    const g = c.createLinearGradient(0, y, 0, end);
    g.addColorStop(0, a);
    g.addColorStop(1, b);
    return g;
  }
  c.fillStyle = gradient(0, 395, "#75bcf5", "#fff4cc");
  c.fillRect(0, 0, 1024, 640);
  c.fillStyle = "#fff4b4";
  c.beginPath();
  c.arc(730, 164, 82, 0, 7);
  c.fill();
  for (const [x, y, w] of [
    [130, 118, 175],
    [40, 158, 144],
    [746, 186, 168],
    [658, 199, 89],
    [463, 90, 85],
  ]) {
    c.fillStyle = "#fff9e9";
    c.beginPath();
    c.ellipse(x, y, w, 4, 0, 0, 7);
    c.fill();
    for (let i = 0; i < 11; i++) {
      c.beginPath();
      c.ellipse(
        x + (rnd() - 0.5) * w * 1.4,
        y - 2,
        w * rnd() * 0.23,
        w * rnd() * 0.09,
        0,
        Math.PI,
        2 * Math.PI,
      );
      c.fill();
    }
  }
  poly(
    "#819fcb",
    [0, 344],
    [195, 190],
    [305, 292],
    [560, 202],
    [630, 252],
    [785, 217],
    [851, 245],
    [970, 138],
    [1024, 213],
    [1024, 400],
    [0, 400],
  );
  poly(
    "#527fc1",
    [0, 364],
    [154, 265],
    [206, 280],
    [336, 145],
    [393, 178],
    [439, 116],
    [553, 263],
    [600, 259],
    [782, 390],
  );
  poly(
    "#3966a2",
    [439, 116],
    [419, 214],
    [485, 330],
    [533, 294],
    [661, 359],
    [553, 263],
  );
  poly(
    "#fff8e7",
    [254, 230],
    [336, 145],
    [393, 178],
    [439, 116],
    [526, 228],
    [471, 188],
    [456, 206],
    [430, 170],
    [384, 246],
    [382, 201],
    [359, 224],
    [330, 183],
    [318, 212],
    [317, 196],
  );
  poly("#b8d8f4", [439, 116], [526, 228], [471, 188], [456, 206], [430, 170]);
  poly("#1c6278", [0, 184], [246, 328], [413, 352], [624, 396], [0, 398]);
  poly(
    "#28877d",
    [1024, 250],
    [920, 282],
    [820, 334],
    [611, 382],
    [431, 400],
    [1024, 400],
  );
  c.fillStyle = gradient(380, 640, "#93e1db", "#1687ae");
  c.fillRect(0, 380, 1024, 260);
  for (let i = 0; i < 340; i++) {
    let x = rnd() * 1024,
      y = 380 + rnd() * 260;
    c.fillStyle =
      Math.abs(x - 735) < 65 + rnd() * 40
        ? "#fff4b39c"
        : i % 2
          ? "#fff9"
          : "#11739640";
    c.fillRect(x, y, rnd() * 65, 1 + rnd() * 2);
  }
  function pine(x, y, h, col) {
    c.fillStyle = col;
    c.fillRect(x - h * 0.018, y - h, h * 0.036, h);
    for (let i = 1; i <= 6; i++) {
      let w = h * (0.035 + 0.026 * i),
        v = y - h + i * h * 0.15;
      poly(col, [x - w, v], [x, v - h * 0.35], [x + w, v], [x, v - h * 0.045]);
    }
  }
  for (let side of [0, 1]) {
    for (let i = 0; i < 170; i++) {
      let x = rnd() * 360;
      pine(
        side ? 1024 - x : x,
        382,
        (365 - x) * (0.06 + rnd() * 0.32),
        side ? "#14655f" : "#134965",
      );
    }
  }
  poly("#144463", [0, 381], [112, 388], [255, 405], [370, 408], [0, 420]);
  poly("#12596b", [1024, 380], [760, 389], [924, 396], [1024, 402]);
  poly("#fffbee", [628, 338], [628, 464], [546, 464]);
  poly("#fc603e", [637, 366], [637, 464], [694, 464]);
  poly("#143857", [540, 471], [702, 471], [679, 486], [566, 486]);
  poly("#ffefe0", [550, 489], [628, 490], [626, 545]);
  poly("#ff9460", [637, 492], [679, 492], [640, 531]);
  for (let i = 0; i < 24; i++) {
    c.fillStyle = "#44afc3";
    c.fillRect(546 + rnd() * 80, 490 + rnd() * 57, 77, 1 + rnd() * 4);
  }
  poly("#123c50", [0, 412], [161, 466], [217, 535], [482, 640], [0, 640]);
  poly("#10374e", [1024, 430], [960, 482], [873, 558], [760, 640], [1024, 640]);
  for (const [x, y, h] of [
    [55, 518, 342],
    [165, 531, 214],
    [233, 581, 146],
    [964, 567, 287],
    [878, 624, 188],
    [1019, 517, 338],
    [324, 634, 122],
  ])
    pine(x, y, h, "#10374e");
  let a = c.getImageData(0, 0, 1024, 640);
  for (let i = 0; i < a.data.length; i += 4) {
    let n = 2 * (rnd() - 0.5);
    for (let k = 0; k < 3; k++) a.data[i + k] += n;
  }
  c.putImageData(a, 0, 0);
  return new Promise((resolve) =>
    canvas.toBlob((b) =>
      resolve(new File([b], "Alpine lake.png", { type: b.type })),
    ),
  );
}
