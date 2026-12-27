/*
 * Animation: what does a Fourier transform do?
 *
 * The light curve is wound around a circle, making f turns per second. The centre of the wound curve is
 * the Fourier transform at the frequency f, divided by the number of bins:
 *
 *     A(f) = sum_k (x_k - <x>) exp(-2 pi i f t_k)
 *
 * and the power is P(f) = 2 |A(f)|^2 / (sum_k x_k), the Leahy normalization. At the frequencies n / T,
 * where T is the length of the light curve, this is what Stingray calculates with
 * Powerspectrum(lc, norm="leahy").
 *
 * No external library is needed. The functions that do the calculations are at the top, and can be used
 * without a browser: const { makeSignal, transform } = require("./fourier_transform.js").
 */
(function () {
  "use strict";

  /* ---------------------------------- Calculations ---------------------------------- */

  const DT = 1 / 64; // Bin time, s
  const LENGTH = 4; // Length of the light curve, s
  const N = LENGTH / DT;
  const MEAN = 10; // Mean counts per bin
  const FREQ_STEP = 0.01; // Hz
  const FREQ_MIN = 0.1;
  const FREQ_MAX = 5;

  const wave = (f, t) => Math.sin(2 * Math.PI * f * t);

  // The expected counts in each bin, for each of the signals in the menu.
  const SIGNALS = {
    one: { label: "one wave, 1.5 Hz", rate: (t) => MEAN + 4 * wave(1.5, t) },
    two: {
      label: "two waves, 1.25 and 3 Hz",
      rate: (t) => MEAN + 3 * wave(1.25, t) + 2 * wave(3, t),
    },
    pulses: {
      label: "pulses, one per second",
      rate: (t) => 6 + 16 * Math.exp(-0.5 * (((t % 1) - 0.5) / 0.1) ** 2),
    },
    noisy: {
      label: "a weak wave, 1.5 Hz, and photon noise",
      rate: (t) => MEAN + 2 * wave(1.5, t),
      noise: true,
    },
  };

  // Random numbers between 0 and 1, always the same for a given seed ("mulberry32" generator).
  function randomGenerator(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let z = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z;
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Random number of photons with a given mean (Knuth's method).
  function poisson(mean, random) {
    const limit = Math.exp(-mean);
    let n = -1;
    for (let p = 1; p > limit; n++) p *= random();
    return n;
  }

  function makeSignal(name) {
    const random = randomGenerator(1);
    const time = Array.from({ length: N }, (_, k) => (k + 0.5) * DT);
    const expected = time.map(SIGNALS[name].rate);
    const counts = SIGNALS[name].noise ? expected.map((c) => poisson(c, random)) : expected;
    const total = counts.reduce((a, b) => a + b, 0);
    return { time, counts, total, excess: counts.map((c) => c - total / N) };
  }

  // The wound curve, its centre and the power at the frequency freq.
  function transform(signal, freq) {
    const curve = signal.time.map((t, k) => {
      const angle = -2 * Math.PI * freq * t;
      return [signal.excess[k] * Math.cos(angle), signal.excess[k] * Math.sin(angle)];
    });
    const centre = [0, 1].map((i) => curve.reduce((sum, p) => sum + p[i], 0) / N);
    const power = (2 * (centre[0] ** 2 + centre[1] ** 2) * N * N) / signal.total;
    return { curve, centre, power };
  }

  if (typeof module !== "undefined") {
    module.exports = { DT, LENGTH, SIGNALS, makeSignal, transform };
  }
  if (typeof document === "undefined") return;

  /* ------------------------------------- Drawing ------------------------------------- */

  const WIND_SECONDS = 8; // Duration of the two animations
  const SCAN_SECONDS = 16;
  const N_FREQ = Math.round((FREQ_MAX - FREQ_MIN) / FREQ_STEP) + 1;
  const freqAt = (i) => FREQ_MIN + i * FREQ_STEP;

  function svg(tag, attributes, parent, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const key in attributes) element.setAttribute(key, attributes[key]);
    if (text) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  const path = (points) =>
    points.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");

  const line = (x1, y1, x2, y2, stroke, parent) =>
    svg("line", { x1, y1, x2, y2, stroke, "stroke-width": 1 }, parent);

  // An x axis with its numbers and title. Returns the function from data to position.
  function xAxis(parent, x0, x1, y, max, title) {
    const scale = (v) => x0 + ((x1 - x0) * v) / max;
    line(x0, y, x1, y, "var(--muted)", parent);
    for (let v = 0; v <= max; v++) {
      line(scale(v), y, scale(v), y + 4, "var(--muted)", parent);
      svg("text", { x: scale(v), y: y + 18, "text-anchor": "middle" }, parent, String(v));
    }
    svg("text", { x: (x0 + x1) / 2, y: y + 36, "text-anchor": "middle" }, parent, title);
    return scale;
  }

  const TEMPLATE = `
    <div class="controls">
      <label>Signal: <select></select></label>
      <button type="button" class="wind"></button>
      <button type="button" class="scan"></button>
      <label class="slider">Frequency:
        <input type="range" min="${FREQ_MIN}" max="${FREQ_MAX}" step="${FREQ_STEP}">
        <output></output>
      </label>
    </div>
    <div class="panels">
      <div class="panel wide"><h4>1. Simulated light curve</h4>
        <svg viewBox="0 0 800 172" role="img"
             aria-label="Simulated light curve: counts per bin as a function of time"></svg></div>
      <div class="panel"><h4>2. The light curve, wound around a circle</h4>
        <svg viewBox="0 0 320 300" role="img"
             aria-label="The light curve wound around a circle, and its centre"></svg></div>
      <div class="panel"><h4>3. Power spectrum</h4>
        <svg viewBox="0 0 480 300" role="img"
             aria-label="Power as a function of frequency"></svg></div>
    </div>
    <p class="message" aria-live="polite"></p>`;

  function start(root) {
    root.innerHTML = TEMPLATE;
    const find = (selector) => root.querySelector(selector);
    const [select, slider, output, message] = ["select", "input", "output", ".message"].map(find);
    const buttons = { wind: find(".wind"), scan: find(".scan") };
    const [lcPlot, circlePlot, powerPlot] = root.querySelectorAll("svg");
    for (const name in SIGNALS) select.add(new Option(SIGNALS[name].label, name));

    // The parts that never change
    const lcTurns = svg("g", {}, lcPlot);
    const lcX = xAxis(lcPlot, 45, 790, 130, LENGTH, "Time (s)");
    svg("text", { x: 14, y: 70, "text-anchor": "middle", transform: "rotate(-90 14 70)" }, lcPlot,
      "Counts per bin");
    const lcMean = line(45, 0, 790, 0, "var(--muted)", lcPlot);
    lcMean.setAttribute("stroke-dasharray", "4 4");
    const lcCurve = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 2 }, lcPlot);
    const lcCursor = line(0, 5, 0, 130, "var(--ink)", lcPlot);
    const lcPoint = svg("circle", { r: 5, fill: "var(--ink)" }, lcPlot);

    const [CX, CY, RADIUS] = [160, 150, 135];
    svg("circle", { cx: CX, cy: CY, r: RADIUS, fill: "none", stroke: "var(--grid)" }, circlePlot);
    line(CX - RADIUS, CY, CX + RADIUS, CY, "var(--grid)", circlePlot);
    line(CX, CY - RADIUS, CX, CY + RADIUS, "var(--grid)", circlePlot);
    const wound = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 1.5 }, circlePlot);
    const hand = line(CX, CY, CX, CY, "var(--ink)", circlePlot);
    const handPoint = svg("circle", { r: 5, fill: "var(--ink)" }, circlePlot);
    const arrow = svg("line", { stroke: "var(--result)", "stroke-width": 4 }, circlePlot);
    const centrePoint = svg("circle",
      { r: 7, fill: "var(--result)", stroke: "#ffffff", "stroke-width": 2 }, circlePlot);

    const freqX = xAxis(powerPlot, 25, 470, 255, FREQ_MAX, "Frequency (Hz)");
    svg("text", { x: 12, y: 130, "text-anchor": "middle", transform: "rotate(-90 12 130)" }, powerPlot,
      "Power");
    const wholeCurve = svg("path", { fill: "none", stroke: "#c4c4c4", "stroke-width": 1.5 }, powerPlot);
    const powerCurve = svg("path", { fill: "none", stroke: "var(--result)", "stroke-width": 2 }, powerPlot);
    const powerDots = svg("g", { fill: "var(--result)" }, powerPlot);
    const freqCursor = line(0, 10, 0, 255, "var(--ink)", powerPlot);
    const powerPoint = svg("circle",
      { r: 7, fill: "var(--result)", stroke: "#ffffff", "stroke-width": 2 }, powerPlot);

    let signal, powers, radiusScale, powerY, index, shown;
    const seen = new Array(N_FREQ).fill(false); // The frequencies that the reader has tried
    let playing = null; // "wind", "scan" or null
    let last = 0;
    let position = 0; // How far the animation is, from 0 to 1

    function setSignal() {
      signal = makeSignal(select.value);
      powers = Array.from({ length: N_FREQ }, (_, i) => transform(signal, freqAt(i)).power);
      const maxPower = Math.max(...powers);
      powerY = (p) => 255 - (235 * p) / maxPower;
      radiusScale = RADIUS / Math.max(...signal.excess.map(Math.abs));
      const top = Math.max(...signal.counts);
      signal.y = (c) => 130 - (120 * c) / top;
      lcCurve.setAttribute("d", path(signal.time.map((t, k) => [lcX(t), signal.y(signal.counts[k])])));
      const meanY = signal.y(signal.total / N);
      lcMean.setAttribute("y1", meanY);
      lcMean.setAttribute("y2", meanY);
      wholeCurve.setAttribute("d", path(powers.map((p, i) => [freqX(freqAt(i)), powerY(p)])));
    }

    // Move to a frequency. All the frequencies in between get their power drawn.
    function setFrequency(i, jump) {
      const from = jump ? i : index;
      for (let j = Math.min(from, i); j <= Math.max(from, i); j++) seen[j] = true;
      index = i;
      shown = 1;
    }

    function draw() {
      const freq = freqAt(index);
      const { curve, centre } = transform(signal, freq);
      const toCircle = (p) => [CX + radiusScale * p[0], CY - radiusScale * p[1]];
      slider.value = freq;
      output.textContent = freq.toFixed(2) + " Hz";

      // One grey band every second turn
      lcTurns.replaceChildren();
      for (let turn = 0; turn < LENGTH * freq; turn += 2) {
        const [x0, x1] = [lcX(turn / freq), lcX(Math.min((turn + 1) / freq, LENGTH))];
        svg("rect", { x: x0, y: 5, width: x1 - x0, height: 125, fill: "#f0f0f0" }, lcTurns);
      }

      // The curve, wound until now, and the hand that is winding it
      const n = Math.max(1, Math.round(shown * N));
      wound.setAttribute("d", path(curve.slice(0, n).map(toCircle)));
      const isWinding = shown < 1;
      for (const element of [lcCursor, lcPoint, hand, handPoint]) {
        element.style.display = isWinding ? "" : "none";
      }
      for (const element of [arrow, centrePoint]) element.style.display = isWinding ? "none" : "";
      const x = lcX(signal.time[n - 1]);
      lcCursor.setAttribute("x1", x);
      lcCursor.setAttribute("x2", x);
      lcPoint.setAttribute("cx", x);
      lcPoint.setAttribute("cy", signal.y(signal.counts[n - 1]));
      const [hx, hy] = toCircle(curve[n - 1]);
      hand.setAttribute("x2", hx);
      hand.setAttribute("y2", hy);
      handPoint.setAttribute("cx", hx);
      handPoint.setAttribute("cy", hy);
      const [ax, ay] = toCircle(centre);
      const ends = { x1: CX, y1: CY, x2: ax, y2: ay };
      for (const key in ends) arrow.setAttribute(key, ends[key]);
      centrePoint.setAttribute("cx", ax);
      centrePoint.setAttribute("cy", ay);

      // In orange, the part of the power spectrum seen until now, with dots at the frequencies n / T
      let d = "";
      powerDots.replaceChildren();
      for (let i = 0; i < N_FREQ; i++) {
        if (!seen[i]) continue;
        const [px, py] = [freqX(freqAt(i)), powerY(powers[i])];
        d += (i && seen[i - 1] ? "L" : "M") + px.toFixed(1) + " " + py.toFixed(1);
        const cycles = freqAt(i) * LENGTH;
        if (Math.abs(cycles - Math.round(cycles)) < 1e-6) {
          svg("circle", { cx: px, cy: py, r: 3.5 }, powerDots);
        }
      }
      powerCurve.setAttribute("d", d);
      freqCursor.setAttribute("x1", freqX(freq));
      freqCursor.setAttribute("x2", freqX(freq));
      powerPoint.setAttribute("cx", freqX(freq));
      powerPoint.setAttribute("cy", powerY(powers[index]));
      powerPoint.style.display = isWinding ? "none" : "";
    }

    function explain() {
      const maxPower = Math.max(...powers);
      const ratio = powers[index] / maxPower;
      // Smaller peaks: only close to the frequencies n / T, because in between the power also
      // oscillates close to a strong peak.
      const nearest = Math.round(freqAt(index) * LENGTH) / LENGTH;
      const isSmallPeak =
        Math.abs(freqAt(index) - nearest) < 0.07 &&
        transform(signal, nearest).power > 0.02 * maxPower;
      if (playing === "wind") {
        message.textContent =
          "The hand makes one turn in each grey or white band of the light curve. Its length is the " +
          "difference between the light curve and its mean (below the mean, it points the other way).";
      } else if (playing === "scan") {
        message.textContent =
          "As the frequency changes, the centre of the wound curve (orange) moves. The power is the " +
          "square of its distance from the centre of the circle, times a constant.";
      } else if (ratio > 0.5) {
        message.textContent =
          "At this frequency the turns keep the pace of the signal: the high points of the light curve " +
          "tend to fall on the same side, the centre of the curve (orange) is far from the middle, and the power " +
          "is high.";
      } else if (isSmallPeak && SIGNALS[select.value].noise) {
        message.textContent =
          "There is no signal at this frequency. But the noise is random: the points never cancel out " +
          "completely, and the power is a bit different from zero.";
      } else if (isSmallPeak) {
        message.textContent =
          "A smaller peak: a weaker part of the signal repeats at this frequency, and moves the centre of " +
          "the curve (orange) a bit away from the middle.";
      } else {
        message.textContent =
          "The orange point is the centre of the wound curve: the farther it is from the middle, the " +
          "higher the power. Here the turns are not in step with the signal, or only in part: most of " +
          "the curve cancels out, and the power is low.";
      }
    }

    function play(name) {
      playing = playing === name ? null : name;
      if (!playing) shown = 1;
      position = 0;
      if (playing === "scan") {
        seen.fill(false);
        setFrequency(0, true);
      } else if (playing === "wind") {
        shown = 0;
      }
      update();
      if (playing) {
        last = performance.now();
        requestAnimationFrame(frame);
      }
    }

    function frame(now) {
      if (!playing) return;
      // The browser stops calling us when the page is hidden: do not jump ahead after that.
      const elapsed = Math.min(now - last, 100) / 1000;
      last = now;
      position += elapsed / (playing === "wind" ? WIND_SECONDS : SCAN_SECONDS);
      if (position >= 1) {
        if (playing === "scan") setFrequency(N_FREQ - 1);
        playing = null;
        shown = 1;
        update();
        return;
      }
      if (playing === "wind") shown = position;
      else setFrequency(Math.round(position * (N_FREQ - 1)));
      draw();
      requestAnimationFrame(frame);
    }

    function update() {
      buttons.wind.textContent = playing === "wind" ? "■ Stop" : "▶ Wind the light curve";
      buttons.scan.textContent = playing === "scan" ? "■ Stop" : "▶ Try all frequencies";
      draw();
      explain();
    }

    select.addEventListener("change", () => {
      playing = null;
      setSignal();
      setFrequency(index, true);
      update();
    });
    slider.addEventListener("input", () => {
      playing = null;
      setFrequency(Math.round((slider.value - FREQ_MIN) / FREQ_STEP));
      update();
    });
    buttons.wind.addEventListener("click", () => play("wind"));
    buttons.scan.addEventListener("click", () => play("scan"));

    setSignal();
    setFrequency(Math.round((1.1 - FREQ_MIN) / FREQ_STEP), true);
    update();
  }

  document.querySelectorAll('[data-animation="fourier_transform"]').forEach(start);
})();
