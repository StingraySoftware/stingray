/*
 * Animation: what does a bispectrum do?
 *
 * We simulate many segments of a light curve. For each of them, and for each pair of frequencies, we
 * multiply three values of its Fourier transform X:
 *
 *     T(f1, f2) = X(f1) X(f2) X*(f1 + f2)
 *
 * T is a complex number, that we draw as an arrow: its direction is phase(f1) + phase(f2) - phase(f1 + f2).
 * The bispectrum is the mean of T over the segments, its direction is the biphase, and the bicoherence is
 * |sum(T)| / sum(|T|), the normalization of Hagihira (2001). This is what Stingray calculates with
 * AveragedBispectrum(lc, segment_size=SEGMENT, bicoherence_norm="hagihira").
 *
 * The noise is Gaussian and constant. Photon noise is stronger when the source is brighter: it is linked
 * to the signal, and gives a small bicoherence, between 0.1 and 0.2 here, also to pairs of frequencies
 * that have no other link. Stingray corrects it with poisson_subtract=True.
 *
 * The patterns of the QPO (web, cross, hypotenuse, diagonal) were described by Maccarone et al. (2011,
 * MNRAS 413, 1819). The product of the QPO and the noise gives the web. The cross and the hypotenuse alone
 * have only half of the waves of this product: they show what the patterns mean, not how a source
 * produces them.
 *
 * No external library is needed, only common.js. The functions that do the calculations are at the top,
 * and can be used without a browser: const { makeSource, makeAverage } = require("./bispectrum.js").
 */
(function () {
  "use strict";

  const common = typeof module !== "undefined" ? require("./common.js") : window.stingrayAnimations;
  const { randomGenerator, svg, path, line, xAxis } = common;

  /* ---------------------------------- Calculations ---------------------------------- */

  const DT = 1 / 64; // Bin time, s
  const SEGMENT = 2; // Length of each segment, s
  const N = SEGMENT / DT;
  const DF = 1 / SEGMENT; // Distance between the Fourier frequencies, Hz
  const MEAN = 20; // Mean flux
  const NOISE = 4; // Standard deviation of the noise in each bin
  const N_FREQ = 12; // Number of values of f1 and f2 in the map

  const wave = (f, t, phase) => Math.cos(2 * Math.PI * f * t + phase);
  const threeWaves = (t, a, b, c) => MEAN + 5 * (wave(2, t, a) + wave(3, t, b) + wave(5, t, c));
  // Position in the cycle, from 0 to 1, of a periodic signal
  const cycle = (f, t, phase) => (f * t + phase / (2 * Math.PI)) % 1;

  const QPO = 4; // Frequency of the quasi-periodic oscillation (QPO), Hz

  // The waves [frequency, amplitude, phase] of a QPO and of broadband noise, for one segment. If the noise
  // changes the strength of the QPO, the light curve contains the product of their waves:
  //
  //     cos(A) cos(B) = cos(A + B) / 2 + cos(A - B) / 2
  //
  // So, a noise wave at the frequency f gives two new waves, at QPO + f and QPO - f, whose phases are the
  // sum and the difference of the phases of the QPO and of the noise wave. "above" and "below" select
  // which of the two are present: both together are the real product.
  function noiseAndQpo({ above = true, below = true, linked = true, harmonic = 0 }) {
    const QPO_AMPLITUDE = 12;
    const STRENGTH = 0.08; // With this value, the noise changes the QPO by about 40% (standard deviation)
    return (phase, gaussian) => {
      const qpoPhase = phase();
      const waves = [[QPO, QPO_AMPLITUDE, qpoPhase], [2 * QPO, harmonic, 2 * qpoPhase]];
      for (let f = DF; f <= N_FREQ * DF; f += DF) {
        const amplitude = (2.1 * Math.hypot(gaussian(), gaussian())) / Math.sqrt(1 + (f / 3) ** 2);
        const noisePhase = phase();
        const product = (STRENGTH * QPO_AMPLITUDE * amplitude) / 2;
        waves.push([f, amplitude, noisePhase]);
        if (above) waves.push([QPO + f, product, linked ? qpoPhase + noisePhase : phase()]);
        if (below && f < QPO) waves.push([QPO - f, product, linked ? qpoPhase - noisePhase : phase()]);
      }
      return waves;
    };
  }

  // The signals in the menu. They have either a function "flux" of the time and of a, b and c, that are new
  // random phases, between 0 and 2 pi, in each segment; or a function that returns the "waves" of a segment.
  // The reader starts from the pair of frequencies in "pair", and from "segments" segments. "about" is
  // the first sentence of the explanation.
  const SIGNALS = {
    linked: {
      label: "three waves, linked phases",
      pair: [2, 3],
      flux: (t, a, b) => threeWaves(t, a, b, a + b),
    },
    independent: {
      label: "three waves, independent phases",
      pair: [2, 3],
      flux: threeWaves,
    },
    pulses: {
      label: "narrow pulses",
      pair: [1.5, 1.5],
      flux: (t, a) => 12 + 32 * Math.exp(-0.5 * ((cycle(1.5, t, a) - 0.5) / 0.1) ** 2),
    },
    sawtooth: {
      label: "slow rise and fast decay",
      pair: [1.5, 1.5],
      // Rises for 80% of the cycle, decays for 20%
      flux: (t, a) => {
        const x = cycle(1.5, t, a);
        return 6 + 28 * (x < 0.8 ? x / 0.8 : (1 - x) / 0.2);
      },
    },
    qpo: {
      label: "QPO and noise, independent",
      pair: [1, QPO],
      segments: 100,
      about: "The noise and the QPO at 4 Hz are independent: the only link is between the QPO and its " +
        "harmonic, the wave at 8 Hz. The power spectrum is almost the same as for the web.",
      waves: noiseAndQpo({ linked: false, harmonic: 4 }),
    },
    web: {
      label: "QPO and noise: web",
      pair: [1, QPO],
      segments: 100,
      about: "The noise changes the strength of the QPO: this gives a cross and a hypotenuse, together " +
        "called a web.",
      waves: noiseAndQpo({ harmonic: 4 }),
    },
    cross: {
      label: "QPO and noise: cross",
      pair: [1, QPO],
      segments: 100,
      about: "Here, only the waves above the frequency of the QPO are linked to it: this gives a cross.",
      waves: noiseAndQpo({ below: false }),
    },
    hypotenuse: {
      label: "QPO and noise: hypotenuse",
      pair: [1, QPO - 1],
      segments: 100,
      about: "Here, only the waves below the frequency of the QPO are linked to it: this gives a " +
        "hypotenuse.",
      waves: noiseAndQpo({ above: false }),
    },
    diagonal: {
      label: "QPO with a changing frequency: diagonal",
      pair: [3, 3],
      segments: 100,
      about: "The frequency of the QPO is different in each segment, between 1.5 and 5.5 Hz, and there " +
        "is a second wave at twice its frequency.",
      waves: (phase) => {
        const [f, a] = [1.5 + (4 * phase()) / (2 * Math.PI), phase()];
        return [[f, 12, a], [2 * f, 7, 2 * a]];
      },
    },
  };

  // A source of segments: each call returns the flux in the bins of a new segment.
  function makeSource(name) {
    const random = randomGenerator(1);
    // Random number with a Gaussian distribution (Box-Muller method)
    const gaussian = () =>
      Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    const phase = () => 2 * Math.PI * random();
    const { flux, waves } = SIGNALS[name];
    if (waves) {
      return function nextSegment() {
        const list = waves(phase, gaussian);
        return Array.from({ length: N }, (_, k) =>
          list.reduce((sum, [f, amplitude, a]) => sum + amplitude * wave(f, (k + 0.5) * DT, a), 2 * MEAN) +
            NOISE * gaussian());
      };
    }
    return function nextSegment() {
      const [a, b, c] = [phase(), phase(), phase()];
      return Array.from({ length: N }, (_, k) =>
        flux((k + 0.5) * DT, a, b, c) + NOISE * gaussian());
    };
  }

  // Fourier transform at the frequencies 0, DF, 2 DF... 2 N_FREQ DF. Each value is [real, imaginary].
  function transform(flux) {
    return Array.from({ length: 2 * N_FREQ + 1 }, (_, i) => {
      let [re, im] = [0, 0];
      flux.forEach((x, k) => {
        const angle = (-2 * Math.PI * i * (k + 0.5)) / N;
        re += x * Math.cos(angle);
        im += x * Math.sin(angle);
      });
      return [re, im];
    });
  }

  const multiply = (x, y) => [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];

  // X(f1) X(f2) X*(f1 + f2), where f1 = i DF and f2 = j DF
  function tripleProduct(X, i, j) {
    const [re, im] = X[i + j];
    return multiply(multiply(X[i], X[j]), [re, -im]);
  }

  // Collects segments, and calculates averages over them
  function makeAverage() {
    const transforms = [];
    const powerSum = new Array(2 * N_FREQ + 1).fill(0);
    const cells = {}; // For each pair of frequencies, the sums of T and of |T|
    const cell = (i, j) => (cells[[i, j]] ??= { re: 0, im: 0, abs: 0 });

    function add(flux) {
      const X = transform(flux);
      transforms.push(X);
      X.forEach(([re, im], i) => (powerSum[i] += re * re + im * im));
      for (let i = 1; i <= N_FREQ; i++) {
        for (let j = 1; j <= N_FREQ; j++) {
          const [re, im] = tripleProduct(X, i, j);
          const sum = cell(i, j);
          sum.re += re;
          sum.im += im;
          sum.abs += Math.hypot(re, im);
        }
      }
    }

    return {
      transforms,
      add,
      // In these units, the noise has a power of 2
      power: (i) => (2 * powerSum[i]) / (transforms.length * N * NOISE ** 2),
      bispectrum: (i, j) => [cell(i, j).re, cell(i, j).im].map((x) => x / transforms.length),
      bicoherence: (i, j) => Math.hypot(cell(i, j).re, cell(i, j).im) / cell(i, j).abs,
      biphase: (i, j) => Math.atan2(cell(i, j).im, cell(i, j).re),
    };
  }

  if (typeof module !== "undefined") {
    module.exports = { DF, N_FREQ, SIGNALS, makeSource, makeAverage, tripleProduct };
  }
  if (typeof document === "undefined") return;

  /* ------------------------------------- Drawing ------------------------------------- */

  const START_SEGMENTS = 30;
  const MAX_SEGMENTS = 500;
  const SEGMENTS_PER_SECOND = 5;
  const MAX_FREQ = N_FREQ * DF;

  const TEMPLATE = `
    <div class="controls">
      <label>Signal: <select></select></label>
      <button type="button" class="play"></button>
      <button type="button" class="more">Add 50 segments</button>
      <button type="button" class="restart">Restart from one segment</button>
      <label class="slider">f₁:
        <input type="range" class="f1" min="${DF}" max="${MAX_FREQ}" step="${DF}">
        <output></output>
      </label>
      <label class="slider">f₂:
        <input type="range" class="f2" min="${DF}" max="${MAX_FREQ}" step="${DF}">
        <output></output>
      </label>
    </div>
    <div class="panels equal">
      <div class="panel"><h4>1. The last segment, and three of its waves</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Simulated light curve of the last segment, and its waves at the frequencies f1, f2
                         and f1 + f2"></svg></div>
      <div class="panel"><h4>2. Power spectrum, mean of all segments</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Mean power as a function of frequency"></svg></div>
      <div class="panel"><h4>3. One arrow per segment, for f₁ and f₂</h4>
        <svg viewBox="0 0 400 320" role="img"
             aria-label="The arrows of all segments, one after the other, and their sum"></svg></div>
      <div class="panel"><h4>4. Bicoherence, for all pairs of frequencies</h4>
        <svg viewBox="0 0 400 320" role="img"
             aria-label="Map of the bicoherence as a function of f1 and f2"></svg></div>
    </div>
    <p class="message" aria-live="polite"></p>`;

  function start(root) {
    root.innerHTML = TEMPLATE;
    const find = (selector) => root.querySelector(selector);
    const [select, playButton, moreButton, restartButton, message] =
      ["select", ".play", ".more", ".restart", ".message"].map(find);
    const sliders = [".f1", ".f2"].map(find);
    const [lcPlot, powerPlot, arrowPlot, mapPlot] = root.querySelectorAll("svg");
    for (const name in SIGNALS) select.add(new Option(SIGNALS[name].label, name));

    // 1. The light curve, and the three waves below it
    const WAVES_Y = [142, 171, 200];
    const lcX = xAxis(lcPlot, 58, 390, 222, SEGMENT, "Time (s)");
    svg("text", { x: 14, y: 60, "text-anchor": "middle", transform: "rotate(-90 14 60)" }, lcPlot,
      "Flux");
    const lcCurve = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 2 }, lcPlot);
    const waves = ["f₁", "f₂", "f₁+f₂"].map((label, i) => {
      line(58, WAVES_Y[i], 390, WAVES_Y[i], "var(--grid)", lcPlot);
      svg("text", { x: 52, y: WAVES_Y[i] + 4, "text-anchor": "end" }, lcPlot, label);
      return svg("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 1.5 }, lcPlot);
    });

    // 2. The power spectrum
    const powerX = xAxis(powerPlot, 30, 390, 222, 2 * MAX_FREQ, "Frequency (Hz)");
    svg("text", { x: 14, y: 125, "text-anchor": "middle", transform: "rotate(-90 14 125)" }, powerPlot,
      "Power");
    const markers = ["f₁", "f₂", "f₁+f₂"].map((label) => {
      const group = svg("g", {}, powerPlot);
      line(0, 20, 0, 222, "var(--muted)", group).setAttribute("stroke-dasharray", "4 4");
      return { group, text: svg("text", { x: 0, y: 12, "text-anchor": "middle" }, group, label) };
    });
    const powerCurve = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 2 }, powerPlot);

    // 3. The arrows. If they were all aligned, their sum would arrive at the circle.
    const [CX, CY, RADIUS] = [200, 160, 135];
    line(CX - RADIUS, CY, CX + RADIUS, CY, "var(--grid)", arrowPlot);
    line(CX, CY - RADIUS, CX, CY + RADIUS, "var(--grid)", arrowPlot);
    svg("circle", { cx: CX, cy: CY, r: RADIUS, fill: "none", stroke: "var(--muted)",
      "stroke-dasharray": "4 4" }, arrowPlot);
    svg("text", { x: CX, y: CY - RADIUS - 8, "text-anchor": "middle" }, arrowPlot,
      "circle: all the arrows aligned");
    const sumArrow = svg("line",
      { stroke: "var(--result)", "stroke-opacity": 0.4, "stroke-width": 9, x1: CX, y1: CY }, arrowPlot);
    const arrows = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 1.2 }, arrowPlot);
    const joints = svg("g", { fill: "var(--signal)" }, arrowPlot);
    const sumPoint = svg("circle",
      { r: 6, fill: "var(--result)", stroke: "#ffffff", "stroke-width": 2 }, arrowPlot);
    const summary = svg("text", { x: CX, y: 316, "text-anchor": "middle" }, arrowPlot);

    // 4. The map, one square per pair of frequencies, and its colour scale
    const [MX, MY, CELL] = [52, 270, 21];
    const cellAt = (i, j) => ({ x: MX + (i - 1) * CELL, y: MY - j * CELL });
    const squares = [];
    for (let i = 1; i <= N_FREQ; i++) {
      for (let j = 1; j <= N_FREQ; j++) {
        const attributes = { ...cellAt(i, j), width: CELL, height: CELL, fill: "var(--result)" };
        const square = svg("rect", attributes, mapPlot);
        square.style.cursor = "pointer";
        square.addEventListener("click", () => {
          pair = [i, j];
          update();
        });
        squares.push({ i, j, square });
      }
    }
    svg("rect", { x: MX, y: MY - N_FREQ * CELL, width: N_FREQ * CELL, height: N_FREQ * CELL, fill: "none",
      stroke: "var(--muted)" }, mapPlot);
    const cursor = svg("rect", { width: CELL, height: CELL, fill: "none", stroke: "var(--ink)",
      "stroke-width": 2.5 }, mapPlot);
    for (let f = 1; f <= MAX_FREQ; f++) {
      const { x, y } = cellAt(f / DF, f / DF);
      svg("text", { x: x + CELL / 2, y: MY + 16, "text-anchor": "middle" }, mapPlot, String(f));
      svg("text", { x: MX - 6, y: y + CELL / 2 + 4, "text-anchor": "end" }, mapPlot, String(f));
    }
    svg("text", { x: MX + (N_FREQ * CELL) / 2, y: MY + 36, "text-anchor": "middle" }, mapPlot, "f₁ (Hz)");
    svg("text", { x: 20, y: 144, "text-anchor": "middle", transform: "rotate(-90 20 144)" }, mapPlot,
      "f₂ (Hz)");
    for (let k = 0; k < 20; k++) {
      svg("rect", { x: 330, y: 220 - k * 8, width: 16, height: 8, fill: "var(--result)",
        "fill-opacity": (k + 0.5) / 20 }, mapPlot);
    }
    svg("rect", { x: 330, y: 68, width: 16, height: 160, fill: "none", stroke: "var(--muted)" }, mapPlot);
    svg("text", { x: 352, y: 232 }, mapPlot, "0");
    svg("text", { x: 352, y: 152 }, mapPlot, "0.5");
    svg("text", { x: 352, y: 72 }, mapPlot, "1");

    let nextSegment, average, flux;
    let pair; // f1 and f2, in units of DF
    let playing = false;
    let last = 0;
    let waiting = 0; // Fraction of a segment that is waiting to be added

    const nSegments = () => average.transforms.length;

    function addSegments(n) {
      for (let k = 0; k < n && nSegments() < MAX_SEGMENTS; k++) {
        flux = nextSegment();
        average.add(flux);
      }
      if (nSegments() >= MAX_SEGMENTS) playing = false;
    }

    function restart(n) {
      nextSegment = makeSource(select.value);
      average = makeAverage();
      waiting = 0;
      addSegments(n);
    }

    function draw() {
      const [i, j] = pair;
      const n = nSegments();

      const top = Math.max(55, ...flux);
      lcCurve.setAttribute("d", path(flux.map((x, k) => [lcX((k + 0.5) * DT), 120 - (115 * x) / top])));
      const components = [i, j, i + j].map((m) => average.transforms[n - 1][m]);
      const waveScale = Math.min(2, (13 * N) / 2 / Math.max(...components.map((x) => Math.hypot(...x))));
      [i, j, i + j].forEach((m, w) => {
        const [re, im] = components[w];
        const points = Array.from({ length: 201 }, (_, k) => {
          const angle = (2 * Math.PI * m * k) / 200;
          const value = (2 / N) * (re * Math.cos(angle) - im * Math.sin(angle));
          return [lcX((k / 200) * SEGMENT), WAVES_Y[w] - waveScale * value];
        });
        waves[w].setAttribute("d", path(points));
      });

      const powers = Array.from({ length: 2 * N_FREQ }, (_, m) => average.power(m + 1));
      const maxPower = Math.max(...powers);
      powerCurve.setAttribute("d",
        path(powers.map((p, m) => [powerX((m + 1) * DF), 222 - (195 * p) / maxPower])));
      [i, j, i + j].forEach((m, w) =>
        markers[w].group.setAttribute("transform", `translate(${powerX(m * DF)} 0)`));
      // The labels of f1 and f2 would overlap if the frequencies are close
      const close = Math.abs(i - j) <= 1;
      markers[0].text.setAttribute("x", close ? (i <= j ? -9 : 9) : 0);
      markers[1].text.setAttribute("x", close ? (i <= j ? 9 : -9) : 0);

      const products = average.transforms.map((X) => tripleProduct(X, i, j));
      const scale = RADIUS / products.reduce((sum, p) => sum + Math.hypot(...p), 0);
      let [x, y] = [CX, CY];
      const points = [[x, y], ...products.map(([re, im]) => [(x += scale * re), (y -= scale * im)])];
      arrows.setAttribute("d", path(points));
      joints.replaceChildren();
      if (n <= 100) points.forEach(([cx, cy]) => svg("circle", { cx, cy, r: 1.8 }, joints));
      sumArrow.setAttribute("x2", x);
      sumArrow.setAttribute("y2", y);
      sumPoint.setAttribute("cx", x);
      sumPoint.setAttribute("cy", y);
      const biphase = Math.round((average.biphase(i, j) * 180) / Math.PI);
      summary.textContent =
        `${n} segment${n > 1 ? "s" : ""}: bicoherence ${average.bicoherence(i, j).toFixed(2)}, ` +
        `biphase ${biphase}°`;

      for (const s of squares) s.square.setAttribute("fill-opacity", average.bicoherence(s.i, s.j));
      const { x: cx, y: cy } = cellAt(i, j);
      cursor.setAttribute("x", cx);
      cursor.setAttribute("y", cy);
    }

    // For the signals with a QPO: where the pair of frequencies is in the pattern, or "" if it is outside
    function position(i, j) {
      const signal = select.value;
      const q = QPO / DF;
      const inMap = (name) => signal === "web" || signal === name;
      if (signal === "diagonal") {
        const onDiagonal = Math.abs(i - j) <= 1 && Math.min(i, j) >= 3 && Math.max(i, j) <= 11;
        return onDiagonal
          ? "This pair is on the diagonal. Only the segments with the QPO close to these frequencies have " +
            "long arrows."
          : "";
      }
      if (i === q && j === q && inMap("qpo")) return "This pair links the QPO to its harmonic, at 8 Hz.";
      if (i + j === q && inMap("hypotenuse")) {
        return "This pair is on the hypotenuse: f₁ + f₂ is the frequency of the QPO.";
      }
      if ((i === q) !== (j === q) && inMap("cross")) {
        return `This pair is on the cross: ${i === q ? "f₁" : "f₂"} is the frequency of the QPO.`;
      }
      if (i + j === 2 * q && signal === "web") {
        return "This pair is on a second, weaker hypotenuse: f₁ + f₂ is the frequency of the harmonic.";
      }
      return "";
    }

    function explain() {
      const [i, j] = pair;
      const n = nSegments();
      const biphase = Math.abs(average.biphase(i, j)) * (180 / Math.PI);
      // If the directions are random, the probability to go so far is about exp(-9)
      const products = average.transforms.map((X) => Math.hypot(...tripleProduct(X, i, j)));
      const sumOfSquares = products.reduce((sum, p) => sum + p * p, 0);
      const isLinked = average.bicoherence(i, j) > 0.3 &&
        (n * Math.hypot(...average.bispectrum(i, j))) ** 2 > 9 * sumOfSquares;
      const threePeaks = [i, j, i + j].every((m) => average.power(m) > 6);
      if (n === 1) {
        message.textContent =
          "With one segment there is only one arrow, and the bicoherence is 1 for all the pairs, whatever " +
          "the signal: it gives no information. Add more segments.";
      } else if (n < 10) {
        message.textContent =
          "With a few segments, the arrows can be aligned by chance: the bicoherence is high also for " +
          "frequencies that have nothing in common. Add more segments.";
      } else if (SIGNALS[select.value].about) {
        const place = position(i, j);
        const b = average.bicoherence(i, j);
        message.textContent = SIGNALS[select.value].about + " " + place + " " +
          (place
            ? b > 0.4
              ? "The phases are linked: the arrows point in about the same direction."
              : "The phases are linked, but the other noise at these frequencies hides part of the link."
            : b > 0.4
              ? "This pair is outside the pattern, but few segments have long arrows here, and these can " +
                "be partly aligned."
              : "This pair is outside the pattern: the arrows cancel out, or almost.");
      } else if (isLinked) {
        const shape =
          biphase < 45
            ? "They point to the right (biphase close to 0°): the light curve has high, narrow peaks, and " +
              "wide, shallow valleys."
            : biphase < 135
              ? "They point up or down (biphase close to 90° or -90°): the light curve does not rise and " +
                "decay at the same speed."
              : "They point to the left (biphase close to 180°): the light curve has wide peaks, and " +
                "deep, narrow valleys.";
        message.textContent =
          "The phases are linked: in all the segments the arrows point in about the same direction, and " +
          "their sum goes far. " + shape;
      } else if (threePeaks) {
        message.textContent =
          "The power spectrum has peaks at the three frequencies, but in each segment the arrow points in " +
          "a random direction, and the arrows cancel out: the three waves are independent. The power " +
          "spectrum alone cannot tell.";
      } else {
        message.textContent =
          "At least one of the three frequencies contains only noise, that has random phases: the arrows " +
          "cancel out, and the bicoherence gets closer to zero as we add segments.";
      }
    }

    function update() {
      playButton.textContent = playing ? "■ Stop" : "▶ Add segments";
      playButton.disabled = moreButton.disabled = nSegments() >= MAX_SEGMENTS;
      sliders.forEach((slider, k) => {
        slider.value = pair[k] * DF;
        slider.nextElementSibling.textContent = (pair[k] * DF).toFixed(1) + " Hz";
      });
      draw();
      explain();
    }

    function frame(now) {
      if (!playing) return;
      // The browser stops calling us when the page is hidden: do not jump ahead after that.
      waiting += (SEGMENTS_PER_SECOND * Math.min(now - last, 100)) / 1000;
      last = now;
      if (waiting >= 1) {
        addSegments(Math.floor(waiting));
        waiting %= 1;
        update();
      }
      if (playing) requestAnimationFrame(frame);
    }

    playButton.addEventListener("click", () => {
      playing = !playing;
      update();
      if (playing) {
        last = performance.now();
        requestAnimationFrame(frame);
      }
    });
    moreButton.addEventListener("click", () => {
      addSegments(50);
      update();
    });
    restartButton.addEventListener("click", () => {
      restart(1);
      update();
    });
    sliders.forEach((slider, k) =>
      slider.addEventListener("input", () => {
        pair[k] = Math.round(slider.value / DF);
        update();
      }));

    function setSignal() {
      pair = SIGNALS[select.value].pair.map((f) => f / DF);
      restart(SIGNALS[select.value].segments ?? START_SEGMENTS);
      update();
    }
    select.addEventListener("change", setSignal);
    setSignal();
  }

  document.querySelectorAll('[data-animation="bispectrum"]').forEach(start);
})();
