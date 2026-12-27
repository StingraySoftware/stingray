/*
 * Animation: what does the coherence measure?
 *
 * We simulate many segments of a light curve in two energy bands, "hard" and "soft". Part of the variability
 * is the same in the two bands (with a delay), the rest is independent, and the noise is always independent.
 * As in the animation of the cross spectrum, each segment gives an arrow, C = H* S, where H and S are the
 * Fourier transforms of the two bands. If P1 and P2 are the powers of the two bands,
 *
 *     coherence = |sum of C|^2 / (sum of P1 x sum of P2)
 *
 * It is the length of the sum of the arrows, squared, if the length is 1 when the arrows are all aligned and
 * the powers of the two bands are always proportional. The raw coherence is this number, minus a small bias.
 * The intrinsic coherence also removes the effect of the noise. They are the same as in Stingray:
 * raw_coherence() and intrinsic_coherence() of AveragedCrossspectrum(hard, soft, segment_size=SEGMENT). See
 * the page on the coherence for the formulas.
 *
 * No external library is needed, only common.js and two_bands.js. The functions that do the calculations are
 * at the top, and can be used without a browser:
 * const { makeSource, makeAverage } = require("./coherence.js").
 */
(function () {
  "use strict";

  const common = typeof module !== "undefined" ? require("./common.js") : window.stingrayAnimations;
  const { randomGenerator, svg, path, line, xAxis } = common;
  const { N, DF, N_FREQ, MEAN, gaussianGenerator, waveAmplitude, addWave, transform, crossProduct,
    makeBandsPlot, makeArrowPlot } = typeof module !== "undefined" ? require("./two_bands.js") : common;

  /* ---------------------------------- Calculations ---------------------------------- */

  const DELAY = 0.1; // Delay of the hard band, s
  const SECOND_DELAY = 0.35; // Delay of the second component, if there is one, s

  // The signals in the menu. "coherence" is the coherence of the two bands without noise, at the frequency f.
  const SIGNALS = {
    same: { label: "same coherence at all frequencies", coherence: (f, shared) => shared },
    slow: { label: "only slow variations are shared", coherence: (f) => 1 / (1 + (f / 2) ** 6) },
    // Two waves with the same power and different phases: their sum has a power cos^2(phase difference / 2)
    two: {
      label: "two components, with different delays",
      coherence: (f) => Math.cos(Math.PI * f * (SECOND_DELAY - DELAY)) ** 2,
    },
  };

  // A source of segments: each call returns the flux in the bins of a new segment, in the two bands.
  // shared: coherence of the signal "same". noise: standard deviation of the noise in each bin.
  function makeSource(name, shared, noise) {
    const gaussian = gaussianGenerator(randomGenerator(1));
    return function nextSegment() {
      const newBand = () => Array.from({ length: N }, () => MEAN + noise * gaussian());
      const [hard, soft] = [newBand(), newBand()];
      for (let i = 1; i < N / 2; i++) {
        const [first, second] = [0, 1].map(() => [gaussian(), gaussian()]);
        const add = (band, wave, power, late) =>
          addWave(band, i, wave.map((x) => waveAmplitude(i) * Math.sqrt(power) * x), late);
        if (name === "two") {
          // Both components are in both bands
          add(soft, first, 0.5, 0);
          add(soft, second, 0.5, 0);
          add(hard, first, 0.5, DELAY);
          add(hard, second, 0.5, SECOND_DELAY);
        } else {
          // The first component is in both bands, the second one only in the hard band
          const coherence = SIGNALS[name].coherence(i * DF, shared);
          add(soft, first, 1, 0);
          add(hard, first, coherence, DELAY);
          add(hard, second, 1 - coherence, 0);
        }
      }
      return { hard, soft };
    };
  }

  // The 68% interval of the intrinsic coherence, as in stingray.fourier.intrinsic_coherence: all the values
  // that are within one standard deviation from the measured one. The standard deviation is the one that we
  // would have if that value were the true coherence. P1, P2: powers. S1, S2: powers without the noise.
  function coherenceInterval(measured, P1, P2, S1, S2, n) {
    const [r1, r2] = [P1 / S1 - 1, P2 / S2 - 1];
    const q = r1 + r2 + r1 * r2;
    const variance = (g) =>
      Math.max(0, (2 * g * (1 - g) * (1 - g + q) + g ** 2 * (r1 + r2) ** 2) / n) +
      ((0.83 * (P1 * P2 - g * S1 * S2)) / (n * S1 * S2)) ** 2;
    const accepted = (g) => (measured - g) ** 2 <= variance(g);
    // Between an accepted value and a rejected one
    const refine = (inside, outside) => {
      for (let k = 0; k < 30; k++) {
        const middle = (inside + outside) / 2;
        if (accepted(middle)) inside = middle;
        else outside = middle;
      }
      return inside;
    };
    const [STEP, MAX] = [0.01, 2];
    const grid = Array.from({ length: MAX / STEP + 1 }, (_, k) => k * STEP).filter(accepted);
    const [bottom, top] = grid.length ? [grid[0], grid[grid.length - 1]] : [Infinity, -Infinity];
    const [low, high] = [Math.max(0, Math.min(bottom, measured)), Math.max(top, measured)];
    const atZero = Math.sqrt(variance(0));
    return [
      measured <= atZero ? measured - atZero : refine(low, STEP * (Math.ceil(low / STEP - 1e-9) - 1)),
      high >= MAX ? high
        : grid.length || measured >= 0 ? refine(high, STEP * (Math.floor(high / STEP + 1e-9) + 1))
          : measured + atZero,
    ];
  }

  // Collects segments, and calculates averages over them. noise: as in makeSource
  function makeAverage(noise) {
    const segments = []; // The Fourier transforms of the two bands, and their products
    const sums = [Array.from({ length: N_FREQ + 1 }, () => [0, 0, 0, 0])]; // After 0, 1, 2... segments
    const noisePower = N * noise ** 2;

    function add({ hard, soft }) {
      const [H, S] = [transform(hard), transform(soft)];
      const cross = H.map((h, i) => crossProduct(h, S[i]));
      sums.push(sums[segments.length].map(([re, im, p1, p2], i) => [re + cross[i][0], im + cross[i][1],
        p1 + H[i][0] ** 2 + H[i][1] ** 2, p2 + S[i][0] ** 2 + S[i][1] ** 2]));
      segments.push({ H, S, cross });
    }

    // Means at the frequency i DF, over the first n segments
    function means(i, n) {
      const [re, im, P1, P2] = sums[n][i].map((sum) => sum / n);
      return { squared: re ** 2 + im ** 2, P1, P2, S1: P1 - noisePower, S2: P2 - noisePower };
    }

    function raw(i, n = segments.length) {
      const { squared, P1, P2, S1, S2 } = means(i, n);
      return Math.max(0, squared - (P1 * P2 - S1 * S2) / n) / (P1 * P2);
    }

    // It is NaN if the power is lower than the noise
    function intrinsic(i, n = segments.length) {
      const { squared, P1, P2, S1, S2 } = means(i, n);
      if (S1 <= 0 || S2 <= 0) return NaN;
      const signal = squared - (P1 * P2) / n;
      return signal / (S1 * S2 - Math.min(Math.max(signal, 0), S1 * S2) / n);
    }

    function interval(i) {
      const { P1, P2, S1, S2 } = means(i, segments.length);
      const measured = intrinsic(i);
      return Number.isNaN(measured) ? [NaN, NaN]
        : coherenceInterval(measured, P1, P2, S1, S2, segments.length);
    }

    // Length of the sum of the arrows when the coherence is 1
    const fullLength = (i) => Math.sqrt(sums[segments.length][i][2] * sums[segments.length][i][3]);
    return { segments, add, raw, intrinsic, interval, fullLength };
  }

  if (typeof module !== "undefined") {
    module.exports = { DF, N_FREQ, SIGNALS, makeSource, makeAverage };
  }
  if (typeof document === "undefined") return;

  /* ------------------------------------- Drawing ------------------------------------- */

  const START_SEGMENTS = 50;
  const MAX_SEGMENTS = 500;
  const SEGMENTS_PER_SECOND = 5;
  const MAX_FREQ = N_FREQ * DF;

  const TEMPLATE = `
    <div class="controls">
      <label>Signal: <select></select></label>
      <button type="button" class="play"></button>
      <button type="button" class="more">Add 50 segments</button>
      <button type="button" class="restart">Restart from one segment</button>
      <label class="slider">Shared variability:
        <input type="range" class="shared" min="0" max="1" step="0.05" value="0.7">
        <output></output>
      </label>
      <label class="slider">Noise:
        <input type="range" class="noise" min="0" max="5" step="0.5" value="2">
        <output></output>
      </label>
      <label class="slider">Frequency:
        <input type="range" class="freq" min="${DF}" max="${MAX_FREQ}" step="${DF}" value="1">
        <output></output>
      </label>
    </div>
    <div class="panels equal">
      <div class="panel"><h4>1. The last segment, in two energy bands</h4>
        <svg viewBox="0 0 400 290" role="img"
             aria-label="Simulated light curves of the last segment in the soft and hard bands, and their
                         waves at the chosen frequency"></svg></div>
      <div class="panel"><h4>2. One arrow per segment, at this frequency</h4>
        <svg viewBox="0 0 400 290" role="img"
             aria-label="The arrows of all segments, one after the other, and their sum"></svg></div>
      <div class="panel"><h4>3. Coherence at all frequencies</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Raw and intrinsic coherence as a function of frequency"></svg></div>
      <div class="panel"><h4>4. Coherence at this frequency, adding segments</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Raw and intrinsic coherence as a function of the number of segments"></svg></div>
    </div>
    <p class="message" aria-live="polite"></p>`;

  function start(root) {
    root.innerHTML = TEMPLATE;
    const find = (selector) => root.querySelector(selector);
    const [select, playButton, moreButton, restartButton, message] =
      ["select", ".play", ".more", ".restart", ".message"].map(find);
    const [sharedSlider, noiseSlider, freqSlider] = [".shared", ".noise", ".freq"].map(find);
    const [lcPlot, arrowPlot, freqPlot, segmentPlot] = root.querySelectorAll("svg");
    for (const name in SIGNALS) select.add(new Option(SIGNALS[name].label, name));

    const drawSegment = makeBandsPlot(lcPlot);
    const drawArrows = makeArrowPlot(arrowPlot, "circle: coherence 1");

    // 3 and 4. The coherence. The intrinsic one can be lower than 0 or higher than 1.
    const [TOP, BOTTOM, LEFT, RIGHT] = [22, 222, 46, 390];
    const [LOWEST, HIGHEST] = [-0.25, 1.25];
    const toY = (v) =>
      BOTTOM - ((BOTTOM - TOP) * (Math.min(HIGHEST, Math.max(LOWEST, v)) - LOWEST)) / (HIGHEST - LOWEST);
    const INPUT = "#a0a0a0";
    const rawStyle = { fill: "#ffffff", stroke: "var(--ink)", "stroke-width": 1.5 };

    function prepare(parent) {
      const middle = (TOP + BOTTOM) / 2;
      svg("text", { x: 14, y: middle, "text-anchor": "middle", transform: `rotate(-90 14 ${middle})` },
        parent, "Coherence");
      for (const v of [0, 0.5, 1]) {
        line(LEFT, toY(v), RIGHT, toY(v), v ? "var(--grid)" : "var(--muted)", parent);
        svg("text", { x: LEFT - 6, y: toY(v) + 4, "text-anchor": "end" }, parent, String(v));
      }
      const cursor = line(0, TOP, 0, BOTTOM, "var(--muted)", parent);
      cursor.setAttribute("stroke-dasharray", "4 4");
      const input = svg("path", { fill: "none", stroke: INPUT, "stroke-width": 2 }, parent);
      return { cursor, input };
    }
    function moveCursor(cursor, x) {
      cursor.setAttribute("x1", x);
      cursor.setAttribute("x2", x);
    }

    // 3. The coherence at all frequencies
    const freqX = xAxis(freqPlot, LEFT, RIGHT, BOTTOM, MAX_FREQ, "Frequency (Hz)");
    const freqLines = prepare(freqPlot);
    svg("circle", { cx: 160, cy: 8, r: 3.5, ...rawStyle }, freqPlot);
    svg("text", { x: 168, y: 12 }, freqPlot, "raw");
    svg("circle", { cx: 215, cy: 8, r: 3.5, fill: "var(--result)" }, freqPlot);
    svg("text", { x: 223, y: 12 }, freqPlot, "intrinsic");
    line(295, 8, 313, 8, INPUT, freqPlot).setAttribute("stroke-width", 2);
    svg("text", { x: 318, y: 12 }, freqPlot, "simulated");
    const points = svg("g", {}, freqPlot);
    for (let i = 1; i <= N_FREQ; i++) {
      const width = freqX(DF) - freqX(0);
      const area = svg("rect", { x: freqX(i * DF) - width / 2, y: TOP, width, height: BOTTOM - TOP,
        fill: "transparent" }, freqPlot);
      area.style.cursor = "pointer";
      area.addEventListener("click", () => {
        freqSlider.value = i * DF;
        update();
      });
    }

    // 4. The coherence as we add segments. The scale is logarithmic.
    const segmentX = (n) => LEFT + ((RIGHT - LEFT) * Math.log(n)) / Math.log(MAX_SEGMENTS);
    line(LEFT, BOTTOM, RIGHT, BOTTOM, "var(--muted)", segmentPlot);
    for (const n of [1, 5, 10, 50, 100, 500]) {
      line(segmentX(n), BOTTOM, segmentX(n), BOTTOM + 4, "var(--muted)", segmentPlot);
      svg("text", { x: segmentX(n), y: BOTTOM + 18, "text-anchor": "middle" }, segmentPlot, String(n));
    }
    svg("text", { x: (LEFT + RIGHT) / 2, y: BOTTOM + 36, "text-anchor": "middle" }, segmentPlot,
      "Number of segments");
    const segmentLines = prepare(segmentPlot);
    const rawLine = svg("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 1.5 }, segmentPlot);
    const intrinsicLine = svg("path",
      { fill: "none", stroke: "var(--result)", "stroke-width": 2 }, segmentPlot);
    const lastPoints = svg("g", {}, segmentPlot);

    function drawPoint(parent, x, i, size) {
      const [low, high] = average.interval(i);
      if (!Number.isNaN(low)) {
        line(x, toY(low), x, toY(high), "var(--result)", parent).setAttribute("stroke-width", 1.5);
      }
      svg("circle", { cx: x, cy: toY(average.raw(i)), r: size, ...rawStyle }, parent);
      const intrinsic = average.intrinsic(i);
      if (!Number.isNaN(intrinsic)) {
        svg("circle", { cx: x, cy: toY(intrinsic), r: size, fill: "var(--result)" }, parent);
      }
    }

    let nextSegment, average, flux;
    let playing = false;
    let last = 0;
    let waiting = 0; // Fraction of a segment that is waiting to be added

    const nSegments = () => average.segments.length;
    const noise = () => Number(noiseSlider.value);
    const trueCoherence = (f) => SIGNALS[select.value].coherence(f, Number(sharedSlider.value));

    function addSegments(n) {
      for (let k = 0; k < n && nSegments() < MAX_SEGMENTS; k++) {
        flux = nextSegment();
        average.add(flux);
      }
      if (nSegments() >= MAX_SEGMENTS) playing = false;
    }

    function restart(n) {
      nextSegment = makeSource(select.value, Number(sharedSlider.value), noise());
      average = makeAverage(noise());
      waiting = 0;
      addSegments(n);
    }

    function toText(coherence) {
      if (Number.isNaN(coherence)) return "not defined";
      if (Math.abs(coherence) > 2) return "too uncertain";
      return coherence.toFixed(2).replace("-0.00", "0.00");
    }

    function draw() {
      const i = Math.round(freqSlider.value / DF);
      const n = nSegments();
      const { H, S } = average.segments[n - 1];
      drawSegment(flux, { hard: H[i], soft: S[i] }, i);
      drawArrows(average.segments.map((s) => s.cross[i]), average.fullLength(i),
        `${n} segment${n > 1 ? "s" : ""}: raw ${toText(average.raw(i))}, ` +
        `intrinsic ${toText(average.intrinsic(i))}`);

      moveCursor(freqLines.cursor, freqX(i * DF));
      freqLines.input.setAttribute("d", path(Array.from({ length: 101 }, (_, k) =>
        [freqX((k / 100) * MAX_FREQ), toY(trueCoherence((k / 100) * MAX_FREQ))])));
      points.replaceChildren();
      for (let k = 1; k <= N_FREQ; k++) drawPoint(points, freqX(k * DF), k, k === i ? 5.5 : 3.5);

      moveCursor(segmentLines.cursor, segmentX(n));
      const y = toY(trueCoherence(i * DF));
      segmentLines.input.setAttribute("d", path([[LEFT, y], [RIGHT, y]]));
      const numbers = average.segments.map((_, k) => k + 1);
      rawLine.setAttribute("d", path(numbers.map((k) => [segmentX(k), toY(average.raw(i, k))])));
      intrinsicLine.setAttribute("d", path(numbers.map((k) => [segmentX(k), average.intrinsic(i, k)])
        .filter(([, v]) => !Number.isNaN(v)).map(([x, v]) => [x, toY(v)])));
      lastPoints.replaceChildren();
      drawPoint(lastPoints, segmentX(n), i, 5.5);
    }

    function explain() {
      const n = nSegments();
      const f = Number(freqSlider.value);
      const i = Math.round(f / DF);
      const coherence = trueCoherence(f);
      const percent = (100 * coherence).toFixed(0);
      let text;
      if (n === 1) {
        text = "With a single segment there is only one arrow, that always arrives at the circle, even if " +
          "the two bands are independent: the coherence appears only when we compare many segments. (The " +
          "raw coherence is lower than 1 because it includes a small correction for the noise.)";
      } else if (n < 10) {
        text = "With a few segments the coherence is still very uncertain: the arrows of independent bands " +
          "can be aligned by chance. Add more segments.";
      } else if (Number.isNaN(average.intrinsic(i))) {
        text = "At this frequency the power is not higher than the noise, so that the intrinsic coherence " +
          "is not defined. Add more segments, or reduce the noise.";
      } else if (select.value === "two" && coherence < 0.6) {
        text = "Everything is shared: both components are in both bands. But they have different delays, " +
          `and at ${f} Hz they disagree on the direction of the arrows: the coherence is only ` +
          `${coherence.toFixed(2)}. A low coherence does not always mean that the bands are independent.`;
      } else if (coherence < 0.05) {
        text = "At this frequency the two bands are independent: the arrows have random directions and " +
          "cancel out. The intrinsic coherence scatters around zero. It can be negative: this is normal.";
      } else if (noise() === 0) {
        text = `Without noise, the raw and the intrinsic coherence are the same: ${percent}% of the ` +
          "variability in one band can be predicted from the other." +
          (coherence > 0.95 ? " The delay turns all the arrows together, and does not matter." : "");
      } else {
        text = `At ${f} Hz, ${percent}% of the variability of the source in one band can be predicted from ` +
          "the other. The noise is independent in the two bands, and makes the raw coherence lower. The " +
          "intrinsic coherence corrects this effect, but its error bars are larger when there is more noise" +
          (average.intrinsic(i) > 1 ? ", and it can even be higher than 1." : ".");
      }
      message.textContent = text;
    }

    function update() {
      playButton.textContent = playing ? "■ Stop" : "▶ Add segments";
      playButton.disabled = moreButton.disabled = nSegments() >= MAX_SEGMENTS;
      sharedSlider.disabled = select.value !== "same";
      sharedSlider.nextElementSibling.textContent =
        sharedSlider.disabled ? "–" : (100 * sharedSlider.value).toFixed(0) + "%";
      noiseSlider.nextElementSibling.textContent = noise().toFixed(1);
      freqSlider.nextElementSibling.textContent = Number(freqSlider.value).toFixed(2) + " Hz";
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
    select.addEventListener("change", () => {
      restart(START_SEGMENTS);
      update();
    });
    for (const slider of [sharedSlider, noiseSlider]) {
      slider.addEventListener("input", () => {
        // The same random numbers, with another signal or noise
        restart(nSegments());
        update();
      });
    }
    freqSlider.addEventListener("input", update);

    restart(START_SEGMENTS);
    update();
  }

  document.querySelectorAll('[data-animation="coherence"]').forEach(start);
})();
