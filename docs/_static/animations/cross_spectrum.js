/*
 * Animation: what does a cross spectrum do?
 *
 * We simulate many segments of a light curve in two energy bands, "hard" and "soft". The hard band is a
 * delayed copy of the soft one, and the delay can change with the frequency. For each segment and each
 * frequency, we multiply the Fourier transforms of the two bands, H and S:
 *
 *     C(f) = H*(f) S(f)
 *
 * C is a complex number, that we draw as an arrow. The cross spectrum is the mean of C over the segments,
 * its angle is the phase lag, and the time lag is angle / (2 pi f). A positive lag means that the hard band
 * is delayed. This is what Stingray calculates with
 * AveragedCrossspectrum(hard, soft, segment_size=SEGMENT), and its methods phase_lag() and time_lag().
 *
 * We build each segment from waves that are periodic in the segment, so that the delay is exact. In real
 * data, the light curve that enters and leaves the segment because of the delay adds a small error.
 *
 * No external library is needed, only common.js. The functions that do the calculations are at the top,
 * and can be used without a browser: const { makeSource, makeAverage } = require("./cross_spectrum.js").
 */
(function () {
  "use strict";

  const common = typeof module !== "undefined" ? require("./common.js") : window.stingrayAnimations;
  const { randomGenerator, svg, path, line, xAxis } = common;

  /* ---------------------------------- Calculations ---------------------------------- */

  const DT = 1 / 32; // Bin time, s
  const SEGMENT = 4; // Length of each segment, s
  const N = SEGMENT / DT;
  const DF = 1 / SEGMENT; // Distance between the Fourier frequencies, Hz
  const MEAN = 25; // Mean flux
  const NOISE = 2; // Standard deviation of the noise in each bin
  const N_FREQ = 16; // Number of frequencies in the plots
  // Seed of the random numbers. We chose one for which the first segment on the screen is typical: in others,
  // the noise can change the order of the two waves.
  const SEED = 303;

  // The signals in the menu. "lag" is the delay of the hard band, in s, at the frequency f. It is null if
  // the two bands are independent. "range" is the largest time lag in the plot.
  const SIGNALS = {
    delay: { label: "same delay at all frequencies", lag: (f, delay) => delay },
    phase: { label: "same phase lag at all frequencies", lag: (f) => 1 / 6 / f, range: 1 },
    mixed: {
      label: "slow variations delayed, fast ones early",
      lag: (f) => 0.25 - 0.31 * Math.min(1, Math.max(0, f - 1)),
      range: 0.5,
    },
    independent: { label: "independent bands", lag: null, range: 2 },
  };

  // Cosine and sine of the angle 2 pi f t, for the frequency i DF and the time (k + 1/2) DT. There are only
  // 2 N different angles: we calculate them once.
  const ANGLES = Array.from({ length: 2 * N }, (_, j) =>
    [Math.cos((Math.PI * j) / N), Math.sin((Math.PI * j) / N)]);
  const cosSin = (i, k) => ANGLES[(i * (2 * k + 1)) % (2 * N)];

  // A source of segments: each call returns the flux in the bins of a new segment, in the two bands.
  function makeSource(name, delay) {
    const random = randomGenerator(SEED);
    // Random number with a Gaussian distribution (Box-Muller method)
    const gaussian = () =>
      Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    const { lag } = SIGNALS[name];
    return function nextSegment() {
      const newBand = () => Array.from({ length: N }, () => MEAN + NOISE * gaussian());
      const [hard, soft] = [newBand(), newBand()];
      for (let i = 1; i < N / 2; i++) {
        // The power of the signal decreases as 1 / f
        const f = i * DF;
        const amplitude = NOISE * Math.sqrt(16 / (N * f));
        const addWave = (band, [a, b], late) => {
          // a cos(x - y) + b sin(x - y), where y is the delay as an angle
          const [c, s] = [Math.cos(2 * Math.PI * f * late), Math.sin(2 * Math.PI * f * late)];
          const [p, q] = [amplitude * (a * c - b * s), amplitude * (a * s + b * c)];
          for (let k = 0; k < N; k++) {
            const [cos, sin] = cosSin(i, k);
            band[k] += p * cos + q * sin;
          }
        };
        const wave = [gaussian(), gaussian()];
        addWave(soft, wave, 0);
        if (lag) addWave(hard, wave, lag(f, delay));
        else addWave(hard, [gaussian(), gaussian()], 0);
      }
      return { hard, soft };
    };
  }

  // Fourier transform at the frequencies 0, DF, 2 DF... N_FREQ DF. Each value is [real, imaginary].
  function transform(flux) {
    return Array.from({ length: N_FREQ + 1 }, (_, i) => {
      let [re, im] = [0, 0];
      flux.forEach((x, k) => {
        const [cos, sin] = cosSin(i, k);
        re += x * cos;
        im -= x * sin;
      });
      return [re, im];
    });
  }

  // H* S
  const crossProduct = (H, S) => [H[0] * S[0] + H[1] * S[1], H[0] * S[1] - H[1] * S[0]];

  // Collects segments, and calculates averages over them
  function makeAverage() {
    const segments = []; // The Fourier transforms of the two bands, and their products
    const sums = Array.from({ length: N_FREQ + 1 }, () => ({ re: 0, im: 0, hard: 0, soft: 0 }));

    function add({ hard, soft }) {
      const [H, S] = [transform(hard), transform(soft)];
      const cross = H.map((h, i) => crossProduct(h, S[i]));
      segments.push({ H, S, cross });
      sums.forEach((sum, i) => {
        sum.re += cross[i][0];
        sum.im += cross[i][1];
        sum.hard += H[i][0] ** 2 + H[i][1] ** 2;
        sum.soft += S[i][0] ** 2 + S[i][1] ** 2;
      });
    }

    // Error on the phase lag, from the coherence, as in stingray.fourier.error_on_averaged_cross_spectrum
    function phaseError(i) {
      const n = segments.length;
      const noise = N * NOISE ** 2;
      const [hard, soft] = [sums[i].hard / n, sums[i].soft / n];
      const bias = n > 500 ? 0 : (hard * soft - (hard - noise) * (soft - noise)) / n;
      const coherence =
        Math.max(0, (sums[i].re ** 2 + sums[i].im ** 2) / n ** 2 - bias) / (hard * soft);
      return Math.sqrt((1 - coherence) / (2 * coherence * n));
    }

    const phaseLag = (i) => Math.atan2(sums[i].im, sums[i].re);
    const toTime = (phase, i) => phase / (2 * Math.PI * i * DF);
    return {
      segments,
      add,
      phaseLag,
      phaseError,
      timeLag: (i) => toTime(phaseLag(i), i),
      timeError: (i) => toTime(phaseError(i), i),
    };
  }

  if (typeof module !== "undefined") {
    module.exports = { DT, DF, N_FREQ, SIGNALS, makeSource, makeAverage };
  }
  if (typeof document === "undefined") return;

  /* ------------------------------------- Drawing ------------------------------------- */

  const START_SEGMENTS = 50;
  const MAX_SEGMENTS = 500;
  const SEGMENTS_PER_SECOND = 5;
  const MAX_FREQ = N_FREQ * DF;
  const HARD = "#4a3aa7"; // Colour of the hard band
  const degrees = (angle) => (angle * 180) / Math.PI;

  const TEMPLATE = `
    <div class="controls">
      <label>Signal: <select></select></label>
      <button type="button" class="play"></button>
      <button type="button" class="more">Add 50 segments</button>
      <button type="button" class="restart">Restart from one segment</button>
      <label class="slider">Delay of the hard band:
        <input type="range" class="delay" min="-0.5" max="0.5" step="0.02" value="0.1">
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
      <div class="panel"><h4>3. Phase lag: the angle of the sum</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Phase lag as a function of frequency"></svg></div>
      <div class="panel"><h4>4. Time lag: the phase lag, in seconds</h4>
        <svg viewBox="0 0 400 270" role="img"
             aria-label="Time lag as a function of frequency"></svg></div>
    </div>
    <p class="message" aria-live="polite"></p>`;

  function start(root) {
    root.innerHTML = TEMPLATE;
    const find = (selector) => root.querySelector(selector);
    const [select, playButton, moreButton, restartButton, message] =
      ["select", ".play", ".more", ".restart", ".message"].map(find);
    const [delaySlider, freqSlider] = [".delay", ".freq"].map(find);
    const [lcPlot, arrowPlot, phasePlot, timePlot] = root.querySelectorAll("svg");
    for (const name in SIGNALS) select.add(new Option(SIGNALS[name].label, name));

    // 1. The light curves, and below them their waves at the chosen frequency
    const WAVE_Y = 205;
    const BANDS = [["soft", "var(--signal)"], ["hard", HARD]];
    const shift = svg("rect", { y: WAVE_Y - 32, height: 64, fill: "#e4e4e4" }, lcPlot);
    const lcX = xAxis(lcPlot, 28, 390, 243, SEGMENT, "Time (s)");
    svg("text", { x: 14, y: 85, "text-anchor": "middle", transform: "rotate(-90 14 85)" }, lcPlot, "Flux");
    line(28, WAVE_Y, 390, WAVE_Y, "var(--grid)", lcPlot);
    const waveTitle = svg("text", { x: 28, y: 164 }, lcPlot);
    const curves = {};
    const waves = {};
    BANDS.forEach(([band, stroke], i) => {
      line(250 + 75 * i, 8, 268 + 75 * i, 8, stroke, lcPlot).setAttribute("stroke-width", 3);
      svg("text", { x: 273 + 75 * i, y: 12 }, lcPlot, band);
      curves[band] = svg("path", { fill: "none", stroke, "stroke-width": 1.5 }, lcPlot);
      waves[band] = svg("path", { fill: "none", stroke, "stroke-width": 2 }, lcPlot);
    });

    // 2. The arrows. If they were all aligned, their sum would arrive at the circle.
    const [CX, CY, RADIUS] = [200, 143, 118];
    line(CX - RADIUS, CY, CX + RADIUS, CY, "var(--grid)", arrowPlot);
    line(CX, CY - RADIUS, CX, CY + RADIUS, "var(--grid)", arrowPlot);
    svg("circle", { cx: CX, cy: CY, r: RADIUS, fill: "none", stroke: "var(--muted)",
      "stroke-dasharray": "4 4" }, arrowPlot);
    svg("text", { x: CX, y: CY - RADIUS - 8, "text-anchor": "middle" }, arrowPlot,
      "circle: all the arrows aligned");
    svg("text", { x: CX + RADIUS + 6, y: CY + 4 }, arrowPlot, "0°");
    const sumArrow = svg("line",
      { stroke: "var(--result)", "stroke-opacity": 0.4, "stroke-width": 9, x1: CX, y1: CY }, arrowPlot);
    const arrows = svg("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 1.2 }, arrowPlot);
    const joints = svg("g", { fill: "var(--ink)" }, arrowPlot);
    const sumPoint = svg("circle",
      { r: 6, fill: "var(--result)", stroke: "#ffffff", "stroke-width": 2 }, arrowPlot);
    const summary = svg("text", { x: CX, y: 285, "text-anchor": "middle" }, arrowPlot);

    // 3 and 4. The lags. The vertical scale goes from -max to max.
    const [TOP, BOTTOM] = [12, 222];
    function makeLagPlot(parent, title) {
      const x = xAxis(parent, 58, 390, BOTTOM, MAX_FREQ, "Frequency (Hz)");
      const middle = (TOP + BOTTOM) / 2;
      svg("text", { x: 14, y: middle, "text-anchor": "middle", transform: `rotate(-90 14 ${middle})` },
        parent, title);
      const cursor = line(0, TOP, 0, BOTTOM, "var(--muted)", parent);
      cursor.setAttribute("stroke-dasharray", "4 4");
      const grid = svg("g", {}, parent);
      const input = svg("path", { fill: "none", stroke: "#a0a0a0", "stroke-width": 2 }, parent);
      const points = svg("g", { fill: "var(--result)", stroke: "var(--result)" }, parent);
      for (let i = 1; i <= N_FREQ; i++) {
        const width = x(DF) - x(0);
        const area = svg("rect", { x: x(i * DF) - width / 2, y: TOP, width, height: BOTTOM - TOP,
          fill: "transparent" }, parent);
        area.style.cursor = "pointer";
        area.addEventListener("click", () => {
          freqSlider.value = i * DF;
          update();
        });
      }
      return { x, cursor, grid, input, points };
    }
    const phaseLags = makeLagPlot(phasePlot, "Phase lag (degrees)");
    const timeLags = makeLagPlot(timePlot, "Time lag (s)");

    function drawLags(plot, max, format, lag, error, input) {
      const y = (v) => (TOP + BOTTOM) / 2 - ((BOTTOM - TOP) / 2) * Math.min(1.02, Math.max(-1.02, v / max));
      const { x, cursor, grid, points } = plot;
      grid.replaceChildren();
      for (const v of [-max, -max / 2, 0, max / 2, max]) {
        line(58, y(v), 390, y(v), v ? "var(--grid)" : "var(--muted)", grid);
        svg("text", { x: 52, y: y(v) + 4, "text-anchor": "end" }, grid, format(v));
      }
      const chosen = Number(freqSlider.value);
      cursor.setAttribute("x1", x(chosen));
      cursor.setAttribute("x2", x(chosen));

      // The delay used in the simulation, interrupted where the phase jumps from 180 to -180 degrees
      let d = "";
      let previous = null;
      for (let f = DF / 2; input && f <= MAX_FREQ + 0.001; f += 0.005) {
        const v = input(f);
        const jump = previous === null || Math.abs(v - previous) > max;
        if (Math.abs(v) <= 1.02 * max) d += `${jump ? "M" : "L"}${x(f).toFixed(1)} ${y(v).toFixed(1)}`;
        previous = Math.abs(v) <= 1.02 * max ? v : null;
      }
      plot.input.setAttribute("d", d);

      points.replaceChildren();
      for (let i = 1; i <= N_FREQ; i++) {
        const [px, v] = [x(i * DF), lag(i)];
        const e = Number.isFinite(error(i)) ? error(i) : 2 * max;
        line(px, y(v - e), px, y(v + e), "var(--result)", points).setAttribute("stroke-width", 1.5);
        svg("circle", { cx: px, cy: y(v), r: i * DF === chosen ? 6 : 3.5 }, points);
      }
    }

    let nextSegment, average, flux;
    let playing = false;
    let last = 0;
    let waiting = 0; // Fraction of a segment that is waiting to be added

    const nSegments = () => average.segments.length;
    const delay = () => Number(delaySlider.value);

    function addSegments(n) {
      for (let k = 0; k < n && nSegments() < MAX_SEGMENTS; k++) {
        flux = nextSegment();
        average.add(flux);
      }
      if (nSegments() >= MAX_SEGMENTS) playing = false;
    }

    function restart(n) {
      nextSegment = makeSource(select.value, delay());
      average = makeAverage();
      waiting = 0;
      addSegments(n);
    }

    function drawSegment(i) {
      const all = [...flux.soft, ...flux.hard];
      const [low, high] = [Math.min(...all), Math.max(...all)];
      const y = (v) => 145 - (125 * (v - low)) / (high - low);
      const { H, S } = average.segments[nSegments() - 1];
      const transforms = { hard: H[i], soft: S[i] };
      const scale = 28 / Math.max(Math.hypot(...H[i]), Math.hypot(...S[i]));
      for (const [band] of BANDS) {
        curves[band].setAttribute("d", path(flux[band].map((v, k) => [lcX((k + 0.5) * DT), y(v)])));
        const [re, im] = transforms[band];
        waves[band].setAttribute("d", path(Array.from({ length: 401 }, (_, k) => {
          const angle = (2 * Math.PI * i * k) / 400;
          return [lcX((k / 400) * SEGMENT),
            WAVE_Y - scale * (re * Math.cos(angle) - im * Math.sin(angle))];
        })));
      }
      waveTitle.textContent = `The part that varies at ${freqSlider.value} Hz:`;

      // The grey band goes from a peak of the soft band to the closest peak of the hard band
      const period = 1 / (i * DF);
      const [re, im] = average.segments[nSegments() - 1].cross[i];
      const lag = (Math.atan2(im, re) / (2 * Math.PI)) * period;
      let peak = ((-Math.atan2(S[i][1], S[i][0]) / (2 * Math.PI)) * period + period) % period;
      while (peak + period < SEGMENT * 0.6 || peak + lag < 0) peak += period;
      const x0 = lcX(Math.min(peak, peak + lag));
      const x1 = Math.min(390, lcX(Math.max(peak, peak + lag)));
      shift.setAttribute("x", x0);
      shift.setAttribute("width", Math.max(0, x1 - x0));
    }

    function drawArrows(i) {
      const n = nSegments();
      const products = average.segments.map((s) => s.cross[i]);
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
      summary.textContent = `${n} segment${n > 1 ? "s" : ""}: phase lag ` +
        `${degrees(average.phaseLag(i)).toFixed(0)}°, time lag ${average.timeLag(i).toFixed(3)} s`;
    }

    function draw() {
      const i = Math.round(freqSlider.value / DF);
      drawSegment(i);
      drawArrows(i);
      const signal = SIGNALS[select.value];
      const input = signal.lag && ((f) => signal.lag(f, delay()));
      const wrapped = input && ((f) => {
        const cycles = f * input(f);
        return 360 * (cycles - Math.round(cycles));
      });
      const range = signal.range ??
        [0.05, 0.1, 0.2, 0.5, 1].find((max) => max >= 1.2 * Math.abs(delay()));
      drawLags(phaseLags, 180, (v) => `${v}°`, (k) => degrees(average.phaseLag(k)),
        (k) => degrees(average.phaseError(k)), wrapped);
      drawLags(timeLags, range, String, average.timeLag, average.timeError, input);
    }

    function explain() {
      const n = nSegments();
      const f = Number(freqSlider.value);
      const i = Math.round(f / DF);
      const signal = SIGNALS[select.value];
      const lag = signal.lag ? signal.lag(f, delay()) : 0;
      const cycles = Math.abs(f * lag);
      let text;
      if (n < 10) {
        text = "With a few segments, we cannot tell a real lag from noise: also the arrows of independent " +
          "bands can be aligned by chance. Add more segments.";
      } else if (!signal.lag) {
        text = "The two bands vary independently: in each segment the arrow has a random direction, and " +
          "the arrows cancel out. The lags are random and have no meaning, even if some error bars are " +
          "small by chance.";
      } else if (Math.abs(cycles - 0.5) < 1e-6) {
        text = "The delay is exactly half a cycle at this frequency: we cannot tell which band comes first.";
      } else if (cycles > 0.5) {
        text = `The delay is ${Math.abs(lag).toFixed(2)} s, but at ${f} Hz half a cycle lasts only ` +
          `${(0.5 / f).toFixed(2)} s. The closest peak of the other band is the wrong one: the phase lag ` +
          `jumps by 360°, and we measure a wrong time lag, ${average.timeLag(i).toFixed(2)} s.`;
      } else if (select.value === "phase") {
        text = "The phase lag is 60°, one sixth of a cycle, at all frequencies. But slow waves have " +
          "longer cycles, so the time lag is longer at low frequencies: it decreases as 1/f.";
      } else if (select.value === "mixed") {
        text = lag > 0
          ? "At this frequency the hard band is delayed: the lag is positive (a \"hard lag\"). At high " +
            "frequencies, the opposite happens."
          : "At this frequency the soft band is delayed: the lag is negative (a \"soft lag\"). The light " +
            "curves alone do not show that slow and fast variations have opposite lags.";
      } else if (lag === 0) {
        text = "The two bands vary together: the arrows point to the right, and all the lags are " +
          "compatible with zero.";
      } else {
        text = `The ${lag > 0 ? "hard" : "soft"} band arrives ${Math.abs(lag).toFixed(2)} s later. At ` +
          `${f} Hz this is ${(100 * cycles).toFixed(0)}% of a cycle, a phase lag of ` +
          `${(360 * f * lag).toFixed(0)}°: this is the angle of the arrows. At higher frequencies the ` +
          "cycles are shorter, and the same delay gives a larger phase lag.";
      }
      message.textContent = text;
    }

    function update() {
      playButton.textContent = playing ? "■ Stop" : "▶ Add segments";
      playButton.disabled = moreButton.disabled = nSegments() >= MAX_SEGMENTS;
      delaySlider.disabled = select.value !== "delay";
      delaySlider.nextElementSibling.textContent =
        delaySlider.disabled ? "–" : delay().toFixed(2) + " s";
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
    delaySlider.addEventListener("input", () => {
      // The same random numbers, with another delay
      restart(nSegments());
      update();
    });
    freqSlider.addEventListener("input", update);

    restart(START_SEGMENTS);
    update();
  }

  document.querySelectorAll('[data-animation="cross_spectrum"]').forEach(start);
})();
