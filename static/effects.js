/**
 * ChatPDFFX — 3D Page Flythrough, Click Path Reveal, Particle Disintegration & Momentum
 */
window.ChatPDFFX = (() => {
  let enabled = true;
  let flyIndex = 0;
  let flyCards = [];
  let onJumpToPage = null;

  function isEnabled() { return enabled; }
  function setEnabled(v) { enabled = Boolean(v); }

  const ripples = [];
  let rippleLoopActive = false;

  function ensureRippleCanvas() {
    let c = document.getElementById("water-ripple-canvas");
    if (!c) {
      c = document.createElement("canvas");
      c.id = "water-ripple-canvas";
      c.setAttribute("aria-hidden", "true");
      Object.assign(c.style, {
        position: "fixed", inset: "0", width: "100%", height: "100%",
        pointerEvents: "none", zIndex: "975",
      });
      document.body.appendChild(c);
    }
    return c;
  }

  function spawnWaterRipple(x, y, maxR = 85, rings = 3, duration = 640, rgb = "236, 72, 153", highlightRgb = "139, 92, 246") {
    if (!enabled) return;
    const now = performance.now();
    for (let i = 0; i < rings; i++) {
      ripples.push({
        x, y, maxR: maxR * (1 - i * 0.14),
        start: now + i * 75,
        duration: duration + i * 85,
        rgb: i % 2 === 0 ? rgb : highlightRgb,
        lineWidth: Math.max(1.2, 2.7 - i * 0.55),
      });
    }
    if (!rippleLoopActive) {
      rippleLoopActive = true;
      requestAnimationFrame(drawRipples);
    }
  }

  function drawRipples(now) {
    const c = ensureRippleCanvas();
    const ctx = c.getContext("2d");
    if (c.width !== window.innerWidth || c.height !== window.innerHeight) {
      c.width = window.innerWidth;
      c.height = window.innerHeight;
    }
    ctx.clearRect(0, 0, c.width, c.height);

    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      if (now < rp.start) continue;
      const t = (now - rp.start) / rp.duration;
      if (t >= 1) { ripples.splice(i, 1); continue; }
      const ease = 1 - Math.pow(1 - t, 3);
      const radius = Math.max(1, rp.maxR * ease);
      const alpha = (1 - t) * 0.65;

      const grad = ctx.createRadialGradient(rp.x, rp.y, Math.max(0, radius - 14), rp.x, rp.y, radius + 4);
      grad.addColorStop(0, `rgba(${rp.rgb}, 0)`);
      grad.addColorStop(0.7, `rgba(${rp.rgb}, ${(alpha * 0.35).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${rp.rgb}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, radius + 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = `rgba(${rp.rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = rp.lineWidth * (1 - t * 0.5);
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, radius, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (ripples.length > 0) requestAnimationFrame(drawRipples);
    else { ctx.clearRect(0, 0, c.width, c.height); rippleLoopActive = false; }
  }

  function triggerClickReveal(event, _color, onMidpoint) {
    if (!enabled || !event) { if (onMidpoint) onMidpoint(); return; }
    const x = event.clientX ?? window.innerWidth / 2;
    const y = event.clientY ?? window.innerHeight / 2;
    const maxR = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    spawnWaterRipple(x, y, maxR * 0.92, 4, 780, "236, 72, 153", "139, 92, 246");

    if (typeof document.startViewTransition === "function") {
      const vt = document.startViewTransition(() => { if (onMidpoint) onMidpoint(); });
      vt.ready.then(() => {
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${maxR}px at ${x}px ${y}px)`] },
          { duration: 600, easing: "cubic-bezier(0.22, 1, 0.36, 1)", pseudoElement: "::view-transition-new(root)" }
        );
      }).catch(() => {});
      return;
    }
    if (onMidpoint) onMidpoint();
  }

  function disintegrateElement(el) {
    if (!enabled || !el) return;
    const canvas = document.getElementById("particle-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    const rect = el.getBoundingClientRect();
    const palette = ["#ec4899", "#8b5cf6", "#34d399", "#faf5ff"];
    const parts = Array.from({ length: 48 }, (_, i) => ({
      x: rect.left + Math.random() * rect.width,
      y: rect.top + Math.random() * rect.height,
      vx: (Math.random() - 0.5) * 4,
      vy: (Math.random() - 0.7) * 3.5,
      size: 2 + Math.random() * 3,
      alpha: 1,
      color: palette[i % palette.length],
    }));
    function tick() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      let alive = false;
      for (const p of parts) {
        p.x += p.vx; p.y += p.vy; p.vy += 0.08; p.alpha -= 0.032;
        if (p.alpha > 0) {
          alive = true;
          ctx.globalAlpha = p.alpha;
          ctx.fillStyle = p.color;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      if (alive) requestAnimationFrame(tick);
      else ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    requestAnimationFrame(tick);
  }

  function initMomentum() {
    document.addEventListener("pointerdown", (e) => {
      if (!enabled) return;
      spawnWaterRipple(e.clientX, e.clientY, 72, 3, 560, "236, 72, 153", "139, 92, 246");
      const btn = e.target.closest(".momentum-btn");
      if (!btn || btn.disabled) return;
      btn.animate(
        [{ transform: "scale(1)" }, { transform: "scale(0.93)" }, { transform: "scale(1.03)" }, { transform: "scale(1)" }],
        { duration: 260, easing: "cubic-bezier(0.34, 1.56, 0.64, 1)" }
      );
    });
  }

  function renderFlythrough(sources, jumpCallback) {
    const stage = document.getElementById("fly-stage");
    const slider = document.getElementById("fly-slider");
    const counter = document.getElementById("fly-counter");
    onJumpToPage = jumpCallback;
    flyCards = sources || [];
    flyIndex = 0;

    if (!flyCards.length) {
      stage.innerHTML = `<div class="viewer-empty">No matching source chunks found above the evidence floor.</div>`;
      slider.max = "0";
      slider.value = "0";
      counter.textContent = "0 / 0";
      return;
    }

    slider.max = String(flyCards.length - 1);
    slider.value = "0";
    stage.innerHTML = "";

    flyCards.forEach((src, i) => {
      const card = document.createElement("div");
      card.className = "fly-card";
      card.innerHTML = `
        <div class="fly-card-top">
          <span class="badge">[${i + 1}] ${src.doc} • p.${src.page || 1}</span>
          <span class="muted">Score ${(src.score || 0).toFixed(2)}</span>
        </div>
        <div class="fly-card-text">${String(src.text || "").replace(/</g, "&lt;")}</div>
      `;
      card.addEventListener("click", () => {
        setFlyIndex(i);
        if (onJumpToPage) onJumpToPage(src.doc, src.page || 1);
      });
      stage.appendChild(card);
    });

    updateFlyPositions();
  }

  function setFlyIndex(idx) {
    if (!flyCards.length) return;
    flyIndex = Math.max(0, Math.min(flyCards.length - 1, idx));
    const slider = document.getElementById("fly-slider");
    if (slider) slider.value = String(flyIndex);
    updateFlyPositions();
  }

  function updateFlyPositions() {
    const stage = document.getElementById("fly-stage");
    const counter = document.getElementById("fly-counter");
    if (!stage || !flyCards.length) return;
    counter.textContent = `${flyIndex + 1} / ${flyCards.length}`;

    const nodes = stage.querySelectorAll(".fly-card");
    nodes.forEach((node, i) => {
      const rel = i - flyIndex;
      node.classList.toggle("active", rel === 0);
      if (rel < 0) {
        node.style.transform = `translate3d(0, -140px, 240px) scale(1.12)`;
        node.style.opacity = "0";
        node.style.pointerEvents = "none";
      } else {
        const z = -rel * 130;
        const y = rel * 24;
        const scale = Math.max(0.65, 1 - rel * 0.08);
        node.style.transform = `translate3d(0, ${y}px, ${z}px) scale(${scale})`;
        node.style.opacity = String(Math.max(0.15, 1 - rel * 0.24));
        node.style.zIndex = String(100 - rel);
        node.style.pointerEvents = "auto";
      }
    });
  }

  function initFlyControls() {
    const vp = document.getElementById("fly-viewport");
    const slider = document.getElementById("fly-slider");
    document.getElementById("fly-prev")?.addEventListener("click", () => setFlyIndex(flyIndex - 1));
    document.getElementById("fly-next")?.addEventListener("click", () => setFlyIndex(flyIndex + 1));
    slider?.addEventListener("input", () => setFlyIndex(parseInt(slider.value, 10)));

    let lastWheel = 0;
    vp?.addEventListener("wheel", (e) => {
      if (!flyCards.length) return;
      e.preventDefault();
      const now = performance.now();
      if (now - lastWheel < 180) return;
      lastWheel = now;
      setFlyIndex(flyIndex + (e.deltaY > 0 ? 1 : -1));
    }, { passive: false });
  }

  return {
    isEnabled, setEnabled, triggerClickReveal, disintegrateElement,
    initMomentum, renderFlythrough, initFlyControls,
  };
})();

