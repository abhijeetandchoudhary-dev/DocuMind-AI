/**
 * DocuMindFX — High-Precision 60FPS Motion & Spatial Interaction Engine
 * Features:
 * - Liquid Cursor Spotlight & Subtle Procedural Ambient Particles
 * - Magnetic Navigation / Buttons & 3D Tilt Parallax
 * - Liquid Circular View-Transition Reveal (theme & view changes)
 * - Object Click Momentum & Tactile Ripples
 * - Particle Disintegration (delete / clear feedback)
 * - Spring-Physics 3D Z-Depth Evidence Flythrough
 */
window.DocuMindFX = (() => {
  let enabled = true;
  let flyIndex = 0;
  let flyCurrent = 0;
  let flyTarget = 0;
  let flyVelocity = 0;
  let flyRafId = 0;
  let flyLastTime = 0;
  let wheelSnapTimer = 0;
  let flyCards = [];
  let onJumpToPage = null;
  let onActiveChange = null;

  let ambientRaf = 0;
  let spotlightRaf = 0;
  let mouseX = window.innerWidth * 0.5;
  let mouseY = window.innerHeight * 0.4;
  let spotX = mouseX;
  let spotY = mouseY;

  const ripples = [];
  let rippleLoopActive = false;
  const cleanups = [];

  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function isEnabled() {
    return enabled;
  }

  function setEnabled(v) {
    enabled = Boolean(v);
    const ambient = document.getElementById("ambient-canvas");
    const spot = document.getElementById("cursor-spotlight");
    if (!enabled || prefersReducedMotion()) {
      if (ambient) ambient.style.opacity = "0";
      if (spot) spot.style.opacity = "0";
      if (ambientRaf) {
        cancelAnimationFrame(ambientRaf);
        ambientRaf = 0;
      }
      if (spotlightRaf) {
        cancelAnimationFrame(spotlightRaf);
        spotlightRaf = 0;
      }
    } else {
      if (ambient) ambient.style.opacity = "1";
      initAmbientField();
      initSpotlightLoop();
    }
    applyFlyTransforms();
  }

  function sizeHiDPICanvas(c) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = window.innerWidth;
    const h = window.innerHeight;
    const targetW = Math.floor(w * dpr);
    const targetH = Math.floor(h * dpr);
    if (c.width !== targetW || c.height !== targetH) {
      c.width = targetW;
      c.height = targetH;
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  /* 1. Liquid Cursor Spotlight */
  function initSpotlightLoop() {
    const spot = document.getElementById("cursor-spotlight");
    if (!spot || !enabled || prefersReducedMotion() || spotlightRaf) return;
    const tick = () => {
      if (!enabled || prefersReducedMotion() || document.hidden) {
        spotlightRaf = 0;
        return;
      }
      spotX += (mouseX - spotX) * 0.14;
      spotY += (mouseY - spotY) * 0.14;
      spot.style.transform = `translate3d(${spotX.toFixed(1)}px, ${spotY.toFixed(1)}px, 0) translate3d(-50%, -50%, 0)`;
      spotlightRaf = requestAnimationFrame(tick);
    };
    spotlightRaf = requestAnimationFrame(tick);
  }

  /* 2. Subtle Procedural Ambient Field (26 GPU-friendly motes) */
  function initAmbientField() {
    const canvas = document.getElementById("ambient-canvas");
    if (!canvas || !enabled || prefersReducedMotion() || ambientRaf) return;
    const count = window.innerWidth < 860 ? 12 : 24;
    const motes = Array.from({ length: count }, (_, i) => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      vx: (Math.random() - 0.5) * 14,
      vy: (Math.random() - 0.5) * 12,
      r: 1 + Math.random() * 1.4,
      vermilion: i % 4 === 0,
      alpha: 0.14 + Math.random() * 0.2,
    }));

    let last = performance.now();
    const step = (now) => {
      if (!enabled || prefersReducedMotion() || document.hidden) {
        ambientRaf = 0;
        return;
      }
      const dt = Math.min(0.05, Math.max(0.001, (now - last) / 1000));
      last = now;
      const { ctx, w, h } = sizeHiDPICanvas(canvas);
      ctx.clearRect(0, 0, w, h);

      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      for (const m of motes) {
        m.x += m.vx * dt;
        m.y += m.vy * dt;
        if (m.x < -10) m.x = w + 10;
        if (m.x > w + 10) m.x = -10;
        if (m.y < -10) m.y = h + 10;
        if (m.y > h + 10) m.y = -10;

        // Subtle cursor repulsion
        const dx = m.x - mouseX;
        const dy = m.y - mouseY;
        const dist = Math.hypot(dx, dy);
        if (dist > 1 && dist < 130) {
          const push = ((130 - dist) / 130) * 18 * dt;
          m.x += (dx / dist) * push;
          m.y += (dy / dist) * push;
        }

        const rgb = m.vermilion
          ? (isLight ? "223, 65, 30" : "255, 90, 54")
          : (isLight ? "6, 154, 114" : "16, 217, 160");
        ctx.fillStyle = `rgba(${rgb}, ${m.alpha})`;
        ctx.beginPath();
        ctx.arc(m.x, m.y, m.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ambientRaf = requestAnimationFrame(step);
    };
    ambientRaf = requestAnimationFrame(step);
  }

  /* 3. Tactile Pointer Ripples */
  function spawnRipple(x, y, maxR = 64, rings = 2, duration = 560) {
    if (!enabled || prefersReducedMotion()) return;
    const now = performance.now();
    for (let i = 0; i < rings; i++) {
      ripples.push({
        x,
        y,
        maxR: maxR * (1 - i * 0.18),
        start: now + i * 55,
        duration: duration + i * 80,
        rgb: i % 2 === 0 ? "255, 90, 54" : "16, 217, 160",
        lineWidth: Math.max(1.0, 2.0 - i * 0.5),
      });
    }
    if (!rippleLoopActive) {
      rippleLoopActive = true;
      requestAnimationFrame(drawRipples);
    }
  }

  function drawRipples(now) {
    const c = document.getElementById("particle-canvas");
    if (!c) {
      rippleLoopActive = false;
      return;
    }
    const { ctx, w, h } = sizeHiDPICanvas(c);
    ctx.clearRect(0, 0, w, h);

    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      if (now < rp.start) continue;
      const t = (now - rp.start) / rp.duration;
      if (t >= 1) {
        ripples.splice(i, 1);
        continue;
      }
      const ease = 1 - Math.pow(1 - t, 3.5);
      const radius = Math.max(1, rp.maxR * ease);
      const alpha = Math.pow(1 - t, 1.8) * 0.45;
      ctx.strokeStyle = `rgba(${rp.rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = Math.max(0.7, rp.lineWidth * (1 - t * 0.4));
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, radius, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (ripples.length > 0) requestAnimationFrame(drawRipples);
    else {
      ctx.clearRect(0, 0, w, h);
      rippleLoopActive = false;
    }
  }

  /* 4. Liquid Circular View-Transition Reveal */
  function triggerClickReveal(event, _unused, onMidpoint) {
    if (!enabled || prefersReducedMotion()) {
      if (onMidpoint) onMidpoint();
      return;
    }
    const x = event?.clientX ?? window.innerWidth * 0.5;
    const y = event?.clientY ?? window.innerHeight * 0.25;
    const maxR = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    spawnRipple(x, y, Math.min(180, maxR * 0.35), 3, 620);

    if (typeof document.startViewTransition === "function") {
      const vt = document.startViewTransition(() => {
        if (onMidpoint) onMidpoint();
      });
      vt.ready
        .then(() => {
          document.documentElement.animate(
            { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${maxR}px at ${x}px ${y}px)`] },
            { duration: 640, easing: "cubic-bezier(0.16, 1, 0.3, 1)", pseudoElement: "::view-transition-new(root)" }
          );
        })
        .catch(() => {});
      return;
    }
    if (onMidpoint) onMidpoint();
  }

  /* 5. Particle Disintegration (Clear / Delete) */
  function disintegrateElement(el) {
    if (!enabled || prefersReducedMotion() || !el) return;
    const canvas = document.getElementById("particle-canvas");
    if (!canvas) return;
    const rect = el.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const palette = ["#FF5A36", "#10D9A0", "#F4F2ED", "#A6ABB8"];
    const parts = Array.from({ length: 38 }, (_, i) => ({
      x: rect.left + Math.random() * rect.width,
      y: rect.top + Math.random() * rect.height,
      vx: (Math.random() - 0.5) * 190,
      vy: (Math.random() - 0.72) * 175,
      size: 1.6 + Math.random() * 2.4,
      alpha: 1,
      color: palette[i % palette.length],
    }));
    let last = performance.now();
    function tick(now) {
      const dt = Math.min(0.05, Math.max(0.001, (now - last) / 1000));
      last = now;
      const { ctx, w, h } = sizeHiDPICanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      let alive = false;
      for (const p of parts) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vy += 240 * dt;
        p.vx *= Math.pow(0.28, dt);
        p.alpha -= 1.75 * dt;
        if (p.alpha > 0) {
          alive = true;
          ctx.globalAlpha = Math.max(0, p.alpha);
          ctx.fillStyle = p.color;
          ctx.fillRect(p.x, p.y, p.size, p.size);
        }
      }
      ctx.globalAlpha = 1;
      if (alive) requestAnimationFrame(tick);
      else ctx.clearRect(0, 0, w, h);
    }
    requestAnimationFrame(tick);
  }

  /* 6. Magnetic Elements & 3D Tilt Surfaces */
  function initInteractiveSurfaces() {
    const onPointerMove = (e) => {
      mouseX = e.clientX;
      mouseY = e.clientY;
      const spot = document.getElementById("cursor-spotlight");
      if (spot && enabled && !prefersReducedMotion()) spot.style.opacity = "1";
    };

    const onPointerDown = (e) => {
      if (!enabled || prefersReducedMotion()) return;
      spawnRipple(e.clientX, e.clientY, 54, 2, 520);
      const btn = e.target.closest(".momentum-btn");
      if (btn && !btn.disabled) {
        btn.animate(
          [{ transform: "scale(1)" }, { transform: "scale(0.955)" }, { transform: "scale(1)" }],
          { duration: 240, easing: "cubic-bezier(0.22, 1, 0.36, 1)" }
        );
      }
    };

    const onVisibility = () => {
      if (!document.hidden && enabled && !prefersReducedMotion()) {
        initAmbientField();
        initSpotlightLoop();
      }
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.addEventListener("pointerdown", onPointerDown, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);

    cleanups.push(() => {
      window.removeEventListener("pointermove", onPointerMove);
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("visibilitychange", onVisibility);
    });

    // Magnetic hover pull
    document.querySelectorAll(".magnetic").forEach((el) => {
      const move = (e) => {
        if (!enabled || prefersReducedMotion()) return;
        const r = el.getBoundingClientRect();
        const dx = (e.clientX - (r.left + r.width / 2)) * 0.16;
        const dy = (e.clientY - (r.top + r.height / 2)) * 0.16;
        el.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
      };
      const leave = () => {
        el.style.transform = "translate3d(0, 0, 0)";
      };
      el.addEventListener("pointermove", move);
      el.addEventListener("pointerleave", leave);
    });

    // 3D Tilt parallax (Desktop fine pointer only)
    if (window.matchMedia && window.matchMedia("(pointer: fine)").matches) {
      document.querySelectorAll(".tilt-surface").forEach((card) => {
        const move = (e) => {
          if (!enabled || prefersReducedMotion()) return;
          const r = card.getBoundingClientRect();
          const px = (e.clientX - r.left) / r.width - 0.5;
          const py = (e.clientY - r.top) / r.height - 0.5;
          card.style.transform = `perspective(950px) rotateX(${(-py * 5.5).toFixed(2)}deg) rotateY(${(px * 6.5).toFixed(2)}deg)`;
        };
        const leave = () => {
          card.style.transform = "perspective(950px) rotateX(0deg) rotateY(0deg)";
        };
        card.addEventListener("pointermove", move);
        card.addEventListener("pointerleave", leave);
      });
    }

    initAmbientField();
    initSpotlightLoop();
  }

  /* 7. Spring-Physics 3D Spatial Evidence Flythrough */
  function escapeHtml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderFlythrough(sources, jumpCallback, activeChangeCallback) {
    const stage = document.getElementById("fly-stage");
    const slider = document.getElementById("fly-slider");
    const counter = document.getElementById("fly-counter");
    const depthReadout = document.getElementById("fly-depth-readout");
    onJumpToPage = jumpCallback;
    onActiveChange = activeChangeCallback;
    flyCards = sources || [];
    flyIndex = 0;
    flyCurrent = 0;
    flyTarget = 0;
    flyVelocity = 0;

    if (!flyCards.length) {
      stage.innerHTML = `<div class="reader-empty"><span class="mono-label">NO PASSAGES</span><p>No source chunks cleared the current evidence floor. Try lowering the Evidence Floor in Index Vault.</p></div>`;
      slider.max = "0";
      slider.value = "0";
      counter.textContent = "0 / 0";
      if (depthReadout) depthReadout.textContent = "INDEX 0";
      if (onActiveChange) onActiveChange(null);
      return;
    }

    slider.max = String(flyCards.length - 1);
    slider.step = "0.01";
    slider.value = "0";
    stage.innerHTML = "";

    flyCards.forEach((src, i) => {
      const card = document.createElement("article");
      card.className = "fly-card";
      const sec = src.section ? `<div class="fly-card-section">§ ${escapeHtml(src.section)}</div>` : "";
      card.innerHTML = `
        <div class="fly-card-top">
          <span class="mono-tag emerald">[${i + 1}] ${escapeHtml(src.doc)} &bull; p.${src.page || 1}</span>
          <span class="mono-label">SCORE ${(src.score || 0).toFixed(2)}</span>
        </div>
        ${sec}
        <div class="fly-card-text">${escapeHtml(src.text)}</div>
      `;
      card.addEventListener("click", () => {
        setFlyIndex(i);
        if (onJumpToPage) onJumpToPage(src.doc, src.page || 1, src.text);
      });
      stage.appendChild(card);
    });

    applyFlyTransforms();
  }

  function startFlyLoop() {
    if (flyRafId) return;
    flyLastTime = performance.now();
    flyRafId = requestAnimationFrame(stepFlyAnimation);
  }

  function stepFlyAnimation(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - flyLastTime) / 1000));
    flyLastTime = now;

    if (!enabled || prefersReducedMotion()) {
      flyCurrent = flyTarget;
      flyVelocity = 0;
    } else {
      const stiffness = 160;
      const damping = 22;
      const force = (flyTarget - flyCurrent) * stiffness;
      flyVelocity = (flyVelocity + force * dt) * Math.exp(-damping * dt);
      flyCurrent += flyVelocity * dt;
    }

    applyFlyTransforms();

    if (Math.abs(flyTarget - flyCurrent) > 0.0008 || Math.abs(flyVelocity) > 0.001) {
      flyRafId = requestAnimationFrame(stepFlyAnimation);
    } else {
      flyCurrent = flyTarget;
      flyVelocity = 0;
      applyFlyTransforms();
      flyRafId = 0;
    }
  }

  function setFlyTarget(val, syncSlider = true) {
    if (!flyCards.length) return;
    flyTarget = Math.max(0, Math.min(flyCards.length - 1, val));
    flyIndex = Math.round(flyTarget);
    if (syncSlider) {
      const slider = document.getElementById("fly-slider");
      if (slider) slider.value = String(flyTarget);
    }
    startFlyLoop();
  }

  function setFlyIndex(idx) {
    setFlyTarget(Math.round(idx), true);
  }

  function getActiveSource() {
    if (!flyCards.length) return null;
    const rounded = Math.max(0, Math.min(flyCards.length - 1, Math.round(flyCurrent)));
    return flyCards[rounded] || null;
  }

  function applyFlyTransforms() {
    const stage = document.getElementById("fly-stage");
    const counter = document.getElementById("fly-counter");
    const depthReadout = document.getElementById("fly-depth-readout");
    if (!stage || !flyCards.length) return;

    const rounded = Math.max(0, Math.min(flyCards.length - 1, Math.round(flyCurrent)));
    if (counter) counter.textContent = `${rounded + 1} / ${flyCards.length}`;
    if (depthReadout) depthReadout.textContent = `PASSAGE #${rounded + 1}`;
    if (onActiveChange) onActiveChange(flyCards[rounded]);

    const nodes = stage.querySelectorAll(".fly-card");
    nodes.forEach((node, i) => {
      const rel = i - flyCurrent;
      node.classList.toggle("active", i === rounded);
      if (rel < -0.02) {
        const pass = -rel;
        const y = -pass * 155;
        const z = pass * 225;
        const scale = 1 + pass * 0.12;
        const tilt = Math.max(-14, -pass * 11);
        const opacity = Math.max(0, 1 - pass * 1.25);
        node.style.transform = `translate3d(0, ${y.toFixed(1)}px, ${z.toFixed(1)}px) rotateX(${tilt.toFixed(2)}deg) scale(${scale.toFixed(4)})`;
        node.style.opacity = opacity.toFixed(3);
        node.style.zIndex = String(110 + Math.round(pass * 10));
        node.style.pointerEvents = opacity > 0.18 ? "auto" : "none";
      } else {
        const clampedRel = Math.max(0, rel);
        const z = -clampedRel * 130;
        const y = clampedRel * 24;
        const scale = Math.max(0.65, 1 - clampedRel * 0.08);
        const tilt = Math.min(8, clampedRel * 2.1);
        const opacity = Math.max(0.08, 1 - clampedRel * 0.25);
        node.style.transform = `translate3d(0, ${y.toFixed(1)}px, ${z.toFixed(1)}px) rotateX(${tilt.toFixed(2)}deg) scale(${scale.toFixed(4)})`;
        node.style.opacity = opacity.toFixed(3);
        node.style.zIndex = String(100 - Math.round(clampedRel));
        node.style.pointerEvents = "auto";
      }
    });
  }

  function initFlyControls() {
    const vp = document.getElementById("fly-viewport");
    const slider = document.getElementById("fly-slider");
    document.getElementById("fly-prev")?.addEventListener("click", () => setFlyIndex(flyIndex - 1));
    document.getElementById("fly-next")?.addEventListener("click", () => setFlyIndex(flyIndex + 1));
    slider?.addEventListener("input", () => setFlyTarget(parseFloat(slider.value), false));
    slider?.addEventListener("change", () => setFlyIndex(parseFloat(slider.value)));

    vp?.addEventListener(
      "wheel",
      (e) => {
        if (!flyCards.length) return;
        e.preventDefault();
        const step = Math.max(-0.55, Math.min(0.55, e.deltaY * 0.004));
        setFlyTarget(flyTarget + step, true);
        clearTimeout(wheelSnapTimer);
        wheelSnapTimer = window.setTimeout(() => setFlyIndex(flyTarget), 150);
      },
      { passive: false }
    );
  }

  function init() {
    initInteractiveSurfaces();
    initFlyControls();
  }

  function destroy() {
    cleanups.forEach((fn) => fn());
    if (ambientRaf) cancelAnimationFrame(ambientRaf);
    if (spotlightRaf) cancelAnimationFrame(spotlightRaf);
    if (flyRafId) cancelAnimationFrame(flyRafId);
  }

  return {
    init,
    destroy,
    isEnabled,
    setEnabled,
    triggerClickReveal,
    disintegrateElement,
    renderFlythrough,
    setFlyIndex,
    getActiveSource,
  };
})();

window.ChatPDFFX = window.DocuMindFX;
