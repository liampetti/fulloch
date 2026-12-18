import { createLifetime } from './browser-lifetime.js';
import { createLogoSprites } from './brand-logo-sprites.js';

export function createBrandLogo(canvas) {
  const lifetime = createLifetime();
  const context = canvas.getContext('2d');
  const sheet = new Image();
  const parloch = new Image();
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let loaded = false;
  let sprites = null;
  let talking = false;
  let remote = false;
  let hatLoaded = false;
  let frame = 0;
  let timer = null;

  const randomDelay = (min, max) => min + Math.random() * (max - min);
  const showFrame = index => {
    frame = index;
    if (!loaded || !context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(sprites, index % 4 * 314, Math.floor(index / 4) * 314,
      314, 314, 0, 0, canvas.width, canvas.height);
    if (remote && hatLoaded) {
      // Clip just the cap from Parloch; the image's face and headset must not
      // cover the sprite's independently animated eyes and mouth.
      context.save();
      context.scale(canvas.width / 314, canvas.height / 314);
      context.translate(24, -3);
      context.scale(0.5, 0.5);
      context.beginPath();
      context.moveTo(120, 150);
      context.lineTo(150, 100);
      context.lineTo(222, 43);
      context.lineTo(237, 8);
      context.lineTo(300, 8);
      context.lineTo(310, 28);
      context.lineTo(375, 27);
      context.lineTo(445, 38);
      context.lineTo(460, 65);
      context.lineTo(446, 120);
      context.lineTo(158, 188);
      context.lineTo(126, 184);
      context.closePath();
      context.clip();
      context.drawImage(parloch, 0, 0);
      context.restore();
    }
  };
  const schedule = (callback, delay) => {
    timer = lifetime.setTimeout(() => { timer = null; callback(); }, delay);
  };
  const blink = (step = 0) => {
    showFrame([1, 2, 1, 0][step]); // F02 → F03 → F02 → F01
    if (step === 3) scheduleIdle();
    else schedule(() => blink(step + 1), step === 1 ? 110 : 80);
  };
  const scheduleIdle = () => {
    schedule(() => {
      if (Math.random() < 0.25) {
        showFrame(4 + Math.floor(Math.random() * 4)); // F05–F08
        schedule(() => { showFrame(0); scheduleIdle(); }, randomDelay(650, 1400));
      } else {
        blink();
      }
    }, randomDelay(2500, 6000));
  };
  const animateTalking = () => {
    let next = 8 + Math.floor(Math.random() * 8); // F09–F16
    if (next === frame) next = 8 + (next - 8 + 1) % 8;
    showFrame(next);
    schedule(animateTalking, randomDelay(90, 180));
  };
  const syncAnimation = () => {
    if (timer !== null) { lifetime.clearTimeout(timer); timer = null; }
    showFrame(0);
    if (!loaded || !context || lifetime.destroyed || reducedMotion.matches || document.hidden) return;
    if (talking) animateTalking();
    else scheduleIdle();
  };

  lifetime.listen(sheet, 'load', () => {
    sprites = createLogoSprites(sheet);
    loaded = true;
    syncAnimation();
  });
  lifetime.listen(parloch, 'load', () => {
    hatLoaded = true;
    showFrame(frame);
  });
  lifetime.listen(document, 'visibilitychange', syncAnimation);
  lifetime.listen(reducedMotion, 'change', syncAnimation);
  sheet.fetchPriority = 'low';
  sheet.src = '/fulloch_animate.png';

  return {
    setTalking(value) {
      if (lifetime.destroyed || talking === !!value) return;
      talking = !!value;
      syncAnimation();
    },
    setRemote(value) {
      remote = !!value;
      if (remote && !parloch.src) parloch.src = '/logo.png?remote=1';
      showFrame(frame);
    },
    destroy() { lifetime.destroy(); showFrame(0); },
  };
}
