// Record a demo video of a finished run from the web viewer's replay.
// Usage: node scripts/record_video.js http://localhost:8000/viewer.html?run=<id> out_dir [fps] [seconds]
// Then: ffmpeg -framerate <fps> -i out_dir/f%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 23 demo.mp4
// The viewer's own loop is stopped and every frame is rendered at a set simulated time.
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const [url, out, fpsArg, secArg] = process.argv.slice(2);
  const fps = +fpsArg || 15, total = +secArg || 75;
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
  p.on('pageerror', e => console.log('pageerror:', e.message));
  await p.goto(url);
  // wait until the whole replay is loaded
  for (let i = 0; i < 240; i++) {
    const s = await p.evaluate(() => window.hangarViewer && window.hangarViewer.frame(0));
    if (s && s.eof && s.tMax > 0) break;
    await p.waitForTimeout(500);
  }
  await p.evaluate(() => window.hangarViewer.stop());
  const tMax = await p.evaluate(() => window.hangarViewer.frame(0).tMax);
  console.log('tMax', tMax);
  if (!(tMax > 0)) { console.log('replay did not load (check the run id)'); await b.close(); process.exit(1); }
  const N = Math.round(fps * total), intro = 0.06, outro = 0.16;   // fractions of the video
  const C = [0, 0, 4];                                             // look at the hangar centre
  for (let i = 0; i < N; i++) {
    const f = i / (N - 1);
    let t;
    if (f < intro) t = 12 * f / intro;                             // search phase
    else if (f < 1 - outro) t = 12 + (tMax - 12) * (f - intro) / (1 - intro - outro);
    else t = tMax;
    const ang = -2.2 + 2 * Math.PI * 0.85 * f;                     // slow orbit
    const dip = Math.exp(-Math.pow((f - 0.55) / 0.08, 2));         // swoop down under the wing mid-run
    const R = 78 - 40 * dip, H = 42 - 34 * dip;
    const cam = [C[0] + R * Math.cos(ang), C[1] + R * Math.sin(ang), H];
    if (i === Math.round(N * (1 - outro))) await p.evaluate(() => document.querySelector('[data-color="height"]').click());
    await p.evaluate(([t, cam, tg]) => window.hangarViewer.frame(t, cam, tg), [t, cam, C]);
    await p.screenshot({ path: `${out}/f${String(i).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 85 });
    if (i % 100 === 0) console.log(i, '/', N, 't', t.toFixed(0));
  }
  await b.close();
})();
