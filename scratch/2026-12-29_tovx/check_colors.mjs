// Read-only: with the colors on, TOvX's shades from the fewest to the most over expected, in every view that has it.
//   node check_colors.mjs http://127.0.0.1:8793/ OUT_DIR
import { createRequire } from "module";
const require = createRequire("A:/code/spmm/scratch/2026-12-18_usage/browser/package.json");
const { chromium } = require("playwright-core");
const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe" });
const page = await browser.newPage({ viewport: { width: 1280, height: 820 }, deviceScaleFactor: 2 });
const errors = [];
page.on("pageerror", e => errors.push(String(e)));
await page.goto(url, { waitUntil: "networkidle" });
await page.waitForSelector("tbody tr td.name");
const read = () => page.evaluate(() => {
  const at = [...document.querySelectorAll("#table thead tr:last-child th")].findIndex(t => t.dataset.k === "tx");
  return [...document.querySelectorAll("#table tbody tr")].map(r => ({ who: r.children[1].textContent.trim(), v: r.children[at].textContent.trim(), s: r.children[at].getAttribute("style") || "" }));
});
const num = v => +v.replace("\u2212", "-");
console.log("colors off, shaded cells:", (await read()).filter(r => r.s).length);
await page.click("#colors");
const check = async name => {
  const rows = await read();
  const bad = rows.filter(r => r.s && (num(r.v) <= -0.4 && r.s.includes("--bad") || num(r.v) >= 0.4 && r.s.includes("--good")));
  console.log(name, "rows", rows.length, "| green", rows.filter(r => r.s.includes("--good")).length, "| red", rows.filter(r => r.s.includes("--bad")).length, "| wrong way", bad.length);
  return rows;
};
await check("as it opens:");
await page.click('thead th[data-k="tx"]');
let rows = await check("most first:");
console.log("  ", rows.slice(0, 3).map(r => `${r.who} ${r.v} ${r.s.match(/--\w+\) \/ [\d.]+/)}`).join(" ; "));
await page.click('thead th[data-k="tx"]');
rows = await check("fewest first:");
console.log("  ", rows.slice(0, 3).map(r => `${r.who} ${r.v} ${r.s.match(/--\w+\) \/ [\d.]+/)}`).join(" ; "));
await page.screenshot({ path: `${out}/tovx_colors.png` });
for (const b of ["pct", "super"]) { await page.click("#" + b); await check("with " + b + ":"); await page.click("#" + b); }
await page.goto(url + "#season=2026&player=203110", { waitUntil: "networkidle" }); await page.waitForTimeout(400);
console.log("Draymond Green:", (await read()).slice(0, 15).map(r => `${r.who} ${r.v} ${r.s.includes("--good") ? "green" : r.s ? "red" : "clear"}`).join(", "));
console.log("page errors:", JSON.stringify(errors));
await browser.close();
