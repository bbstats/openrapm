// Read-only: the TOvX header, its hover text, its cells with every button, the CSV, and screenshots.
//   node check_page.mjs http://127.0.0.1:8792/ OUT_DIR        (run where playwright-core is installed)
import { createRequire } from "module";
const require = createRequire("A:/code/spmm/scratch/2026-12-18_usage/browser/package.json");
const { chromium } = require("playwright-core");
import { readFileSync } from "fs";
const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe" });
const errors = [];
for (const [name, width, height] of [["wide", 1280, 820], ["phone", 390, 780]]) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 2 });
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto(url, { waitUntil: "networkidle" });
  await page.waitForSelector("tbody tr td.name");
  const headers = await page.$$eval("thead th", all => all.map(t => t.textContent.trim()));
  const at = headers.indexOf("TOvX");
  const col = () => page.$$eval("tbody tr", (rows, i) => rows.slice(0, 5).map(r => r.children[1].textContent.trim() + " " + r.children[i].textContent.trim()), at);
  console.log(name, "headers:", headers.join(" | "));
  if (name === "wide") {
    console.log("hover text:", await (await page.$('thead th[data-k="tx"]')).getAttribute("title"));
    console.log("as it opens:", await col());
    await page.screenshot({ path: `${out}/tovx_open.png` });
    await page.click('thead th[data-k="tx"]'); await page.waitForTimeout(200);
    console.log("most over:", await col());
    await page.click('thead th[data-k="tx"]'); await page.waitForTimeout(200);
    console.log("fewest:", await col());
    await page.screenshot({ path: `${out}/tovx_sorted.png` });
    for (const b of ["pct", "super", "colors"]) {
      await page.click("#" + b); await page.waitForTimeout(200);
      console.log("with", b, ":", await col());
      await page.click("#" + b);
    }
    const [download] = await Promise.all([page.waitForEvent("download"), page.click("#csv-view")]);
    console.log("csv:", readFileSync(await download.path(), "utf-8").split("\r\n").slice(0, 2));
    await page.goto(url + "#season=2026&player=203110", { waitUntil: "networkidle" }); await page.waitForTimeout(400);
    await page.screenshot({ path: `${out}/tovx_player.png` });
    console.log("Draymond Green's seasons:", await page.$$eval("tbody tr", (rows, i) => rows.slice(0, 15).map(r => r.children[1].textContent.trim() + " " + r.children[i].textContent.trim()), at));
  } else {
    const wide = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    console.log("phone page width, window width:", wide);
    await page.screenshot({ path: `${out}/tovx_phone.png` });
  }
  await page.close();
}
console.log("page errors:", JSON.stringify(errors));
await browser.close();
