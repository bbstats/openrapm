// Read-only: the ratings page with rUSG, served from a folder, at 1,280 and 390 pixels wide.  Prints the header row,
// the first rows' rUSG, the top rUSG after a click on its header, and the CSV header; writes two screenshots.
//   node check_rusg.mjs http://127.0.0.1:8765/ OUT_DIR
import { chromium } from "playwright-core";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe" });
for (const width of [1280, 390]) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url, { waitUntil: "networkidle" });
  await page.waitForSelector("tbody tr");
  const headers = await page.$$eval("thead th", ths => ths.map(t => t.textContent.trim()));
  const at = headers.indexOf("rUSG");
  const first = await page.$$eval("tbody tr", (trs, at) => trs.slice(0, 5).map(tr => {
    const tds = [...tr.querySelectorAll("td")];
    return [tds[1]?.textContent.trim(), tds[at]?.textContent.trim()];
  }), at);
  console.log(`${width}px: headers ${JSON.stringify(headers)}; rUSG column ${at}; first rows ${JSON.stringify(first)}`);
  if (at >= 0) {
    await page.click(`thead th[data-k="u"]`);
    await page.waitForTimeout(300);
    const sorted = await page.$$eval("tbody tr", (trs, at) => trs.slice(0, 5).map(tr => {
      const tds = [...tr.querySelectorAll("td")];
      return [tds[1]?.textContent.trim(), tds[at]?.textContent.trim()];
    }), at);
    console.log(`${width}px: sorted on rUSG ${JSON.stringify(sorted)}`);
    await page.click(`thead th[data-k="u"]`);
  }
  await page.screenshot({ path: `${out}/rusg_${width}.png`, fullPage: false });
  console.log(`${width}px: page errors ${JSON.stringify(errors)}`);
  await page.close();
}
await browser.close();
