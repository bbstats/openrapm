// Read-only: the aUSG header, its hover text, and a screenshot of the ratings page sorted on it.
//   node check_ausg.mjs http://127.0.0.1:8791/ OUT_DIR
import { chromium } from "playwright-core";
const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe" });
const page = await browser.newPage({ viewport: { width: 1280, height: 820 }, deviceScaleFactor: 2 });
const errors = [];
page.on("pageerror", e => errors.push(String(e)));
await page.goto(url, { waitUntil: "networkidle" });
await page.waitForSelector("tbody tr");
const th = await page.$('thead th[data-k="u"]');
console.log("header:", (await th.textContent()).trim(), "| hover text:", await th.getAttribute("title"));
await th.click();
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/ausg_sorted.png` });
console.log("page errors:", JSON.stringify(errors));
await browser.close();
