// Read-only: screenshots of the ratings page for the owner, at 1,280 pixels and twice the pixel density: as it opens,
// and sorted on rUSG.
//   node screenshot_rusg.mjs http://127.0.0.1:8791/ OUT_DIR
import { chromium } from "playwright-core";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe" });
const page = await browser.newPage({ viewport: { width: 1280, height: 820 }, deviceScaleFactor: 2 });
await page.goto(url, { waitUntil: "networkidle" });
await page.waitForSelector("tbody tr");
await page.screenshot({ path: `${out}/rusg_opens.png` });
await page.click(`thead th[data-k="u"]`);
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/rusg_sorted.png` });
await browser.close();
