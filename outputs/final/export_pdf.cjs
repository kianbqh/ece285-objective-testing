// Optional offline PDF export with Playwright and Chromium. Run from any working directory.
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const extensionRevision = process.env.ECE285_EVIDENCE_REVISION || "f833cab3ac7b1f254af9b5be92c07cb246495c03";
const artifactBranch = "exp/e2-external-validation";

async function exportPDF(browser, name) {
  const page = await browser.newPage({viewport: {width: 1280, height: 720}});
  await page.route(/^https?:/, route => route.abort());
  await page.goto(pathToFileURL(path.join(__dirname, name + ".html")).href);
  await page.emulateMedia({media: "print"});
  await page.evaluate(() => document.fonts.ready);
  const localTargets = await page.evaluate(() => [...document.links]
    .map(a => a.getAttribute("href"))
    .filter(href => href && !href.startsWith("#") && !/^[a-z]+:/i.test(href)));
  for (const target of localTargets) {
    if (!fs.existsSync(path.resolve(__dirname, target))) {
      throw new Error(name + ": missing linked evidence " + target);
    }
  }
  const layout = await page.evaluate(({extensionRevision, artifactBranch}) => {
    const missing = [...document.images].filter(i => !i.complete || !i.naturalWidth).map(i => i.src);
    if (missing.length) throw new Error("Missing local figures: " + missing.join(", "));
    // Local inter-document links are for a repository checkout. PDF viewers may run elsewhere.
    const repo = "https://github.com/kianbqh/ece285-objective-testing";
    for (const a of document.links) {
      const href = a.getAttribute("href");
      if (href === "../../README.md") a.href = repo + "/blob/" + artifactBranch + "/README.md";
      if (href === "README.md" || href === "report.pdf") a.href = repo + "/blob/" + artifactBranch + "/outputs/final/" + href;
      if (href && href.startsWith("../../phase2/")) {
        const revision = href.includes("/extensions/") ? extensionRevision : "e4edad1744baa11dc7b1ee01bd6bf4c2afda5f82";
        a.href = repo + "/blob/" + revision + "/" + href.slice(6);
      }
    }
    return [...document.querySelectorAll("section")].map((sec,i) => {
      const foot = sec.querySelector("footer, .foot").getBoundingClientRect();
      const children = [...sec.children].filter(e => !e.matches("footer,.foot"));
      const bottom = Math.max(...children.map(e => e.getBoundingClientRect().bottom));
      return {page: i+1, clearancePx: Math.round(foot.top-bottom)};
    });
  }, {extensionRevision, artifactBranch});
  if (layout.some(p => p.clearancePx<2)) throw new Error(name + " overflows: "+ JSON.stringify(layout));
  await page.pdf({path: path.join(__dirname, name + ".pdf"), preferCSSPageSize: true, printBackground: true});
  console.log(name, JSON.stringify(layout));
  await page.close();
}

async function main() {
  if (!/^[0-9a-f]{40}$/.test(extensionRevision || "")) throw new Error("Set the extension evidence revision to its 40-character commit.");
  const binary = process.env.CHROMIUM_EXECUTABLE_PATH;
  if (binary && !fs.existsSync(binary)) throw new Error("Requested browser executable does not exist.");
  const browser = await chromium.launch({executablePath: binary || undefined, headless: true});
  try {
    for (const name of ["report","slides"]) await exportPDF(browser,name);
  } finally {
    await browser.close();
  }
}
main().catch(err => {console.error(err); process.exitCode=1});
