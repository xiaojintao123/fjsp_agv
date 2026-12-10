import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import fs from "node:fs/promises";
import path from "node:path";

const [modules, source, request, output, preview] = process.argv.slice(2);
const require = createRequire(path.join(modules, "a5-builder.cjs"));
const { SpreadsheetFile, FileBlob } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")));
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(source));
const edits = JSON.parse(await fs.readFile(request, "utf8"));

async function render(stage, sheetName, range) {
  const png = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(preview, stage), new Uint8Array(await png.arrayBuffer()));
}

await render("before_equipment.png", "04设备表", "A1:G13");
await render("before_notes.png", "08说明", "A23:B28");
for (const edit of edits) {
  const sheet = workbook.worksheets.getItem(edit.sheet);
  const cell = sheet.getRange(edit.address);
  if ((cell.values[0][0] ?? null) !== edit.before) {
    throw new Error(`Original value differs at ${edit.sheet}!${edit.address}`);
  }
  if (edit.after === null) {
    cell.clear({ applyTo: "contents" });
  } else {
    cell.values = [[edit.after]];
  }
}
await render("after_equipment.png", "04设备表", "A1:G13");
await render("after_notes.png", "08说明", "A29:B35");
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(output);
