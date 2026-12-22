// Copy the viewer to a folder for hosts that don't serve .glb files: the model becomes base64 text in parts.
//   node site.mjs outdir
import fs from "fs";
const out = process.argv[2], glb = fs.readFileSync("temple.glb"), PART = 9_000_000;       // a multiple of 3, so each part decodes on its own
fs.mkdirSync(out + "/model", { recursive: true });
const names = [];
for (let i = 0; i * PART < glb.length; i++) { names.push(`model/temple-${i + 1}.txt`); fs.writeFileSync(`${out}/${names[i]}`, glb.subarray(i * PART, (i + 1) * PART).toString("base64")); }
const bytes = names.reduce((n, f) => n + fs.statSync(`${out}/${f}`).size, 0);
for (const f of ["app.js", "lib", "renders"]) fs.cpSync(f, `${out}/${f}`, { recursive: true });
fs.writeFileSync(out + "/index.html", fs.readFileSync("index.html", "utf8").replace(/<meta name="model"[^>]*>/, `<meta name="model" content="${names.join(" ")}" data-bytes="${bytes}">`));
