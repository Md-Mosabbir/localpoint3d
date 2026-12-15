// Writes the plain-text script from script_data.js:  node presentation/zoom_deck/write_script.js  (writes presentation/script/LocalPoint3D_zoom_script.txt)
const fs = require("fs");
const S = require("./script_data.js");
const mmss = (t) => `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
let t = 0, out = [];
const total = S.reduce((a, e) => a + e.secs, 0);
const words = S.reduce((a, e) => a + e.text.split(/\s+/).length, 0);
out.push("LocalPoint3D: 8-minute Zoom presentation script");
out.push(`Speakers: Md Mosabbir Hossain Khan, Shahedul Islam Shikder, Fahim Muntasir`);
out.push(`About ${words} words, planned ${mmss(total)} at about 135 words a minute, leaving room under the 8-minute limit.`);
out.push("");
for (const e of S) {
  out.push(`SLIDE ${e.slide}: ${e.title}`);
  out.push(`${e.speaker.toUpperCase()}  (${mmss(t)} to ${mmss(t + e.secs)})`);
  out.push(e.text);
  out.push("");
  t += e.secs;
}
fs.writeFileSync(process.argv[2] || require("path").join(__dirname, "..", "script", "LocalPoint3D_zoom_script.txt"), out.join("\n"));
console.log(out.join("\n"));
