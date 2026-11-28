
const fs=require('fs');
const W=String.raw`F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\.session_tmp.md`;
let s=fs.readFileSync(W,'utf8');
s=s.replace(/#### Tool: [\s\S]*?(?=\n#### Thinking|\n### \*\*|\n#### Tool:|$)/g,'');
fs.writeFileSync(String.raw`F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\.session_prose.md`,s);
console.log(s.length);
