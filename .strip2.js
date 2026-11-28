
const fs=require('fs');
const D=String.raw`F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\`;
let s=fs.readFileSync(D+'.session_prose.md','utf8');
const lines=s.split(/\r?\n/);
let out=[]; let inThink=false;
for(const l of lines){
  if(/^#### Thinking/.test(l)){inThink=true;continue;}
  if(/^#### Tool/.test(l)){inThink=false;continue;}
  if(/^### \*\*/.test(l)){inThink=false;out.push('');out.push(l);continue;}
  if(inThink) { out.push('    [think] '+l); continue;}
  out.push(l);
}
const t=out.join('\n');
fs.writeFileSync(D+'.session_speech.md',t);
console.log('LEN', t.length, t.split('\n').length);
const parts=t.split('### **You**');
for(let i=1;i<parts.length;i++){ console.log('=== You msg '+i+' ==='); console.log(parts[i].slice(0,900).replace(/\[think\]/g,'')); }
