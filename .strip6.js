const fs=require('fs');
const D='F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/';
const t=fs.readFileSync(D+'.session_speech.md','utf8');
const parts=t.split('### **You**');
const last=parts[55];
const idx=last.indexOf('### **Assistant**');
console.log(last.slice(0,300));
const asst=last.slice(idx);
// remove hook lines
const a2=asst.split('\n').filter(l=>!/^\[hook:/.test(l)).join('\n');
console.log('LEN speech', a2.length);
console.log(a2.slice(0,12000));
