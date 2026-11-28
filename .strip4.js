const fs=require('fs');
const D='F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/';
const t=fs.readFileSync(D+'.session_speech.md','utf8');
const parts=t.split('### **You**');
const res=[];
for(let i=23;i<parts.length;i++){ res.push('=== You msg '+i+' ===\n'+parts[i].slice(0,700)); }
console.log('total user msgs', parts.length-1);
console.log(res.join('\n').slice(0,15000));
