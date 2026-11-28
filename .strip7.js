const fs=require('fs');
const t=fs.readFileSync('F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/.session_prose.md','utf8');
const parts=t.split('### **You**');
const res=[];
for(let i=1;i<parts.length;i++){
  const p=parts[i];
  // assistant final answer = last text after last '#### Tool' / thinking block; approximate: take last 2500 chars of assistant section
  const ai=p.indexOf('### **Assistant**');
  const asst=ai>=0?p.slice(ai):'';
  res.push('--- You '+i+' ---\n'+(p.slice(0,400))+'\n>>> ASSISTANT TAIL: '+asst.slice(-1800));
}
fs.writeFileSync('F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/.session_answers.md',res.join('\n\n'));
console.log('ok', res.length);
