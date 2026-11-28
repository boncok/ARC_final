const {execFileSync}=require('child_process');
let o='';
try{ o=execFileSync('F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe',['export/relu6/eval_real.py','metric','--split','synth','work/q_relu6/real_soup05_i8_val320.npz'],{cwd:'F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI',maxBuffer:1e8, encoding:'utf8'}); }catch(e){ o=String(e.stdout||'')+String(e.stderr||'')+'ERR '+e.message; }
require('fs').writeFileSync('F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/.out.txt', o);
