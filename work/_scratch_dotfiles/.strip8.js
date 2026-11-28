const fs=require('fs');
const z=fs.readFileSync('F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/real_probe_soup05_i8_web_web.npz');
console.log('size',z.length);
z.writeUInt32LE(0x04034b50,0);
fs.writeFileSync('F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/_probe.npz',z);
