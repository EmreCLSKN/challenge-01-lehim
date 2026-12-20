const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const dir = process.argv[2] || require("node:path").join(__dirname, "../web");
const ids = new Map(), callbacks = [], text = [];
const cekim = process.env.IDRAK_CEKIM === "1";
let tick = 1000, failed = false, src = 'vo', depthMatch = true, captured = 100, document;
const Ctx = () => new Proxy({
  fillText: (s) => text.push(s), measureText: s => ({width: 7*s.length}),
  createImageData: (w,h) => ({data:new Uint8ClampedArray(w*h*4)}),
  createLinearGradient: () => ({addColorStop(){}})
}, {get(o,k){return k in o ? o[k] : () => {}}});
class Dom {
  constructor(tag = 'div') {
    this.style={}; this.dataset={}; this.clientWidth=920; this.clientHeight=600;
    const classes = new Set();
    this.classList={toggle(k,v){if(v===undefined)v=!classes.has(k);v?classes.add(k):classes.delete(k);},
      contains:k=>classes.has(k),add:k=>classes.add(k),remove:(...a)=>a.forEach(k=>classes.delete(k))};
    this.hidden=false; this.width=0; this.height=0; this.handlers={}; this.children=[];
    this.ownerDocument=document; this.tagName=tag;
  }
  getContext(type) {return type==='2d'?Ctx():null;}
  insertBefore(x){this.children.unshift(x);}
  appendChild(x){this.children.push(x);}
  replaceChildren(){this.children.length=0; this.innerHTML='';}
  setAttribute(){}
  addEventListener(n,f){this.handlers[n]=f;}
  getBoundingClientRect(){return {width:this.clientWidth,height:this.clientHeight};}
  play(){return Promise.resolve();}
}
const views=['ust','3d','xy','xz','yz','quad'].map(view=>{
  const e = new Dom('button');
  e.dataset.view=view; e.getAttribute=()=>view; return e;
});
document={
  getElementById(id){if(!ids.has(id))ids.set(id,new Dom());return ids.get(id);},
  createElement:tag=>new Dom(tag),createElementNS:(_,tag)=>new Dom(tag),
  addEventListener(){}, removeEventListener(){},
  querySelectorAll(sel){return sel==='button[data-view]'?views:[];}
};
const fixture = {
  calibrated:false,mode:'live',model:'s',stereo_w:960,stereo_h:720,fx:794,fy:793,cx:480,cy:360,
  camera_pitch_deg:-45,z_min_m:0.4,z_max_m:8,voxel_size:0.08,baseline_m:0.04,
  min_conf:3,voxel_min_hits:4,reset_epoch:1,center_depth_m:2.4,yolo_ms:42,
  fps:{sde:20,yolo:19,map:9},
  mavlink:{connected:true,armed:false,flight_mode:'STABILIZE',vo_inlier:48,rel_alt_m:-10,
  roll_deg:0,pitch_deg:0,yaw_deg:0,cam_pos_enu:[0,0,0],cam_R_enu:[1,0,0,0,0,1,0,-1,0]},
  tracks:[{id:4,label:'person',nx1:.4,ny1:.4,nx2:.55,ny2:.8, has_depth:true,
    score:.81,conf_avg:6,samples:180,distance_m:2.4,sigma_z_m:.08,world_enu:[0,2.4,-.1]}]
};
const sandbox = {console:{...console,error:()=>{}},document,Math,AbortController,DOMException,
  localStorage:{getItem(){},setItem(){}},location:{hostname:'localhost',search:cekim?'?cekim=1':''},
  performance:{now:()=>tick}, devicePixelRatio:1, addEventListener(){},
  requestAnimationFrame(f){sandbox.raf=f;},setTimeout(){},clearTimeout(){},
  setInterval(f){callbacks.push(f);},
  async fetch(path){
    if (path==='/api/state') {
      if (failed) throw new Error('closed');
      return {ok:true,json:async()=>({...fixture,capture_s:captured,age_ms:70,depth_match:depthMatch,
        mavlink:{...fixture.mavlink,pose_mode:src}})};
    }
    return {ok:false};
  }
};
sandbox.window = sandbox; sandbox.self = sandbox;
const cx = vm.createContext(sandbox);
for(const name of ['vendor/three.min.js','vendor/OrbitControls.js','hareket.js','ust.js','app.js'])
  vm.runInContext(fs.readFileSync(dir+'/'+name,'utf8'),cx,{filename:name});
(async()=>{
  await new Promise(setImmediate);
  assert.equal(ids.get('pillMode').textContent,'CANLI · YOLOX-S');
  assert.equal(ids.get('stDet').textContent,1);
  assert.match(ids.get('takipDurum').textContent,cekim ? /Canlı nesne tespiti/ : /3B takip açık/);
  assert.equal(document.getElementById('app').classList.contains('cekim'),cekim);
  if (cekim) assert.equal(ids.get('cekimBaglantisi').href,'/');
  assert.equal(views[0].classList.contains('active'), true);
  assert.equal(views[1].disabled,true);
  tick+=80;
  sandbox.raf();
  depthMatch=false; captured+=.1; await callbacks[0]();
  assert.match(ids.get('takipDurum').textContent,cekim ? /Canlı nesne tespiti/ : /eşleşen derinlik yok/);
  src='vo-kayip'; captured+=.1; await callbacks[0]();
  assert.match(ids.get('takipDurum').textContent,cekim ? /Canlı nesne tespiti/ : /tahmin beklemede/);
  tick+=80; sandbox.raf();
  assert.equal(text.some(s=>s.includes('harita beklemede')), !cekim);
  assert(text.some(s=>s.includes('#4')));
  failed=true; await callbacks[0]();
  assert.match(ids.get('pillMode').textContent,/BAĞLANTI KESİLDİ/);
  assert.equal(ids.get('stDet').textContent,'–');
  console.log('Panel testi geçti. Üstten görünüm, derinlik kaybı, VO kaybı ve bağlantı kesintisi.');
})().catch(e=>{console.error(e);process.exitCode=1;});
