// Films the workshop page: steps its story clock one twenty-fourth of a second at a time and saves each picture.
// Usage: node capture.js <first frame> <last frame> [frames folder]     The page must be served at http://127.0.0.1:8791/ (see make_film.sh).
// It can be stopped and started again; frames already saved are skipped.
const {chromium}=require('playwright');const fs=require('fs');const a=+process.argv[2],z=+process.argv[3],out=process.argv[4]||'frames';
(async()=>{fs.mkdirSync(out,{recursive:true});const b=await chromium.launch();const p=await b.newPage({viewport:{width:1280,height:720}});
await p.addInitScript(()=>{window.__TEST={};});await p.goto('http://127.0.0.1:8791/index.html');await p.waitForFunction('window.__workshop',{timeout:120000});await p.waitForTimeout(2500);
const name=i=>`${out}/${String(i).padStart(5,'0')}.jpg`;let first=a;while(first<=z&&fs.existsSync(name(first)))first++;
for(let i=Math.max(0,first-36);i<first;i++)await p.evaluate(t=>window.__workshop.shot(t),i/24);            // run the fire in for a second and a half before the first new frame
for(let i=first;i<=z;i++){const s=await p.evaluate(t=>window.__workshop.shot(t),i/24);if(i===first&&!s.pics.every(Boolean)){console.log('pictures not loaded');process.exit(2);}
  await p.screenshot({path:name(i),type:'jpeg',quality:93});if(i%300===0)console.log('frame',i);}
console.log('done',a,z);await b.close();})().catch(e=>{console.error(String(e).slice(0,300));process.exit(1);});
