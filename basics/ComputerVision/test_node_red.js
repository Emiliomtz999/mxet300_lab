// Run with: node tests/test_node_red.js (no Node-RED or camera needed).
const fs=require('fs'),path=require('path'),assert=require('assert');
const nodes=JSON.parse(fs.readFileSync(path.join(__dirname,'../node_red/MXET300_Camera_Monitor_Flow.json'),'utf8'));
const ids=new Set(nodes.map(n=>n.id));
assert.equal(ids.size,nodes.length);
for(const n of nodes){
 for(const targets of n.wires||[])for(const id of targets)assert(ids.has(id),'Missing wire '+id);
 for(const key of ['z','group','tab'])if(n[key])assert(ids.has(n[key]),'Missing config '+n[key]);
 for(const id of n.scope||[])assert(ids.has(id));
}
assert.equal(nodes.filter(n=>n.type==='ui_template').length,3);
let stored;
const flow={set:(key,v)=>{stored=v;},get:()=>stored};
const node={status:()=>{}};
const summary=nodes.find(n=>n.name==='Summarize camera status');
const fn=new Function('msg','node','flow','Buffer',summary.func);
const fresh=()=>({schema_version:1,status:'tracking',captured_unix:Date.now()/1000-.05,
 live_source:true,target_name:'package_7',target_visible:true,ambiguous:false,
 target_candidate_count:1,stable:true,pickup_calibrated:false,aligned_for_pickup:false,
 target:{name:'package_7',center_px:[160,120],horizontal_error:0,width_fraction:.25,clipped:false}});
function run(payload,error){return fn({payload,error},node,flow,Buffer).payload;}
let count=0;
function check(name,test){test();count++;console.log('PASS '+name);}
check('flow references and three dashboard widgets',()=>assert.equal(nodes.length,21));
check('live target',()=>{const p=run(fresh());assert(p.stable_target);assert.equal(p.status,'tracking');});
check('missing file displays actual error',()=>assert(run(null,{message:'ENOENT file missing'}).reason.includes('ENOENT')));
check('configuration is not a status message',()=>assert.equal(run({schema_version:1,profiles:{}}).status,'invalid_data'));
check('stale target is rejected',()=>{const s=fresh();s.captured_unix-=3;const p=run(s);assert(!p.stable_target);assert.equal(p.status,'stale');});
check('future target is rejected',()=>{const s=fresh();s.captured_unix+=3;assert.equal(run(s).status,'stale');});
check('wrong target is rejected',()=>{const s=fresh();s.target_name='lab_color';assert.equal(run(s).status,'wrong_target');});
check('offline demo displays match count but not live target',()=>{const s=fresh();s.live_source=false;const p=run(s);assert(!p.stable_target);assert(p.detected_stable);assert.equal(p.candidate_count,1);assert.equal(p.status,'offline_demo_or_replay');});
check('ambiguous target is not selected',()=>{const s=fresh();Object.assign(s,{status:'ambiguous',ambiguous:true,target_candidate_count:2,target:null});assert(!run(s).stable_target);});
check('camera errors are visible',()=>{const s=fresh();Object.assign(s,{status:'camera_error',target:null,error:'Could not open camera'});assert.equal(run(s).reason,'Could not open camera');});
check('inconsistent target is rejected',()=>{const s=fresh();s.target.width_fraction=Infinity;assert.equal(run(s).status,'invalid_target');});
check('alignment needs unclipped geometry and calibration',()=>{const s=fresh();s.status='aligned';s.aligned_for_pickup=true;assert(!run(s).image_aligned);s.pickup_calibrated=true;assert(run(s).image_aligned);s.target.clipped=true;assert(!run(s).image_aligned);});
const imageFn=new Function('msg','flow','Buffer',nodes.find(n=>n.name==='Camera image for dashboard').func);
check('JPEG buffer becomes image URL',()=>{run(fresh());assert.equal(imageFn({payload:Buffer.from([255,216])},flow,Buffer).payload.image,'data:image/jpeg;base64,/9g=');});
check('image error stays visible',()=>assert(imageFn({error:{message:'EACCES'}},flow,Buffer).payload.note.includes('EACCES')));
check('old images hidden when detector stops',()=>{const s=fresh();s.status='stopped';s.stable=false;run(s);assert.equal(imageFn({payload:Buffer.from([1])},flow,Buffer).payload.image,null);});
for(const n of nodes.filter(n=>n.type==='ui_template')){
 for(const match of n.format.matchAll(/<script>([\s\S]*?)<\/script>/g))new Function('scope',match[1]);
}
console.log(`${count} checks passed; dashboard template scripts parse.`);
function ranged(){
 const s=fresh();s.camera_calibrated=true;s.target.method='aruco';
 s.target.distance={valid:true,range_m:.62,depth_m:.6,reprojection_error_px:.3};return s;
}
check('valid range reaches dashboard',()=>{const p=run(ranged());assert.equal(p.range_m,.62);assert.equal(p.depth_m,.6);});
check('range clears on stale or stopped target',()=>{const s=ranged();s.captured_unix-=3;assert.equal(run(s).range_m,null);s.captured_unix=Date.now()/1000;s.status='stopped';assert.equal(run(s).range_m,null);});
check('range clears for offline, acquisition and ambiguity',()=>{
 for(const change of [{live_source:false},{stable:false,status:'acquiring'},{ambiguous:true,target_candidate_count:2,status:'ambiguous'}]){
  const s=Object.assign(ranged(),change);assert.equal(run(s).range_m,null);
 }
});
check('range requires valid lens calibration and complete marker',()=>{const s=ranged();s.camera_calibrated=false;assert.equal(run(s).range_m,null);s.camera_calibrated=true;s.target.clipped=true;assert.equal(run(s).range_m,null);});
check('bad range cannot appear as zero',()=>{for(const value of [null,NaN,-1,0,Infinity]){const s=ranged();s.target.distance.range_m=value;assert.equal(run(s).range_m,null);}});
check('bad pose quality rejects range',()=>{const s=ranged();s.target.distance.reprojection_error_px=5;assert.equal(run(s).range_m,null);});
console.log(`${count} total dashboard checks passed.`);
