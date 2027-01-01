// Replay the offline script's calculation and selection logic with minimal DOM
// stand-ins. This is not a layout, accessibility or real-browser assertion.
const source=require('node:fs').readFileSync(process.argv[2],'utf8');
const assert=require('node:assert/strict');
const dataset=source.split('<script id="dataset" type="application/json">')[1].split('</script>')[0];
const logic=source.split('<script>')[1].split('</script>')[0];
const elements={dataset:{textContent:dataset}};
let boxes=[];
const document={
  addEventListener(){},
  getElementById(id){
    if(!elements[id])elements[id]={value:'',selectedOptions:[{text:id}],set innerHTML(v){
      this.html=v;
      if(id==='filter')this.value='';
      if(id==='content')boxes=[...v.matchAll(/data-source="(\d+)"/g)].map(m=>({dataset:{source:m[1]},value:'1'}));
    },get innerHTML(){return this.html}};
    return elements[id];
  },
  querySelectorAll(s){return s==='input.x'?boxes:[]}
};
const test=`
assert(el('result').textContent.startsWith('Total 470 '));
el('zero').onclick();
assert(el('result').textContent.startsWith('Total 0 '));
const kc=getBoxes().find(b=>d.ids[+b.dataset.source]==='29');
kc.value='3';kc.oninput();
assert(el('result').textContent.startsWith('Total 6 '));
el('one').onclick();
el('filter').value='MBON';el('filter').onchange();
assert.equal(results.length,48);
let checked=0;
for(const map of ['fly','worm','gap','all']){
  el('map').value=map;el('map').onchange();
  el('search').value=['fly','all'].includes(map)?'4230749':'VA10';el('search').oninput();el('search').onkeydown({key:'Enter'});
  assert.equal(d.ids[cell],el('search').value);
  for(const key of ['selected','neutral','mixed']){
    el('mode').value=key;el('mode').onchange();
    for(let j=0;j<d.ids.length;j++){
      show(j);checked++;
      if(d.incoming[j].length){
        assert(el('result').textContent.startsWith('Total '+sum(d.incoming[j])+' '));
        el('zero').onclick();assert(el('result').textContent.startsWith('Total 0 '));
      }
    }
  }
}
assert.equal(checked,19386);
console.log(checked,'cell views exercised');
`;
new Function('document','assert','getBoxes',logic+test)(document,assert,()=>boxes);
