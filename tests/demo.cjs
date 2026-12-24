// Contrôle hors navigateur des interactions de la page autonome.
const fs = require("node:fs");
const vm = require("node:vm");
const check = require("node:assert/strict");
const html = fs.readFileSync("demo.html","utf-8");
const script = html.split("<script>")[1].split("</script>")[0];
const elements = {};
class El {
  constructor() {
    this.dataset = {};
    this.children = [];
    this.selectedIndex = 0;
  }
  get value(){return this.selectedIndex}
  setAttribute(a,b){this[a]=b}
  add(node){this.children.push(node)}
  append(node){this.children.push(node)}
  replaceChildren(){this.children=[]}
  getContext(){return {drawImage(){},strokeRect(){}}}
}
for(const match of html.matchAll(/ id="(\w+)"/g))elements[match[1]]=new El();
elements.reveal=new El();
const masks=[0,2,4].map(k=>{const el=new El(); el.dataset.k=k; return el});
const document={getElementById:id=>elements[id],createElement:()=>new El(),querySelectorAll:()=>masks};
class Img {set src(v){this.url=v;this.onload()}get src(){return this.url}}
let tick;
vm.runInNewContext(script,{document,Image:Img,Option:El,clearInterval(){},setInterval(f){tick=f;return 1}});
for(let i=0;i<24;i++){
  for(const mask of masks) {
    mask.onclick();
    check.equal(elements.strip.children.length,8);
    check.equal(elements.seen.textContent,(8-mask.dataset.k)+"/8 détections");
    elements.strip.children[0].onclick();
    check.ok(elements.values.innerHTML.includes("Piéton"));
    elements.play.onclick();
    for(let j=0;j<7;j++)tick();
    check.equal(elements.time.textContent,"Instant de prédiction");
    check.equal(elements.metrics.innerHTML.match(/<tr>/g).length,5);
    check.equal(elements.field.innerHTML.match(/<article>/g).length,3);
    check.ok(elements.finding.textContent.includes(mask.dataset.k===4?'10 erreurs':'11 erreurs'));
    check.ok(!elements.bars.innerHTML.includes("NaN"));
  }
  elements.reveal.onclick();
  check.ok(elements.truth.innerHTML.includes('Observation à +1 s'));
  elements.next.onclick();
  check.ok(elements.truth.innerHTML.includes('Voir la suite'));
}
console.log("24 scènes × 3 masques, lecture, changement de scène et révélation validés.");
