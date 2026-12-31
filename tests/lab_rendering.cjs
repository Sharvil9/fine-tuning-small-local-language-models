// Small DOM fixture for response rendering. Browser verification is separate.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.textContent = ""; this.events = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, callback) { this.events[name] = callback; }
  get text() { return this.textContent + this.children.map(x => x.text).join("\n"); }
  set innerHTML(_) { throw Error("User/model text must never become HTML"); }
}
const elements = new Map();
const document = {
  createElement: tag => new Element(tag),
  getElementById: id => { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); },
  querySelectorAll: () => []
};
const context = vm.createContext({document, console});
const script = fs.readFileSync("src/project01/lab/lab.js", "utf8").replace(/\nboot\(\);\s*$/, "");
vm.runInContext(script, context);
vm.runInContext(`
state.config = {variants:{base:{name:"Pretrained"}}};
var fixture = document.createElement("div");
var condition = {variant:"base",phase:"complete",result:{
  views:{strict:{json_valid:false},diagnostic:{valid:false,parsed:null,errors:["invalid JSON: <script>"],fence_treated:false}},
  output:"<script>alert('raw')</script>",shared:{model:{repo:"pinned",revision:"revision"},generation:{}},
  adapter:null,adapter_tensors_verified:0,worker_pid:10,peak_mlx_bytes:1024,finish_reason:"stop"
}};
prediction(fixture,condition);
`, context);
let text = vm.runInContext("fixture.text", context);
assert.match(text, /Raw JSON invalid/);
assert.match(text, /View validator rejected/);
assert.match(text, /invalid JSON: <script>/);
assert.match(text, /<script>alert\('raw'\)<\/script>/);
assert.match(text, /Semantic correctness: unscored/);
vm.runInContext(`
condition.result.views.diagnostic = {valid:true,parsed:{intent:"alarm_set",slots:[
  {name:"time",value:"seven"},{name:"time",value:"seven"}]},errors:[]};
prediction(fixture,condition);
`, context);
text = vm.runInContext("fixture.text", context);
assert.equal((text.match(/seven/g) || []).length, 2);
assert.match(text, /Semantic correctness: unscored/);
assert.doesNotMatch(text, /Matches user-provided reference/);
vm.runInContext(`
condition.result.reference_scores = {diagnostic:{joint_exact:false,intent_correct:true,missing_slots:1,extra_slots:2}};
prediction(fixture,condition);
`, context);
assert.match(vm.runInContext("fixture.text", context), /Differs from user-provided reference/);
vm.runInContext(`state.job={conditions:[condition,condition]}; invalidate();`, context);
assert.equal(vm.runInContext("state.job", context), null);
assert.doesNotMatch(elements.get("left-result").text, /seven/);
console.log("Rendering checks passed: invalid/raw text, safe text output, repetitions, reference-only claims, stale-result clearing.");
vm.runInContext(`
var metrics = {joint_exact:.5,intent_accuracy:.5,slot_f1:.5,json_valid_rate:1,valid_rate:1};
var groups = {no_slot:{case_count:2,joint_exact_count:1,joint_exact:.5},
  single_slot:{case_count:1,joint_exact_count:0,joint_exact:0},multi_slot:{case_count:1,joint_exact_count:1,joint_exact:1}};
var one = {metrics,by_slot_count:groups};
var experiments = [
 {id:'m14-fixture',title:'Historical fixture',completed:'2026-11-20',case_count:4,
  conditions:{Left:one,Right:one},paired:{},limitations:[],examples:[],sources_sha256:{}},
 {id:'m17-fixture',title:'Prompting fixture',registered:'2026-12-29',case_count:4,normalized:true,
  conditions:{A:one,B:one,C:one,D:one},strict_conditions:{A:one,B:one,C:one,D:one},
  paired:{primary:{label:'PRIMARY C versus B',improved:1,regressed:2,delta_pp:-5,ci95_pp:[-10,0]}},
  limitations:[],examples:[],sources_sha256:{}}
];
benchmark({experiments});
`, context);
assert.match(elements.get("benchmark-content").text, /PRIMARY C versus B/);
assert.match(elements.get("benchmark-content").text, /-10\.00 to \+0\.00/);
assert.match(elements.get("benchmark-content").text, /No slots · 2 cases/);
assert.doesNotMatch(elements.get("benchmark-content").text, /994/);
vm.runInContext(`
var picker = document.getElementById('benchmark-content').children[0].children[0];
picker.value='m14-fixture'; picker.events.change();
`, context);
assert.match(elements.get("benchmark-content").text, /Completed 2026-11-20/);
assert.doesNotMatch(elements.get("benchmark-content").children[1].text, /PRIMARY C versus B/);
console.log("Recorded-view checks passed: experiment selection, dynamic denominators, signed intervals, separate strict results.");
vm.runInContext(`
benchmark({experiments:[{id:'m18-fixture',title:'Interrupted experiment',registered:'2026-12-30',
  recorded:true,case_count:4,conditions:{Reference:one,Fallback:one},
  diagnostic_conditions:{Reference:one,Fallback:one},paired:{},examples:[],limitations:[],sources_sha256:{},
  experimental_adapter:{title:'Changed artifact rejected',status:'No independent new-model quality measurement'},
  selection_history:{case_count:4,nonempty_count:2,no_slot_count:2,checkpoints:{
    'Step 0':{nonempty_correct:1,joint_correct:2,no_slot_correct:1,validator_correct:4,
      validation_loss:.5,status:'Fallback retained'},
    'Step 200':{nonempty_correct:2,joint_correct:2,no_slot_correct:0,validator_correct:4,
      validation_loss:.4,status:'Rejected by guardrail'}}}}]});
`,context);
assert.match(elements.get('benchmark-content').text,/Changed artifact rejected/);
assert.match(elements.get('benchmark-content').text,/No independent new-model quality measurement/);
assert.match(elements.get('benchmark-content').text,/Single-fence diagnostic/);
assert.match(elements.get('benchmark-content').text,/No-slot joint · 2 cases/);
assert.match(elements.get('benchmark-content').text,/Fallback retained/);
assert.match(elements.get('benchmark-content').text,/0\.500000/);
console.log('Interrupted-view checks passed: rejected artifact, selection guardrail history, fallback and diagnostic labels.');
