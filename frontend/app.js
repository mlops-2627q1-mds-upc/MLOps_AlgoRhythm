"use strict";
const genres = "acoustic afrobeat alt-rock alternative ambient anime black-metal bluegrass blues brazil breakbeat british cantopop chicago-house children chill classical club comedy country dance dancehall death-metal deep-house detroit-techno disco disney drum-and-bass dub dubstep edm electro electronic emo folk forro french funk garage german gospel goth grindcore groove grunge guitar happy hard-rock hardcore hardstyle heavy-metal hip-hop honky-tonk house idm indian indie indie-pop industrial iranian j-dance j-idol j-pop j-rock jazz k-pop kids latin latino malay mandopop metal metalcore minimal-techno mpb new-age opera pagode party piano pop pop-film power-pop progressive-house psych-rock punk punk-rock r-n-b reggae reggaeton rock rock-n-roll rockabilly romance sad salsa samba sertanejo show-tunes singer-songwriter ska sleep songwriter soul spanish study swedish synth-pop tango techno trance trip-hop turkish world-music".split(" ");
const audio = [
  ["danceability","Danceability",0.65,0,1,0.01],
  ["energy","Energy",0.82,0,1,0.01],
  ["valence","Valence",0.55,0,1,0.01],
  ["acousticness","Acousticness",0.12,0,1,0.01],
  ["speechiness","Speechiness",0.05,0,1,0.01],
  ["instrumentalness","Instrumentalness",0.001,0,1,0.001],
  ["liveness","Liveness",0.18,0,1,0.01]
];
const technical = [
  ["tempo","Tempo (BPM)",122,40,240,1,0,undefined,0.1],
  ["loudness","Loudness (dB)",-4.2,-60,5,0.1,undefined,undefined,0.1],
  ["duration_ms","Duration (seconds)",210,30,600,1,0.001,undefined,0.001]
];
const identity = [
  ["key","Musical key",5,["C","C♯ / D♭","D","D♯ / E♭","E","F","F♯ / G♭","G","G♯ / A♭","A","A♯ / B♭","B"].map((v,i)=>[i,v])],
  ["mode","Mode",1,[[1,"Major"],[0,"Minor"]]],
  ["explicit","Explicit content",0,[[0,"No"],[1,"Yes"]]]
];
const $ = id => document.getElementById(id);
const form = $("prediction-form");
const inputs = {};
const sliders = {};
let pending = false;
let account = null;
let latestPrediction = null;
let historyItems = [];
let historyOffset = 0;
let historyHasMore = false;
let historyLoading = false;
let historyRequest = 0;
const PAGE_SIZE = 10;
let saving = false;
let signingIn = false;
const secureLogin = window.isSecureContext || (window.location.hostname === "nattech.fib.upc.edu" && window.location.port === "40562");
const MODEL_VERSION = "random_forest_v1";

function element(tag,className,text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function option(value,text) {
  const node = element("option",null,text);
  node.value = String(value);
  return node;
}
function clearResult() {
  latestPrediction = null;
  refreshSave();
  $("score").textContent = "—";
  $("score-ring").style.setProperty("--level","0%");
  $("result-copy").textContent = "Run a prediction to see the model's estimate.";
}
function changed() {
  if (!pending) {clearResult(); $("message").textContent = "";}
}
function updateGenre() {
  const input = $("genre");
  const normalized = input.value.trim().toLowerCase();
  input.setCustomValidity(genres.includes(normalized) ? "" : "Choose a supported genre.");
  for (const button of $("genre-shortcuts").children) {
    const active = button.dataset.genre === normalized;
    button.classList.toggle("active",active);
    button.setAttribute("aria-pressed",String(active));
  }
}
function selectGenre(value) {
  $("genre").value = value;
  updateGenre();
  changed();
}
for (const g of genres) $("genre-options").append(option(g,g));
for (const g of ["pop","rock","latin","reggaeton","jazz","hip-hop","electronic","classical"]) {
  const button = element("button","genre-chip",g);
  button.type = "button";
  button.dataset.genre = g;
  button.addEventListener("click",()=>selectGenre(g));
  $("genre-shortcuts").append(button);
}
$("genre").addEventListener("input",updateGenre);
$("genre").addEventListener("focus",()=> $("genre").select());
updateGenre();
for (const [name,title,value,options] of identity) {
  const label = element("label",null,title);
  const select = element("select");
  select.id = name;
  select.name = name;
  select.required = true;
  for (const [v,t] of options) {
    const opt = option(v,t);
    opt.defaultSelected = v === value;
    select.append(opt);
  }
  label.htmlFor = name;
  label.append(select);
  inputs[name] = select;
  $("identity-fields").append(label);
}
function buildSlider(d,parent,normalized) {
  const [name,title,value,min,max,step,manualMin,manualMax,manualStep] = d;
  const field = element("div","slider-field");
  const header = element("div","slider-header");
  const label = element("label",null,title);
  label.htmlFor = name;
  const number = element("input","value-input");
  number.type = "number";
  number.id = name;
  number.name = name;
  number.required = true;
  number.defaultValue = String(value);
  number.step = String(manualStep ?? step);
  if (normalized || manualMin!==undefined) number.min = String(normalized ? min : manualMin);
  if (normalized || manualMax!==undefined) number.max = String(normalized ? max : manualMax);
  header.append(label,number);
  const range = element("input","feature-slider");
  range.type = "range";
  range.id = name+"-slider";
  range.min = String(min); range.max = String(max); range.step = String(step);
  range.defaultValue = String(value);
  range.setAttribute("aria-label",title);
  const labels = element("div","range-labels");
  const left = element("span",null,String(min)), right = element("span",null,String(max));
  labels.append(left,right);
  if (name === "duration_ms") {
    left.textContent = "0:30"; right.textContent = "10:00";
  }
  const hint = element("small","slider-hint");
  function sync() {
    if (number.value !== "" && Number.isFinite(Number(number.value))) range.value = number.value;
    const val = Number(number.value);
    if (number.value !== "" && (val<min || val>max)) {
      hint.textContent = "Outside slider range · typed value used";
    } else if (name === "duration_ms" && val>0) {
      const sec = Math.floor(val);
      hint.textContent = Math.floor(sec/60)+":"+String(sec%60).padStart(2,"0")+" min";
    } else hint.textContent = "";
  }
  range.addEventListener("input",()=>{number.value = range.value; sync(); changed();});
  number.addEventListener("input",()=>{sync(); changed();});
  sync();
  field.append(header,range,labels,hint);
  parent.append(field);
  inputs[name]=number;
  sliders[name]={range,sync};
}
audio.forEach(d=>buildSlider(d,$("audio-fields"),true));
technical.forEach(d=>buildSlider(d,$("technical-fields"),false));
function describeError(data, status) {
  if (Array.isArray(data?.detail)) return data.detail.map(x=>x.msg).join("; ");
  if (typeof data?.detail === "string") return data.detail;
  return "API returned HTTP " + status + ".";
}
async function checkHealth() {
  const health = $("health");
  try {
    const response = await fetch("/api/health",{cache:"no-store"});
    if (!response.ok) throw Error("API unavailable");
    const data = await response.json();
    if (data.status !== "ok" || ![true,"true"].includes(data.model_loaded)) throw Error("Model unavailable");
    health.textContent = "API online · Model loaded";
    health.className = "health ok";
  } catch {
    health.textContent = "API unavailable";
    health.className = "health error";
  }
}
form.addEventListener("reset",event=>{
  event.preventDefault();
  if (pending) return;
  for (const [name,,value] of [...audio,...technical,...identity]) inputs[name].value=String(value);
  for (const {sync} of Object.values(sliders)) sync();
  selectGenre("pop");
});
form.addEventListener("input",event=>{changed();});
form.addEventListener("submit",async event=>{
  event.preventDefault();
  if (pending || !form.reportValidity()) return;
  const payload = {};
  for (const [name] of [...audio,...technical,...identity]) {
    payload[name] = Number(inputs[name].value);
    if (name==="duration_ms") payload[name] = Math.round(payload[name]*1000);
  }
  payload.genre = $("genre").value.trim().toLowerCase();
  pending = true;
  clearResult();
  $("message").textContent = "";
  const controls = [...form.querySelectorAll("input,select,button")];
  controls.forEach(c=>c.disabled=true);
  $("predict").textContent = "Predicting…";
  try {
    const response = await fetch("/api/predict",{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)
    });
    const data = await response.json().catch(()=>null);
    if (!response.ok) throw Error(describeError(data,response.status));
    const score = data?.predicted_popularity;
    if (typeof score !== "number" || !Number.isFinite(score) || score < 0 || score > 100) throw Error("Invalid prediction returned by the API.");
    $("score").textContent = score.toFixed(2);
    $("score-ring").style.setProperty("--level",score+"%");
    $("result-copy").textContent = "Estimated popularity for the submitted audio features.";
    latestPrediction = {payload, score, saved: false};
    refreshSave();
  } catch (error) {
    $("message").textContent = error.message || "Unable to reach the API.";
  } finally {
    pending = false;
    controls.forEach(c=>c.disabled=false);
    $("predict").textContent = "Predict popularity →";
    refreshSave();
    checkHealth();
  }
});
function refreshSave() {
  $("save-button").disabled = !account || !latestPrediction || latestPrediction.saved || saving || pending;
  $("save-message").textContent = !account ? "Sign in to save predictions." :
    saving ? "Saving…" : !latestPrediction ? "Run a prediction first." :
    latestPrediction.saved ? "Saved to PostgreSQL." : "Save this result to your account.";
}
function renderSession() {
  $("account-name").textContent = account ? account.username : "Guest user";
  $("account-description").textContent = account ? "Signed in · Your predictions are private." : "You can predict without signing in.";
  $("login-form").hidden = !!account || !secureLogin;
  $("logout-button").hidden = !account;
  $("logout-button").disabled = saving;
  $("session-history").hidden = !account;
  renderHistory();
  refreshSave();
}
function resetHistory() {
  historyRequest++;
  historyItems = [];
  historyOffset = 0;
  historyHasMore = false;
  historyLoading = false;
  $("history-status").textContent = "";
  $("history-retry").hidden = true;
  renderHistory();
}
function renderHistory() {
  const list = $("session-items");
  list.replaceChildren();
  for (const item of historyItems) {
    const row = element("li","session-item");
    const detail = element("div","history-detail");
    detail.append(element("span",null,item.song_features.genre ?? "Unknown genre"));
    const date = new Date(item.created_at);
    detail.append(element("small",null,Number.isNaN(date.getTime()) ? "" : date.toLocaleString()));
    row.append(detail,element("strong",null,item.predicted_popularity.toFixed(2)));
    list.append(row);
  }
  $("history-page").textContent = "Page "+(Math.floor(historyOffset/PAGE_SIZE)+1);
  $("history-prev").disabled = !account || historyLoading || historyOffset===0;
  $("history-next").disabled = !account || historyLoading || !historyHasMore;
}
async function loadHistory(offset=0) {
  if (!account || offset<0) return;
  const currentAccount = account;
  const requestId = ++historyRequest;
  historyLoading = true;
  $("history-status").textContent = "Loading predictions…";
  $("history-retry").hidden = true;
  renderHistory();
  try {
    const query = new URLSearchParams({limit:String(PAGE_SIZE+1),offset:String(offset)});
    const response = await fetch("/api/users/"+encodeURIComponent(currentAccount.id)+"/songs?"+query,{
      headers:{"Authorization":"Bearer "+currentAccount.token},cache:"no-store"
    });
    const data = await response.json().catch(()=>null);
    if (account!==currentAccount || requestId!==historyRequest) return;
    if (response.status===401) {logout("Session expired. Please sign in again.");return;}
    if (!response.ok) throw Error(describeError(data,response.status));
    if (!Array.isArray(data)) throw Error("Unexpected history response.");
    historyOffset=offset;
    historyHasMore=data.length>PAGE_SIZE;
    historyItems=data.slice(0,PAGE_SIZE);
    $("history-status").textContent=historyItems.length ? "" : "No saved predictions yet.";
  } catch(error) {
    if (account!==currentAccount || requestId!==historyRequest) return;
    $("history-status").textContent=error.message;
    $("history-retry").hidden=false;
  } finally {
    if (account===currentAccount && requestId===historyRequest) {
      historyLoading=false;
      renderHistory();
    }
  }
}
$("history-prev").addEventListener("click",()=>loadHistory(historyOffset-PAGE_SIZE));
$("history-next").addEventListener("click",()=>loadHistory(historyOffset+PAGE_SIZE));
$("history-retry").addEventListener("click",()=>loadHistory(historyOffset));
function tokenSubject(token) {
  // The subject only selects the URL. FastAPI validates the JWT and ownership.
  const segment = token.split(".")[1];
  if (!segment) throw Error("Invalid login response.");
  const base64 = segment.replace(/-/g,"+").replace(/_/g,"/");
  const claims = JSON.parse(atob(base64.padEnd(Math.ceil(base64.length/4)*4,"=")));
  if (!/^\d+$/.test(String(claims.sub))) throw Error("Invalid user identifier.");
  return String(claims.sub);
}
$("login-form").addEventListener("submit",async event=>{
  event.preventDefault();
  if (!secureLogin || signingIn || account) return;
  signingIn = true;
  $("login-button").disabled = true;
  $("account-message").textContent = "";
  const username = $("username").value.trim();
  try {
    const response = await fetch("/api/auth/login",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({username,password:$("password").value})
    });
    const data = await response.json().catch(()=>null);
    if (!response.ok) throw Error(describeError(data,response.status));
    if (typeof data?.access_token !== "string") throw Error("Invalid login response.");
    account = {username,token:data.access_token,id:tokenSubject(data.access_token)};
    resetHistory();
    $("username").value = "";
    renderSession();
    loadHistory(0);
  } catch (error) {
    $("account-message").textContent = error.message;
  } finally {
    $("password").value = "";
    $("login-button").disabled = false;
    signingIn = false;
  }
});
function logout(message="Signed out.") {
  account = null;
  resetHistory();
  clearResult();
  renderSession();
  $("account-message").textContent = message;
}
$("logout-button").addEventListener("click",()=>{if(!saving)logout();});
$("save-button").addEventListener("click",async()=>{
  if (!account || !latestPrediction || latestPrediction.saved || saving || pending) return;
  const item = latestPrediction;
  const activeAccount = account;
  saving = true;
  $("logout-button").disabled = true;
  refreshSave();
  try {
    const query = new URLSearchParams({predicted_popularity:String(item.score),model_version:MODEL_VERSION});
    const response = await fetch("/api/users/"+encodeURIComponent(activeAccount.id)+"/songs?"+query,{
      method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+activeAccount.token},
      body:JSON.stringify(item.payload)
    });
    const data = await response.json().catch(()=>null);
    if (response.status===401) {logout("Session expired. Please sign in again.");return;}
    if (!response.ok) throw Error(describeError(data,response.status));
    if (data?.status!=="saved") throw Error("Unexpected save response.");
    item.saved = true;
    renderSession();
    loadHistory(0);
  } catch(error) {
    $("save-message").textContent = error.message;
    return;
  } finally {
    saving = false;
    $("logout-button").disabled = false;
    $("save-button").disabled = !account || !latestPrediction || latestPrediction.saved || pending;
  }
  refreshSave();
});
renderSession();
if (!secureLogin) $("account-message").textContent = "Sign-in is available on localhost or HTTPS. Guest predictions remain available.";
checkHealth();
