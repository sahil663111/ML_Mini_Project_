import {comparisonPanels, pcaPanels, bindFeatureRanking} from "./comparisons.js";
import {bindViewer} from "./molecule3d.js";

const $ = selector => document.querySelector(selector);
const app = $("#app");
const pages = [
  ["overview", "Overview"], ["studio", "Molecule studio"], ["models", "Model arena"],
  ["compare", "Comparison lab"], ["molecule3d", "3D molecule"],
  ["data", "Data atlas"], ["clusters", "Clusters"], ["features", "Feature lab"],
  ["method", "Methodology"], ["history", "History"],
];
const palette = ["#365dba", "#af5736", "#327c70", "#8755aa", "#89701d", "#a94a71", "#176a91", "#585c4f"];
const number = (value, places = 2) => value == null ? "—" : Number(value).toFixed(places);
const count = value => Number(value).toLocaleString("en-US");
const percent = value => number(value * 100, 1) + "%";
const safe = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[ch]);
const diagram = smiles => "/api/drawing?smiles=" + encodeURIComponent(smiles);
let report, extra, compare, task = "regression", modelName, clusterName = "K-means", exampleIndex = 0;
let lastSmiles = "", sortField = "", sortDirection = 1, arenaSplit = "test";
let generation = 0, pendingSmiles = "";

async function api(path, payload) {
  const options = payload ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)} : {};
  const response = await fetch("/api/" + path, options);
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "Check the molecule and threshold values.");
  return data;
}

const page = (title, description) => '<div class="page-title"><h1>' + title + '</h1><p>' + description + '</p></div>';
const card = (title, caption, body, action = "") => '<section class="card"><div class="section-head"><h2>' + title +
  '</h2>' + action + '</div>' + (caption ? '<p class="small">' + caption + '</p>' : '') + body + '</section>';
const grid = (...cards) => '<div class="grid">' + cards.join("") + '</div>';
const metric = (label, value, hint) => '<div class="metric"><span>' + label + '</span><strong>' + value +
  '</strong><small>' + hint + '</small></div>';
const metrics = (...items) => '<div class="metrics">' + items.join("") + '</div>';
const note = message => '<p class="callout small">' + message + '</p>';
const link = (label, path) => '<a href="' + path + '">' + label + '</a>';
const options = (items, selected) => items.map(item => '<option ' +
  (item === selected ? "selected" : "") + '>' + safe(item) + '</option>').join("");

function table(headers, rows, style = "") {
  return '<div class="scroll"><table class="' + style + '"><thead><tr>' + headers.map(v => '<th scope="col">' + v +
    '</th>').join("") + '</tr></thead><tbody>' + rows.map(row => '<tr>' + row.map(v => '<td>' + v +
    '</td>').join("") + '</tr>').join("") + '</tbody></table></div>';
}

function bar(label, fraction, value) {
  const width = Math.max(0, Math.min(1, fraction)) * 100;
  return '<div class="bars"><span>' + safe(label) + '</span><span class="track"><i style="width:' + width +
    '%"></i></span><span>' + value + '</span></div>';
}

function plot(points, {xLabel, yLabel, xDomain, yDomain, mode = "line", groups, names, tips,
  diagonal, segments, seriesColors, zeroLine} = {}) {
  const W = 580, H = 285, L = 60, R = 18, T = 18, B = 49;
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const [xmin, xmax] = xDomain || [Math.min(...xs), Math.max(...xs)];
  const [ymin, ymax] = yDomain || [Math.min(...ys), Math.max(...ys)];
  const x = v => L + (v - xmin) / (xmax - xmin || 1) * (W-L-R);
  const y = v => H-B - (v - ymin) / (ymax-ymin || 1) * (H-T-B);
  const line = (x1,y1,x2,y2,stroke) => '<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+stroke+'"/>';
  const text = (px,py,label,extra="") => '<text x="'+px+'" y="'+py+'" '+extra+'>'+safe(label)+'</text>';
  let body = "";
  for (let tick=0; tick<=4; tick++) {
    const a = xmin + tick*(xmax-xmin)/4, b = ymin + tick*(ymax-ymin)/4;
    body += line(L,y(b),W-R,y(b),"#e0e3eb") + text(L-8,y(b)+4,number(b, Math.abs(b)>100 ? 0 : 1),'text-anchor="end"');
    body += text(x(a),H-B+20,number(a,1),'text-anchor="middle"');
  }
  if (diagonal) {
    const low = Math.max(xmin,ymin), high = Math.min(xmax,ymax);
    body += line(x(low),y(low),x(high),y(high),"#8d9cbd");
  }
  if (zeroLine && ymin < 0 && ymax > 0) body += line(L,y(0),W-R,y(0),"#8d9cbd");
  if (segments) {
    body += segments.map((segment,i)=>'<polyline fill="none" stroke="'+(seriesColors?.[i] || palette[0])+'" stroke-width="1.65" points="'+
      segment.map(([a,b])=>x(a)+","+y(b)).join(" ")+'"/>').join("");
  } else if (mode === "scatter") {
    body += points.map(([a,b], i) => {
      const group = groups?.[i] ?? 0;
      const tooltip = tips?.[i] || (names?.[group] || "") + " (" + number(a) + ", " + number(b) + ")";
      return '<circle cx="'+x(a)+'" cy="'+y(b)+'" r="2.8" fill="'+(group === -1 ? "#a1a5ac" : palette[group%palette.length])+
        '" fill-opacity=".63"><title>'+safe(tooltip)+'</title></circle>';
    }).join("");
  } else if (mode === "histogram") {
    const width = (W-L-R)/points.length;
    body += points.map(([a,b]) => '<rect x="'+(x(a)-width/2+1)+'" y="'+y(b)+'" width="'+(width-2)+'" height="'+
      (y(0)-y(b))+'" fill="'+palette[0]+'"><title>'+safe(number(a)+" eV · "+count(b))+'</title></rect>').join("");
  } else {
    body += '<polyline fill="none" stroke="'+palette[0]+'" stroke-width="2.5" points="'+points.map(p=>x(p[0])+","+y(p[1])).join(" ")+'"/>';
  }
  return '<svg class="plot" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+safe(xLabel+" versus "+yLabel)+'">'+
    body+text(W/2,H-5,xLabel,'text-anchor="middle"')+
    '<text transform="translate(15 '+(H/2)+') rotate(-90)" text-anchor="middle">'+safe(yLabel)+'</text></svg>';
}

const ui = {card,grid,table,bar,plot,safe,number,percent,options};

function distribution(values, domain) {
  const [min,max] = domain;
  const width = (max-min)/22 || 1;
  const bins = Array(22).fill(0);
  for (const value of values) bins[Math.min(21,Math.max(0,Math.floor((value-min)/width)))]++;
  return bins.map((value,i)=>[min+(i+.5)*width,value]);
}

function overview() {
  const {audit, regression, classification, examples} = report;
  const sample = examples[0];
  const hero = '<section class="hero"><div><p class="eyebrow">QM9 benchmark</p><h1>Predict the gap from molecular structure</h1>' +
    '<p>Enter a SMILES string to estimate the energy gap between frontier orbitals. Compare the models and inspect their performance on unseen molecular formulas.</p>' +
    '<a class="action primary" href="#studio">Open molecule studio →</a></div><figure class="molecule"><img src="' +
    diagram(sample.smiles) + '" alt="2D depiction of a held-out QM9 molecule"><figcaption><strong>' +
    safe(sample.formula) + '</strong> · QM9 reference gap ' + number(sample.gap_ev) + ' eV</figcaption></figure></section>';
  return hero + metrics(metric("Source records", count(audit.rows), "Full CSV audited"),
    metric("Benchmark molecules", count(audit.benchmark_rows), "After structure filtering"),
    metric("Test RMSE", number(regression[0].rmse, 3) + " eV", safe(regression[0].name)),
    metric("Test F1", number(classification[0].f1, 3), safe(classification[0].name))) +
    (extra ? grid(card("Model comparison","Rank validation scores, compare classifiers on a radar, and inspect five grouped folds.",
      "<p>Three-class test macro F1 <strong>"+number(extra.bands.models[0].test.f1,3)+"</strong>.</p>",link("Explore comparisons ↗","#compare")),
    card("PCA compression",extra.pca.full+" inputs reduce to "+extra.pca.at_95+" components at 95% explained variance.",
      "<p>Inspect the contributing descriptors and fingerprint bits in Feature lab.</p>",link("Explore PCA ↗","#features"))) : "") +
    grid(card("Two ways to predict a gap", "", "<p><strong>Regression</strong> estimates the reference gap in electronvolts.</p>" +
      "<p><strong>Classification</strong> predicts whether a gap is at or below the training median of " + number(report.cutoff_ev) +
      " eV. Validation picks a separate model for each task.</p>", link("Compare models ↗","#models")),
    card("Held-out formula groups", "All benchmark molecules with the same formula stay together.", splitTable(), link("See protocol ↗","#method")));
}

function splitTable() {
  return table(["Split","Molecules","Formulas","Lower-gap share"], Object.entries(report.split).map(([k,v]) =>
    [safe(k),count(v.rows),count(v.formulas),percent(v.lower_gap_rate)]));
}

function studio() {
  const sample = report.examples[exampleIndex];
  const input = pendingSmiles || sample.smiles;
  const caption = input === sample.smiles ? "Held-out example · " + sample.formula + " · QM9 reference " + number(sample.gap_ev) + " eV" : "";
  const form = '<form id="experiment"><label>SMILES<input id="smiles" type="text" maxlength="250" required value="' +
    safe(input) + '" spellcheck="false" autocomplete="off"></label><label>Lower-gap probability cutoff <output id="threshold-value">0.50</output>' +
    '<input id="threshold" type="range" min=".05" max=".95" step=".01" value=".5"></label>' +
    '<div class="row"><button class="primary" type="submit">Run all models</button><button type="button" id="example">Next test example</button></div></form>' +
    '<p id="example-note" class="small" aria-live="polite">' + safe(caption) + '</p><p id="studio-error" class="error" role="alert" hidden></p>';
  return page("Molecule studio", "Enter a neutral, connected molecule with up to nine heavy atoms from C, N, O and F.") +
    grid(card("Structure input", "The slider applies to probability models. SVMs use their own decision boundary.", form),
      card("2D structure", "Atom connectivity from the submitted SMILES.", '<div class="molecule"><img id="structure" src="' +
        diagram(input) + '" alt="2D structure of the current molecule"><code id="canonical">' + safe(input) + '</code></div>')) +
    '<div id="prediction" aria-live="polite"></div>';
}

function bindStudio(token) {
  const input = $("#smiles"), threshold = $("#threshold"), illustration = $("#structure");
  threshold.oninput = () => { $("#threshold-value").textContent = number(threshold.value); };
  input.oninput = () => {
    $("#example-note").textContent = "";
    $("#prediction").innerHTML = "";
    $("#studio-error").hidden = true;
  };
  $("#example").onclick = () => {
    exampleIndex = (exampleIndex + 1) % report.examples.length;
    const sample = report.examples[exampleIndex];
    input.value = sample.smiles;
    input.oninput();
    illustration.src = diagram(sample.smiles);
    $("#canonical").textContent = sample.smiles;
    $("#example-note").textContent = "Held-out example · " + sample.formula + " · QM9 reference " + number(sample.gap_ev) + " eV";
  };
  $("#experiment").onsubmit = async event => {
    event.preventDefault();
    const button = event.submitter, error = $("#studio-error");
    const smiles = input.value.trim(), selectedThreshold = Number(threshold.value);
    error.hidden = true;
    button.disabled = true;
    try {
      const result = await api("predict", {smiles, threshold:selectedThreshold});
      if (token !== generation || input.value.trim() !== smiles || Number(threshold.value) !== selectedThreshold) return;
      illustration.src = diagram(result.smiles);
      $("#canonical").textContent = result.smiles + " · " + result.formula;
      showPrediction(result);
    } catch (e) {
      if (token !== generation) return;
      error.textContent = e.message;
      error.hidden = false;
    } finally { button.disabled = false; }
  };
}

function showPrediction(result) {
  lastSmiles = result.smiles;
  const bestReg = result.regression[0], bestCls = result.classification[0];
  const hit = report.examples.find(example => example.smiles === result.smiles);
  const ref = hit ? '<p>Held-out QM9 reference <strong>' + number(hit.gap_ev,3) + ' eV</strong>. Absolute error ' +
    number(Math.abs(bestReg.gap_ev-hit.gap_ev),3) + ' eV.</p>' : "";
  const neighbor = result.nearest;
  const agreement = result.classification.filter(v => v.lower === bestCls.lower).length;
  $("#prediction").innerHTML = grid(
    card("Predicted HOMO–LUMO gap", safe(bestReg.name), '<p class="big">' + number(bestReg.gap_ev,3) + ' eV</p>' + ref +
      '<p>Closest development fingerprint <code>' + safe(neighbor.smiles) + '</code> · similarity ' +
      number(neighbor.similarity,2) + ' · reference ' + number(neighbor.gap_ev,3) + ' eV.</p>' +
      note("Tanimoto similarity compares fingerprint bits. It does not quantify prediction uncertainty."), link("View molecule in 3D ↗","#molecule3d")),
    card("Binary gap class", safe(bestCls.name), '<p class="big">' + (bestCls.lower ? "Lower gap" : "Higher gap") +
      '</p><p>' + (bestCls.kind === "probability" ? percent(bestCls.score) + " uncalibrated lower-gap probability" :
      number(bestCls.score,3) + " decision margin") + '</p><p>Reference class cutoff ' +
      number(result.cutoff_ev,3) + ' eV. ' + agreement + ' of ' + result.classification.length +
      ' configurations agree with this class.</p>')) +
    (result.bands?.length ? card("Low / medium / high prediction",safe(result.bands[0].name)+" · selected by validation macro F1",
      '<p class="big">'+safe(result.bands[0].label)+'</p><p>Training cutoffs '+
      result.band_cutoffs.map(v=>number(v,3)+" eV").join(" and ")+
      '. Scores are uncalibrated.</p>'+table(["Configuration","Predicted band","Low","Medium","High"],result.bands.map(v=>
        [safe(v.name),safe(v.label),...["Low","Medium","High"].map(b=>percent(v.probabilities[b]))])),link("Inspect three-class evaluation ↗","#compare/bands")):"") +
    grid(card("All regression estimates", "", table(["Configuration","Estimated gap (eV)"],result.regression.map(
      v=>[safe(v.name),number(v.gap_ev,3)]))),
    card("All classification estimates", "", table(["Configuration","Output type","Score","Class"],result.classification.map(
      v=>[safe(v.name),v.kind,v.kind==="probability"?percent(v.score):number(v.score,3),v.lower?"Lower":"Higher"]))));
}

function modelArena() {
  const classification = task === "classification";
  const validation = classification && extra && arenaSplit === "validation";
  const rows = report[task].map(row=>{
    if (!classification) return row;
    if (validation) return {...row,...extra.validation[row.name]};
    const [[tn,fp],[fn,tp]] = row.confusion;
    return {...row,balanced_accuracy:(tn/Math.max(1,tn+fp)+tp/Math.max(1,tp+fn))/2};
  });
  if (!rows.some(v=>v.name===modelName)) modelName = rows[0].name;
  const select = '<label>Inspect a configuration<select id="model">' + options(rows.map(v=>v.name), modelName) + '</select></label>';
  const headers = classification ? ["Model","Train F1","Validation F1",...(validation?[]:["Test F1"]),"Accuracy","Balanced accuracy","Precision","Recall","ROC-AUC","Fit s"] :
    ["Model","Validation RMSE","Test RMSE","MAE","MSE","R²","Fit s"];
  const fields = classification ? ["train_f1","validation_f1",...(validation?[]:["f1"]),"accuracy","balanced_accuracy","precision","recall","auc","train_seconds"] :
    ["validation_rmse","rmse","mae","mse","r2","train_seconds"];
  if (sortField) rows.sort((a,b)=>sortDirection*(sortField==="name"?a.name.localeCompare(b.name):a[sortField]-b[sortField]));
  const chosen = report[task][0].name;
  const sortable = headers.map((label,i)=>{
    const key = i===0?"name":fields[i-1];
    const arrow = sortField===key?(sortDirection===1?" ↑":" ↓"):" ↕";
    return '<button class="sort" data-sort="'+key+'" type="button" aria-label="Sort by '+label+'">'+label+arrow+'</button>';
  });
  const body = table(sortable, rows.map(r=>[safe(r.name)+(r.name===chosen?' <span class="chip">Selected</span>':""),
    ...fields.map(f=>number(r[f],3))]));
  const splitControls = classification && extra ? '<div class="row result"><label>Score table partition<select id="arena-split">'+
    ['test','validation'].map(name=>'<option value="'+name+'" '+(arenaSplit===name?'selected':'')+'>'+name+'</option>').join("")+
    '</select></label></div>':"";
  return page("Model arena", "Validation selects the champion. Sort any column to compare the configurations on a different metric.") +
    '<div class="row"><button data-task="regression" class="'+(!classification?'primary':'')+'">Gap regression</button>' +
    '<button data-task="classification" class="'+(classification?'primary':'')+'">Gap classification</button><a href="#compare">Metrics, radar, CV, and three-class results ↗</a></div>' +
    splitControls + '<div class="result">' + card(classification ? "Gap classification" : "Gap regression",
      classification ? (validation ? "The score columns reflect validation. ROC and confusion plots below use the held-out test set." :
        "Accuracy, precision, recall and ROC-AUC reflect the held-out test set.") : "RMSE and MAE are in eV. MSE is in eV².",
      body, link("Download CSV ↓","/api/export/"+task)) + '</div>' +
    '<div class="result">' + select + '<div id="model-detail"></div></div>';
}

function modelDetail() {
  const row = report[task].find(v=>v.name===modelName);
  if (task === "regression") {
    const pairs = row.residuals.map(([actual,error])=>[actual,actual+error]);
    const ref = pairs.map(pair=>pair[0]), estimates=pairs.map(pair=>pair[1]);
    const errors = row.residuals.map(pair=>pair[1]);
    const limits = [Math.min(...ref,...estimates),Math.max(...ref,...estimates)];
    const errorRange = [Math.min(...errors),Math.max(...errors)];
    const observed = distribution(ref,limits), predicted=distribution(estimates,limits);
    const errorHistogram = distribution(errors,errorRange);
    const commonY = [0,Math.max(...observed.map(v=>v[1]),...predicted.map(v=>v[1]))];
    $("#model-detail").innerHTML = grid(card("Actual vs predicted","The diagonal shows exact agreement.",
      plot(pairs,{xLabel:"Reference gap (eV)",yLabel:"Predicted gap (eV)",xDomain:limits,yDomain:limits,mode:"scatter",diagonal:true})),
    card("Held-out residuals", "Positive residuals are overestimates.",
      plot(row.residuals,{xLabel:"Reference gap (eV)",yLabel:"Prediction − reference (eV)",mode:"scatter",zeroLine:true}))) +
    grid(card("Residual distribution","Histogram from the saved held-out error sample.",
      plot(errorHistogram,{xLabel:"Prediction − reference (eV)",yLabel:"Molecules",xDomain:errorRange,
        yDomain:[0,Math.max(...errorHistogram.map(p=>p[1]))],mode:"histogram"})),
    card("Reference and predicted gap distributions","Both lines use the same bins and held-out molecules.",
      plot(observed.concat(predicted),{xLabel:"Gap (eV)",yLabel:"Molecules",xDomain:limits,yDomain:commonY,
        segments:[observed,predicted],seriesColors:palette})+
      '<div class="legend"><span><i style="background:#365dba"></i>Reference</span><span><i style="background:#af5736"></i>Predicted</span></div>'))+
    note("MAE averages absolute errors. RMSE gives larger errors more weight. R² compares squared error with a constant equal to the test mean.");
    return;
  }
  const [[tn,fp],[fn,tp]] = row.confusion;
  $("#model-detail").innerHTML = grid(card("ROC curve", "Compares true and false positive rates across score thresholds.",
    plot(row.roc,{xLabel:"False positive rate",yLabel:"True positive rate",xDomain:[0,1],yDomain:[0,1],diagonal:true})),
    card("Confusion matrix", "Rows are calculated reference classes. Columns are predicted classes.",
      table(["Reference","Higher","Lower"],[["Higher",count(tn),count(fp)],["Lower",count(fn),count(tp)]],"matrix") +
      "<p class='small'>Precision asks how many lower-gap predictions are correct. Recall asks how many actual lower-gap molecules were found. F1 balances precision and recall. Accuracy counts all correct decisions. ROC-AUC evaluates score ranking.</p>"));
}

function dataAtlas() {
  const {audit, gap_histogram:h, preview, element_counts:elements} = report;
  const points = h.counts.map((v,i)=>[(h.edges[i]+h.edges[i+1])/2,v]);
  return page("Data atlas", "Inspect the source file, benchmark filters, and reference values.") +
    metrics(metric("CSV records",count(audit.rows),number(audit.bytes/1e6,1)+" MB"),
      metric("Variables",count(audit.columns.length),"Across all source rows"),
      metric("Missing cells",count(Object.values(audit.missing).reduce((a,b)=>a+b,0)),"Full-file audit"),
      metric("Exact duplicate rows",count(audit.duplicate_rows),"Full-file audit")) +
    grid(card("Reference gap distribution","Molecules used in the benchmark.",plot(points,{
      xLabel:"HOMO–LUMO gap (eV)",yLabel:"Molecules",xDomain:[h.edges[0],h.edges.at(-1)],yDomain:[0,Math.max(...h.counts)],mode:"histogram"})),
      card("Composition and filtering","Element presence can overlap.",Object.entries(elements).map(([k,v])=>
        bar(k,v/audit.benchmark_rows,count(v))).join("") +
        "<p class='small'>" + count(audit.sample_before_structure_filter) + " rows sampled · " +
        count(audit.invalid_or_outside_qm9) + " invalid or outside scope · " + count(audit.duplicate_structures_in_sample) +
        " repeated canonical structures removed.</p>")) +
    card("Benchmark preview","Source row numbers are zero-based.",table(["Row","SMILES","Formula","Reference (eV)","Split"],
      preview.map(v=>[v.source_row,'<code>'+safe(v.smiles)+'</code>',safe(v.formula),number(v.gap_ev,3),safe(v.split)]))) +
    grid(card("Field dictionary","Inputs are generated from SMILES.",
      table(["Field","Meaning"],[["smiles","Molecular structure string"],["inchi","Source identifier"],["gap","Reference target, stored in Hartree"],["homo / lumo","Reference orbital energies"],["Other fields","Computed geometry and thermodynamic properties"]])),
    card("Source provenance","Pinned Hugging Face CSV.",'<p class="mono">SHA-256 '+safe(audit.sha256)+'</p>',link("Source data ↗",audit.source)));
}

function clusters() {
  const c = report.clustering, row = c.results.find(r=>r.name===clusterName);
  const labs = c.labels[clusterName];
  const labels = [...new Set(labs)].sort((a,b)=>a-b);
  const choose = '<label>Clustering method<select id="cluster">'+options(c.results.map(r=>r.name),clusterName)+'</select></label>';
  const tree = extra?.dendrogram;
  const largest = Math.max(...row.profiles.map(v=>v.size));
  return page("Cluster explorer","See how similarities in molecular descriptors organize a fixed sample of " + count(labs.length) + " molecules.") +
    grid(card("Projection of descriptor space","Hover a molecule to see its formula and reference gap.",plot(c.points,{
      xLabel:"PC1 ("+percent(c.explained[0])+")",yLabel:"PC2 ("+percent(c.explained[1])+")",mode:"scatter",groups:labs,
      tips:c.examples.map(v=>v.formula+" · "+v.smiles+" · "+number(v.gap_ev)+" eV")})+
      '<div class="legend">'+labels.map(v=>'<span><i style="background:'+(v<0?"#a1a5ac":palette[v%palette.length])+
      '"></i>'+(v<0?"Noise":"Cluster "+v)+'</span>').join("")+'</div>',choose),
      card("K-means elbow","Inertia falls as more centers are added.",plot(c.elbow.map(v=>[v.k,v.inertia]),{xLabel:"K",yLabel:"Inertia"}) +
        '<p class="small">Selected K = '+c.results[0].clusters+' by the highest silhouette among K = 2–8.</p>' +
        table(["K", ...c.elbow.slice(1).map(v=>v.k)], [["Silhouette", ...c.elbow.slice(1).map(v=>number(v.silhouette,3))]]))) +
    card("Clustering comparison","All methods use the same standardized 2D descriptors.",table(["Method","Clusters","Noise","Silhouette","Homogeneity","Completeness"],
      c.results.map(v=>[safe(v.name),v.clusters,v.noise,number(v.silhouette,3),number(v.homogeneity,3),number(v.completeness,3)]))) +
    '<div class="result">' + card(safe(clusterName) + " profiles","Reference gap labels are attached after fitting. DBSCAN silhouette excludes noise.",
      table(["Cluster","Size","Mean gap (eV)","Mean heavy atoms"],row.profiles.map(v=>[v.label<0?"Noise":v.label,v.size,number(v.gap_ev,3),number(v.heavy_atoms)])) +
      note("Silhouette measures separation. Homogeneity asks whether each cluster mostly contains one gap class. Completeness asks whether each gap class is concentrated in a single cluster.")) + '</div>'+
    grid(card("Cluster sizes","Counts by cluster for the selected method.",row.profiles.map(v=>
      bar(v.label<0?"Noise":"Cluster "+v.label,v.size/largest,count(v.size))).join("")),
    card("Silhouette by method","Higher indicates more separated groups. DBSCAN noise is excluded.",c.results.map(v=>
      bar(v.name,v.silhouette??0,number(v.silhouette,3))).join(""))) +
    (tree ? card("Ward dendrogram","An independent sample of "+tree.rows+" training molecules illustrates hierarchical merge heights.",
      plot(tree.segments.flat(),{xLabel:"Leaf order coordinate",yLabel:"Ward merge height",segments:tree.segments})):"");
}

function featureLab() {
  const f = report.feature;
  const miScale = Math.max(.001,...f.mutual_information.map(v=>v[1]));
  const impScale = Math.max(.001,...f.importance.map(v=>v.mean));
  const descriptors = report.features;
  const corr = table(["Descriptor", ...descriptors.map(safe)], descriptors.map(a=>[safe(a), ...descriptors.map(b=>{
    const v = report.correlation[a][b];
    return '<span style="background:rgba(54,93,186,'+ (Math.abs(v)*.19) +');padding:.17rem .3rem">'+number(v)+'</span>';
  })]),"matrix");
  return page("Feature lab","Inspect which structure descriptors relate to the lower-gap class.") +
    grid(card("Permutation importance","Validation F1 drop from reordering a descriptor. Four repeats on "+f.importance_rows+" rows.",
      f.importance.map(v=>bar(v.name,v.mean/impScale,number(v.mean,3))).join("")),
    card("Mutual information","Estimated on "+count(f.selection_rows)+" training molecules.",
      f.mutual_information.map(([k,v])=>bar(k,v/miScale,number(v,3))).join(""))) +
    card("Feature selection","Forward and backward methods select six descriptors using grouped training folds. Embedded selection uses a random forest.",
      Object.entries(f.selection).map(([k,list])=>'<h3>'+safe(k)+'</h3><p>'+list.map(v=>'<span class="chip">'+safe(v)+'</span>').join("")+'</p>').join("")) +
    '<div class="result">'+card("Descriptor correlations","Pearson correlation across the benchmark. Redundant descriptors can share importance.",corr)+'</div>'+
    (extra ? '<div class="result">'+card("Compare feature rankings","Composite is the average percentile rank across the four training-only scoring methods.",
      '<div id="feature-ranking-bars"></div>',
      '<label>Ranking method<select id="feature-ranking"><option value="composite">Composite</option><option value="mutual_information">Mutual information</option><option value="correlation">Absolute target correlation</option><option value="forest">Random forest Gini</option><option value="l1">L1 logistic coefficients</option></select></label>')+'</div>'+
      pcaPanels(extra,report,ui):"");
}

function methodology() {
  const f = report.feature;
  return page("Methodology", "How ORBITAL turns a source CSV into a reproducible molecular benchmark.") +
    grid(card("Training and evaluation","Split by formula before fitting. Realized molecule counts vary with formula-group sizes.",splitTable() +
      note("Development CV F1 on "+count(f.cv_rows)+" molecules: "+f.cv_f1.map(v=>number(v,3)).join(" / ")+
      ". This checks stability after model selection."),link("Download split manifest ↓","/api/export/splits")),
    card("Inputs and scope","Reference gaps are calculated QM9 values.", "<p>RDKit computes 16 molecular descriptors and 128 binary Morgan fingerprint bits from SMILES. Polynomial regressors use six descriptors to bound expansion size. HOMO, LUMO and all computed quantum properties are excluded from prediction inputs.</p>" +
      "<p>Neutral, connected C/H/N/O/F molecules with at most nine heavy atoms match the supported chemical scope. Predictions can be less reliable for unusual structures within that scope. The reference cutoff is a benchmark convention.</p>")) +
    grid(card("Syllabus coverage","Implemented experiments mapped to the original project brief.",table(["Unit","Implemented comparison"],[
      ["I","Baselines, grouped CV, error analysis"],["II","Scaling, classification and regression metrics"],
      ["III","KNN, linear / logistic regression, MLP"],["IV","Naive Bayes, SVM kernels, SVR"],
      ["V","Trees, bagging, boosting, feature selection, PCA"],["VI","K-means, DBSCAN, spectral and hierarchical clustering"]
    ]) + "<p class='small'>Multinomial Naive Bayes uses nonnegative inputs. Its count-data assumption is a teaching approximation.</p>"),
    card("Reproducibility","Seed "+report.seed+" · CSV revision "+safe(report.audit.revision)+".",
      table(["Dependency","Version"],Object.entries(report.environment).map(([k,v])=>[safe(k),safe(v)])) +
      "<p>Training wall time "+number(report.training_seconds,1)+" seconds. The fit time in the arena measures the training-only fit per configuration.</p>",
      link("Download JSON ↓","/api/export/report"))) +
    '<div class="result">'+card("Panels guide","Use this map for the demonstration.",
      table(["Panel","What to inspect"],[
        [link("Comparison lab","#compare"),"Validation metric ranking, radar, grouped CV, three gap bands"],
        [link("Model arena","#models"),"Sortable results, ROC/confusion matrices, prediction and residual charts"],
        [link("Clusters","#clusters"),"PCA scatter, cluster sizes, silhouette, Ward dendrogram"],
        [link("Feature lab","#features"),"Descriptor rankings, selection, PCA variance and loadings"],
        [link("3D molecule","#molecule3d"),"Rotate an illustrative RDKit conformer"],
        [link("Molecule studio","#studio"),"Train-derived classifiers and a regression estimate for a SMILES entry"],
      ]))+'</div>';
}

function comparisonsPage() {
  return page("Comparison lab","Compare model trade-offs, formula-grouped scores, and the three energy-gap classes.") +
    (extra ? '<div id="comparison-panels"></div><p class="result">'+link("Download comparison report ↓","/api/export/comparisons")+'</p>' :
      note("Run python -m backend.comparisons and restart the application to prepare this panel."));
}

function molecule3d() {
  const input = lastSmiles || report.examples[0].smiles;
  return page("3D molecule explorer","Explore the shape of an illustrative conformer generated from SMILES.") +
    grid(card("Choose a molecule","Use a QM9-compatible SMILES string.",
      '<form id="geometry-form"><label>SMILES<input name="smiles" type="text" maxlength="250" required spellcheck="false" value="'+safe(input)+'"></label>'+
      '<button class="primary" type="submit">Generate 3D structure</button></form>'+
      '<p id="geometry-status" role="status"></p>'+
      '<p>Drag or focus the canvas and use the arrow keys to rotate.</p>'+
      note("Coordinates come from an RDKit ETKDG conformer. The ML models still use 2D SMILES features, and QM9 reference values are separate.")),
    card("Ball-and-stick view","",'<canvas id="molecule-canvas" width="720" height="485" tabindex="0" aria-label="Molecule viewer"></canvas>'+
      '<div class="legend"><span><i style="background:#445470"></i>Carbon</span><span><i style="background:#d6dce7"></i>Hydrogen</span><span><i style="background:#375cba"></i>Nitrogen</span><span><i style="background:#b84b37"></i>Oxygen</span><span><i style="background:#28836b"></i>Fluorine</span></div>',
      '<button id="geometry-reset" type="button">Reset rotation</button>'));
}

async function history() {
  const rows = await api("history");
  return page("Experiment history","The 30 most recent predictions saved in the local database.") +
    card("Saved runs","Times are shown in your browser’s timezone.",
      rows.length ? table(["Run","Time","SMILES","Gap estimate","Binary class","Gap band"], rows.map(v=>[
        v.id,safe(new Date(v.created).toLocaleString()),
        '<button data-smiles="'+safe(v.inputs.smiles)+'"><code>'+safe(v.inputs.smiles)+'</code></button>',
        number(v.output.regression[0].gap_ev,3)+" eV",v.output.classification[0].lower?"Lower":"Higher",
        safe(v.output.bands?.[0]?.label ?? "—"),
      ])) : "<p>Run a prediction in Molecule studio to create a record.</p>");
}

async function render() {
  const token = ++generation;
  const [route, panel] = location.hash.slice(1).split("/");
  const name = pages.some(([id])=>id===route) ? route : "overview";
  const views = {overview,studio,models:modelArena,data:dataAtlas,clusters,features:featureLab,method:methodology,
    history,compare:comparisonsPage,molecule3d};
  $("#nav").innerHTML = pages.map(([id,label])=>'<a href="#'+id+'" '+(id===name?'aria-current="page"':'')+'>'+label+'</a>').join("");
  try {
    const html = await views[name]();
    if (token !== generation) return;
    app.innerHTML = html;
    if (name === "studio") { bindStudio(token); pendingSmiles = ""; }
    if (name === "clusters") $("#cluster").onchange = event => {clusterName=event.target.value;render();};
    if (name === "compare" && compare) compare.mount($("#comparison-panels"),panel);
    if (name === "features" && extra) bindFeatureRanking(extra,ui);
    if (name === "molecule3d") bindViewer(api,()=>token===generation);
    if (name === "models") {
      modelDetail();
      const splitChoice = $("#arena-split");
      if (splitChoice) splitChoice.onchange = async event=>{
        arenaSplit=event.target.value; sortField="";
        await render();
        $("#arena-split")?.focus();
      };
      $("#model").onchange = event => {modelName=event.target.value;modelDetail();};
      document.querySelectorAll("[data-task]").forEach(button=>button.onclick=()=>{task=button.dataset.task;sortField="";render();});
      document.querySelectorAll("[data-sort]").forEach(button=>button.onclick=async ()=>{
        const field = button.dataset.sort;
        sortDirection = field===sortField?-sortDirection:([ "name","validation_rmse","rmse","mae","mse","train_seconds"].includes(field)?1:-1);
        sortField = field;
        await render();
        document.querySelector('[data-sort="'+field+'"]')?.focus();
      });
    }
    if (name === "history") document.querySelectorAll("[data-smiles]").forEach(button=>button.onclick=()=>{
      pendingSmiles=button.dataset.smiles;location.hash="studio";
    });
  } catch (e) {
    if (token === generation) app.innerHTML = '<p class="error" role="alert">'+safe(e.message)+'</p>';
  }
}

window.addEventListener("hashchange",()=>{
  if (!report) return;
  window.scrollTo(0,0);
  render();
});
try {
  report = await api("report");
  try { extra = await api("comparisons"); compare = comparisonPanels(report,extra,ui); }
  catch { extra = null; }
  await render();
} catch (e) {
  app.innerHTML = page("Benchmark unavailable",safe(e.message))+
    "<p>Run <code>python -m backend.train</code> and restart the application.</p>";
}
