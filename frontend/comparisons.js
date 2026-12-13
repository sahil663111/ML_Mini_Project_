const METRICS = [["accuracy","Accuracy"],["balanced_accuracy","Balanced accuracy"],
  ["precision","Precision"],["recall","Recall"],["f1","F1"],["auc","ROC-AUC"]];
const COLS = ["#365dba","#b65438","#237a69","#77519e","#a56b18","#a13f76"];

export function comparisonPanels(report, extra, ui) {
  const {card, grid, table, bar, plot, safe, number, percent, options} = ui;
  const byName = extra.validation;
  const winner = report.classification[0].name;
  const names = report.classification.map(row=>row.name);
  let tab = "Metrics", metric = "f1", selected = new Set(names.slice(0,3)), bandModel = extra.bands.models[0].name;

  function ranking() {
    const board = [...names].sort((a,b)=>byName[b][metric]-byName[a][metric]);
    const controls = '<label>Validation metric<select id="ranking-metric">' +
      METRICS.map(([key,label])=>'<option value="'+key+'" '+(key===metric?"selected":"")+'>'+label+'</option>').join("") +
      '</select></label>';
    return card("Classification metrics","All 17 binary models scored on the same validation formulas.",board.map(name=>
      bar(name+(name===winner?" ★":""),byName[name][metric],percent(byName[name][metric]))).join(""),controls) +
      '<p class="callout">★ '+safe(winner)+' was selected by validation F1. Changing the metric changes the ranking.</p>';
  }

  function radar() {
    const center = 210, size = 137;
    const position = (index,value) => {
      const angle = index/6*Math.PI*2-Math.PI/2;
      return [center+size*value*Math.cos(angle),center+size*value*Math.sin(angle)];
    };
    const points = values => values.map((value,i)=>position(i,value).join(",")).join(" ");
    const shell = [.25,.5,.75,1].map(value=>'<polygon points="'+points(Array(6).fill(value))+
      '" fill="none" stroke="#cdd5e8"/>').join("");
    const axes = METRICS.map(([,label],i)=>{
      const [x,y] = position(i,1), [tx,ty] = position(i,1.21);
      return '<line x1="210" y1="210" x2="'+x+'" y2="'+y+'" stroke="#cdd5e8"/>'+
        '<text x="'+tx+'" y="'+ty+'" text-anchor="middle">'+label+'</text>';
    }).join("");
    const entries = [...selected];
    const overlays = entries.map((name,i)=>'<polygon points="'+points(METRICS.map(([key])=>byName[name][key]))+
      '" fill="'+COLS[i]+'" fill-opacity=".10" stroke="'+COLS[i]+'" stroke-width="2.5"/>').join("");
    const svg = '<svg class="plot radar" viewBox="-22 0 464 420" role="img" aria-label="Validation metrics radar chart">' +
      shell+axes+overlays+'</svg>';
    return grid(card("Validation radar","All six axes use a common scale from 0 to 1.",svg +
      '<div class="legend">'+entries.map((name,i)=>'<span><i style="background:'+COLS[i]+'"></i>'+safe(name)+'</span>').join("")+'</div>'),
      card("Choose models","Select up to six configurations.",'<fieldset class="picker">'+names.map(name=>
        '<label><input type="checkbox" data-radar="'+safe(name)+'" '+(selected.has(name)?"checked ":"")+
        (selected.size===6&&!selected.has(name)?"disabled":"")+'> '+safe(name)+'</label>').join("")+'</fieldset>'));
  }

  function cv() {
    const result = extra.cv;
    return grid(card("Five formula-grouped folds",safe(result.model)+" · "+result.rows.toLocaleString()+" training molecules.",
      result.folds.map(row=>bar("Fold "+row.fold,row.f1,number(row.f1,3))).join("")+
      '<p class="callout">Mean F1 '+number(result.mean,3)+' · fold standard deviation '+number(result.std,3)+'.</p>'),
      card("Fold audit","Each fold fits on training formulas outside its validation fold.",table(
        ["Fold","Fit rows","Validation rows","Validation formulas","Shared formulas"],result.folds.map(row=>
          [row.fold,row.fit_rows,row.validation_rows,row.validation_formulas,row.formula_overlap]))+
      "<p>The validation-selected classifier is rerun here as a stability check. These folds live inside the original training partition.</p>"));
  }

  function bands() {
    const {models,labels,cutoffs,distribution} = extra.bands;
    const chosen = models.find(model=>model.name===bandModel);
    const control = '<label>Inspect a classifier<select id="band-model">'+options(models.map(v=>v.name),bandModel)+'</select></label>';
    return '<p class="callout">Training terciles define the classes. Low ≤ '+number(cutoffs[0],3)+' eV. Medium extends to '+
      number(cutoffs[1],3)+' eV. Higher values are High.</p>' +
      card("Three-class leaderboard","Ranked by validation macro F1. Macro scores give each class the same weight.",
        table(["Configuration","Validation macro F1","Test macro F1","Test accuracy","Test ROC-AUC (OvR)"],models.map((row,i)=>
          [safe(row.name)+(i===0?' <span class="chip">Selected</span>':""),number(row.validation.f1,3),number(row.test.f1,3),
            percent(row.test.accuracy),number(row.test.auc,3)])), '<a href="/api/export/bands">Download CSV ↓</a>')+
      grid(card("Observed class distribution","Counts grouped by benchmark partition.",table(["Partition",...labels],
        Object.entries(distribution).map(([split,counts])=>[safe(split),...counts]))),
      card("Three-class confusion matrix","Rows are QM9 reference classes and columns are predictions.",
        table(["Reference",...labels],chosen.confusion.map((row,i)=>[labels[i],...row]),"matrix"),control))+
      grid(...labels.map(label=>card(label+" class ROC","One class versus the other two on held-out molecules.",
        plot(chosen.roc[label],{xLabel:"False positive rate",yLabel:"True positive rate",xDomain:[0,1],yDomain:[0,1],diagonal:true}))));
  }

  function mount(host, panel) {
    if (panel === "bands") tab = "Low / medium / high";
    function show() {
      const panels = {Metrics:ranking,Radar:radar,"CV scores":cv,"Low / medium / high":bands};
      host.innerHTML = '<div class="row comparisons-tabs">'+Object.keys(panels).map(name=>
        '<button type="button" data-panel="'+name+'" aria-pressed="'+(name===tab)+'" class="'+(name===tab?"primary":"")+'">'+name+'</button>').join("") +
        '</div><div class="result">'+panels[tab]()+'</div>';
      const rerender = selector => { show(); host.querySelector(selector)?.focus(); };
      host.querySelectorAll("[data-panel]").forEach(button=>button.onclick=()=>{
        tab=button.dataset.panel; rerender('[data-panel="'+tab+'"]');
      });
      const metricChoice = host.querySelector("#ranking-metric");
      if (metricChoice) metricChoice.onchange = event=>{ metric=event.target.value;rerender("#ranking-metric"); };
      const bandChoice = host.querySelector("#band-model");
      if (bandChoice) bandChoice.onchange = event=>{ bandModel=event.target.value;rerender("#band-model"); };
      host.querySelectorAll("[data-radar]").forEach((input,index)=>input.onchange=()=>{
        if (input.checked) selected.add(input.dataset.radar); else selected.delete(input.dataset.radar);
        show();
        host.querySelectorAll("[data-radar]")[index].focus();
      });
    }
    show();
  }
  return {mount};
}

export function pcaPanels(extra, report, ui) {
  const {card,grid,table,plot,safe,number} = ui;
  const pca = extra.pca;
  const baseline = ["Logistic regression","Logistic + PCA"].map(name=>{
    const r=report.classification.find(row=>row.name===name);
    return [name,number(r.validation_f1,3),number(r.f1,3)];
  });
  return grid(card("PCA cumulative explained variance",pca.full+" inputs → "+pca.at_95+
      " components for 95% variance. 90% at "+pca.at_90+" components.",
    plot(pca.cumulative.map((v,i)=>[i+1,v]),{xLabel:"Components",yLabel:"Cumulative fraction",yDomain:[0,1]})),
  card("Validation projected into training PCA","The two classes are attached for display after projection.",
    plot(pca.projection,{xLabel:"PC1",yLabel:"PC2",mode:"scatter",groups:pca.reference_class})+
    '<div class="legend"><span><i style="background:#365dba"></i>Higher gap</span><span><i style="background:#af5736"></i>Lower gap</span></div>')) +
    grid(...Object.entries(pca.loadings).map(([component,values])=>card(component+" loadings",
      "Largest absolute weights on the standardized inputs. The sign sets a component’s orientation.",
      table(["Input","Loading"],values.map(([name,value])=>[safe(name),number(value,3)])))))+
    card("Logistic regression with and without PCA","The PCA pipeline preserves at least 95% of training variance.",
      table(["Configuration","Validation F1","Test F1"],baseline));
}

export function bindFeatureRanking(extra, ui) {
  const {bar,number} = ui;
  const select = document.querySelector("#feature-ranking");
  const target = document.querySelector("#feature-ranking-bars");
  function update() {
    const key=select.value;
    const rows=[...extra.feature_ranks].sort((a,b)=>b[key]-a[key]);
    const max=Math.max(.001, ...rows.map(row=>row[key]));
    target.innerHTML=rows.map(row=>bar(row.name,row[key]/max,number(row[key],3))).join("");
  }
  select.onchange=update;
  update();
}
