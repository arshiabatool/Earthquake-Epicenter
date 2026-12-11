(function(){
const E=window.EVENTS,G=window.GRID,T=window.TABLES,S=window.SUMMARY;
const $=id=>document.getElementById(id);
const fmt=n=>Number(n).toLocaleString('en-US');

// KPIs
$('kpis').innerHTML=[[fmt(S.n_events),'events, M ≥ 4.0'],[fmt(S.n_mainshocks),'mainshocks after declustering'],[S.Mc_all.toFixed(1),'completeness magnitude Mc'],[S.b_value.toFixed(2),'Gutenberg–Richter b-value']].map(k=>`<div class="kpi"><b>${k[0]}</b><span>${k[1]}</span></div>`).join('');

// Findings
const F=[
['0.68 / 0.27','Nearest-neighbour ratio','Shallow and deep mainshocks are strongly clustered (ratio &lt; 1, p &lt; 0.001). Ripley\'s L exceeds the random envelope at every distance.'],
['0.50 / 0.59','Global Moran\'s I','Declustered counts on the 0.5° grid are positively autocorrelated, shallow and deep (queen weights, p = 0.001).'],
['5 hot spots','Shallow High-High clusters','Balochistan belt, Hindu Kush foothills, Kashmir–Ladakh, Hazara–Kashmir and Pamir–Gilgit. Deep events concentrate in the Hindu Kush–Pamir zone. No High-High cluster on the Makran coast.'],
['93% nugget','Magnitude semivariogram','Magnitude has almost no spatial structure. Depth does (range about 121 km). Kriging cross-validation RMSE 0.190 vs data SD 0.192.'],
['R² 0.44 vs 0.39','OLS vs Random Forest','Under spatial block CV the OLS baseline did at least as well as Random Forest. Residuals stay spatially autocorrelated (Moran\'s I 0.13 and 0.17).'],
['0.40 – 0.50','Sensitivity of Moran\'s I','Stable across grid size, weights and the M ≥ 4.4 completeness cut-off.']];
$('findings').innerHTML=F.map(f=>`<div class="find"><span class="big">${f[0]}</span><h3>${f[1]}</h3><p>${f[2]}</p></div>`).join('');

// Map
const map=L.map('map',{preferCanvas:true}).fitBounds([[23,60],[38,78]]);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:12,attribution:'© OpenStreetMap contributors'}).addTo(map);
map.createPane('grid');map.getPane('grid').style.zIndex=410;
map.createPane('events');map.getPane('events').style.zIndex=450;
const canvas=L.canvas({pane:'events'});
const evLayer=L.layerGroup().addTo(map);
const gridLayer=L.layerGroup().addTo(map);

// colour helpers
const lisaCols={1:['#d7191c','High-High (hot cluster)'],2:['#fdae61','Low-High (outlier)'],3:['#2c7bb6','Low-Low (cold cluster)'],4:['#abd9e9','High-Low (outlier)']};
function lerp(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
function hex(h){return [1,3,5].map(i=>parseInt(h.substr(i,2),16))}
function ramp(stops,t){t=Math.max(0,Math.min(1,t));const n=stops.length-1,i=Math.min(n-1,Math.floor(t*n));const c=lerp(hex(stops[i]),hex(stops[i+1]),t*n-i);return `rgb(${c})`}
const seq=['#fff5eb','#fdd0a2','#fd8d3c','#d94801','#7f2704'];
const div=['#2c7bb6','#abd9e9','#f7f7f7','#fdae61','#d7191c'];
const LAYERS={
 lisa_sh:{i:5,type:'lisa',title:'LISA cluster type, shallow'},
 lisa_dp:{i:7,type:'lisa',title:'LISA cluster type, deep'},
 gi_sh:{i:6,type:'div',max:6,title:'Gi* z-score, shallow'},
 gi_dp:{i:8,type:'div',max:6,title:'Gi* z-score, deep'},
 n_sh:{i:2,type:'seq',title:'Shallow mainshocks per cell'},
 n_dp:{i:3,type:'seq',title:'Deep mainshocks per cell'},
 n_all:{i:4,type:'seq',title:'All mainshocks per cell'},
 future:{i:9,type:'seq',title:'Observed shallow count 2013–2025'},
 ols:{i:11,type:'seq',title:'OLS predicted count (block CV)'},
 rf:{i:10,type:'seq',title:'RF predicted count (block CV)'}};
function drawGrid(){
 gridLayer.clearLayers();const key=$('layer').value,op=+$('op').value;$('opV').textContent=op.toFixed(2);
 const lg=$('legend');if(key==='none'){lg.innerHTML='';return}
 const L_=LAYERS[key];let max=1;
 if(L_.type==='seq')max=Math.max(...G.map(r=>r[L_.i]),1);
 G.forEach(r=>{
  const v=r[L_.i];let col=null,label='';
  if(L_.type==='lisa'){ if(!v)return; col=lisaCols[v][0]; label=lisaCols[v][1]}
  else if(L_.type==='div'){ if(Math.abs(v)<1.96)return; col=ramp(div,(v/L_.max+1)/2); label='Gi* z = '+v.toFixed(2)}
  else { if(v<=0.05)return; col=ramp(seq,Math.sqrt(v/max)); label=(key==='future'||key==='ols'||key==='rf'?'value ':'count ')+(Number.isInteger(v)?v:v.toFixed(2))}
  const b=[[r[1]-.25,r[0]-.25],[r[1]+.25,r[0]+.25]];
  L.rectangle(b,{pane:'grid',stroke:false,fillColor:col,fillOpacity:op}).bindTooltip(`<b>Cell ${r[0].toFixed(2)}°E, ${r[1].toFixed(2)}°N</b><br>${label}<br>Shallow mainshocks: ${r[2]}<br>Deep mainshocks: ${r[3]}<br>Observed 2013–25 shallow: ${r[9]}`,{sticky:true}).addTo(gridLayer)});
 let h=`<b>${L_.title}</b>`;
 if(L_.type==='lisa')h+=Object.values(lisaCols).map(c=>`<div><i style="background:${c[0]}"></i>${c[1]}</div>`).join('')+'<div>Not significant cells are left blank.</div>';
 else if(L_.type==='div')h+=`<div><i style="background:linear-gradient(90deg,${div.join(',')});width:7rem"></i></div><div>−6 &nbsp; … &nbsp; 0 &nbsp; … &nbsp; +6 (only |z| ≥ 1.96 drawn)</div>`;
 else h+=`<div><i style="background:linear-gradient(90deg,${seq.join(',')});width:7rem"></i></div><div>0 … ${max<10?max.toFixed(1):max}</div>`;
 lg.innerHTML=h;
}

// Events + charts
let chYear,chMag,chDepth;
function filtered(){
 const sh=$('fShallow').checked,dp=$('fDeep').checked,ms=$('fMain').checked,m0=+$('magMin').value;
 let y0=+$('y0').value,y1=+$('y1').value;if(y0>y1)[y0,y1]=[y1,y0];
 return E.filter(e=>{const deep=e[2]>70;return ((deep&&dp)||(!deep&&sh))&&(!ms||e[5])&&e[3]>=m0&&e[4]>=y0&&e[4]<=y1});
}
function drawEvents(){
 evLayer.clearLayers();
 $('magV').textContent=(+$('magMin').value).toFixed(1);
 let y0=+$('y0').value,y1=+$('y1').value;$('y0V').textContent=Math.min(y0,y1);$('y1V').textContent=Math.max(y0,y1);
 const f=filtered();$('nShown').textContent=fmt(f.length);
 if($('showEv').checked){f.forEach(e=>{const deep=e[2]>70,c=deep?'#1c5d99':'#d9480f';
  L.circleMarker([e[1],e[0]],{renderer:canvas,radius:Math.max(1.5,(e[3]-3.3)*1.6),color:c,weight:.5,fillColor:c,fillOpacity:.45})
   .bindTooltip(`M ${e[3].toFixed(1)} · depth ${e[2]==null?'n/a':e[2]+' km'}<br>${e[4]} · ${e[5]?'mainshock':'aftershock/dependent'}`).addTo(evLayer)})}
 updateCharts(f);
}
function updateCharts(f){
 const years=[...Array(26)].map((_,i)=>2000+i);
 const sh=years.map(y=>f.filter(e=>e[4]===y&&e[2]<=70).length),dp=years.map(y=>f.filter(e=>e[4]===y&&e[2]>70).length);
 const bins=[];for(let m=4;m<=7.6;m+=.2)bins.push(+m.toFixed(1));
 const mc=bins.map(b=>f.filter(e=>e[3]>=b-.001&&e[3]<b+.2-.001).length);
 const db=[...Array(15)].map((_,i)=>i*30);const dc=db.map(d=>f.filter(e=>e[2]!=null&&e[2]>=d&&e[2]<d+30).length);
 const common={animation:false,responsive:true,plugins:{legend:{display:false}}};
 if(!chYear){
  chYear=new Chart($('cYear'),{type:'bar',data:{labels:years,datasets:[{label:'Shallow',data:sh,backgroundColor:'#d9480f'},{label:'Deep',data:dp,backgroundColor:'#1c5d99'}]},options:{...common,plugins:{legend:{display:true}},scales:{x:{stacked:true},y:{stacked:true}}}});
  chMag=new Chart($('cMag'),{type:'bar',data:{labels:bins,datasets:[{data:mc,backgroundColor:'#b04600'}]},options:{...common,scales:{y:{type:'logarithmic',min:.8},x:{title:{display:true,text:'Magnitude'}}}}});
  chDepth=new Chart($('cDepth'),{type:'bar',data:{labels:db.map(d=>d+'–'+(d+30)),datasets:[{data:dc,backgroundColor:'#51606f'}]},options:{...common,scales:{x:{title:{display:true,text:'Depth (km)'}}}}});
 }else{
  chYear.data.datasets[0].data=sh;chYear.data.datasets[1].data=dp;chYear.update();
  chMag.data.datasets[0].data=mc.map(v=>v||null);chMag.update();chDepth.data.datasets[0].data=dc;chDepth.update();
 }
}
['showEv','fShallow','fDeep','fMain','magMin','y0','y1'].forEach(id=>$(id).addEventListener('input',drawEvents));
['layer','op'].forEach(id=>$(id).addEventListener('input',drawGrid));
$('reset').onclick=()=>{$('showEv').checked=$('fShallow').checked=$('fDeep').checked=true;$('fMain').checked=false;$('magMin').value=4;$('y0').value=2000;$('y1').value=2025;drawEvents()};
drawGrid();drawEvents();

// Tables
const names={pp:'Point pattern (ANN)',moran:'Moran & Geary',vario:'Semivariograms',models:'Model comparison',ols:'OLS coefficients',imp:'RF importance',clusters:'Shallow hot-spot clusters',sens:'Sensitivity'};
const tb=$('tabbar');
function showTable(k){
 [...tb.children].forEach(b=>b.classList.toggle('on',b.dataset.k===k));
 const t=T[k];const fm=v=>typeof v==='number'?(Math.abs(v)<0.001&&v!==0?v.toExponential(2):+v.toFixed(3)):v;
 $('tablehost').innerHTML='<table><thead><tr>'+t.cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>'+t.rows.map(r=>'<tr>'+r.map(v=>`<td>${fm(v)}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
}
Object.keys(names).forEach(k=>{const b=document.createElement('button');b.textContent=names[k];b.dataset.k=k;b.onclick=()=>showTable(k);tb.appendChild(b)});
showTable('pp');

// Figures
const figs=[['fig1_epicentres.png','Fig 1. Epicentres by depth class, 2000–2025'],['fig2_catalogue_quality.png','Fig 2. Catalogue quality: completeness and declustering'],['fig3_kernel_density.png','Fig 3. Kernel density of declustered events'],['fig4_ripley_L.png','Fig 4. Ripley\'s L with Monte Carlo envelope'],['fig5_moran_scatter.png','Fig 5. Moran scatterplots'],['fig6_lisa_gistar.png','Fig 6. LISA clusters and Gi* z-scores'],['fig7_semivariograms.png','Fig 7. Semivariograms'],['fig8_kriging.png','Fig 8. Kriged surfaces'],['fig9_models.png','Fig 9. OLS vs Random Forest under spatial block CV']];
$('gallery').innerHTML=figs.map(f=>`<figure><img loading="lazy" src="figures/${f[0]}" alt="${f[1]}"><figcaption>${f[1]}</figcaption></figure>`).join('');
const lb=$('lightbox');
$('gallery').addEventListener('click',e=>{const im=e.target.closest('figure');if(!im)return;lb.querySelector('img').src=im.querySelector('img').src;lb.querySelector('p').textContent=im.querySelector('figcaption').textContent;lb.hidden=false});
lb.onclick=()=>lb.hidden=true;document.addEventListener('keydown',e=>{if(e.key==='Escape')lb.hidden=true});

// Downloads
const dls=[['downloads/cleaned_catalogue.csv','Cleaned USGS catalogue (CSV)'],['downloads/grid_cells_results.csv','Grid-cell results (CSV)'],['downloads/grid_cells_results.geojson','Grid-cell results (GeoJSON, for QGIS)'],['downloads/results_summary.json','Results summary (JSON)'],['downloads/table_model_comparison.csv','Model comparison (CSV)'],['downloads/table_global_moran_geary_count.csv','Moran / Geary table (CSV)'],['downloads/table_point_pattern.csv','Point pattern table (CSV)'],['downloads/table_semivariogram_models.csv','Semivariogram table (CSV)'],['code/analysis.py','analysis.py (full pipeline)'],['code/plots.py','plots.py (figures)']];
$('dl').innerHTML=dls.map(d=>`<li><a href="${d[0]}" download>${d[1]}</a></li>`).join('');
})();
