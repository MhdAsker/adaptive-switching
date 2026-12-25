import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowRight, BarChart3, BatteryCharging, Clock3, Download, FlaskConical, GitCompare, Wind } from "lucide-react";
import type { EChartsOption, SeriesOption } from "echarts";
import Chart from "./echarts";
import { clock, day, fmt, number, percent, text, type Data } from "./types";

type Surface = "Forecast performance" | "Failure analysis" | "Expert arena" | "Historical replay" | "Before / after" | "Economic research";
const surfaces: {name:Surface; icon:typeof Activity}[] = [
  {name:"Forecast performance",icon:BarChart3}, {name:"Failure analysis",icon:Activity},
  {name:"Expert arena",icon:Wind}, {name:"Historical replay",icon:Clock3},
  {name:"Before / after",icon:GitCompare}, {name:"Economic research",icon:BatteryCharging},
];
const colors: Record<string,string> = {M01:"#8f9ffc",M02:"#efaf6f",M03:"#84a4c6",M04:"#55e1bd",
  M05:"#a99cf8",M08:"#69b6fa",M10:"#f4c27a",M11:"#f187a9",M12:"#d8e6f7"};
const primary = Array.from({length:12},(_, i)=>"M"+String(i+1).padStart(2,"0"));
const expertInputs = ["wind","solar","scarcity","momentum","interaction","day_ahead","ridge"];
const legend = {bottom:4,textStyle:{color:"#a9bad1"}};
const metricLabels: Record<string,string> = {mae:"MAE",rmse:"RMSE",median_ae:"Median AE",bias:"Mean bias",
  skill_vs_da:"Skill vs day-ahead",directional_accuracy:"Direction",negative_precision:"Neg. precision",
  negative_recall:"Neg. recall",negative_f1:"Neg. F1",extreme_mae:"Extreme MAE",extreme_rmse:"Extreme RMSE",
  spearman:"Spearman",kendall:"Kendall",coverage:"Coverage",predictions:"Forecasts"};
const rateMetrics = new Set(["coverage","directional_accuracy","skill_vs_da","skill","negative_precision",
  "negative_recall","negative_f1","outside_p01_p99_share","negative_share"]);
const label = (v:unknown, key:string) => rateMetrics.has(key) ? percent(v) :
  fmt(v, ["predictions","eligible","paired_n","n","extreme_n","model_fits"].includes(key) ? 0 :
    ["spearman","kendall","correlation","p_value","holm_p"].includes(key) ? 3 : 2);

function useResource<T>(path:string, fallback:T) {
  const [value,setValue] = useState(fallback);
  const [error,setError] = useState("");
  useEffect(()=>{
    const abort = new AbortController();
    setError("");
    if(path) fetch(path,{signal:abort.signal}).then(response=>{
      if (!response.ok) throw new Error("This study artifact is unavailable.");
      return response.json();
    }).then(data=>{if(!abort.signal.aborted) setValue(data);}).catch(e=>{
      if(!abort.signal.aborted) setError(e.message);
    });
    return ()=>abort.abort();
  },[path]);
  return {value,error};
}
const table = (name:string, active=true) => active ? "/api/lab/"+name : "";
function useTable(name:string, active=true) {
  return useResource<{rows:Data[]}>(table(name,active),{rows:[]}).value.rows;
}

function LabCard({title,sub,download,children}:{
  title:string;sub?:string;download?:string;children:React.ReactNode;
}) {
  return <section className="lab-card panel">
    <header className="lab-card-heading"><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>
      {download && <a className="small lab-download" href={"/api/lab/"+download+"?download=true"}>
        <Download size={14}/> CSV</a>}</header>{children}
  </section>;
}
const base: EChartsOption = {
  animation:false, textStyle:{color:"#a6b8d2",fontFamily:"Segoe UI, sans-serif"},
  tooltip:{trigger:"axis",backgroundColor:"#101d2e",borderColor:"#344864",textStyle:{color:"#e5efff"}},
  grid:{left:55,right:22,top:22,bottom:56},
};
const axis = {axisLabel:{color:"#91a6c1"},axisLine:{lineStyle:{color:"#304563"}},
  splitLine:{lineStyle:{color:"#20334a",type:"dashed" as const}}};
function Plot({option,wide=false}:{option:EChartsOption;wide?:boolean}) {
  return <div className={"lab-plot"+(wide?" lab-plot-wide":"")}><Chart option={option}/></div>;
}
function LinePlot({rows,x,y,codes}:{rows:Data[];x:string;y:string;codes:string[]}) {
  const points = [...new Set(rows.map(r=>text(r[x])))].sort();
  const series:SeriesOption[] = codes.flatMap(code=>{
    const selection = rows.filter(r=>r.strategy===code);
    if(!selection.length) return [];
    const mapped = new Map(selection.map(r=>[text(r[x]),number(r[y])]));
    return [{type:"line",name:code,showSymbol:points.length<20,symbolSize:5,
      data:points.map(p=>mapped.get(p)??null),color:colors[code]??"#7fb6d8",
      lineStyle:{width:code==="M04"?3:1.75}}];
  });
  return <Plot wide option={{...base, xAxis:{...axis,type:"category",data:points,
    axisLabel:{color:"#9db2ce",formatter:(v:string)=>v.slice(5)}},
    yAxis:{...axis,type:"value",scale:true},
    legend,series}}/>;
}
function CompactTable({rows,columns,maxRows=24}:{rows:Data[];columns:[string,string][];maxRows?:number}) {
  return <div className="table-scroll"><table><thead><tr>{columns.map(([key,title])=><th key={key}>{title}</th>)}</tr></thead>
    <tbody>{rows.slice(0,maxRows).map((r,i)=><tr key={i}>{columns.map(([key])=><td key={key}>
      {typeof r[key]==="string"?String(r[key]):label(r[key],key)}</td>)}</tr>)}</tbody></table></div>;
}
function Heat({rows,axisY,axisX,metric,range}:{
  rows:Data[];axisY:string;axisX:string;metric:string;range?:[number,number];
}) {
  const x = [...new Set(rows.map(r=>text(r[axisX])))];
  const y = [...new Set(rows.map(r=>text(r[axisY])))];
  const values = rows.flatMap(r=>number(r[metric])===null?[]:[[x.indexOf(text(r[axisX])),y.indexOf(text(r[axisY])),Number(r[metric])]]);
  const z = values.map(v=>v[2]);
  return <Plot option={{...base,grid:{left:140,right:24,top:7,bottom:64},
    tooltip:{...base.tooltip,trigger:"item"},xAxis:{...axis,type:"category",data:x},
    yAxis:{...axis,type:"category",data:y,inverse:true,
      axisLabel:{color:"#91a6c1",formatter:(name:string)=>name.replace("Temperature scarcity proxy","Scarcity proxy")}},
    visualMap:{min:range?.[0]??Math.min(...z),max:range?.[1]??Math.max(...z),orient:"horizontal",calculable:false,
      left:"center",bottom:3,text:[fmt(range?.[1]??Math.max(...z),range?3:0),fmt(range?.[0]??Math.min(...z),range?3:0)],
      textStyle:{color:"#91a6c1"},inRange:{color:["#104555","#40b8a2","#e9aa70"]}},
    series:[{type:"heatmap",data:values,label:{show:true,color:"#e7f0fb",formatter:p=>fmt((p.value as number[])[2],range?3:1)}}]}}/>;
}

function Performance({leaderboard}:{leaderboard:Data[]}) {
  const monthly=useTable("monthly");
  const regimes=useTable("regime_performance");
  const [metric,setMetric]=useState("mae");
  const [trend,setTrend]=useState("mae");
  const [sample,setSample]=useState("Same products as SDAC");
  const [all,setAll]=useState(false);
  const visible = leaderboard.filter(r=>r.sample===sample && (all || primary.includes(text(r.strategy))));
  const order = new Set(["mae","rmse","median_ae","extreme_mae","extreme_rmse"]);
  const rank = (v:unknown) => {
    const n=number(v);
    if(n===null) return Infinity;
    return metric==="bias" ? Math.abs(n) : order.has(metric)?n:-n;
  };
  const sorted = visible.sort((a,b)=>rank(a[metric])-rank(b[metric]));
  const columns:[string,string][] = [["strategy","ID"],["model","Forecast"],
    ...Object.entries(metricLabels),["mae_ci_low","MAE CI low"],["mae_ci_high","MAE CI high"],["paired_n","SDAC pairs"]];
  return <>
    <div className="lab-grid">
      <LabCard title="Monthly forecast errors" sub="Common products with an eligible day-ahead price" download="monthly">
        <label className="lab-control"><span>Chart metric</span><select value={trend} onChange={e=>setTrend(e.target.value)}>
          <option value="mae">MAE</option><option value="rmse">RMSE</option><option value="bias">Mean bias</option>
        </select></label>
        <LinePlot rows={monthly} x="month" y={trend} codes={["M02","M04","M05","M10","M12"]}/>
      </LabCard>
      <LabCard title="Regime error heatmap" sub="MAE in EUR/MWh · issue-known proxy regimes" download="regime_performance">
        {regimes.length>0 && <Heat rows={regimes.filter(r=>["M02","M04","M05","M08","M10","M12"].includes(text(r.strategy)))}
          axisY="regime" axisX="strategy" metric="mae"/>}
      </LabCard>
    </div>
    <LabCard title="Forecast leaderboard" sub="Rankings change with the metric and sample. Intervals use UTC day blocks." download="leaderboard">
      <div className="lab-filters"><label className="lab-control"><span>Sample</span>
        <select value={sample} onChange={e=>setSample(e.target.value)}><option>Same products as SDAC</option><option>Available observations</option></select></label>
        <label className="lab-control"><span>Rank by</span><select value={metric} onChange={e=>setMetric(e.target.value)}>
          {Object.entries(metricLabels).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
        <label className="lab-toggle"><input type="checkbox" checked={all} onChange={e=>setAll(e.target.checked)}/> Include sensitivity variants</label>
      </div>
      <CompactTable rows={sorted} columns={columns} maxRows={80}/>
    </LabCard>
  </>;
}

function Failure() {
  const shift=useTable("feature_shift"), residual=useTable("residuals"), calibration=useTable("calibration");
  const distribution=useTable("monthly_distributions"), annual=useTable("annual_distributions"), rolling=useTable("rolling");
  const extremes=useTable("condition_errors");
  const methods=useTable("bias_methods");
  const [rollingMetric,setRollingMetric]=useState("mae");
  const [showRows,setShowRows]=useState(false);
  const largest=useTable("largest-errors",showRows);
  const points=calibration.filter(r=>r.strategy==="M02" || r.strategy==="M04");
  const spans=distribution.filter(r=>r.series==="actual_price");
  return <>
    <div className="lab-grid">
      <LabCard title="Forecast calibration" sub="Mean actual versus mean forecast by forecast decile" download="calibration">
        {calibration.length>0 && <Plot option={{...base,grid:{left:55,right:22,top:34,bottom:63},
          xAxis:{...axis,type:"value",name:"Forecast EUR/MWh",nameLocation:"middle",nameGap:23},
          yAxis:{...axis,type:"value",name:"Observed EUR/MWh",nameLocation:"end",nameGap:12},
          tooltip:{...base.tooltip,trigger:"item"},
          legend,series:["Jan-Jul","Aug-Dec"].flatMap((period,j)=>
            ["M02","M04"].map(code=>({type:"scatter",name:code+" "+period,symbolSize:j?10:6,
              itemStyle:{color:colors[code],opacity:j?1:.52},data:points.filter(p=>p.period===period&&p.strategy===code)
                .map(p=>[Number(p.forecast_mean),Number(p.actual_mean)])})))}}/>}
      </LabCard>
      <LabCard title="The price distribution shifted" sub="Target quantiles by UTC issuance month" download="monthly_distributions">
        {spans.length>0 && <Plot option={{...base,xAxis:{...axis,type:"category",data:spans.map(r=>text(r.month).slice(5))},
          yAxis:{...axis,type:"value"},legend,series:[
            {type:"line",name:"Target median",data:spans.map(r=>number(r.median)),itemStyle:{color:"#51e1bc"}},
            {type:"line",name:"Target P95",data:spans.map(r=>number(r.p95)),itemStyle:{color:"#e9ad77"}},
            {type:"line",name:"Phase 6 median",data:distribution.filter(r=>r.series==="M02").map(r=>number(r.median)),
              itemStyle:{color:"#969bf6"},lineStyle:{type:"dashed"}},
          ]}}/>}
      </LabCard>
      <LabCard title="Residual distribution" sub="Forecast minus observed price" download="residuals">
        {residual.length>0 && <Plot option={{...base,grid:{left:55,right:22,top:22,bottom:70},
          xAxis:{...axis,type:"category",data:residual.filter(r=>r.strategy==="M02").map(r=>text(r.band)),
          axisLabel:{rotate:29,color:"#90a5c1",fontSize:8}},yAxis:{...axis,type:"value"},
          legend,series:["M02","M04","M05"].map(code=>({type:"bar",name:code,
            itemStyle:{color:colors[code]},data:residual.filter(r=>r.strategy===code).map(r=>Number(r.share)*100)}))}}/>}
      </LabCard>
      <LabCard title="Rolling forecast error and prices" sub="14-day windows on matched products" download="rolling">
        <label className="lab-control"><span>Rolling metric</span><select value={rollingMetric} onChange={e=>setRollingMetric(e.target.value)}>
          <option value="mae">MAE</option><option value="rmse">RMSE</option>
          <option value="price_mean">Observed mean price</option><option value="price_median">Observed median price</option>
        </select></label>
        {rolling.length>0 && <LinePlot rows={rolling} x="date" y={rollingMetric}
          codes={rollingMetric.startsWith("price_")?["M04"]:["M02","M04","M05"]}/>}
      </LabCard>
    </div>
    <div className="lab-grid">
      <LabCard title="Training versus test features" sub="Distribution distance and percentage outside the development P01–P99" download="feature_shift">
        <CompactTable rows={shift} columns={[["feature","Feature"],["development_median","Train median"],
          ["test_median","Test median"],["outside_p01_p99_share","Outside share"],["ks_distance","KS distance"]]}/>
      </LabCard>
      <LabCard title="Annual price distributions" download="annual_distributions">
        <CompactTable rows={annual} columns={[["year","Year"],["n","Targets"],["median","Median"],
          ["p05","P05"],["p95","P95"],["negative_share","Negative share"]]}/>
      </LabCard>
      <LabCard title="Extrapolation and late-year errors" download="condition_errors">
        <CompactTable rows={extremes.filter(r=>r.strategy==="M02")} columns={[["condition","Condition"],
          ["predictions","Products"],["mae","MAE"],["bias","Bias"],["forecast_mean","Mean forecast"],["actual_mean","Mean actual"]]}/>
      </LabCard>
      <LabCard title="Delayed bias correction" sub="One horizon per method selected on 2025" download="bias_methods">
        <CompactTable rows={methods} columns={[["method","Method"],["window_days","Days"],
          ["validation_mae","2025 MAE"],["mae","2026 MAE"],["bias","2026 bias"],["negative_f1","Negative F1"]]}/>
      </LabCard>
      <LabCard title="Largest local forecasting errors" sub="Individual prices are available in this local replay.">
        <button className="small lab-control" onClick={()=>setShowRows(!showRows)}>{showRows?"Hide local rows":"Show local rows"}</button>
        {showRows && <CompactTable rows={largest} columns={[["delivery_start","Delivery (UTC)"],["M02","Phase 6 forecast"],
          ["actual_price","Observed"],["abs_error","Absolute error"]]} maxRows={10}/>}
      </LabCard>
    </div>
  </>;
}

function Experts({local}:{local:boolean}) {
  const corr=useTable("expert_correlations"), specialization=useTable("specialization")[0]??{};
  const shap=useTable("shap_groups");
  const [time,setTime]=useState("");
  const [retrospective,setRetrospective]=useState(false);
  const [correlation,setCorrelation]=useState("Signed residual");
  const inquiry=useResource<{issue?:Data;weights?:Data;history?:Data[];retrospective?:Data}>(local?
    "/api/lab/arena?retrospective="+retrospective+(time?"&at="+encodeURIComponent(time+"Z"):""):"",{});
  const row=inquiry.value.issue??{}, weights=inquiry.value.weights??{};
  const outcomes=retrospective ? inquiry.value.retrospective : undefined;
  const evolution=inquiry.value.history??[];
  const audit=(key:string)=>key==="day_ahead"?"M04":key==="ridge"?"A_ridge":"M06_"+key;
  const timestamp=(value:unknown)=>Date.parse(text(value));
  return <>
    <LabCard title="Seven forecast inputs at issuance" sub="Weights come from past released errors. Day-ahead and anchored ridge can take weight from the specialists.">
      {inquiry.error && <p role="status">{inquiry.error}</p>}
      {!local && <p className="lab-notice">Individual forecasts require the local empirical bundle.</p>}
      <div className="lab-filters"><label className="lab-control"><span>Issue clock · UTC</span>
        <input aria-label="Arena issue time UTC" type="datetime-local" value={time} onChange={e=>setTime(e.target.value)}/></label>
        <label className="lab-toggle"><input type="checkbox" checked={retrospective} onChange={e=>setRetrospective(e.target.checked)}/>
          Show retrospective Phase 6 decision outcome</label></div>
      {text(row.forecast_id) && <p className="lab-notice">{day(timestamp(row.forecast_issued_at))} {clock(timestamp(row.forecast_issued_at))} Berlin
        {" · "}Modeled outcome release {day(timestamp(row.target_observed_at))} {clock(timestamp(row.target_observed_at))}</p>}
      <div className="lab-experts">{expertInputs.map(key=>
        <div key={key}><span>{key.replace("_"," ")}</span><strong>{fmt(row[audit(key)],1)}</strong>
          {key!=="day_ahead" && key!=="ridge" && <small>Phase 6 {fmt(row["P6_"+key+"_prediction"],1)}</small>}
          <div className="lab-meter"><i style={{width:(Number(weights["weight_"+key]??0)*100)+"%"}}/></div>
          <small>{percent(weights["weight_"+key])} weight</small></div>)}</div>
      {outcomes && <p className="lab-notice">Retrospective Phase 6 hard decision · selected {text(outcomes.chosen)} ·
        best after release {text(outcomes.oracle)} · missed MAE {fmt(outcomes.missed_improvement)} EUR/MWh</p>}
    </LabCard>
    {evolution.length>0 && <LabCard title="Weights leading up to issuance"
      sub="The seven-expert gate favors lower absolute errors on the 42-day release-time record. The chart samples weights every four hours.">
      <Plot wide option={{...base,xAxis:{...axis,type:"time",axisLabel:{color:"#91a6c1"}},
        yAxis:{...axis,type:"value",min:0,max:1,axisLabel:{color:"#91a6c1",formatter:(v:number)=>percent(v)}},legend,
        series:expertInputs.map(key=>({type:"line",name:key.replace("_"," "),showSymbol:false,
          data:evolution.map(r=>[timestamp(r.forecast_issued_at),number(r["weight_"+key])])}))}}/>
    </LabCard>}
    <div className="lab-grid">
      <LabCard title="Expert correlation" sub="Phase 6 individual forecasts" download="expert_correlations">
        <label className="lab-control"><select aria-label="Correlation type" value={correlation} onChange={e=>setCorrelation(e.target.value)}>
          <option>Signed residual</option><option>Forecast</option></select></label>
        {corr.length>0 && <Heat rows={corr.filter(r=>r.metric===correlation)} axisX="expert_a" axisY="expert_b" metric="correlation"
          range={correlation==="Forecast"?[.97,1]:[.996,1]}/>}
      </LabCard>
      <LabCard title="Retrospective room for better selection" sub="Hindsight picks the lowest realized loss for each product." download="specialization">
        <div className="lab-metric-list">
          <span>Phase 6 hard selection</span><strong>{fmt(specialization.phase6_hard_mae)} €/MWh</strong>
          <span>Phase 6 five-expert oracle</span><strong>{fmt(specialization.phase6_five_oracle_mae)} €/MWh</strong>
          <span>Selection hit rate (ties included)</span><strong>{percent(specialization.phase6_hard_oracle_hit_rate)}</strong>
          <span>Phase 7 spread oracle</span><strong>{fmt(specialization.phase7_five_oracle_mae)} €/MWh</strong></div>
      </LabCard>
    </div>
    <LabCard title="Spread-model feature influence" sub="Per-feature mean absolute TreeSHAP, summed within feature families" download="shap_groups">
      <CompactTable rows={shap.filter(r=>r.strategy==="M05").sort((a,b)=>Number(b.sum_mean_abs_shap)-Number(a.sum_mean_abs_shap))}
        columns={[["group","Family"],["sum_mean_abs_shap","Summed mean |SHAP| (€/MWh)"],["features","Features"],["n","Sample"]]}/>
    </LabCard>
  </>;
}

function Before() {
  const comparisons=useTable("before_after"), da=useTable("matched_dayahead");
  const monthly=useTable("monthly");
  const compute=useTable("computation");
  const [benchmark,setBenchmark]=useState("phase6");
  const [trend,setTrend]=useState("bias");
  const rows=(benchmark==="phase6"?comparisons:da).filter(r=>primary.includes(text(r.strategy)));
  const ranked=[...rows].sort((a,b)=>Number(a.mae_diff)-Number(b.mae_diff));
  const reference=new Map(monthly.filter(r=>r.strategy===(benchmark==="phase6"?"M02":"M04")).map(r=>[r.month,Number(r.mae)]));
  const monthlyDifference=monthly.map(r=>({...r,mae: Number(r.mae)-(reference.get(r.month)??0)}));
  return <>
    <div className="lab-grid">
      <LabCard title="Matched change in MAE" sub="Negative differences favor the candidate. See the pair counts below." download={benchmark==="phase6"?"before_after":"matched_dayahead"}>
        <label className="lab-control"><span>Benchmark</span><select value={benchmark} onChange={e=>setBenchmark(e.target.value)}>
          <option value="phase6">Phase 6 soft</option><option value="sdac">Day-ahead price</option></select></label>
        {ranked.length>0 && <Plot option={{...base,grid:{left:57,right:27,top:14,bottom:31},tooltip:{...base.tooltip,trigger:"item"},
          xAxis:{...axis,type:"value"},yAxis:{...axis,type:"category",data:ranked.map(r=>text(r.strategy)),inverse:true},
          series:[{type:"bar",data:ranked.map(r=>({value:number(r.mae_diff),itemStyle:{
            color:Number(r.mae_diff)<0?"#51c7a6":"#edab71"}}))}]}}/>}
      </LabCard>
      <LabCard title="Monthly differences" sub="Common products with an eligible day-ahead price" download="monthly">
        <label className="lab-control"><span>Monthly series</span><select value={trend} onChange={e=>setTrend(e.target.value)}>
          <option value="bias">Mean forecast bias</option><option value="mae">MAE difference vs benchmark</option>
        </select></label>
        {monthly.length>0 && <LinePlot rows={trend==="mae"?monthlyDifference:monthly} x="month" y={trend} codes={["M02","M04","M05","M10","M12"]}/>}
      </LabCard>
    </div>
    <LabCard title="Paired inference" sub="Three-day bootstrap intervals and Holm-adjusted HAC tests. Exploratory 2026 comparisons.">
      <CompactTable rows={ranked} columns={[["strategy","ID"],["model","Candidate"],["paired_n","Pairs"],
        ["mae_diff","Δ MAE"],["mae_low","CI lower"],["mae_high","CI upper"],["skill","Relative skill"],
        ["bias_difference","Δ bias"],["holm_p","Holm p"]]}/>
    </LabCard>
    <LabCard title="Computational cost" sub="Recorded fit seconds, summed over fits; jobs can run concurrently." download="computation">
      <CompactTable rows={[...compute].sort((a,b)=>Number(b.total_cpu_wall_seconds)-Number(a.total_cpu_wall_seconds))}
        columns={[["model","Fit or schedule"],["model_fits","Fits"],["total_cpu_wall_seconds","Summed seconds"]]} maxRows={14}/>
    </LabCard>
  </>;
}

type Study = {available?:boolean;local_replay?:boolean;test_products?:number;common_products?:number;
  last_issue?:string;selected?:{selected?:string}};
export default function ResearchLab({openReplay}:{openReplay:()=>void}) {
  const study=useResource<Study>("/api/lab",{}).value;
  const leaderboard=useTable("leaderboard",!!study.available);
  const [view,setView]=useState<Surface>("Forecast performance");
  const comparable=leaderboard.filter(r=>r.sample==="Same products as SDAC");
  const sdac=comparable.find(r=>r.strategy==="M04");
  const selected=comparable.find(r=>r.strategy==="M12");
  const precision=useMemo(()=>({test:fmt(study.test_products,0),pairs:fmt(study.common_products,0),
    sdac:fmt(sdac?.mae,2),picked:fmt(selected?.mae,2)}),[study,sdac,selected]);
  if(!study.available) return <LabCard title="Research Lab"><p className="lab-notice">Phase 7 aggregate files are loading or unavailable.</p></LabCard>;
  return <div className="lab-shell">
    <section className="lab-banner" aria-label="Empirical study summary">
      <div className="lab-banner-copy"><span><FlaskConical size={15}/> EMPIRICAL STUDY · 2026</span>
        <h2>German ID-AEP forecasting</h2><p>Exploratory reuse of the inspected 2026 holdout.</p></div>
      <div className="lab-summary">
        <div><small>Holdout forecasts</small><strong>{precision.test}</strong></div>
        <div><small>SDAC matched</small><strong>{precision.pairs}</strong></div>
        <div><small>SDAC MAE</small><strong>{precision.sdac}</strong></div>
        <div><small>Selected model MAE</small><strong>{precision.picked}</strong></div>
      </div>
    </section>
    <nav className="lab-nav" aria-label="Research Lab pages">
      {surfaces.map(({name,icon:Icon})=><button key={name} onClick={()=>setView(name)} aria-current={view===name?"page":undefined}>
        <Icon size={16}/> {name}</button>)}
    </nav>
    {view==="Forecast performance"&&<Performance leaderboard={leaderboard}/>}
    {view==="Failure analysis"&&<Failure/>}
    {view==="Expert arena"&&<Experts local={!!study.local_replay}/>}
    {view==="Before / after"&&<Before/>}
    {view==="Historical replay"&&<LabCard title="Replay a 2026 market day" sub="Berlin delivery clock and delayed target release overlaid on the same timeline.">
      <div className="lab-notice">Jump to a recorded price spike, negative price, forecast error, expert switch, or drift alert.</div>
      <button className="small lab-action" onClick={openReplay}>Open historical replay <ArrowRight size={16}/></button>
    </LabCard>}
    {view==="Economic research"&&<LabCard title="Executable BESS profitability is unmeasured"
      sub="The historical ID-AEP bundle contains published delivery prices and documented release assumptions.">
      <div className="lab-notice">Order books, timestamped fills and executable prices are required to estimate intraday
        strategy P&amp;L, throughput and inventory. Forecast rank and spread results are descriptive.</div>
      <a className="small lab-action" href="https://github.com/MhdAsker/adaptive-switching/blob/main/docs/2026_BESS_RESULTS.md">
        Economic evidence limits <ArrowRight size={16}/></a>
    </LabCard>}
  </div>;
}
