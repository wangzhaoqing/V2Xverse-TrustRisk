import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';

const face = 'Noto Sans CJK SC';
const ink = '#111111', magenta = '#980978', blue = '#3F7391', gray = '#594F58';
const light = '#F8F1F7', head = '#EEE5ED', line = '#D7CBD5';

const fmt = (x, dp = 2) => x.toLocaleString('en-US', {minimumFractionDigits:dp, maximumFractionDigits:dp});
const sign = (x, dp = 1) => (x < 0 ? '−' : x > 0 ? '+' : '') + fmt(Math.abs(x),dp);
const percent = (x, digits = 1) => fmt(x * 100,digits) + '%';
const rate = (num, den) => `${num} / ${den}（${percent(num/den)}）`;
const delta = (before,after,digits=1) => sign((after/before-1)*100,digits)+'%';
const diffCount = (a,b) => a===b ? '持平' : sign(b-a,0)+' 项';
const sum = xs => xs.reduce((acc,x)=>acc+x,0);

function label(slide,name,text,left,top,width,height,opts={}) {
  const s = slide.shapes.add({name,geometry:'textbox',position:{left,top,width,height}});
  s.text = text;
  s.text.style = {
    typeface:face,fontSize:opts.size??22,color:opts.color??ink,bold:opts.bold??false,
    alignment:opts.align??'left',verticalAlignment:'middle',autoFit:'none',
    wrap:opts.wrap?'square':'none',insets:0,
  };
  return s;
}

function addTable(slide, tableSpec) {
  const {values, widths, heightPerRow = 44, rowHeights, textSize = 21, highlightRows = [],
    positiveRows = [], caveatRows = [], alignLeft = [0]} = tableSpec;
  const heights = rowHeights ?? values.map((_,i)=>i===0?46:heightPerRow);
  const columns=widths.length;
  const table=slide.tables.add({rows:values.length,columns,left:35,top:203,width:1210,
    height:sum(heights),columnWidths:widths,values});
  table.styleOptions={headerRow:false,firstColumn:false,bandedRows:false};
  table.borders.assign({width:0.8,style:'solid',fill:line});
  for(let i=0;i<values.length;i++) {
    table.rows[i].height=heights[i];
    for(let j=0;j<columns;j++) {
      const cell = table.getCell(i,j);
      const base = i===0?head:highlightRows.includes(i)?light:'#FFFFFF';
      table.cells.block({row:i,column:j,rowCount:1,columnCount:1}).assign({
        fill:base,anchor:'middle',margins:{left:11,right:11,top:5,bottom:5}
      });
      let color = ink;
      if (i>0 && j===columns-1 && positiveRows.includes(i)) color=magenta;
      if (i>0 && j===columns-1 && caveatRows.includes(i)) color=gray;
      cell.text.style={typeface:face,fontSize:textSize,color,bold:i===0 ||
        (j===columns-1&&positiveRows.includes(i)) ||
        (j===0&&highlightRows.includes(i)),
        alignment:alignLeft.includes(j)?'left':'center',verticalAlignment:'middle',
        insets:{left:11,right:11,top:5,bottom:5},wrap:'square',autoFit:'none'};
    }
  }
}

function page(presentation,spec,offset) {
  const slide=offset ? presentation.slides.add({width:1280,height:720}) : presentation.slides.add({layoutId:'/ppt/slideLayouts/slideLayout6.xml'});
  const index=presentation.slides.items.length+offset;
  label(slide,'section','Decision Plan',16,13,905,59,{size:44,bold:true});
  label(slide,'title',spec.title,30,86,980,47,{size:29,bold:true,color:magenta});
  label(slide,'scope',spec.scope,35,141,1210,48,{size:21});
  addTable(slide,spec);
  if (spec.note) label(slide,'method-note',spec.note,35,611,1210,30,{size:16,color:gray});
  if (spec.takeaway) label(slide,'takeaway',spec.takeaway,35,640,1210,27,{size:19,color:magenta,bold:true});
  label(slide,'page',String(index),1238,678,23,23,{size:16,color:'#FFFFFF',align:'center'});
  slide.speakerNotes.text=spec.notes;
}

const [reportPath, outputPath] = process.argv.slice(2);
const report = JSON.parse(await fs.readFile(reportPath,'utf8'));
const n = report.measured_pairs;
const shared = report.common_safe_passages;
if (report.planned_pairs !== 32 || n !== 32 ||
    new Set(report.pairs.map(x => x.case+'/'+x.condition)).size !== 32) {
  throw new Error('Publication requires all 32 verified pairs');
}
const {M2: old, P22: current} = report.results;
const pct = (a,b) => a===b?'持平':sign(100*(b-a)/n)+' 个百分点';
const paired = (a,b,digits=2) => shared ? [fmt(a,digits),fmt(b,digits),
  a===b?'持平':a===0?'增加 '+fmt(b,digits):delta(a,b)] : ['—','—','—'];
const p = Presentation.create({slideSize:{width:1280,height:720}});
page(p, {
  title:'当前 P22 与无风险场 M2 的批量配对实测',
  scope:'Town05 16 个场景，路侧时延 0 和 400 ms。双方各重新评测 32 个条件。',
  widths:[395,255,255,305],heightPerRow:42,highlightRows:[1,3,5],
  values:[
    ['指标','M2（无风险场）','P22 风险场联合规划','变化'],
    ['零碰撞条件数',rate(old.zero_collision,n),rate(current.zero_collision,n),
     pct(old.zero_collision,current.zero_collision)],
    ['原生完整通行（路线 100%）',rate(old.native_full_passage,n),rate(current.native_full_passage,n),
     pct(old.native_full_passage,current.native_full_passage)],
    ['安全完整通行',rate(old.safe_full_passage,n),rate(current.safe_full_passage,n),
     pct(old.safe_full_passage,current.safe_full_passage)],
    ['碰撞事件',String(old.collisions),String(current.collisions),diffCount(old.collisions,current.collisions)],
    ['累计停车时间（秒）',...paired(old.paired_stop_s,current.paired_stop_s)],
    ['单场停车时间中位数（秒）',...paired(old.paired_stop_median_s,current.paired_stop_median_s)],
    ['持续至少 0.5 秒的停车次数',...paired(old.paired_stop_count,current.paired_stop_count,0)],
    ['累计仿真通行时间（秒）',...paired(old.paired_game_s,current.paired_game_s)]
  ],
  note:`时间与停车只比较双方安全通行的 ${shared} 个条件。停车按准备后实测速度低于 0.15 m/s 计。`,
  takeaway:'安全完整通行要求走完全程、零碰撞、车身无采样重叠与道路越界，并通过安全证据检查。',
  notes:'数据来源\nresults/p22_m2_paired_20261126/paired_report.json\n同场景、路线、种子、模型和时延，两个版本均为新跑。碰撞数取原生评测行人、车辆、环境三类。P22 额外核查逐帧完整车身。受阻、超时及碰撞均保留在通行率分母。'
},18);
await (await PresentationFile.exportPptx(p)).save(outputPath);
