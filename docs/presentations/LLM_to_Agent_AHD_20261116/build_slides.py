from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pathlib import Path
import json
OUT=Path(__file__).parent
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
BG='F7F8FA';NAVY='162840';TEAL='087E8B';GRAY='526176';PALE='E6F2F1';WHITE='FFFFFF';ORANGE='AD5C25'
refs={
1:('EoH · ICML 2024','Liu et al. Evolution of Heuristics: Towards Efficient Automatic Algorithm Design Using Large Language Model. ICML 2024.','https://proceedings.mlr.press/v235/liu24bs.html'),
2:('ReEvo · NeurIPS 2024','Ye et al. ReEvo: Large Language Models as Hyper-Heuristics with Reflective Evolution. NeurIPS 2024.','https://arxiv.org/abs/2402.01145'),
3:('ReAct · ICLR 2023','Yao et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023.','https://arxiv.org/abs/2210.03629'),
4:('AgenticEvolve · 2026预印本','Peng et al. AgenticEvolve: Evolutionary Program Search with Persistent Language Model Agents that Design and Run Experiments. arXiv:2610.31326, 2026.','https://arxiv.org/abs/2610.31326'),
5:('TRACE · 2026预印本','Ayala-Romero et al. TRACE: Tackling Real-World Resource Assignment Problems via Agentic Heuristic Design. arXiv:2610.01887, 2026.','https://arxiv.org/abs/2610.01887')}
def box(sl,x,y,w,h,fill=WHITE,line=None,radius=True):
 sh=sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(fill);sh.line.fill.background() if line is None else None
 if line:sh.line.color.rgb=RGBColor.from_string(line)
 if radius:
  try:sh.adjustments[0]=.12
  except:pass
 return sh

def txt(sl,x,y,w,h,text,size=22,color=NAVY,bold=False):
 sh=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.word_wrap=True;tf.margin_left=Inches(.02);tf.margin_right=Inches(.02);tf.margin_top=0;tf.margin_bottom=0
 for i,line in enumerate(text.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(8)
  ea=OxmlElement('a:ea');ea.set('typeface','Microsoft YaHei');p._p.get_or_add_pPr().get_or_add_defRPr().append(ea)
 return sh

def base(n,tag,title,sub):
 sl=prs.slides.add_slide(prs.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=RGBColor.from_string(BG)
 box(sl,.5,.42,.09,.37,TEAL,radius=False);txt(sl,.72,.42,11,.3,tag,12,TEAL,True);txt(sl,.65,.97,12.1,.62,title,28,NAVY,True);txt(sl,.67,1.72,12,.55,sub,17,GRAY);txt(sl,12.04,.43,.6,.3,f'{n:02d} / 03',11,GRAY)
 return sl

def foot(sl,ids):
 y=7.02
 for i in ids:
  label,url=refs[i][0],refs[i][2];sh=txt(sl,.67,y,12,.21,f'[{i}] {label}  |  {url}',9,GRAY);sh.text_frame.paragraphs[0].runs[0].hyperlink.address=url;y+=.19

def note(sl,body,ids):
 sl.notes_slide.notes_text_frame.text=body+'\n\n参考文献（点击页脚亦可打开）：\n'+'\n'.join(f'[{i}] {refs[i][1]}\n{refs[i][2]}' for i in ids)

s=base(1,'背景一 / LLM驱动的自动算法设计','LLM已能生成算法，搜索过程仍多由外部流程组织','已有进展：用语言与代码表达算法，并通过执行评估迭代改进。')
for x,num,title,body in [(.67,'01','EoH：思想与代码共同进化 [1]','LLM描述算法思想并生成代码；\n进化框架组织选择、变异与评估。'),(6.84,'02','ReEvo：反思指导下一次生成 [2]','比较算法表现，形成语言反馈；\n短期与长期反思引导后续修改。')]:
 box(s,x,2.42,5.82,1.58);txt(s,x+.22,2.6,5.38,.4,title,21,NAVY,True);txt(s,x+.22,3.11,5.38,.72,body,18,GRAY)
txt(s,.7,4.29,11.9,.35,'代表性流程示意：外部框架调度循环，LLM承担生成或反思环节',17,GRAY)
for x,w,t in [(.78,2.4,'父代代码与表现'),(3.81,2.4,'LLM生成／修改'),(6.84,2.4,'执行与评估'),(9.87,2.4,'选择并继续搜索')]:box(s,x,4.96,w,.65,PALE);txt(s,x+.1,5.12,w-.2,.35,t,18,TEAL,True)
for x in [3.3,6.33,9.36]:txt(s,x,5.1,.4,.4,'→',23,TEAL)
box(s,.67,5.98,12,.65,NAVY);txt(s,.88,6.12,11.55,.38,'进一步的问题：生成下一版之前，模型能否主动获取缺少的实验依据？',21,WHITE,True)
foot(s,[1,2]);note(s,'讲述重点：先承认LLM驱动AHD的有效性，不把已有方法描述成一次生成后就结束。EoH在思想与代码空间进行进化；ReEvo已有反思机制。这里概括的是代表性架构，不覆盖所有LLM-AHD方法。待解决的扩展点，是候选生成期间能否主动执行检查、获取新观察，而不只是利用框架已经提供的反馈。',[1,2])

s=base(2,'背景二 / 从生成能力走向交互研究能力','Agent化：让模型参与决定“下一步该做什么”','概念来源：ReAct将推理与环境行动交替组织，使新观察能够改变后续计划。[3]')
# two-column contrast
for x,title,body,fill in [(.67,'以生成／反思为主的调用','读取已有代码与反馈\n提出或修改候选\n由预设流程安排执行',WHITE),(6.84,'具备工具的算法设计Agent','提出当前待解决的问题\n自主选工具、写检查、做实验\n根据观察继续修改或提交',PALE)]:
 box(s,x,2.5,5.82,2.15,fill);txt(s,x+.24,2.7,5.3,.45,title,22,TEAL if fill==PALE else NAVY,True);txt(s,x+.24,3.33,5.3,1.17,body,20,GRAY)
for x,w,t in [(.83,2.3,'提出判断／问题'),(3.88,2.3,'调用工具实验'),(6.93,2.3,'获得执行观察'),(9.98,2.3,'更新判断与代码')]:box(s,x,5.03,w,.66,WHITE);txt(s,x+.08,5.2,w-.16,.36,t,18,NAVY,True)
for x in [3.36,6.41,9.46]:txt(s,x,5.15,.4,.4,'→',23,TEAL)
txt(s,4.68,5.85,5.4,.3,'← 按需要继续取证与修改，而非一次调用完成 →',13,TEAL)
box(s,.67,6.32,12,.45,NAVY);txt(s,.88,6.4,11.5,.3,'迁移动机：把“如何探索与利用反馈”也交给模型参与决策。',19,WHITE,True)
foot(s,[3]);note(s,'通俗解释：LLM是核心模型，Agent是围绕模型组织工具、状态和行动反馈的运行系统，不是换一个模型，也不要求多个Agent或训练模型参数。ReAct是一般Agent方法来源，研究了问答与交互任务，不是TSP或自动算法设计的直接性能证据。表格比较的是典型工作方式，不声称所有LLM方法都没有工具或规划。我们借鉴的是主动取证与反馈更新的组织方式；能否选对实验、控制成本仍需验证。',[3])

s=base(3,'背景三 / 自动算法设计中的直接证据','已有研究支持：自主实验与日志分析值得引入','研究落点：让执行结果参与下一次设计，同时评估最终算法质量与研究成本。')
for x,title,sub,body,caveat in [(.67,'AgenticEvolve [4]','把一次候选生成扩展为持续实验会话','Agent在正式评估之间编写并运行分析脚本。\nNo-analysis关闭分析工具，其余机制保留。\n在所测启发式任务中，开启分析的最终均值更好。','等成本优势随任务、模型和预算变化。'),(6.84,'TRACE [5]','把执行日志转化为可用的诊断知识','Reasoner提出假设，Coder执行代码检查。\n产出文字知识或可调用工具，反馈给算法生成。\n关闭工作流后退化为EoH，用于检查日志贡献。','证据来自资源分配任务，不能直接外推到TSP。')]:
 box(s,x,2.43,5.82,3.32);txt(s,x+.24,2.64,5.3,.43,title,24,TEAL,True);txt(s,x+.24,3.19,5.3,.4,sub,18,NAVY,True);txt(s,x+.24,3.82,5.3,1.2,body,18,GRAY);txt(s,x+.24,5.18,5.3,.38,caveat,14,ORANGE)
box(s,.67,6.01,12,.64,NAVY);txt(s,.88,6.13,11.56,.39,'我们的研究问题：如何把“观察—实验—修改”组织成更有效的算法搜索？',21,WHITE,True)
foot(s,[4,5]);note(s,'这一页把一般Agent思想落到算法设计论文。AgenticEvolve保留岛屿、档案与正式评估机制，不是完全删除进化框架。No-analysis是有价值的机制对照，但等评估次数不等于等LLM成本，不能概括成Agent总是更省钱。TRACE针对系统性质未完全给定的真实资源分配，强调日志的增量信息；它保留进化骨架。两篇均按2026预印本标注，不宣称已录用。上述证据说明这条研究路线有依据，不证明我们的实现已优于基线，也不把Agent本身当创新点。正式汇报落脚：研究有效探索与反馈利用，并用同条件最终质量、请求Token与耗时检验。',[4,5])
prs.core_properties.title='从LLM自动算法设计到Agent自动算法设计：背景与依据';prs.core_properties.subject='论文支撑的三页研究背景';prs.core_properties.author='Research briefing'
prs.save(OUT/'LLM到Agent_自动算法设计背景_3页.pptx')
manifest={'slides':3,'sources':{i:{'short':a,'title':b,'url':c} for i,(a,b,c) in refs.items()},'date':'2026-11-16','claims':'Paper-derived mechanisms; research motivation marked as synthesis; no claim of our benchmark superiority'}
(OUT/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(OUT/'LLM到Agent_自动算法设计背景_3页.pptx')


