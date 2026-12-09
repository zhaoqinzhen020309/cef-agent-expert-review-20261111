"""Plot stored completed-search measurements, without rerunning algorithms."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parent
for path in (Path('C:/Windows/Fonts/msyh.ttc'),Path('C:/Windows/Fonts/simhei.ttf')):
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(path)).get_name()
        break
plt.rcParams.update({'axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
with (OUT/'rounds.csv').open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
x=[int(r['round']) for r in rows]
current=[float(r['train_gap_pct']) for r in rows]
best=[float(r['best_gap_pct']) for r in rows]
seconds=[float(r['mean_solve_s']) for r in rows]
fig,axes=plt.subplots(2,1,figsize=(8.8,7.3),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.15,1]})
axes[0].semilogy(x,current,'o-',color='#a45d20',label='本轮候选',linewidth=1.6,markersize=5)
axes[0].semilogy(x,best,'s--',color='#216b91',label='历史最佳',linewidth=1.8,markersize=4)
axes[0].set_ylabel('平均训练 gap（%，对数轴）')
axes[0].set_title('一次搜索的10轮轨迹：第9轮产生最终选中的程序',loc='left',fontsize=14)
axes[0].legend(frameon=False,ncol=2,loc='upper right')
axes[0].grid(axis='y',alpha=.22)
axes[0].annotate('第9轮：0.009414%',xy=(9,best[8]),xytext=(6.4,.06),arrowprops={'arrowstyle':'->','color':'#216b91'},fontsize=11)
bars=axes[1].bar(x,seconds,color='#377a95',width=.62)
axes[1].bar_label(bars,labels=[f'{v:.2f}' for v in seconds],padding=4,fontsize=10)
axes[1].set_ylim(0,31)
axes[1].set_ylabel('平均单题实际求解时间（秒）')
axes[1].set_xlabel('搜索轮次（不是独立实验次数）')
axes[1].set_title('外部上限始终为60秒；生成程序自行决定提前结束',loc='left',fontsize=12)
axes[1].set_xticks(x)
axes[1].grid(axis='y',alpha=.18)
axes[1].set_axisbelow(True)
fig.savefig(OUT/'trajectory.png',dpi=180)
fig.savefig(OUT/'trajectory.svg')
plt.close(fig)
print(OUT/'trajectory.png')
