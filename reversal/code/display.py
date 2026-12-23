from plots import *
import json
pages=[]
def add(tab,title,labels,points,start,focus,note,sample,**kw):
    assert all(len(v)==len(labels.split()) for v in points.values())
    pages.append(dict(tab=tab,title=title,labels=labels.split(),points=points,start=start,focus=focus,note=note,sample=sample,**kw))
def opts(d,cols):
    return {'种子 '+str(int(s)):v[cols.split()].tolist() for s,v in d.groupby('seed').mean().iterrows()}
d=read('direction')
for col in ['no_area','no_rest','no_both','transfer']:
    d[col]+=d.short
add('单方向检验','续训后，单独移除理论预测的有向面积','16个系数 64个系数 只移除面积 只移除其余部分 移除两者 将面积加到16',
    opts(d,'short fine no_area no_rest no_both transfer'),'种子 419',2,
    '把模型的反对称响应拆成沿有向面积的投影与其余部分。投影系数用另外 4,096 个样本估计，全程不使用终点标签拟合系数。种子 103、419、953 在续训后实现反超。',
    '16,384 个新任务。下拉菜单可切换训练种子。归一化均方误差越低越好。',digits=4)
d=read('ablate')
add('移除信号','续训后，同一网络输出的对照','16个系数 64个系数 移除变号成分 移除奇成分 移除对称成分',
    opts(d,'short long removed odd_removed sym_removed'),'种子 419',2,
    '对新增频率分别变换坐标轴的符号，再交换两个轴，可拆出与有向面积相符的输出。只移除这一成分，观察 64 系数模型的优势是否还在。',
    '16,384 个新任务。下拉菜单可切换六个训练种子。归一化均方误差越低越好。',digits=4)
v=read('holdout')
points=opts(v,'short long adjusted');points['六个模型均值']=v[['short','long','adjusted']].mean().tolist()
add('恢复信号','原始检查点，无需再训练','16个系数 64个系数 64加面积修正',points,'六个模型均值',2,
    '用前 16 个系数估计粗轨迹，把后 48 个系数形成的有向面积转到相应姿态，再加到预测上。','独立的 16,384 个任务。修正使用已知旋转规律，未读取隐藏标签。',digits=4)
t=read('target').mean();b=read('sector').mean();keys=['axial','odd','symmetric','scalar']
def fractions(x,prefix):
    a=np.array([x[prefix+k] for k in keys]);return (a*100/a.sum()).tolist()
add('信号分布','新增频率的能量占比','变号成分 奇成分 对称成分 全偶成分',{'已知任务的目标':fractions(t,'target_'),'原模型的输出':fractions(b,'v_')},'已知任务的目标',0,
    '目标中占比最大的成分在交换两个相关轴时会变号。切换到模型输出，可看到模型对新增信息的反应主要集中在哪里。','两组分别使用 8,192 个任务。各自在自身总能量内归一化。',percent=True,digits=1)
ds=pd.concat([read('long'+str(s)) for s in seeds])
points={}
for seed,v in ds.groupby('seed'):
    u=v.groupby('step').mean();points['种子 '+str(seed)]=[u.short.iloc[0],u.long.iloc[0],u.short.iloc[-1],u.long.iloc[-1]]
add('继续训练','相同更新步数下的两种分辨率','起点·16个系数 起点·64个系数 续训·16个系数 续训·64个系数',points,'种子 103',3,
    '每个分支各续训 9,600 步。六组中三组出现自然反超，另外三组仍由较短输入领先。','4,096 个测试任务。同一训练步数对应的计算量随长度而变。',digits=4)
d=read('matched')
points={f'路径 {int(r)} · 种子 {int(seed)}':v[['fine','alt','odd','sym']].mean().tolist()
        for (r,seed),v in d.groupby(['r','seed'])}
add('等幅对照','每个样本上减去等长的三个分量','原始预测 反对称方向 奇方向 对称方向',points,
    '路径 1024 · 种子 419',1,'每个分量都缩到三者里最小的范数，保留方向。部分移除与完整移除可能产生不同的排名。','每种路径长度各 8,192 个新任务。',digits=4)
d=d[d.r==1024]
add('上下文交换','交换示范后，模型预测的是哪个终点？','原示范 交换示范 交换示范和目标 无关示范',
    opts(d,'fine wrong twin unrelated'),'种子 103',2,
    '交换每对示范中的前后顺序，保留待预测的查询。若评分目标也换成顺序相反的终点，误差会回落。','8,192 个新任务，路径长度 1,024。',digits=4)
(ROOT/'findings.html').write_text((ROOT/'code'/'panel.in').read_text().replace('__DATA__',json.dumps(pages,ensure_ascii=False)))
