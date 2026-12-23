from checks import *
pages=[]
def add(tab,title,labels,points,start,focus,note,sample,**kw):
    pages.append(dict(tab=tab,title=title,labels=labels.split(),points=points,start=start,focus=focus,note=note,sample=sample,**kw))
def grid(frame,by,fmt,cols):
    return {fmt.format(int(i)):x[cols.split()].tolist() for i,x in frame.groupby(by).mean(numeric_only=True).iterrows()}
z=read('joint')
cols='raw context query both swapped counter'
points={'三次训练均值':z[cols.split()].mean().tolist(),**grid(z,'seed','种子 {}',cols)}
sample='数值为归一化矩阵均方误差，越低越好。每组在相同的 1,024 个新任务上比较。'
add('双长输入','示范和查询各 1,024 条','无修正 只调示范权重 只合并查询 两项同时用 再交换示范 同步换评分目标',points,'三次训练均值',3,
    '单用一种修正仍会失效。两项一起用后，交换示范使误差回升。把评分目标也换成对应任务，表现随之恢复。',sample)
add('示范数量','查询固定为 64 步','新示范 复制旧示范 校正示范权重 校正后交换',grid(read('context').query('n>=64'),'n','{} 条示范','raw duplicate balanced swapped'),'1024 条示范',2,
    '复制 64 条旧示范就能复现退化。每层对示范键的打分加上 log(64/n)，可以精确抵消均匀复制。',sample)
add('查询长度','示范固定为 64 条','原始查询 校正查询权重 连续归一化求和 打乱再合并 每组只取一项 每组取平均',grid(read('repair'),'r','{} 步','raw calibrated coarse shuffle sample mean'),'1024 步',2,
    '每个连续分组的和除以组长的平方根，保留顺序和波动尺度。只调权重无法恢复长查询。',sample)
z=read('confirm_report').query("seed!='conditional_se'")
z['name']=z.seed.map(lambda t:'复核组均值' if t=='mean' else '种子 '+str(t))
points={x['name']:[x['bins16'],x['cosine16'],x['cosine64']] for _,x in z.iterrows()}
add('独立复核','同一条 1,024 步轨迹', '分组 16 余弦 16 余弦 64',points,'复核组均值',1,
    '64 个余弦系数能精确恢复前 16 个。三个新种子中，使用 16 个系数的网络都取得了更低的误差。','每组 4,096 个新任务。三种输入分别适配 2,400 步，计算量随长度变化。',digits=4)
d=read('broad').groupby(['m','method','trial']).optical.mean().groupby(['m','method']).mean().unstack()
d['full']=read('broad').groupby('trial').uncompressed.mean().mean()
add('真实轨迹','BROAD 光学姿态误差','连续等分 常数和斜率 局部频谱 余弦投影 未压缩',grid(d.reset_index(),'m','每轴 {} 个系数','bins linear local8 cosine full'),'每轴 64 个系数',3,
    '所有方法保留相同的角速度总和。用压缩信号重建原时间网格，再通过旋转积分与光学姿态比较。','11 条留出记录，222 个窗口。先在每条记录内平均，再给各记录相同权重。此处使用物理积分器。',digits=2,deg=True)
(ROOT/'findings.html').write_text((ROOT/'code'/'panel.in').read_text().replace('__DATA__',json.dumps(pages,ensure_ascii=False)))
