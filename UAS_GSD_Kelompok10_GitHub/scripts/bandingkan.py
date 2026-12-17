"""Jalankan dari direktori utama repo dengan python scripts/bandingkan.py."""
import zipfile
from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(next((root/'results').glob('Output*.zip'))) as z:
    def read(name):
        return pd.read_csv(z.open(name+'.csv'))
    d=read('hasil_ablasi_per_run')
    p=read('prediksi_uji').drop_duplicates(['seed','source','target'])
    area=read('indeks_simpul').set_index('idx').name.map(read('audit_pemetaan').set_index('name').area)
assert len(p)==588*6 and area.notna().all()
u,v=p.source.map(area),p.target.map(area)
p['same_area']=((u==v)&(u!='lainnya')).astype(int)
print(p.groupby('label').same_area.mean())
print('AP area',sum(average_precision_score(g.label,g.same_area) for _,g in p.groupby('seed'))/6)
for label,x in [('Kontrol',d[d.condition_id=='Tanpa Wikipedia']),('Semua kondisi',d)]:
    for k in ('AP_uji','DirAcc_uji'):
        m=x.groupby(['seed','model'])[k].mean().unstack()
        print(label,k,'delta G2-B2',(m.G2-m.B2).mean(),'p t',ttest_rel(m.G2,m.B2).pvalue,'p Wilcoxon',wilcoxon(m.G2,m.B2).pvalue)
