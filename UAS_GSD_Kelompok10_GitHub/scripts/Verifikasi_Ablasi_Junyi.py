"""Jalankan python Verifikasi_Ablasi_Junyi.py Output_Ablasi_Wikipedia_....zip

Pemeriksaan mandiri dari berkas hasil, tanpa membuka notebook atau melatih model.
Dependensi numpy, pandas, scipy dan scikit-learn. Tidak menulis ke arsip.
Hash memeriksa konsistensi internal, bukan otentikasi pihak ketiga.
"""
import argparse, zipfile, json, hashlib, io
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, balanced_accuracy_score


def equal(actual, expected, what):
    if not np.allclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f'{what} berbeda: {actual} vs {expected}')


def require(test, message):
    if not test:
        raise ValueError(message)


def check(file):
    with zipfile.ZipFile(file) as z:
        require(z.testzip() is None, 'CRC ZIP tidak sesuai')
        def obj(name):
            return json.loads(z.read(name+'.json'))
        def csv(name):
            return pd.read_csv(io.BytesIO(z.read(name+'.csv')),float_precision='round_trip')
        def sha(name):
            return hashlib.sha256(z.read(name)).hexdigest()
        h=obj('checksums')
        require(set(h)==set(z.namelist())-{'checksums.json'},'Daftar berkas tidak sesuai')
        for name,sig in h.items():
            require(sha(name)==sig, name+' tidak sesuai')
        decision=obj('keputusan_validasi')
        require(obj('segel')['sha256']==sha('keputusan_validasi.json'),'Segel tidak cocok')
        require(sha('manifest.json')==decision['config_hash'],'Manifest berbeda')
        require(sha('validasi_per_run.csv')==decision['validasi_sha256'],'Validasi berubah')
        require(sha('seleksi_validasi.csv')==decision['seleksi_sha256'],'Seleksi berubah')
        v=csv('validasi_per_run')
        cfg=obj('manifest')
        curves=obj('kurva_latih')['data']
        audit=csv('audit_sampling')
        require(len(v)==108 and v.status.eq('ok').all(), 'Audit penuh memerlukan 108 run yang berhasil')
        require(not v.duplicated(['model','seed','condition_id']).any(),'Duplikasi run')
        require(set(v.run_id)==set(curves)==set(decision['checkpoints']),'Checkpoint tidak lengkap')
        require(set(audit.seed)==set(range(6)) and audit.epoch_diaudit.eq(300).all(),'Audit tidak lengkap')
        require(audit[['overlap_bce','overlap_listwise']].eq(0).all().all(),'Ada irisan negatif')
        require(v.groupby('seed').split_hash.nunique().eq(1).all() and v.groupby('seed').schedule_hash.nunique().eq(1).all(),'Jadwal berbeda')
        for r in v.itertuples():
            a=np.array(curves[r.run_id])[:,-1]
            equal(r.AP_val,max(a),r.run_id)
            require(r.epoch_terbaik==a.argmax()+1 and r.epoch_jalan==len(a),'Checkpoint salah epoch')
        names=[c['label'] for c in cfg['protocol']['conditions']]
        require(len(names)==9 and set(names)==set(v.condition_id),'Kondisi berbeda')
        for m in ['B2','G2']:
            frame=v[v.model==m]
            t=frame.pivot(index='seed',columns='condition_id',values='AP_val')
            base=t['Tanpa Wikipedia']
            possible=[]
            for k in ['Wikipedia penuh','Cosine artikel','Nama–artikel simetris','Nama–artikel berarah','Wikipedia PCA32']:
                col=t[k]
                gain=col.mean()-base.mean()
                if gain<.005 or sum(col>base)<4 or col.std()>base.std()+.005:
                    continue
                if k in ['Cosine artikel','Nama–artikel simetris','Nama–artikel berarah']:
                    if col.mean()<=max(t['Mask artikel'].mean(),t['Pasangan nol'].mean()):
                        continue
                params=frame.loc[frame.condition_id==k,'parameter'].iloc[0]
                possible.append((-col.mean(),col.std(),params,names.index(k),k))
            choice=min(possible)[4] if possible else 'Tanpa Wikipedia'
            require(choice==decision['pilihan'][m],'Pilihan validasi keliru')
            print(m,'terpilih melalui validasi',choice)
        f=csv('hasil_ablasi_per_run')
        preds=csv('prediksi_uji')
        summary=csv('tabel_ablasi_ringkasan').set_index('Kondisi')
        delta=csv('tabel_ablasi_kontras')
        require(len(f)==108 and set(f.run_id)==set(v.run_id) and len(preds)==108*588,'Jumlah run/prediksi salah')
        require(f.waktu_uji.min()>=decision['waktu_kunci'],'Ada evaluasi sebelum kunci')
        saved=v.set_index('run_id')
        reports=preds.groupby('run_id')
        for seed,block in preds.groupby('seed'):
            require(block.groupby(['source','target','label']).size().eq(18).all(),'Kandidat antar kondisi berbeda')
        for r in f.itertuples():
            equal(r.threshold,saved.at[r.run_id,'threshold'],'Ambang')
            equal(r.AP_val,saved.at[r.run_id,'AP_val'],'AP validasi')
            require(r.terpilih==(decision['pilihan'][r.model]==r.condition_id),'Penanda seleksi salah')
            g=reports.get_group(r.run_id)
            require(len(g)==588 and g.label.sum()==98 and not g.duplicated(['source','target']).any(),'Kandidat tidak sah')
            y=g.label.to_numpy()
            score=g.score.to_numpy()
            seq=np.argsort(-score,kind='stable')
            # AP bertangga, kelompokkan semua skor yang seri pada ambang yang sama.
            ends=np.r_[np.flatnonzero(np.diff(score[seq])),len(y)-1]
            tp=np.cumsum(y[seq])[ends]
            ap=np.dot(np.diff(np.r_[0,tp]),tp/(ends+1))/98
            auc=(rankdata(score)[y==1].sum()-98*99/2)/(98*490)
            equal(ap,r.AP_uji,'AP')
            equal(auc,r.AUC_uji,'ROC-AUC')
            pred=score>=r.threshold
            for metric,fn in [('Precision',precision_score),('Recall',recall_score),('F1',f1_score),
                              ('Accuracy',accuracy_score),('BalAcc',balanced_accuracy_score)]:
                equal(fn(y,pred),getattr(r,metric+'_uji'),metric)
            q=g[g.direction_ok]
            require(q.label.eq(1).all() and len(q)==r.n_dir_uji,'Penyebut arah salah')
            equal((np.sign(q.score-q.reverse_score).mean()+1)/2,r.DirAcc_uji,'Arah')
        for (m,k),g in f.groupby(['model','condition_id']):
            for metric in ['AP_val','AP_uji','AUC_uji','DirAcc_uji']:
                equal(g[metric].mean(),summary.at[k,metric+'_'+m],'Rata-rata')
                equal(g[metric].std(),summary.at[k,metric+'_SD_'+m],'SD')
        for r in delta.itertuples():
            p=f[f.model==r.model].pivot(index='seed',columns='condition_id',values=r.metrik)
            diff=p[r.kondisi]-p[r.pembanding]
            equal(diff.mean(),r.delta_mean,'Delta')
            equal(diff.median(),r.delta_median,'Median')
            equal(sum(diff>0),r.menang,'Jumlah menang')
            equal(diff.values,[getattr(r,'delta_seed_'+str(i)) for i in range(6)],'Selisih berpasangan')
        print('LULUS • 108 run, 63.504 skor, keputusan, kurva, ringkasan dan delta konsisten.')
        print('Batas audit: prediksi validasi, bobot dan riwayat kandidat tiap epoch tidak tersimpan di ZIP.')
        print('Untuk membuktikan ulang sampler, rekonstruksi jadwal dari notebook dan input asli.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip')
    check(parser.parse_args().zip)
