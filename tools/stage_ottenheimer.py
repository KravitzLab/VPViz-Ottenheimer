"""Stage GSE262729 original cell-called VP count matrices, no inferred labels.

Run from repository root. No publication. Rat NAc libraries are excluded.
The authors' later QC, doublet rejection, and MapMyCells assignments are
not asserted to have been reproduced by this stage.
"""
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, unquote
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

ROOT = Path('staging/ottenheimer')
ROOT.mkdir(parents=True, exist_ok=True)
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE262nnn/GSE262729/'
SAMPLES = {
    'GSM8174620': ('mouse', 'HS', 'High-fat diet', 2, 'mouse-HS', 'VP mouse, high-fat diet, 2 weeks'),
    'GSM8174621': ('mouse', 'CS', 'Standard chow', 2, 'mouse-CS', 'VP mouse, control diet, 2 weeks'),
    'GSM8174622': ('mouse', 'HL', 'High-fat diet', 5, 'mouse-HL', 'VP mouse, high-fat diet, 5 weeks'),
    'GSM8174623': ('mouse', 'CL', 'Matched control diet', 5, 'mouse-CL', 'VP mouse, matched diet, 5 weeks'),
    'GSM8174624': ('rat', 'V1', 'Standard chow', None, 'rat-VP-pooled', 'VP rat, batch 1'),
    'GSM8174625': ('rat', 'V2', 'Standard chow', None, 'rat-VP-pooled', 'VP rat, batch 2'),
}
EXCLUDED = {'GSM8174626','GSM8174627'}
def download(url, path):
    if not path.exists():
        with urllib.request.urlopen(url,timeout=120) as r, path.with_suffix(path.suffix+'.tmp').open('wb') as f:
            while chunk := r.read(1024*1024):
                f.write(chunk)
        path.with_suffix(path.suffix+'.tmp').replace(path)
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()

def records(soft):
    result = {}
    current = None
    for line in soft.splitlines():
        if line.startswith('^SAMPLE = '):
            current = line.split(' = ',1)[1]
            result[current] = {}
        elif current and line.startswith('!Sample_') and ' = ' in line:
            k,v = line.split(' = ',1)
            result[current].setdefault(k,[]).append(v)
        elif line.startswith('^'):
            current = None
    return result

def https(url):
    u = urlsplit(url)
    assert u.hostname=='ftp.ncbi.nlm.nih.gov', f'Unexpected source host {url}'
    return urlunsplit(('https',u.netloc,u.path,u.query,u.fragment))

def strings(x):
    return np.asarray(x).astype(str)

def read10x(path):
    with h5py.File(path,'r') as f:
        g=f['matrix']; shape=tuple(map(int,g['shape'][:]))
        features=g['features']
        ids=strings(features['id'][:]); symbols=strings(features['name'][:]); types=strings(features['feature_type'][:])
        assert len(ids)==len(symbols)==shape[0] and len(set(ids))==len(ids)
        assert np.all(types=='Gene Expression'), 'Unexpected feature type; inspect rather than drop counts'
        barcodes=strings(g['barcodes'][:])
        assert len(barcodes)==shape[1] and len(set(barcodes))==len(barcodes)
        data=g['data'][:]
        assert np.issubdtype(data.dtype,np.integer) and np.all(data>=0)
        x=sp.csc_matrix((data,g['indices'][:],g['indptr'][:]),shape=shape).T.tocsr()
        x.sum_duplicates();x.eliminate_zeros();x.sort_indices()
        assert x.nnz==len(x.data) and np.all(x.data>0)
        return x,ids,symbols,barcodes

def main():
    softfile=ROOT/'GSE262729_family.soft.gz'
    softsha=download(BASE+'soft/GSE262729_family.soft.gz',softfile)
    soft=gzip.decompress(softfile.read_bytes()).decode()
    (ROOT/'GSE262729_family.soft').write_text(soft)
    rec=records(soft)
    assert set(rec)==set(SAMPLES)|EXCLUDED, f'Unexpected sample set: {set(rec)}'
    audit={'source':'GSE262729','soft_sha256':softsha,'study':'Ottenheimer 2025','annotation_status':'Original cell-called barcodes only; published QC/MapMyCells labels not available in these count matrices','excluded_samples':sorted(EXCLUDED),'samples':{},'species':{}}
    # Capture complete series/sample file inventory, including any annotation files.
    audit['supplementary_inventory']=[line for line in soft.splitlines() if 'supplementary_file' in line]
    for species in ('mouse','rat'):
        matrices=[]; obs=[]; gene_ids=None; gene_symbols=None
        for gsm,(sp_name,short,diet,weeks,pool,title) in SAMPLES.items():
            if sp_name!=species: continue
            meta=rec[gsm]
            assert meta['!Sample_title']==[title], (gsm,meta['!Sample_title'])
            assert meta['!Sample_organism_ch1']==['Mus musculus' if species=='mouse' else 'Rattus norvegicus']
            assert any('ventral pallidum' in s.lower() for s in meta['!Sample_source_name_ch1'])
            links=[x for k,vs in meta.items() if k.startswith('!Sample_supplementary_file') for x in vs if urlsplit(x).path.lower().endswith('.h5')]
            assert len(links)==1,(gsm,links)
            url=https(links[0]); name=Path(unquote(urlsplit(url).path)).name
            path=ROOT/name; sha=download(url,path)
            x,ids,symbols,barcodes=read10x(path)
            if gene_ids is None: gene_ids=ids;gene_symbols=symbols
            else:
                index=pd.Index(ids).get_indexer(gene_ids)
                assert len(ids)==len(gene_ids) and (index>=0).all()
                assert np.array_equal(symbols[index],gene_symbols)
                x=x[:,index].tocsr()
            totals=np.asarray(x.sum(axis=1,dtype=np.int64)).ravel()
            mt=np.char.startswith(np.char.lower(gene_symbols),'mt-')
            mt_pct=100*np.asarray(x[:,mt].sum(axis=1,dtype=np.int64)).ravel()/np.maximum(totals,1)
            candidate=(totals>=1000)&(totals<=(20000 if species=='mouse' else 40000))&(mt_pct<10)
            # These flags do not include the paper's ribosomal or SOLO doublet filters.
            frame=pd.DataFrame({'barcode':barcodes,'sample':short,'geo_sample':gsm,'study':'Ottenheimer 2025','species':species,'region':'VP','diet':diet,'diet_weeks':np.nan if weeks is None else weeks,'pool_id':pool,'sex':'mixed pooled; individual sex unknown','library_umis':totals,'mitochondrial_pct':mt_pct,'candidate_count_mt_qc':candidate},index=pd.Index([short+':'+b for b in barcodes],name='cell_id'))
            obs.append(frame);matrices.append(x)
            audit['samples'][gsm]={'species':species,'condition':diet,'weeks':weeks,'pool_id':pool,'source':url,'sha256':sha,'barcodes':len(barcodes),'genes':len(ids),'raw_umis':int(totals.sum()),'candidate_count_mt_qc':int(candidate.sum())}
            print(gsm,audit['samples'][gsm],flush=True)
        allx=sp.vstack(matrices,format='csr');allobs=pd.concat(obs)
        assert allobs.index.is_unique
        assert np.array_equal(np.asarray(allx.sum(axis=1,dtype=np.int64)).ravel(),allobs.library_umis.to_numpy())
        var=pd.DataFrame({'gene_symbol':gene_symbols},index=pd.Index(gene_ids,name='gene_id'))
        a=ad.AnnData(X=allx,obs=allobs,var=var)
        a.uns['source']='GSE262729'
        a.uns['annotation_status']=audit['annotation_status']
        out=ROOT/(species+'-cell-called-raw.h5ad')
        a.write_h5ad(out,compression='gzip')
        check=ad.read_h5ad(out)
        assert np.array_equal(check.obs_names,a.obs_names) and np.array_equal(check.var_names,a.var_names)
        assert (check.X!=a.X).nnz==0
        audit['species'][species]={'barcodes':a.n_obs,'genes':a.n_vars,'raw_umis':int(allobs.library_umis.sum()),'count_mt_qc_candidates':int(allobs.candidate_count_mt_qc.sum()),'pooled_units':int(allobs.pool_id.nunique()),'libraries':int(allobs['sample'].nunique()),'raw_roundtrip_verified':True}
        print(species,audit['species'][species],flush=True)
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':
    main()
