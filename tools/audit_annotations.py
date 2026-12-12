"""Audit upstream notebook dependencies and public annotation availability.
Does not claim reproduced labels or publish any data."""
import json, urllib.request, pathlib, re
ROOT=pathlib.Path("audit"); ROOT.mkdir(exist_ok=True)
REV="a565f4a44012db9f6a7dfa8a8794eb49bb6b4633"
BASE="https://raw.githubusercontent.com/djottenheimer/VP-RNA/"+REV+"/"
result={}
for name in ("ppVPmouse","ppVPNACrat"):
    path="pre-processing/"+name+".ipynb"
    with urllib.request.urlopen(BASE+path,timeout=120) as r: nb=json.load(r)
    code="\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    (ROOT/(name+".py")).write_text(code)
    result[name]={"source":BASE+path,"external_inputs":[l.strip() for l in code.splitlines() if any(k in l for k in ("read_csv","read_table","read_h5ad","read_10x_h5","biomart","mmc.csv"))],"qc_and_mapping":[l.strip() for l in code.splitlines() if any(k in l.lower() for k in ("filter_cells","pct_counts","solo","scvi","mmcdata","leiden","highly_variable","predict("))]}
url="https://api.github.com/repos/djottenheimer/VP-RNA/git/trees/"+REV+"?recursive=1"
with urllib.request.urlopen(url,timeout=120) as r: files=json.load(r)
result["upstream_data_files"]=[x["path"] for x in files["tree"] if re.search(r"\.(csv|tsv|h5ad|rds|parquet|xlsx|zip)$",x["path"],re.I)]
result["annotation_status"]="Unverified: notebook code is not equivalent to a published per-cell annotation table."
(ROOT/"annotation-audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
