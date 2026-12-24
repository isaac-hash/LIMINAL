import json, os, urllib.request, concurrent.futures as cf
docs=[json.loads(l) for l in open('documents_test.jsonl')]
base='https://huggingface.co/datasets/DevLCodes/three-way-matching-dataset/resolve/main/'
def get(d):
    p=d['file_path']
    if os.path.exists(p) and os.path.getsize(p)==int(d['size_bytes']): return 1
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for a in range(3):
        try:
            urllib.request.urlretrieve(base+p, p+'.part'); os.replace(p+'.part', p); return 1
        except Exception as e: err=e
    print('fail',p,err); return 0
with cf.ThreadPoolExecutor(24) as ex: n=sum(ex.map(get,docs))
print('done',n,'of',len(docs))
