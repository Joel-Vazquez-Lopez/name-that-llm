import json,sys
for p in sys.argv[1:]:
    nb=json.load(open(p))
    for i,c in enumerate(nb['cells']):
        s=''.join(c['source'])
        print(f"# ---- [{i}] {c['cell_type']}"); print(s)
