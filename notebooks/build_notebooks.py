"""Builds Kaggle notebooks (.ipynb) from the tested .py sources (cells separated by '# %%')."""
import os, re, sys, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); KAG = os.path.join(HERE, '..', 'kaggle')


def from_py(src, libs=()):
    text = open(os.path.join(HERE, src), encoding='utf-8-sig').read()
    cells = []
    for block in re.split(r'^# %%', text, flags=re.M):
        if not block.strip(): continue
        if block.startswith(' [markdown]'):
            body = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in block.split('\n')[1:]).strip()
            cells.append(nbf.v4.new_markdown_cell(body))
        elif 'LIBS_PLACEHOLDER' in block:
            for name in libs:
                code = open(os.path.join(HERE, name), encoding='utf-8-sig').read()
                cells.append(nbf.v4.new_code_cell(f'%%writefile notebooks/{name}\n' + code))
        else:
            cells.append(nbf.v4.new_code_cell(block.strip('\n')))
    return cells


def write(cells, folder, name):
    nb = nbf.v4.new_notebook(); nb['cells'] = cells
    nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    os.makedirs(os.path.join(KAG, folder), exist_ok=True)
    nbf.write(nb, os.path.join(KAG, folder, name)); print('written', folder, name)


which = sys.argv[1:] or ['gpu']
if 'gpu' in which:
    write(from_py('cgm_gpu.py', ['cgm_lib.py', 'cgm_mem.py', 'cgm_lstm.py', 'cgm_tsfm.py', 'cgm_metrics.py']), 'nb_gpu', 'cgm-02-gpu-comparators.ipynb')
