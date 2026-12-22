# -*- coding: utf-8 -*-
"""2( fig1_factors.pdf, fig:factors): (c) centre tails, , , , p . 
 ../figure/fig_merge.py 1 , ; HML , results/fix_2026-12-22/. 
 centre, tails 0(fig_merge.py 17 ), old, . : python -B fs_fig1.py
 : python -B fs_fig1.py old old ( old _ ), 12-22 , 04_draft/figures/fig1_factors.pdf , ."""
import sys, os, json, builtins, io
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'; DUET = os.path.dirname(os.path.dirname(C)) + '/first_round'
sys.path.insert(0, C + '/figure'); import style; style.OUT = O
src = open(C + '/figure/fig_merge.py', encoding='utf-8').read(); a = src.index('import sys, json'); b = src.index('# ---------- 2 ----------'); code = src[a:b].replace('from style import *', 'from style import *; import style; OUT = style.OUT')
new = json.load(open(O + 'fs_hml_refit.json', encoding='utf-8'))['converged_total_centre_tail']; real = json.load; mode = sys.argv[1] if len(sys.argv) > 1 else 'new'
def load(f, *k, **kw):
    d = real(f, *k, **kw)
    if mode == 'new' and str(getattr(f, 'name', '')).endswith('emp_i12_final_HML.json'): m = d['models']['normal']; m['KL_med_q25_q75'][0], m['KL_center'][0], m['KL_tail'][0] = new
    return d
json.load = load; sys.argv = ['fig_merge.py', DUET]; exec(compile(code.replace("'fig1_factors_TS'", "'fig1_factors'" if mode == 'new' else "'fig1_factors_old _ '").replace("'fig1_TS_data.json'", "'fig1_factors_data.json'" if mode == 'new' else "'fig1_factors_old _ .json'"), 'fig_merge.py', 'exec'), {'__name__': 'fig'})
