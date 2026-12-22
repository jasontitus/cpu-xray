import sys, re, collections
sys.path.insert(0, __import__('os').path.dirname(__file__))
from stacks import load
ENC=[ # (stage, regex on any frame) in priority order
 ('In-loop filter: GDF (search+apply)', r'^gdf_'),
 ('In-loop filter: CDEF (search+apply)', r'cdef'),
 ('In-loop filter: loop restoration', r'rest_kernel|restoration|wiener|sgr|lr_|_rest_'),
 ('In-loop filter: deblock', r'dlf_|lpf|loop_filter'),
 ('In-loop filter: CCSO', r'ccso'),
 ('TPL (lookahead propagation)', r'tpl_'),
 ('Temporal filter (MCTF)', r'temporal_filter|tf_'),
 ('Motion estimation (HME/ME)', r'motion_estimation|hme|ext_all_sad|sad_loop_kernel|open_loop'),
 ('Global motion', r'global_motion|gm_'),
 ('Entropy coding / bitstream', r'entropy_coding|^write_|av2_write|pack_|od_ec_enc|bitstream'),
 ('MD: trellis/TCQ quant', r'trellis|pre_quant|update_nbr_diagonal|find_best_path|update_states|decide_states'),
 ('MD: coeff RD (optimize_txb/cost_coeffs/quant)', r'optimize_txb|cost_coeffs|optimize_fsc|quantize|av2_quant|update_coeff'),
 ('MD: fwd/inv transform', r'txfm|stxfm|fwd_|inv_'),
 ('MD: inter prediction (MC/warp/subpel)', r'convolve|warp|inter_pred|upsampled|build_inter|obmc|masked|optflow|refinemv'),
 ('MD: intra prediction', r'intra_pred|dr_prediction|intra_edge|smooth|paeth|cfl|filter_intra|mhccp'),
 ('MD: distortion (SAD/var/SSE)', r'sad|variance|sse|mse|dist_'),
 ('MD: control/search logic', r'pick_partition|md_|mode_decision|inject|search|candidate|ref_mv|setup_ref|mvp'),
]
DEC=[
 ('In-loop filter: GDF', r'^gdf_'),
 ('In-loop filter: CDEF', r'cdef'),
 ('In-loop filter: loop restoration', r'restoration|wiener|sgr|lr_|convolve_symmetric|pc_wiener'),
 ('In-loop filter: deblock', r'lpf|loop_filter|set_lpf'),
 ('In-loop filter: CCSO', r'ccso'),
 ('Entropy decode / parse', r'od_ec_dec|read_|parse_|decode_cdf|daala|av2_read'),
 ('Inter prediction (MC/warp/optflow/refinemv)', r'convolve|warp|inter_pred|subpel|build_inter|optflow|refinemv|make_inter|sad\d|mc_border|span_submv|blend|masked'),
 ('MV field / projection', r'motion_field|copy_frame_mvs|ref_mv|tmvp|mfmv'),
 ('Intra prediction', r'intra|dr_prediction|smooth|paeth|cfl'),
 ('Inverse transform + recon', r'txfm|idct|iadst|inv_'),
 ('Output (downshift/write/md5)', r'downshift|img_|md5|fwrite|write_image|MD5'),
 ('memcpy/memset/page faults', r'mem(set|move|cpy)|page|clear_page'),
]
def classify(fr, rules):
    for name, rx in rules:  # leaf-first: the innermost frames decide when they match
        r=re.compile(rx)
        if any(r.search(f) for f in fr[:3]): return name
    for name, rx in rules:
        r=re.compile(rx)
        if any(r.search(f) for f in fr): return name
    return 'other: '+fr[0]
if __name__=='__main__':
    st=load(sys.argv[1]); rules=ENC if sys.argv[2]=='enc' else DEC
    c=collections.Counter(classify(fr, rules) for fr in st)
    oth=sum(v for k,v in c.items() if k.startswith('other'))
    for k,v in sorted(((k,v) for k,v in c.items() if not k.startswith('other')), key=lambda x:-x[1]): print(f"{100*v/len(st):5.1f}%  {k}")
    print(f"{100*oth/len(st):5.1f}%  other (top: {', '.join(k[7:] for k,_ in sorted(((k,v) for k,v in c.items() if k.startswith('other')), key=lambda x:-x[1])[:6])})")
