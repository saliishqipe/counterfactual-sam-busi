import sys, runpy, torch, torch.nn as nn
import lesion_adapter_v2 as la
class IdModule(nn.Identity):
    def __init__(self, *a, **k): super().__init__()
la.LesionSpecializedAdapterV2 = IdModule
la.MaskRefinementHead = IdModule
DEC = 'checkpoints/decoder_only_best_Curated_BUSI_prepared.pth'
_load = torch.load
def patched(f, *a, **k):
    if isinstance(f, str) and 'lsam_v2_best' in f:
        print('[decoder-only] loading', DEC, 'instead of', f, flush=True); f = DEC
    return _load(f, *a, **k)
torch.load = patched
sys.argv = ['run_counterfactual_batch.py'] + sys.argv[1:]
runpy.run_path('run_counterfactual_batch.py', run_name='__main__')
