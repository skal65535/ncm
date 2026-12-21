"""Public runtime classes and compatibility exports for the demo."""

from demo.variants.codec import (
    RESULT_POINTS as RESULT_POINTS,
)
from demo.variants.codec import (
    SEED_REPLICATION as SEED_REPLICATION,
)
from demo.variants.codec import (
    VARIANT_SPECS as VARIANT_SPECS,
)
from demo.variants.sudoku import (
    SUDOKU_PRESETS as SUDOKU_PRESETS,
)
from demo.variants.tinystories import (
    TS_LARGE_VARIANT_SPECS as TS_LARGE_VARIANT_SPECS,
)
from demo.variants.wmt14 import (
    WMT14_DOMAIN_SPECS as WMT14_DOMAIN_SPECS,
)
from demo.variants.wmt14 import (
    WMT14_FULL_TABLE as WMT14_FULL_TABLE,
)
from demo.variants.xsum import (
    PARETO_FRONTIER_POINTS as PARETO_FRONTIER_POINTS,
)
from demo.variants.xsum import (
    PHASE3_XSUM_SUMMARY_TABLE as PHASE3_XSUM_SUMMARY_TABLE,
)
from demo.variants.xsum import (
    XSUM_VARIANT_SPECS as XSUM_VARIANT_SPECS,
)

from .codec import (
    DemoRuntime as DemoRuntime,
)
from .codec import (
    HybridGenerator as HybridGenerator,
)
from .codec import (
    MinimalGenerator as MinimalGenerator,
)
from .codec import (
    SmallCodecLabRuntime as SmallCodecLabRuntime,
)
from .codec import (
    _BaseToyGenerator as _BaseToyGenerator,
)
from .codec import (
    _Cfg as _Cfg,
)
from .common import (
    _MPS_LOCK as _MPS_LOCK,
)
from .common import (
    CODEBOOK_V as CODEBOOK_V,
)
from .common import (
    COLLAPSE_CHAR_REP_MAX as COLLAPSE_CHAR_REP_MAX,
)
from .common import (
    COLLAPSE_ENTROPY_MIN as COLLAPSE_ENTROPY_MIN,
)
from .common import (
    COLLAPSE_WORD_REP_MAX as COLLAPSE_WORD_REP_MAX,
)
from .common import (
    CONTEXT_LEN as CONTEXT_LEN,
)
from .common import (
    DEFAULT_SCRATCH as DEFAULT_SCRATCH,
)
from .common import (
    N_EMBD as N_EMBD,
)
from .common import (
    N_HEAD as N_HEAD,
)
from .common import (
    N_LAYER as N_LAYER,
)
from .common import (
    ROOT as ROOT,
)
from .common import (
    _collapse_adjacent_tokens as _collapse_adjacent_tokens,
)
from .common import (
    _pick_demo_device as _pick_demo_device,
)
from .common import (
    _pick_penalized_tokens as _pick_penalized_tokens,
)
from .common import (
    _sample_from_logits as _sample_from_logits,
)
from .common import (
    _sentence_bleu4 as _sentence_bleu4,
)
from .common import (
    _text_metrics as _text_metrics,
)
from .common import (
    logger as logger,
)
from .sudoku import (
    SudokuRuntime as SudokuRuntime,
)
from .tinystories import (
    LargeTSRuntime as LargeTSRuntime,
)
from .wmt14 import (
    WMT14Runtime as WMT14Runtime,
)
from .xsum import (
    XSumRuntime as XSumRuntime,
)
