"""Stable import paths for registry entries and existing checkpoints."""

from models.quantization.resampling import (
    _MPS_AREA_MAT_CACHE as _MPS_AREA_MAT_CACHE,
    _area_downsample_bcl as _area_downsample_bcl,
    Phi as Phi,
    PhiConvStack as PhiConvStack,
    PhiShared as PhiShared,
    PhiPartiallyShared as PhiPartiallyShared,
    PhiNonShared as PhiNonShared,
)
from models.quantization.alignment import (
    _householder_reflect as _householder_reflect,
    HouseholderAligner as HouseholderAligner,
)
from models.quantization.base import (
    _cfg_get as _cfg_get,
    _build_quant_resi as _build_quant_resi,
    _make_learned_down_l1 as _make_learned_down_l1,
    _make_learned_up_l1 as _make_learned_up_l1,
    _plan_cascade_strides as _plan_cascade_strides,
    _cascade_norm as _cascade_norm,
    _make_cascaded_down_l1 as _make_cascaded_down_l1,
    _make_cascaded_up_l1 as _make_cascaded_up_l1,
    _make_zeroinit_residual_conv as _make_zeroinit_residual_conv,
    VectorQuantizerBaseClass as VectorQuantizerBaseClass,
)
from models.quantization.residual import (
    MultiscaleResidualVectorQuantizer as MultiscaleResidualVectorQuantizer,
)
from models.quantization.cholesky import (
    MultiscaleCholeskyOMPQuantizer as MultiscaleCholeskyOMPQuantizer,
)
from models.quantization.codebooks import (
    _EmaCodebookLevel as _EmaCodebookLevel,
    _EmaGainCodebookLevel as _EmaGainCodebookLevel,
)
from models.quantization.hybrid import (
    HybridMultiscaleQuantizer as HybridMultiscaleQuantizer,
)
