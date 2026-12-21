"""Optional inference support for the released NCM checkpoints."""
from .common import logger

try:
    from models.next_concept import NextConceptTransformer
    from tokenization.cholesky_omp import BatchedCholeskyOMP
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    from utils.generation import make_token_picker
    available = True
except ImportError as error:
    logger.warning("Official NCM unavailable (%s)", error)
    available = False
