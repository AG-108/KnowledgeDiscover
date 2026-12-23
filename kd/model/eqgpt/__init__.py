"""
EqGPT: generative PDE-structure discovery via a GPT pretrained on a math
handbook of 221 known PDE forms, fine-tuned per target dataset using
reward signals from a sparse-regression fit over surrogate-network
derivatives.

Adapted from the original EqGPT repository (Apache License 2.0),
whose optional data subset is stored at `kd/dataset/data/eqgpt/` in this project
(the upstream implementation has been removed from that data directory):
    "PDEGPT: Learning from Math handbooks for Partial Differential
    Equation Discovery" (https://www.nature.com/articles/s41467-025-65114-2)

This subpackage covers GPT pretraining, the surrogate, reward-guided structure
search, and opt-in post-search PINN coefficient refinement (pinn.py). Historical
configurations retain the three-stage default. The fourth stage distinguishes
the paper's least squares from the official script's TLS-SVD coefficients.
"""

from .gpt import GPT, set_device
from .surrogate import NN, train_surrogate_model, random_data, generate_meta_grid
from .pretrain import pretrain_gpt
from .reward import calculate_reward, get_mask_invalid, find_min_no_repeat, sentence_to_str
from .vocab import word2id, id2word, vocab_size, get_train_dataset

__all__ = [
    "GPT", "set_device",
    "NN", "train_surrogate_model", "random_data", "generate_meta_grid",
    "pretrain_gpt",
    "calculate_reward", "get_mask_invalid", "find_min_no_repeat", "sentence_to_str",
    "word2id", "id2word", "vocab_size", "get_train_dataset",
]
