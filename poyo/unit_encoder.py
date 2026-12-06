"""Replace POYO's unit lookup table with an encoder of unit features.

POYO uses ``model.unit_emb`` in three ways: ``tokenizer(unit_ids)`` maps unit ids
to global indices, ``is_lazy()`` checks that it is ready, and calling it on the
indices returns one embedding per spike. UnitFeatureEncoder keeps the same
interface, but computes each embedding from the unit's features (unit_features.py)
with a small MLP instead of looking it up, so POYO itself is unchanged.

Usage (after ``model.init_vocabs(dataset)``):
    model.unit_emb = UnitFeatureEncoder.from_model(model, dataset)
"""

from collections import OrderedDict

import torch
from hydra.utils import instantiate
from torch import nn

from poyo.unit_features import NUM_ANATOMY_FEATURES, build_feature_table


class UnitFeatureEncoder(nn.Module):
    """MLP on per-unit features.

    If anatomy is on, the last NUM_ANATOMY_FEATURES feature columns are x, y, z in mm.
    During training each unit's position is shifted by Gaussian noise with std
    coord_jitter_um (one shift per unit per forward pass), so the MLP learns a
    smooth function of location instead of using the exact position as a unit ID.
    """

    def __init__(self, vocab, features, dim, hidden_dim=128, anatomy=False, coord_jitter_um=0.0, layer_norm=True):
        super().__init__()
        self.vocab = OrderedDict(vocab)
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32))
        self.num_coords = NUM_ANATOMY_FEATURES if anatomy else 0
        self.coord_jitter_mm = coord_jitter_um / 1e3
        if layer_norm:
            self.mlp = nn.Sequential(
                nn.Linear(self.features.shape[1], hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
                nn.LayerNorm(dim)
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.features.shape[1], hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
            )

    @classmethod
    def from_model(cls, model, dataset, split_id, session_time, hidden_dim=128, population=True, waveforms=True, anatomy=False, 
                    coord_jitter_um=0.0,):
        """Build from a POYO whose vocabularies were initialized on `dataset`."""
        vocab = model.unit_emb.vocab
        features = build_feature_table(dataset, vocab, split_id, session_time, coupling=population, waveforms=waveforms, anatomy=anatomy)
        return cls(vocab, features, model.unit_emb.embedding_dim, hidden_dim, anatomy, coord_jitter_um)

    def tokenizer(self, words):
        if isinstance(words, str):
            return self.vocab[words]
        return [self.vocab[w] for w in words]

    def is_lazy(self):
        return False

    def forward(self, input):
        x = self.features[input]
        if self.training and self.num_coords and self.coord_jitter_mm > 0:
            # one random shift per unit, shared by all of that unit's spikes
            shift = torch.randn(len(self.features), self.num_coords, device=x.device)
            x = torch.cat([x[..., : -self.num_coords],
                           x[..., -self.num_coords :] + self.coord_jitter_mm * shift[input]], -1)
        return self.mlp(x)


def load_with_encoder(model_cfg, checkpoint, dataset, hidden_dim=128, anatomy=False,
                      layer_norm=None):
    """Load a checkpoint trained with UnitFeatureEncoder.

    POYO.load_pretrained cannot do this: it rebuilds the lookup table, which has
    different weights. The vocabularies are rebuilt from `dataset`, so it must
    hold the same recordings as during training.

    The feature table is NOT recomputed: the checkpoint holds it (buffer unit_emb.features),
    so evaluation uses exactly the training-time features and z-score statistics.
    layer_norm=None detects from the checkpoint whether the encoder had an output LayerNorm.
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    model = instantiate(model_cfg, dim_out=state_dict["readout.weight"].size(0))
    model.init_vocabs(dataset)

    features = state_dict["unit_emb.features"]
    if features.shape[0] != len(model.unit_emb.vocab):
        raise ValueError(f"checkpoint has {features.shape[0]} unit rows but the dataset's vocab has "
                         f"{len(model.unit_emb.vocab)}; use the same recordings as in training")
    if layer_norm is None:
        layer_norm = "unit_emb.mlp.3.weight" in state_dict
    model.unit_emb = UnitFeatureEncoder(model.unit_emb.vocab, torch.zeros_like(features),
                                        model.unit_emb.embedding_dim, hidden_dim, anatomy,
                                        layer_norm=layer_norm)
    model.load_state_dict(state_dict)  # fills the feature table and the MLP weights
    return model
