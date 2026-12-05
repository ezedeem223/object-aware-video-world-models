"""Prospective reducer-visible C4 forward wrapper, not an execution command.

Factory/calls require the separate neural execution authority at the caller.
The source-only grant cannot run this module. No real numerical test or fit
has been executed merely by preparing these definitions.
"""


def build_envelope(dynamics, codec, *, meter, lookup, deterministic_reference=False):
    from torch import nn
    from .differentiable import run_pair
    from .objectives import auxiliary_objective, base_objective
    if sum(p.numel() for p in dynamics.parameters()) != 937221:
        raise ValueError("Full unchanged dynamics capacity")
    if any(not p.requires_grad for p in dynamics.parameters()):
        raise ValueError("Every original dynamics parameter remains trainable")
    if codec.training or any(p.requires_grad or p.grad is not None for p in codec.parameters()):
        raise ValueError("Qualified frozen R4 remains eval and has no parameter gradients")

    class Envelope(nn.Module):
        def __init__(self):
            super().__init__()
            self.dynamics = dynamics
            self.codec = codec
            self.register_buffer('fixed_inverse_table', lookup, persistent=False)
            self.meter = meter
            self.deterministic_reference = bool(deterministic_reference)

        def train(self, mode=True):
            super().train(mode)
            self.codec.eval()
            if self.deterministic_reference:
                self.dynamics.eval()
            return self

        def forward(self, ordinary, *, object_cells, object_eligible,
                    native_frames, object_frames, paired=None):
            if not self.training or self.dynamics.training == self.deterministic_reference:
                raise ValueError("Base .1 training dropout; only the separately priced reference uses deterministic eval")
            self.meter.reserve('ordinary_outer_forwards')
            outputs = self.dynamics(ordinary['tokens'], ordinary['actions'], ordinary['valid'])
            base = base_objective(outputs, ordinary, object_cells, object_eligible,
                native_frames=native_frames, object_frames=object_frames)
            result = dict(loss=base['loss'], base=base, auxiliary=None)
            if paired is not None:
                # This call is INSIDE the second outer DDP forward. Inner
                # variable-h calls are local and use the same shared weights.
                generated = run_pair(self.dynamics, self.codec, paired['observed_ids'],
                    paired['historical_actions'], paired['action_driver'],
                    meter=self.meter, lookup=self.fixed_inverse_table)
                aux = auxiliary_objective(generated, paired['source'],
                    global_pairs=paired['global_pairs'])
                result['loss'] = result['loss']+2.*aux['loss']
                result['auxiliary'] = aux
                # Already-computed outputs can be observed by the one priced
                # affected numerical fixture. No second trajectory is run.
                result['paired_generated'] = generated
            return result

    return Envelope()
