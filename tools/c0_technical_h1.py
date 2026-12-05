"""One CPU compatibility request from a trusted C0 checkpoint and synthetic IDs.

This does not score video quality, use game observations or train a model.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True,help='Trusted owner-provided C0 checkpoint; not bundled')
    parser.add_argument('--sha256',required=True,help='Expected trusted checkpoint identity')
    parser.add_argument('--output',type=Path,required=True,help='New private output directory')
    args=parser.parse_args()
    if len(args.sha256)!=64 or digest(args.checkpoint)!=args.sha256:raise ValueError('Checkpoint SHA-256 mismatch')
    args.output.mkdir(parents=True,exist_ok=False)
    def audit(event,values):
        if event.startswith('socket.'):raise PermissionError('CPU compatibility request is offline')
        if event=='open' and isinstance(values[0],(str,bytes)):
            name=str(values[0]).lower()
            if name.endswith(('.rom','.a26','.bin','.npz','.npy')):
                raise PermissionError('No ROM or scientific arrays in this compatibility request')
    sys.addaudithook(audit)
    import torch
    from pollux.phase3 import Phase3Model
    from pollux.continuous import state_hash
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if torch.cuda.is_initialized():raise RuntimeError('CPU only')
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    expected=dict(context_transitions=20,dropout=.1,encoder_channels=64,residual_blocks=1,
        token_embedding_dim=64,transformer_embed_dim=128,transformer_heads=4,transformer_layers=4,vocab_size=64)
    if saved.get('model_config')!=expected or saved.get('updates')!=8192:
        raise ValueError('This compatibility entrypoint accepts the registered C0 shape/endpoint only')
    model=Phase3Model(expected).to('cpu');model.load_state_dict(saved['model'],strict=True)
    model.eval();model.requires_grad_(False)
    before=state_hash(model.state_dict())
    assert before==state_hash(saved['model'])
    counts=dict(encoder_forwards=0,decoder_forwards=0,transformer_position_calls=0)
    def hook(key):
        def callback(*unused):counts[key]+=1
        return callback
    handles=[model.encoder.register_forward_hook(hook('encoder_forwards')),
        model.decoder.register_forward_hook(hook('decoder_forwards'))]
    original=model.transformer._forward_positions
    def forward(*args,**kw):
        counts['transformer_position_calls']+=1
        return original(*args,**kw)
    model.transformer._forward_positions=forward
    started=time.perf_counter()
    try:
        with torch.inference_mode():
            history=torch.zeros((1,5,16),dtype=torch.long)
            past_actions=torch.zeros((1,4),dtype=torch.long)
            action=torch.zeros((1,),dtype=torch.long)
            cache=model.transformer.init_cache(1,model.device,max_len=356)
            position=model.transformer.prime_cache(history,past_actions,cache,start_pos=0)
            assert position==84
            logits,tokens,hidden,end=model.transformer.generate_frame_cached(action,cache,start_pos=position,sample=False,temperature=1.)
            frame=model.decode(tokens)
        assert end==101 and tokens.shape==(1,16) and logits.shape==(1,16,64)
        assert frame.shape==(1,3,64,64) and torch.isfinite(frame).all()
        assert frame.min()>=0 and frame.max()<=1
        assert sum(p.numel() for p in model.transformer.parameters())==920005
        assert all(p.dtype==torch.float32 for p in model.parameters())
        assert counts==dict(encoder_forwards=0,decoder_forwards=1,transformer_position_calls=18)
        assert state_hash(model.state_dict())==before
        assert digest(args.checkpoint)==args.sha256
        assert not any(p.grad is not None for p in model.parameters())
    finally:
        model.transformer._forward_positions=original
        for handle in handles:handle.remove()
    elapsed=time.perf_counter()-started
    image=(frame[0].clamp(0,1).mul(255).round().to(torch.uint8).permute(1,2,0).contiguous().numpy())
    image_path=args.output/'SYNTHETIC_CONTEXT_H1_COMPATIBILITY_ONLY.ppm'
    image_path.write_bytes(b'P6\n64 64\n255\n'+image.tobytes())
    receipt=dict(status='TRAINED_C0_CPU_H1_TECHNICAL_COMPATIBILITY_PASS',checkpoint_sha256=args.sha256,
        checkpoint_immutable=True,strict_model_state_unchanged=True,model_state_sha256=before,
        model_config=expected,transformer_parameters=sum(p.numel() for p in model.transformer.parameters()),
        input='SYNTHETIC_ZERO_IDS_FIVE_FRAMES_FOUR_ACTIONS_NEXT_ACTION_ZERO',
        counts=counts,generation_requests=1,generated_frames=1,generated_IDs=16,
        observed_prime_position=position,complete_frame_end_position=end,
        native_shape=list(frame.shape),dtype=str(frame.dtype),device=str(frame.device),
        generated_ID_values=tokens.tolist(),technical_seconds=elapsed,
        image_sha256=digest(image_path),image_redistribution='WITHHOLD_PUBLIC',
        quality_score='NOT_MEASURED',performance_benchmark='NOT_ESTABLISHED_BY_ONE_REQUEST',
        optimizer_calls=0,retained_training_updates=0,GPU_calls=0,ROM_or_source_data_reads=0,
        DEV_FINAL_reads=0,independent_research_replication=False,
        runtime_versions=dict(torch=str(torch.__version__)))
    (args.output/'TECHNICAL_RESULT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))


if __name__=='__main__':main()
