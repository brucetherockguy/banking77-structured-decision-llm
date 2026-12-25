"""Restore float32 LoRA tensors onto BF16 base weights without a BF16 round trip."""
from pathlib import Path
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

def restore(base,directory):
    path=Path(directory)
    cfg=LoraConfig.from_pretrained(str(path))
    cfg.inference_mode=True
    model=get_peft_model(base,cfg,autocast_adapter_dtype=True)
    state=load_file(str(path/'adapter_model.safetensors'))
    result=set_peft_model_state_dict(model,state)
    missing=[n for n in result.missing_keys if 'lora_' in n]
    if missing or result.unexpected_keys:
        raise ValueError(f'Adapter key mismatch: {missing} {result.unexpected_keys}')
    model.requires_grad_(False)
    return model.eval()
