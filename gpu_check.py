"""Verify adapter training, checkpoint reload and batch scoring on synthetic tiny Qwen3."""
import tempfile
import torch
from peft import LoraConfig,get_peft_model,PeftModel
from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
from decision import *
from adapters import restore
import argparse
def main(tokenizer):
    torch.manual_seed(77)
    tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
    cfg=Qwen3Config(vocab_size=151936,hidden_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=16,intermediate_size=128,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,tie_word_embeddings=True)
    codec=Codec(tok,'C17')
    d=torch.tensor(codec.digits,device='cuda')
    samples=random.Random(33).sample(dataset()['train'],8)
    x,m,y=batch(codec.encode(samples),tok.pad_token_id,'cuda')
    with tempfile.TemporaryDirectory() as tmp:
        Qwen3ForCausalLM(cfg).save_pretrained(tmp)
        def load():
            return Qwen3ForCausalLM.from_pretrained(tmp,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
        model=load()
        conf=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
             target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj'])
        model=get_peft_model(model,conf)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,fused=True)
        base=predict(model.eval(),x,m,d)['tree']
        for method in ('SFT','Tree'):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=train_loss(model.train(),x,m,y,d,tok.eos_token_id,method)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            assert norm>0
            optimizer.step()
            print(method,'loss',loss.item(),'grad norm',norm.item())
        score=predict(model.eval(),x,m,d)['tree']
        assert not torch.allclose(score,base)
        model.save_pretrained(tmp+'/adapter')
        restored=restore(load(),tmp+'/adapter')
        for k, v in model.named_parameters():
            torch.testing.assert_close(v,restored.get_parameter(k),rtol=0,atol=0)
        for k,v in model.named_buffers():
            torch.testing.assert_close(v,restored.get_buffer(k),rtol=0,atol=0)
        other=predict(restored.eval(),x,m,d)['tree']
        torch.testing.assert_close(score,other,atol=1e-5,rtol=1e-5)
        print('GPU_ADAPTER_CHECK_OK max reload diff', (score-other).abs().max().item())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--tokenizer',default='models/Qwen3-1.7B')
    main(a.parse_args().tokenizer)
