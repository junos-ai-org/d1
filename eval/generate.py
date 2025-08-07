import torch, random
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
import torch.distributed as dist
import torch, random
import numpy as np
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import math
import torch
import numpy as np
import torch.nn.functional as F
import os
from transformers import AutoTokenizer, AutoModel
from model.modeling_llada import LLaDAModelLM
import numpy as np
import torch.nn.functional as F



tokenizer = AutoTokenizer.from_pretrained('/home/work/jihoon_wombat_storage/MODELS/LLaDA-8B-Instruct', trust_remote_code=False)


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


@ torch.no_grad()
def generate(model, prompt, tokenizer, steps=128, gen_length=128, block_length=128, temperature=0., cfg_scale=0.0,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''
    B = prompt.shape[0]
    L = prompt.shape[1]
    x = torch.full((B, L + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :L] = prompt.clone()

    # x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    # x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0
            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, i] if threshold is None else None, threshold)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)
            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break
    return x, nfe


@ torch.no_grad()
def generate_with_prefix_cache(model, prompt, tokenizer, steps=128, gen_length=128, block_length=128, temperature=0., cfg_scale=0.0,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''

    B = prompt.shape[0]
    L = prompt.shape[1]
    x = torch.full((B, L + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :L] = prompt.clone()

    # x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    # x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
            
    for num_block in range(num_blocks):
        current_block_start = prompt.shape[1] + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        output = model(x, use_cache=True)
        past_key_values = output.past_key_values

        mask_index = (x == mask_id)
        mask_index[:, current_block_end:] = 0
        if factor is None:
            x0, transfer_index = get_transfer_index(output.logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, 0] if threshold is None else None, threshold)
        else:
            x0, transfer_index = get_transfer_index_dynamic(output.logits, temperature, remasking, mask_index, x, None, factor)
        x[transfer_index] = x0[transfer_index]

        new_past_key_values = []
        for i in range(len(past_key_values)):
            new_past_key_values.append(())
            for j in range(len(past_key_values[i])):
                new_past_key_values[i] += (past_key_values[i][j][:, :, :current_block_start],)
        
        past_key_values = new_past_key_values
        nfe += 1
        
        i = 1
        while True:
            if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
                break
            nfe += 1
            mask_index = (x[:, current_block_start:] == mask_id)
            mask_index[:, block_length:] = 0

            logits = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], num_transfer_tokens[:, i] if threshold is None else None, threshold)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], None, factor)
            x[:, current_block_start:][transfer_index] = x0[transfer_index]
            
            i += 1


    return x, nfe


@torch.no_grad()
def generate_with_dual_cache(model, prompt, tokenizer, steps=128, gen_length=128, block_length=128, temperature=0.,
                              cfg_scale=0.0, remasking='low_confidence', mask_id=126336,
                              threshold=None, factor=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The token id of [MASK] is 126336.
    '''

    B = prompt.shape[0]
    L = prompt.shape[1]
    x = torch.full((B, L + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :L] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    for num_block in range(num_blocks):
        current_block_start = L + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        # Initial forward
        output = model(x, use_cache=True)
        past_key_values = output.past_key_values

        # Step 1: First transfer
        mask_index = (x == mask_id)
        mask_index[:, current_block_end:] = 0

        if factor is None:
            x0, transfer_index = get_transfer_index(output.logits, temperature, remasking, mask_index, x,
                                                    num_transfer_tokens[:, 0] if threshold is None else None, threshold)
        else:
            x0, transfer_index = get_transfer_index_dynamic(output.logits, temperature, remasking, mask_index, x,
                                                            None, factor)
        x[transfer_index] = x0[transfer_index]
        nfe += 1

        # Prune cache up to current block
        new_past_key_values = []
        for i in range(len(past_key_values)):
            new_past_key_values.append(())
            for j in range(len(past_key_values[i])):
                new_past_key_values[i] += (past_key_values[i][j][:, :, :current_block_start],)
        past_key_values = new_past_key_values

        # Iterative refinement
        i = 1
        while True:
            if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
                break
            nfe += 1

            mask_index = (x[:, current_block_start:] == mask_id)
            mask_index[:, block_length:] = 0

            logits = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True).logits

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking,
                    mask_index,
                    x[:, current_block_start:],
                    num_transfer_tokens[:, i] if i < num_transfer_tokens.shape[1] else None,
                    threshold
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(
                    logits, temperature, remasking,
                    mask_index,
                    x[:, current_block_start:],
                    None,
                    factor
                )
            x[:, current_block_start:][transfer_index] = x0[transfer_index]
            i += 1

    return x, nfe



def get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens, threshold=None):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.squeeze(
            torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    if threshold is not None:
        num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    for j in range(confidence.shape[0]):
        _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j])
        transfer_index[j, select_index] = True
        # print(confidence.shape[0], len(select_index))
        if threshold is not None:
            for k in range(1, num_transfer_tokens[j]):
                if confidence[j, select_index[k]] < threshold:
                    transfer_index[j, select_index[k]] = False
    return x0, transfer_index

def get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, num_transfer_tokens, factor=1):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)  # b, l

    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # b, l
    elif remasking == 'random':
        x0_p = torch.rand(x0.shape, device=x0.device)
    else:
        raise NotImplementedError(remasking)

    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)
    transfer_index = torch.zeros_like(x0, dtype=torch.bool)

    for j in range(confidence.shape[0]):
        num_to_transfer = mask_index[j].sum().item()
        if num_to_transfer == 0:
            continue

        ns = list(range(1, num_to_transfer + 1))
        es = [factor / (n + 1) for n in ns]
        threshs = [1 - e for e in es]
        threshs[0] = -1

        sorted_conf = torch.sort(confidence[j][mask_index[j]], descending=True)[0]

        top_i = len(threshs)  # fallback
        for i in range(len(threshs)):
            if sorted_conf[i] < threshs[i]:
                top_i = i
                break
        if top_i == 0:
            top_i = 1  # always transfer at least 1 token

        _, select_index = torch.topk(confidence[j], k=top_i)
        # print(confidence.shape[0], len(select_index))
        transfer_index[j, select_index] = True

    return x0, transfer_index


@torch.no_grad()
def generate_llada(model, prompt, tokenizer, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    """
    Batched version of generate(). Supports arbitrary batch sizes.

    Args:
        model: Mask predictor.
        prompt: Tensor of shape (B, L).
        steps: Sampling steps.
        gen_length: Generated answer length.
        block_length: Block length.
        temperature: Sampling temperature.
        cfg_scale: Classifier-free guidance scale.
        remasking: Remasking strategy.
        mask_id: [MASK] token ID.
    """
    B, L = prompt.shape  # batch size, prompt length
    x = torch.full((B, L + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :L] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_start = L + num_block * block_length
        block_end = L + (num_block + 1) * block_length

        block_mask_index = (x[:, block_start:block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)

            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            elif remasking == 'low_confidence_w_rescoring':
                p = F.softmax(logits, dim=-1)
                x0_p_all = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                x0_p = x0_p_all
            elif remasking == 'bernoulli_scaled':
                p_dist = F.softmax(logits, dim=-1)
                conf = torch.gather(p_dist, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                scale = (steps - i) / float(steps)
                prob = (1.0 - conf) * scale
                bern_mask = torch.bernoulli(prob).bool()
                block_mask = torch.zeros_like(bern_mask)
                block_mask[:, block_start:block_end] = 1
                bern_mask &= block_mask.bool()
                x = torch.where(bern_mask, x0, x)
                continue
            elif remasking == 'random':
                x0_p = torch.rand_like(x0, dtype=torch.float)
            elif remasking == 'gaussian':
                x0_p = standard_normal_cdf(torch.randn_like(x0, dtype=torch.float))
            elif remasking == 'beta':
                alpha, beta_param = 0.9, 3.5
                beta_dist = torch.distributions.Beta(alpha, beta_param)
                x0_p = beta_dist.sample((B, x0.shape[1])).to(x0.device)
            elif remasking == 'chi_squared':
                df = 6
                chi_dist = torch.distributions.Chi2(df=df)
                x0_p = chi_dist.sample((B, x0.shape[1])).to(x0.device)
                x0_p = 1. - x0_p / (x0_p.max(dim=-1, keepdim=True).values + 1e-6)
            else:
                raise NotImplementedError(remasking)

            # Mask everything beyond current block
            x0_p[:, block_end:] = -np.inf
            x0 = torch.where(mask_index, x0, x)

            if remasking == 'low_confidence_w_rescoring':
                min_conf_threshold = 0.15
                confidence_mask = (x0_p < min_conf_threshold)
                confidence = torch.where(confidence_mask, x0_p, torch.tensor(-np.inf, device=x0.device))
            else:
                confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(B):
                valid_token_count = (confidence[j] != -np.inf).sum().item()
                k = min(num_transfer_tokens[j, i].item(), valid_token_count)
                if k > 0:
                    _, select_index = torch.topk(confidence[j], k=k)
                    transfer_index[j, select_index] = True
                else:
                    fallback_mask = mask_index[j].nonzero(as_tuple=False).squeeze(-1)
                    if fallback_mask.numel() > 0:
                        rand_select = fallback_mask[torch.randint(0, fallback_mask.numel(), (1,))]
                        transfer_index[j, rand_select] = True

            x[transfer_index] = x0[transfer_index]

            ###############
            # decoded = tokenizer.batch_decode(x[:, L:], skip_special_tokens=False)
            # for b in range(B):
            #     masked = decoded[b].replace("<|mdm_mask|>", "🟨")
            #     print(f"[{b}] Step {i}/{steps} Block {num_block}: {masked}")
            ###############
    return x



def main():
    import time
    def set_seed(seed):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(42)

    device = 'cuda'

    model = LLaDAModelLM.from_pretrained('/home/work/jihoon_wombat_storage/MODELS/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('/home/work/jihoon_wombat_storage/MODELS/LLaDA-8B-Instruct', trust_remote_code=True)

    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"
    prompt = "John runs 60 miles a week. He runs 3 days a week.  He runs 3 hours the first day and half as much the other two days he runs.  How fast does he run?"
    prompt = 'What is the answer of 333 * 333?'
    prompt = 'A fruit vendor bought 50 watermelons for $80. He sold all of them at a profit of 25%. How much was each watermelon sold?'
    prompt = 'The girls are trying to raise money for a carnival. Kim raises $320 more than Alexandra, who raises $430, and Maryam raises $400 more than Sarah, who raises $300. How much money, in dollars, did they all raise in total?'
    prompt = "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? "

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    
    # # baseline
    # start_time = time.time()
    # out, nfe = generate(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence')
    # print(f'baseline latency: {time.time()-start_time}')
    # print('-'*30)
    
    # # prefix cache
    # start_time = time.time()
    # out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence')
    # print(f'prefix cache latency: {time.time()-start_time}')
    # print('-'*30)
    
    # # parallel
    # start_time = time.time()
    # out, nfe = generate(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', threshold=0.9)
    # print(f'parallel latency: {time.time()-start_time}')
    # print('-'*30)

    # parallel factor
    start_time = time.time()
    out, nfe = generate(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', factor=1.0)
    print(f'parallel factor latency: {time.time()-start_time}')
    print('-'*30)

    # # prefix cache+parallel
    # start_time = time.time()
    # out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', threshold=0.9)
    # print(f'prefix cache+parallel latency: {time.time()-start_time}')
    # print('-'*30)

    # # dual cache+parallel
    # start_time = time.time()
    # out, nfe = generate_with_dual_cache(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', threshold=0.9)
    # # print(tokenizer.batch_decode(out_1[0][:, input_ids.shape[1]:], skip_special_tokens=True)[0])
    # print(f'dual cache+parallel latency: {time.time()-start_time}')
    # print('-'*30)

    # prefix cache+parallel factor
    start_time = time.time()
    out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', factor=1.0)
    print(f'prefix cache+parallel factor latency: {time.time()-start_time}')
    print('-'*30)

    # dual cache+parallel factor
    start_time = time.time()
    out, nfe = generate_with_dual_cache(model, input_ids, tokenizer, steps=128, gen_length=256, block_length=32, temperature=0., remasking='low_confidence', factor=1.0)
    print(f'dual cache+parallel factor latency: {time.time()-start_time}')
    print('-'*30)
    

    


if __name__ == '__main__':
    main()
