import os
import time
import torch
from torch import nn


# HYPER_PARAMS
learning_rate = 0.002
batch_size = 16 # how many independent sequences to process in parallel
n_embeds = 384 #TODO: figure out best value here
n_heads = 6
n_layers = 6

head_dim = n_embeds // n_heads # this is why number of embeddings needs to be divisible by number of heads

block_size = 256 # what is the max context length


max_iters = 10000
eval_interval = 500
learning_rate = 3e-4

torch.manual_seed(42)


with open('data/data.txt') as f:
    text = f.read()

chars = sorted(list(set(text)))

chars += ['_']

vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i : ch for i, ch in enumerate(chars)}

mask_token_id = stoi['_']


device = 'mps' # this is for mac


def encode(text: str) -> list[int]:
    return [stoi[ch] for ch in text]

def decode(buffer: list[int]) -> str:
    return "".join([itos[i] for i in buffer])

# train data
data = torch.tensor(encode(text), dtype=torch.long)
n = int(len(text) * 0.9) # first 90% used for training

train_data = data[:n]
val_data = data[n:]

eval_iter = 200



def norm(x):
    return torch.nn.functional.rms_norm(x, (x.size(-1), ))


# def apply_rotary_encoding(x, cos, sin):
#     assert x.ndim == 4 # check is multihead attention
    
#     d = x.shape[3] //2 
#     x1, x2 = x[..., :d], x[..., d:] # split input in 2 sections
#     y1 = x1 * cos + x2 * sin
#     y2 = x1 * (-sin) + x2 * cos
    
#     out = torch.concat([y1, y2]) # merge splits to get same dimension as input
#     out = out.to(x.dtype) # make sure type matches
#     return out
    

def apply_rotary_encoding(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]  # split up last time into two halves
    y1 = x1 * cos + x2 * sin  # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    out = torch.cat([y1, y2], 3)  # re-assemble
    out = out.to(x.dtype)  # ensure input/output dtypes match
    return out


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.W_k = torch.nn.Linear(n_embeds, n_embeds, bias=False)
        self.W_q = torch.nn.Linear(n_embeds, n_embeds, bias=False)
        self.W_v = torch.nn.Linear(n_embeds, n_embeds, bias=False)
        self._c_proj = torch.nn.Linear(n_embeds, n_embeds, bias=False)

    
    def forward(self, x, cos_sin):
        # (batch, token, channel)
        B, T, C = x.size()
        
        # project for each head
        q = self.W_q(x).view(B, T, n_heads, head_dim)
        k = self.W_k(x).view(B, T, n_heads, head_dim)
        v = self.W_v(x).view(B, T, n_heads, head_dim)

        cos, sin = cos_sin
        
        q, k = apply_rotary_encoding(q, cos, sin), apply_rotary_encoding(k, cos, sin)
        
        q, k = norm(q), norm(k)
        
        q, k, v = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2)
        ) # (B, T H, D) -> (B, H, T, D)

        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)

        # reassemble heads and project
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self._c_proj(y)
        return y 
    

    def split_heads(self, x):
        # x size = (B, T, n_embeds)
        
        batch_size = x.size(0)

        # first split the emebdding dim in (n_head, head_embedding_dim)
        temp = x.view((batch_size, -1, n_heads, head_dim))
        # now swap sql_len and n_head dimensions
        # output shape = (batch_size, n_heads, seq_len, head_embed_dim)
        return temp.tranpose(1, 2)
    

class MLP(nn.Module):
    def __init__(self,):
        super().__init__()
        
        self._ins = nn.Linear(n_embeds, 4 * n_embeds, bias=False)
        self._out = nn.Linear(4 * n_embeds, n_embeds, bias=False)

    def forward(self, x):
        
        y = self._ins(x)
        y = nn.functional.relu(y).square()
        y = self._out(y)
        return y
    

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttentionBlock()
        self.mlp = MLP()
    
    def forward(self, x, cos_sin):
        y = x + self.attn(norm(x), cos_sin)
        y = y + self.mlp(norm(y))
        return y
    

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        
        # token embeddings
        self.token_emb = nn.Embedding(vocab_size, n_embeds)
        
        # rotary embeddings
        self.rotary_seq_len = block_size * 2
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len)
        
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        
        # transformer blocks
        self.blocks = nn.ModuleList([Block() for _ in range(n_layers)])

        # output head to predict tokens
        self.lm_head = nn.Linear(n_embeds, vocab_size, bias=False)

        self.apply(self._init_weights)

    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal(module.weight, mean=0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal(module.weight, mean=0, std=0.02)

        

    def forward(self, idx, target=None, mask=None):
        B, T = idx.size()
        # get embeddings
        x = self.token_emb(idx) # (B, T, n_embeds)
        x = norm(x)

        # get rotary embeddings
        assert T <= self.cos.size(1)
        cos_sin = (self.cos[:, :T], self.sin[:, :T])

        # forward thorugh transofrmer blocks
        for block in self.blocks:
            x = block(x, cos_sin)
        
        x = norm(x)
        
        # predicts denosied tokens
        logits = self.lm_head(x) # (B, T, vocab_size)
        
        if target is None:
            loss = None
        else:
            # we need to calculate loss
            
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            target_flat = target.view(B * T)

            if mask is not None:
                mask_flat = mask.view(B * T)
                loss = nn.functional.cross_entropy(logits_flat, target_flat, reduction='none')
                loss = (loss * mask_flat).sum() / mask_flat.sum()
            else:
                loss = nn.functional.cross_entropy(logits_flat, target_flat)

        return logits, loss





        


    def _precompute_rotary_embeddings(self, seq_len, base=1000, device=None):
        
        if device is None:
            device = self.token_emb.weight.device

        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1 / (base ** (channel_range / head_dim))
        t =  torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cos, sin = (
            cos[None, :, None, :],
            sin[None, :, None, :],
        ) # add batch and head dims
        return cos, sin

    

@torch.no_grad
def generate(
    model, 
    max_new_tokens, 
    prompt_len=16, 
    temp=1.0, 
    confidence_threshold=0.95, 
    top_k=3,
    callback=None
):
    all_tokens = data[:prompt_len].tolist()
    total_steps = 0

    while len(all_tokens) - prompt_len < max_new_tokens:
        if callback is not None:
            callback(all_tokens, max_new_tokens)
        block_len = min(240, prompt_len + max_new_tokens - len(all_tokens))
        
        # Initialize: last prompt_len tokens + masks
        x = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=device)
        x[0, :prompt_len]= torch.tensor(all_tokens[-prompt_len:], device=device)
        
        # track which tokens need decoding
        masked = torch.zeros(1, block_size, dtype=torch.bool, device=device)
        masked[0, prompt_len: prompt_len + block_len]= True

        while masked.any():
            total_steps += 1
            
            # get predicts and confindece
            logits, _ = model(x)
            probs = nn.functional.softmax(logits/temp, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, k=top_k, )
            confidences = top_k_probs.sum(dim=-1)

            # decode high confidence scores
            decode_masked = (confidences >= confidence_threshold) & masked
            if not decode_masked.any():
                masked_confidences = torch.where(
                    masked, confidences, torch.tensor(-float('inf'))
                ) 
                decode_masked.view(-1)[masked_confidences.argmax()] = True
            
            top_k_probs_norm = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
            sampled_k = torch.multinomial(top_k_probs_norm.view(-1, top_k), 1).view(
                1, block_size
            )
            
            samlpe_tokens = torch.gather(
                top_k_indices, -1, sampled_k.unsqueeze(-1)
            ).squeeze(-1)
            
            x = torch.where(
                decode_masked, samlpe_tokens, x
            )
            masked = masked & ~decode_masked
            
        # extract and append gathered tokens

        all_tokens.extend(x[0, prompt_len: prompt_len + block_len].tolist())

    tokens_generated = len(all_tokens) - prompt_len
    print(f"Total steps: {total_steps} for {tokens_generated} tokens")
    print(f"Avg decoded per step: {tokens_generated / total_steps:.2f}")
    return decode(all_tokens)



# [NEW]: Modify get batch to do masking
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == "train" else val_data
    idx = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in idx])
    y = x.clone()  # original tokens

    # Mask tokens with random probability per sample
    mask_probs = torch.rand(batch_size, 1)
    mask = torch.rand(batch_size, block_size) < mask_probs
    x[mask] = mask_token_id

    x, y, mask = x.to(device), y.to(device), mask.to(device)
    return x, y, mask

        

def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'eval']:
        losses = torch.zeros(eval_iter)

        for epoch in range(eval_iter):
            X, Y, M = get_batch(split)
            _, loss = model(X, Y, M)
            losses[epoch] = loss.item()
        out[split] = losses.mean()

    model.train()
    return out


def train():
    weights_path = "weights/diffusion.pt"
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)

    model = Model()
    m = model.to(device=device)


    print(f"model have {sum([p.numel() for p in m.parameters()])/1e6}  M parameters")
    
    # trainnig loop
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    start = time.time()
    
    for iter in range(max_iters):
        print(f'training step {iter}')
        if iter % eval_interval == 0 or iter == max_iters -1:
            losses = estimate_loss(m)
            print(
                f'step {iter} train loss {losses["train"]:.4f}',
                f'val losses {losses["eval"]:.4f} time {time.time() - start:.2f} seconds'
            )
            sample = generate(m, max_new_tokens=240)
            print(f'sample \n{sample}\n')

        xb, yb, mb = get_batch('train')
        logits, loss = model(xb, yb, mb)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    
    print(f'total training time {time.time() - start:.2f} sec')
    print('saving weights to ' + weights_path)
    torch.save(model.state_dict(), weights_path)
    return m
        

def use(m):
    start = time.time()
    output = generate(
        m, max_new_tokens=2000, temp=0.8, confidence_threshold=0.95, top_k=2,
        callback=print_sequence
    )
    print(f"Total generation time: {time.time() - start:.2f} seconds")
    print(f"\nOutput:\n{output}")



def load_model(weights_path: str):
    model = Model()
    m = model.to(device=device)
    m.load_state_dict(torch.load(
            weights_path,
            map_location=device
        )
    )
    return m



def print_sequence(sequence, seq_len):
    sentence = [itos[c] for c in sequence]
    sentence += ['[X]' * (seq_len - len(sequence))]
    print(''.join(sentence ))

if __name__ == '__main__':
    # m = train()
    weights_path = "weights/diffusion.pt"
    m = load_model(weights_path=weights_path)
    use(m)




        
        