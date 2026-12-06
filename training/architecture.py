import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# variant: (use graph, use mamba, g added to the lane input, g conditions delta/B/C, parallel streams)
VARIANTS = {
    'gcond':    (True,  True,  True,  True,  False),   # GC-Mamba (proposed)
    'gsel':     (True,  True,  False, True,  False),   # g only in the selection
    'serial':   (True,  True,  True,  False, False),   # graph -> plain Mamba
    'parallel': (True,  True,  False, False, True),    # graph and Mamba side by side
    'graph':    (True,  False, False, False, False),   # R-GCN only
    'mamba':    (False, True,  False, False, False),   # Bi-Mamba only
}


# ----------------------------- Graph -----------------------------
class RGCN(nn.Module):
    def __init__(self, d, num_relations, dropout=0.1):
        super().__init__()
        self.R = num_relations
        self.W = nn.Parameter(torch.empty(num_relations, d, d))
        nn.init.xavier_uniform_(self.W.view(num_relations * d, d))
        self.root = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, rel, is_cross):
        n = h.shape[0]
        # intra-modal edges weighted by angular similarity (MMGCN), cross-modal edges = 1
        hd = h.detach()
        cos = F.cosine_similarity(hd[src], hd[dst], dim=-1).clamp(-1 + 1e-6, 1 - 1e-6)
        w = torch.ones(src.shape[0], device=h.device, dtype=h.dtype)
        w = torch.where(is_cross, w, 1.0 - torch.acos(cos) / math.pi)

        hr = torch.einsum('nd,rdk->nrk', h, self.W)
        msg = hr[src, rel]
        # mean over the neighbours of each (node, relation)
        key = dst * self.R + rel
        denom = torch.zeros(n * self.R, device=h.device, dtype=h.dtype).index_add_(0, key, w)
        coef = w / denom[key].clamp(min=1e-6)
        agg = torch.zeros_like(h).index_add_(0, dst, msg * coef.unsqueeze(-1))
        return self.drop(F.gelu(agg + self.root(h)))


def lanes_to_nodes(lanes, node_index, num_nodes):
    flat = lanes[0].new_zeros(num_nodes, lanes[0].shape[-1])
    for k, x in enumerate(lanes):
        idx = node_index[:, k]
        valid = idx >= 0
        flat[idx[valid]] = x[valid]
    return flat


def nodes_to_lanes(flat, node_index):
    out = []
    for k in range(node_index.shape[1]):
        idx = node_index[:, k]
        x = flat[idx.clamp(min=0)]
        out.append(x * (idx >= 0).unsqueeze(-1).to(x.dtype))
    return out


# ----------------------------- Mamba -----------------------------
class SelectiveScan(nn.Module):
    """One direction of the selective SSM, step by step over the utterances of a dialogue."""

    def __init__(self, d_inner, d_state, d_cond, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        self.Di, self.Ds = d_inner, d_state
        self.dt_rank = max(1, math.ceil(d_inner / 16))
        self.x_proj = nn.Linear(d_cond, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        # columns of the condition holding g, and which of delta/B/C must not see g
        self.g_slice = None
        self.g_off_train = frozenset()
        self.g_off_eval = frozenset()   # test-time probe

    def get_params(self, c):
        p = self.x_proj(c)
        g_off = self.g_off_train | self.g_off_eval
        p0 = p
        if g_off and self.g_slice is not None:
            c0 = c.clone()
            c0[:, self.g_slice[0]:self.g_slice[1]] = 0
            p0 = self.x_proj(c0)
        r, Ds = self.dt_rank, self.Ds
        dt = F.softplus(self.dt_proj((p0 if 'delta' in g_off else p)[:, :r]))
        B = (p0 if 'B' in g_off else p)[:, r:r + Ds]
        C = (p0 if 'C' in g_off else p)[:, r + Ds:r + 2 * Ds]
        return dt, B, C

    def forward(self, u, cond):
        batch_size, L, _ = u.shape
        A = -torch.exp(self.A_log)
        h = u.new_zeros(batch_size, self.Di, self.Ds)
        ys = []
        for t in range(L):
            ut = u[:, t]
            dt, Bt, Ct = self.get_params(cond[:, t])
            h = torch.exp(dt.unsqueeze(-1) * A) * h + (dt * ut).unsqueeze(-1) * Bt.unsqueeze(1)
            ys.append((h * Ct.unsqueeze(1)).sum(-1) + self.D * ut)
        return torch.stack(ys, 1)


def reverse(x, rev_idx):
    # reverse the valid part of every dialogue, padding stays at the end
    idx = rev_idx.view(*rev_idx.shape, *([1] * (x.dim() - 2))).expand_as(x)
    return torch.gather(x, 1, idx)


class MambaLane(nn.Module):
    """Bidirectional Mamba block over the utterances of one modality."""

    def __init__(self, d, d_state=16, d_conv=4, cond_on_graph=False, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, d_conv, groups=d, padding=d_conv - 1)
        self.cond_on_graph = cond_on_graph
        d_cond = d + (d if cond_on_graph else 0)
        self.fwd = SelectiveScan(d, d_state, d_cond)
        self.bwd = SelectiveScan(d, d_state, d_cond)
        if cond_on_graph:   # cond = [conv(u) ; g]
            self.fwd.g_slice = self.bwd.g_slice = (d, 2 * d)
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def causal_conv(self, u):
        L = u.shape[1]
        return F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))

    def forward(self, x, g, mask, rev_idx):
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        u = u * mask.unsqueeze(-1)

        uf = self.causal_conv(u)
        yf = self.fwd(uf, torch.cat([uf, g], -1) if self.cond_on_graph else uf)

        ub = self.causal_conv(reverse(u, rev_idx))
        gb = reverse(g, rev_idx) if self.cond_on_graph else None
        yb = reverse(self.bwd(ub, torch.cat([ub, gb], -1) if self.cond_on_graph else ub), rev_idx)

        y = (yf + yb) * F.silu(z)
        return x + self.drop(self.out_proj(y))


# ----------------------------- GC-Mamba -----------------------------
class GCMamba(nn.Module):
    def __init__(
        self,
        in_dims,
        num_classes,
        num_relations,
        variant='gcond',
        d=128,
        layers=2,
        d_state=16,
        d_conv=4,
        dropout=0.4,
        max_speakers=16,
        fusion='xattn',
        num_heads=4,
        modality_dropout=0.3,
        g_cond=('delta', 'B', 'C')
    ):
        super().__init__()
        self.use_graph, self.use_mamba, self.g_input, self.g_params, self.parallel = VARIANTS[variant]
        self.mods = list(in_dims)
        self.fusion = fusion
        self.max_speakers = max_speakers
        self.modality_dropout = modality_dropout
        self.eval_mask_mods = frozenset()   # test-time probe: zero whole modalities
        M = len(self.mods)

        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(D, d), nn.LayerNorm(d), nn.Dropout(dropout))
                                   for m, D in in_dims.items()})
        self.spk_emb = nn.Embedding(max_speakers, d)
        self.gnn = nn.ModuleList(RGCN(d, num_relations, dropout) for _ in range(layers)) \
            if self.use_graph else None
        self.lanes = nn.ModuleList(
            nn.ModuleDict({m: MambaLane(d, d_state, d_conv, self.g_params, dropout) for m in self.mods})
            for _ in range(layers)) if self.use_mamba else None
        self.gnorm = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers)) if self.use_graph else None
        for scan in self.scans():
            scan.g_off_train = frozenset({'delta', 'B', 'C'} - set(g_cond))

        # fusion
        self.fuse_gate = nn.Linear(M * d, M)
        if fusion == 'xattn':
            self.xattn = nn.ModuleDict({m: nn.MultiheadAttention(d, num_heads, dropout=dropout, batch_first=True)
                                        for m in self.mods})
            self.xnorm = nn.ModuleDict({m: nn.LayerNorm(d) for m in self.mods})
        if fusion in ('concat', 'xattn'):
            self.fuse_cat = nn.Sequential(nn.Linear(M * d, d), nn.GELU(), nn.Dropout(dropout))

        # one auxiliary classifier per modality + the main classifier
        self.aux = nn.ModuleDict({m: nn.Linear(d, num_classes) for m in self.mods})
        self.classifier = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, num_classes)
        )

    def scans(self):
        if self.lanes is None:
            return []
        return [s for lane in self.lanes for m in self.mods for s in (lane[m].fwd, lane[m].bwd)]

    def set_probe(self, mask_mods=(), g_off=()):
        self.eval_mask_mods = frozenset(mask_mods)
        for scan in self.scans():
            scan.g_off_eval = frozenset(g_off)

    def graph_step(self, l, H, batch):
        flat = lanes_to_nodes([H[m] for m in self.mods], batch['node_index'], batch['num_nodes'])
        out = self.gnn[l](flat, batch['edge_src'], batch['edge_dst'], batch['edge_rel'], batch['edge_is_cross'])
        return dict(zip(self.mods, nodes_to_lanes(out, batch['node_index'])))

    def forward(self, batch):
        mask = batch['mask']
        mk = mask.unsqueeze(-1)
        spk = batch['speakers'].clamp(max=self.max_speakers - 1)

        H = {m: self.proj[m](batch['feats'][m]) for m in self.mods}
        if self.training and self.modality_dropout > 0:
            # drop whole modalities of an utterance (never all of them)
            B, L = mask.shape
            keep = torch.rand(B, L, len(self.mods), device=mask.device) >= self.modality_dropout
            none = ~keep.any(-1)
            keep[none, torch.randint(len(self.mods), (int(none.sum()),), device=mask.device)] = True
            H = {m: H[m] * keep[..., k:k + 1] for k, m in enumerate(self.mods)}
        if self.eval_mask_mods:
            H = {m: H[m] * 0 if m in self.eval_mask_mods else H[m] for m in self.mods}
        H = {m: (H[m] + self.spk_emb(spk)) * mk for m in self.mods}

        Hg = dict(H) if self.parallel else None
        n_layers = len(self.lanes) if self.use_mamba else len(self.gnn)
        for l in range(n_layers):
            if self.parallel:
                G = self.graph_step(l, Hg, batch)
                Hg = {m: self.gnorm[l](Hg[m] + G[m]) * mk for m in self.mods}
                H = {m: self.lanes[l][m](H[m], None, mask, batch['rev_idx']) for m in self.mods}
                continue
            G = self.graph_step(l, H, batch) if self.use_graph else None
            if not self.use_mamba:
                H = {m: self.gnorm[l](H[m] + G[m]) * mk for m in self.mods}
                continue
            new = {}
            for m in self.mods:
                x = H[m] + G[m] if self.g_input else H[m]
                g = G[m] if self.g_params else None
                new[m] = self.lanes[l][m](x, g, mask, batch['rev_idx'])
            H = {m: new[m] * mk for m in self.mods}
        if self.parallel:
            H = {m: H[m] + Hg[m] for m in self.mods}

        if self.fusion == 'xattn':
            # each modality attends to the other modalities over the whole dialogue
            pad = ~mask
            X = {}
            for m in self.mods:
                kv = torch.cat([H[o] for o in self.mods if o != m], 1)
                kpad = torch.cat([pad for o in self.mods if o != m], 1)
                a, _ = self.xattn[m](H[m], kv, kv, key_padding_mask=kpad, need_weights=False)
                X[m] = self.xnorm[m](H[m] + a) * mk
            H = X

        stack = torch.stack([H[m] for m in self.mods], 2)
        alpha = torch.softmax(self.fuse_gate(stack.flatten(2)), -1)
        if self.fusion in ('concat', 'xattn'):
            fused = self.fuse_cat(stack.flatten(2))
        else:
            fused = (alpha.unsqueeze(-1) * stack).sum(2)

        return {
            'logits': self.classifier(fused),
            'aux_logits': {m: self.aux[m](H[m]) for m in self.mods},
        }
