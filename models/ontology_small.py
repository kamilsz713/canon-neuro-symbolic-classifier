import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_float32_matmul_precision('high')


class NumericalFeatureTokenizer(nn.Module):
    def __init__(self, num_features, embedding_dim, dropout=0.2):
        super().__init__()
        self.W1 = nn.Parameter(torch.Tensor(num_features, embedding_dim))
        self.B1 = nn.Parameter(torch.Tensor(num_features, embedding_dim))
        self.W2 = nn.Parameter(torch.Tensor(num_features, embedding_dim))
        self.B2 = nn.Parameter(torch.Tensor(num_features, embedding_dim))

        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.zeros_(self.B1)
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
        nn.init.zeros_(self.B2)

        self.activation = nn.GELU()

    def forward(self, x):
        x_expanded = x.unsqueeze(-1)
        hidden = self.activation(x_expanded * self.W1 + self.B1)
        embedded = hidden * self.W2 + self.B2
        return embedded


class FeatureGating(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        bottleneck_dim = max(16, input_dim // 8)

        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, input_dim),
            nn.LayerNorm(input_dim)
        )

    def forward(self, x):
        logits = self.attention(x) - 1.0
        mask = torch.sigmoid(logits * 5.0)
        return x * mask, mask


class OntologyCrossAttentionFusion(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, x_mlp, branch_features):
        ont_seq = torch.stack(branch_features, dim=1)
        mlp_query = x_mlp.unsqueeze(1)

        attn_out, _ = self.cross_attn(query=mlp_query, key=ont_seq, value=ont_seq)
        attn_out = attn_out.squeeze(1)

        x = self.norm1(x_mlp + attn_out)
        out = self.norm2(x + self.ffn(x))
        return out


class GatedBlock(nn.Module):
    def __init__(self, input_dim, output_dim, dropout):
        super().__init__()
        self.fc_val = nn.Linear(input_dim, output_dim)
        self.fc_gate = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        val = self.fc_val(x)
        gate = torch.sigmoid(self.fc_gate(x))
        x = val * gate
        x = self.norm(x)
        return self.dropout(x)


class ResidualGatedNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList()
        self.input_layer = GatedBlock(input_dim, hidden_dim, dropout)

        for _ in range(num_layers):
            self.layers.append(GatedBlock(hidden_dim, hidden_dim, dropout))

    def forward(self, x):
        x = self.input_layer(x)
        for layer in self.layers:
            x = x + layer(x)
        return x


class NodeNN(nn.Module):
    def __init__(self, children, hidden_dim, dropout, is_leaf=False):
        super().__init__()
        self.is_leaf = is_leaf
        self.hidden_dim = hidden_dim

        if is_leaf:
            self.indexes = children
            self.encoder = nn.Sequential(
                nn.Linear(len(children), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Tanh(),
                nn.Dropout(dropout)
            )
        else:
            self.indexes = nn.ModuleList(children)
            num_children = len(children)
            self.edge_weights = nn.Parameter(torch.zeros(num_children))
            self.post_process = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.PReLU(),
                nn.Dropout(dropout)
            )

    def forward(self, x):
        if self.is_leaf:
            x_subset = x[:, self.indexes]
            return self.encoder(x_subset)
        else:
            child_outputs = [child(x) for child in self.indexes]
            stacked = torch.stack(child_outputs, dim=1)
            weights = F.softmax(self.edge_weights, dim=0)
            aggregated = torch.sum(stacked * weights.view(1, -1, 1), dim=1)
            out = self.post_process(aggregated)
            return out + aggregated

    def forward_with_branches(self, x):
        if self.is_leaf:
            return self.encoder(x[:, self.indexes]), []
        else:
            child_outputs = [child(x) for child in self.indexes]
            stacked = torch.stack(child_outputs, dim=1)
            weights = F.softmax(self.edge_weights, dim=0)
            aggregated = torch.sum(stacked * weights.view(1, -1, 1), dim=1)
            out = self.post_process(aggregated)
            final_out = out + aggregated
            return final_out, child_outputs


class FeatureInteractionAttention(nn.Module):
    def __init__(self, num_features, token_dim, num_heads=2, dropout=0.2):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm(x + self.dropout(attn_out))
        return x


class TabularMoE(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_experts=3, dropout=0.4):
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_experts)
        )
        self.experts = nn.ModuleList([
            ResidualGatedNet(input_dim, hidden_dim, num_layers=1, dropout=dropout)
            for _ in range(num_experts)
        ])

    def forward(self, x):
        weights = torch.softmax(self.router(x), dim=-1)
        expert_outs = [expert(x) for expert in self.experts]

        output = torch.zeros_like(expert_outs[0])
        for i, out in enumerate(expert_outs):
            output += weights[:, i].unsqueeze(-1) * out
        return output


class Model(nn.Module):
    def __init__(self, input_dim, ontology_map, config):
        super().__init__()
        self.config = config

        self.hidden_dim = int(config.get("hidden_dim", 96))
        self.dropout = float(config.get("dropout", 0.2))
        self.lr = float(config.get("lr", 8e-4))
        self.weight_decay = float(config.get("weight_decay", 5e-3))
        self.aux_weight = float(config.get("aux_weight", 0.08))
        self.rank_weight = float(config.get("rank_weight", 0.15))
        self.rank_margin = float(config.get("rank_margin", 0.1))
        self.branch_head_weight = float(config.get("branch_head_weight", 0.1))
        self.mlp_layers = int(config.get("mlp_layers", 2))

        self.token_dim = int(config.get("token_dim", 8))
        self.focal_gamma = float(config.get("focal_gamma", 2.0))
        self.focal_alpha = float(config.get("focal_alpha", 0.75))

        pos_weight = config.get("pos_weight", None)
        self.register_buffer("pos_weight_tensor",
                             torch.tensor(float(pos_weight), dtype=torch.float32) if pos_weight else None)

        terapia_intensywna = NodeNN([0, 2], self.hidden_dim, self.dropout, is_leaf=True)
        ciezkosc_powiklan = NodeNN([3, 4], self.hidden_dim, self.dropout, is_leaf=True)
        manifestacja_kliniczna = NodeNN([1], self.hidden_dim, self.dropout, is_leaf=True)

        self.smiertelnosc = NodeNN(
            [terapia_intensywna, ciezkosc_powiklan, manifestacja_kliniczna],
            self.hidden_dim,
            self.dropout,
        )

        self.tokenizer = NumericalFeatureTokenizer(input_dim, self.token_dim)

        self.feature_attention = FeatureInteractionAttention(
            num_features=input_dim,
            token_dim=self.token_dim,
            num_heads=2,
            dropout=self.dropout
        )

        tokenized_dim = input_dim * self.token_dim
        self.feature_gating = FeatureGating(tokenized_dim)

        self.mlp = TabularMoE(
            input_dim=tokenized_dim,
            hidden_dim=self.hidden_dim,
            num_experts=3,
            dropout=self.dropout
        )

        self.fusion_module = OntologyCrossAttentionFusion(self.hidden_dim, self.dropout)

        self.onto_head = nn.Linear(self.hidden_dim, 1)
        self.mlp_head = nn.Linear(self.hidden_dim, 1)

        num_branches = len(self.smiertelnosc.indexes)
        self.aux_heads = nn.ModuleList([
            nn.Linear(self.hidden_dim, 1) for _ in range(num_branches)
        ])

        bottleneck_head_dim = max(16, self.hidden_dim // 4)

        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, bottleneck_head_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(bottleneck_head_dim, 1)
        )

    def _focal_loss(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)

        alpha_t = targets * self.focal_alpha + (1 - targets) * (1 - self.focal_alpha)

        focal_loss = alpha_t * (1 - pt) ** self.focal_gamma * bce_loss
        return focal_loss.mean()

    def _pairwise_auc_loss(self, logits, y_true):
        logits = logits.view(-1)
        y_true = y_true.view(-1)
        pos_logits = logits[y_true > 0.5]
        neg_logits = logits[y_true <= 0.5]

        if pos_logits.numel() == 0 or neg_logits.numel() == 0:
            return logits.new_tensor(0.0)

        diff = pos_logits[:, None] - neg_logits[None, :]
        return F.softplus(self.rank_margin - diff).mean()

    def forward(self, x, return_aux=False):
        x_ont, branch_features = self.smiertelnosc.forward_with_branches(x)

        x_tok = self.tokenizer(x)
        x_tok = self.feature_attention(x_tok)
        x_flat = x_tok.reshape(x.shape[0], -1)

        x_gated, mask = self.feature_gating(x_flat)
        x_mlp = self.mlp(x_gated)

        fused_features = self.fusion_module(x_mlp, branch_features)

        combined_features = torch.cat([fused_features, x_ont], dim=-1)
        fused_logits = self.classifier(combined_features)

        onto_logits = self.onto_head(x_ont)
        mlp_logits = self.mlp_head(x_mlp)

        final_logits = fused_logits + self.branch_head_weight * (onto_logits + mlp_logits)

        extras = {"mask_mean": mask.mean()}

        if return_aux and len(branch_features) > 0:
            aux_logits = [self.aux_heads[i](feat) for i, feat in enumerate(branch_features)]
            return final_logits, aux_logits, extras

        return final_logits, extras

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_float = y.float().view(-1)

        alpha = self.config.get("mixup_alpha", 0.2)
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
            index = torch.randperm(x.size(0)).to(x.device)

            mixed_x = lam * x + (1 - lam) * x[index, :]
            y_a, y_b = y_float, y_float[index]

            logits, aux_logits_list, extras = self(mixed_x, return_aux=True)
            logits = logits.view(-1)

            main_loss = lam * self._focal_loss(logits, y_a) + (1 - lam) * self._focal_loss(logits, y_b)
        else:
            logits, aux_logits_list, extras = self(x, return_aux=True)
            logits = logits.view(-1)
            main_loss = self._focal_loss(logits, y_float)

        rank_loss = self._pairwise_auc_loss(logits, y_float)
        sparsity_loss = extras['mask_mean']
        sparsity_weight = float(self.config.get("sparsity_weight", 0.05))

        total_loss = main_loss + self.rank_weight * rank_loss + sparsity_weight * sparsity_loss

        self.log('mask_mean', extras['mask_mean'], on_step=True, on_epoch=False, prog_bar=False)
        self.log('train_loss', total_loss, prog_bar=True)
        self.log('train_focal', main_loss, prog_bar=False)
        self.log('train_rank', rank_loss, prog_bar=False)

        return total_loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_float = y.float().view(-1)

        logits, extras = self(x, return_aux=False)
        logits = logits.view(-1)

        val_loss = self._focal_loss(logits, y_float) + self.rank_weight * self._pairwise_auc_loss(logits, y_float)
        probs = torch.sigmoid(logits)

        probs_np = probs.detach().cpu().numpy()
        y_np = y.detach().cpu().numpy()
        try:
            val_auc = float(roc_auc_score(y_np, probs_np))
        except ValueError:
            val_auc = 0.5

        self.log('val_loss', val_loss, prog_bar=True)
        self.log('mask_mean', extras['mask_mean'], on_step=False, on_epoch=True, prog_bar=False)
        self.log('val_auc', val_auc, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        decay_params, no_decay_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad: continue
            if param.ndim == 1 or name.endswith('.bias') or 'norm' in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        base_optimizer = torch.optim.AdamW(
            [
                {'params': decay_params, 'weight_decay': self.weight_decay},
                {'params': no_decay_params, 'weight_decay': 0.0},
            ],
            lr=self.lr, betas=(0.9, 0.95),
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            base_optimizer, T_0=20, T_mult=2, eta_min=1e-6
        )

        return {
            "optimizer": base_optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }
