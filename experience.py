#!/usr/bin/env python3
"""10-fold CV benchmark WITH validation chunk.
Usage: python3 experience.py <dataset.csv> [output.json]
No parallelism. num_workers=0 everywhere.

Each outer fold's training set is further split 80/20 (StratifiedGroupKFold)
into train_proper and val.  Early stopping uses val; test is never peeked at."""

import signal; signal.signal(signal.SIGINT, signal.SIG_IGN)
import os, sys, csv, ast as pyast, json, time, gc, warnings
csv.field_size_limit(sys.maxsize); warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from transformers import T5EncoderModel, AutoTokenizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score

# ─── CONFIG ───
SEED = 42; N_FOLDS = 10; VAL_INNER_FOLDS = 5   # 80/20 inner split
FT_EPOCHS = 15; FT_LR = 2e-5; FT_BATCH = 24; FT_UNFREEZE = 6; FT_PATIENCE = 3
GNN_EPOCHS = 50; GNN_LR = 1e-3; GNN_BATCH = 64; GNN_PATIENCE = 12; MAX_NODES = 300
MLP_HIDDEN = 256; MLP_DROPOUT = 0.3
CLS_EPOCHS = 80; CLS_LR = 1e-3; CLS_BATCH = 128; CLS_PATIENCE = 15

SEQ_MODEL = {'hf': 'microsoft/codereviewer', 'type': 't5'}
MODEL_NAME = 'CodeReviewer'

torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# ─── AST ───
AST_TYPES = sorted({n.__name__ for n in pyast.__dict__.values()
                    if isinstance(n, type) and issubclass(n, pyast.AST)})
NODE2ID = {t: i+1 for i, t in enumerate(AST_TYPES)}
NUM_NODE_TYPES = len(NODE2ID) + 1

def code_to_graph(code, max_n=MAX_NODES):
    try: tree = pyast.parse(code)
    except: return Data(x=torch.tensor([[0]], dtype=torch.long),
                        edge_index=torch.zeros(2, 0, dtype=torch.long))
    nodes, edges = [], []
    def visit(n, pid=None):
        nid = len(nodes); nodes.append(NODE2ID.get(type(n).__name__, 0))
        if pid is not None: edges.append((pid, nid)); edges.append((nid, pid))
        for c in pyast.iter_child_nodes(n):
            if len(nodes) < max_n: visit(c, nid)
    visit(tree)
    x = torch.tensor([[n] for n in nodes], dtype=torch.long)
    ei = (torch.tensor(edges, dtype=torch.long).t().contiguous()
          if edges else torch.zeros(2, 0, dtype=torch.long))
    return Data(x=x, edge_index=ei)

# ─── Models ───
class DenseGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NUM_NODE_TYPES, 32)
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList()
        in_d = 32
        for _ in range(3):
            self.convs.append(GCNConv(in_d, 128))
            self.bns.append(nn.BatchNorm1d(128)); in_d = 128
        self.fc = nn.Linear(128, 128)
    def forward(self, data):
        x = self.emb(data.x.squeeze(-1))
        for conv, bn in zip(self.convs, self.bns):
            x = torch.relu(bn(conv(x, data.edge_index)))
        return self.fc(global_mean_pool(x, data.batch))

class SimpleMLP(nn.Module):
    def __init__(self, in_dim, n_cls=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, MLP_HIDDEN), nn.BatchNorm1d(MLP_HIDDEN),
            nn.ReLU(), nn.Dropout(MLP_DROPOUT),
            nn.Linear(MLP_HIDDEN, 128), nn.BatchNorm1d(128),
            nn.ReLU(), nn.Dropout(MLP_DROPOUT),
            nn.Linear(128, n_cls))
    def forward(self, x): return self.net(x)

def load_model_and_tok():
    model = T5EncoderModel.from_pretrained(SEQ_MODEL['hf'])
    tok = AutoTokenizer.from_pretrained(SEQ_MODEL['hf'])
    return model, tok

def get_layers(model):
    return model.encoder.block

def encode(model, ids, mask):
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)

# ── helpers for batched GNN eval ──
def _gnn_eval_batch(gnn, gnn_head, gb_list, ga_list, batch_size, device):
    """Run GNN in eval mode → (probs, emb_before, emb_after)."""
    all_p, all_eb, all_ea = [], [], []
    n = len(gb_list)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bb = Batch.from_data_list(gb_list[s:e]).to(device)
            ba = Batch.from_data_list(ga_list[s:e]).to(device)
            with autocast():
                eb = gnn(bb); ea = gnn(ba)
                logits = gnn_head(torch.cat([eb, ea, eb - ea], 1))
            all_p.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
            all_eb.append(eb.float().cpu()); all_ea.append(ea.float().cpu())
    return torch.cat(all_p).numpy(), torch.cat(all_eb), torch.cat(all_ea)

def _seq_eval_batch(model, head, dl, device):
    """Run seq encoder in eval mode → probs."""
    preds = []
    with torch.no_grad():
        for ids, mask, _ in dl:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with autocast():
                emb = encode(model, ids, mask)
                preds.append(torch.softmax(head(emb).float(), 1)[:, 1].cpu())
    return torch.cat(preds).numpy()

def _seq_extract_embs(model, dl, device):
    """Extract frozen seq embeddings."""
    embs = []
    with torch.no_grad():
        for ids, mask, _ in dl:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with autocast():
                embs.append(encode(model, ids, mask).float().cpu())
    return torch.cat(embs)

# ─── MAIN ───
if len(sys.argv) < 2:
    print("Usage: python3 experience.py <dataset.csv> [output.json]")
    sys.exit(1)

DATA_CSV = sys.argv[1]
OUT_JSON = sys.argv[2] if len(sys.argv) > 2 else "results.json"

print(f"{'='*70}", flush=True)
print(f"10-Fold CV Benchmark (WITH val chunk): {MODEL_NAME} ({SEQ_MODEL['hf']})", flush=True)
print(f"Dataset: {DATA_CSV}, Output: {OUT_JSON}", flush=True)
print(f"{'='*70}", flush=True)

t_global = time.time()
df = pd.read_csv(DATA_CSV)
col_y = 'label' if 'label' in df.columns else 'y'
col_b = 'code_before' if 'code_before' in df.columns else 'old_code'
col_a = 'code_after' if 'code_after' in df.columns else 'new_code'
labels = df[col_y].values
groups = df['commit'].values
print(f"  {len(df)} rows, {labels.sum()} pos ({labels.mean()*100:.1f}%)", flush=True)

# Pre-load tokenizer (shared across folds)
print(f"  Loading {MODEL_NAME} tokenizer...", flush=True)
_, tok = load_model_and_tok()
print(f"  Tokenizer ready.", flush=True)

skgf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
results = []

for fold, (tr_idx, te_idx) in enumerate(skgf.split(df, labels, groups)):
    t_fold = time.time()

    # ── INNER SPLIT: train_proper / val (80/20, group-stratified) ──
    inner_skgf = StratifiedGroupKFold(n_splits=VAL_INNER_FOLDS,
                                       shuffle=True, random_state=SEED + fold)
    # Take first fold of inner split → val ≈ 20 %
    inner_tr_pos, inner_val_pos = next(
        inner_skgf.split(df.iloc[tr_idx], labels[tr_idx], groups[tr_idx]))
    tp_idx = tr_idx[inner_tr_pos]   # train_proper (absolute indices into df)
    val_idx = tr_idx[inner_val_pos]  # validation   (absolute indices into df)

    y_tp  = labels[tp_idx]
    y_val = labels[val_idx]
    y_te  = labels[te_idx]

    wt = torch.tensor([1.0, (y_tp == 0).sum() / max((y_tp == 1).sum(), 1)],
                       dtype=torch.float32).to(device)

    print(f"\n{'='*70}", flush=True)
    print(f"FOLD {fold+1}/{N_FOLDS}  "
          f"Train: {len(tp_idx)} ({y_tp.sum()} pos) | "
          f"Val: {len(val_idx)} ({y_val.sum()} pos) | "
          f"Test: {len(te_idx)} ({y_te.sum()} pos)", flush=True)
    print(f"{'='*70}", flush=True)

    # ════════════════════════════════════════════
    # GNN (shared structural view)
    # ════════════════════════════════════════════
    print(f"  [GNN] Building AST graphs...", flush=True)
    t_gnn = time.time()
    # train_proper
    tp_cb = [str(df.iloc[i][col_b]) for i in tp_idx]
    tp_ca = [str(df.iloc[i][col_a]) for i in tp_idx]
    tp_gb = [code_to_graph(c) for c in tp_cb]; tp_ga = [code_to_graph(c) for c in tp_ca]
    # val
    v_cb  = [str(df.iloc[i][col_b]) for i in val_idx]
    v_ca  = [str(df.iloc[i][col_a]) for i in val_idx]
    v_gb  = [code_to_graph(c) for c in v_cb]; v_ga = [code_to_graph(c) for c in v_ca]
    # test
    te_cb = [str(df.iloc[i][col_b]) for i in te_idx]
    te_ca = [str(df.iloc[i][col_a]) for i in te_idx]
    te_gb = [code_to_graph(c) for c in te_cb]; te_ga = [code_to_graph(c) for c in te_ca]
    print(f"  [GNN] Training (early-stop on val)...", flush=True)

    gnn = DenseGCN().to(device)
    gnn_head = nn.Linear(384, 2).to(device)
    gnn_opt = torch.optim.Adam(
        list(gnn.parameters()) + list(gnn_head.parameters()), lr=GNN_LR)
    gnn_loss = nn.CrossEntropyLoss(weight=wt); gnn_sc = GradScaler()
    best_gv, gp = 0, 0; n_tp = len(tp_idx)
    best_gnn_state = None; best_gnn_head_state = None

    for ep in range(GNN_EPOCHS):
        gnn.train(); gnn_head.train()
        perm = np.random.permutation(n_tp)
        for s in range(0, n_tp, GNN_BATCH):
            idx = perm[s:s + GNN_BATCH]
            bb = Batch.from_data_list([tp_gb[i] for i in idx]).to(device)
            ba = Batch.from_data_list([tp_ga[i] for i in idx]).to(device)
            yb = torch.tensor(y_tp[idx], dtype=torch.long, device=device)
            gnn_opt.zero_grad(set_to_none=True)
            with autocast():
                eb = gnn(bb); ea = gnn(ba)
                feat = torch.cat([eb, ea, eb - ea], 1)
                loss = gnn_loss(gnn_head(feat), yb)
            gnn_sc.scale(loss).backward()
            gnn_sc.step(gnn_opt); gnn_sc.update()

        # Early stop on **validation**, not test
        gnn.eval(); gnn_head.eval()
        vp_, _, _ = _gnn_eval_batch(gnn, gnn_head, v_gb, v_ga, GNN_BATCH * 2, device)
        vauc = roc_auc_score(y_val, vp_)
        if vauc > best_gv:
            best_gv = vauc; gp = 0
            best_gnn_state = {k: v.cpu().clone() for k, v in gnn.state_dict().items()}
            best_gnn_head_state = {k: v.cpu().clone() for k, v in gnn_head.state_dict().items()}
        else:
            gp += 1
            if gp >= GNN_PATIENCE: break

    # Restore best model and evaluate on TEST
    if best_gnn_state is not None:
        gnn.load_state_dict({k: v.to(device) for k, v in best_gnn_state.items()})
        gnn_head.load_state_dict({k: v.to(device) for k, v in best_gnn_head_state.items()})
    gnn.eval(); gnn_head.eval()
    te_gp, te_eb, te_ea = _gnn_eval_batch(gnn, gnn_head, te_gb, te_ga, GNN_BATCH * 2, device)

    sp = (te_gp > 0.5).astype(int)
    struct = {
        'struct_f1': f1_score(y_te, sp), 'struct_auc': roc_auc_score(y_te, te_gp),
        'struct_prec': precision_score(y_te, sp, zero_division=0),
        'struct_rec': recall_score(y_te, sp, zero_division=0),
        'struct_acc': accuracy_score(y_te, sp),
    }
    print(f"  [GNN] Done ep {ep+1} (val AUC={best_gv:.3f}): "
          f"Test F1={struct['struct_f1']:.3f} AUC={struct['struct_auc']:.3f} "
          f"({time.time()-t_gnn:.0f}s)", flush=True)

    # Cache GNN embeddings for train_proper, val, test
    # train_proper embeddings
    tp_gp, tp_eb2, tp_ea2 = _gnn_eval_batch(gnn, gnn_head, tp_gb, tp_ga, GNN_BATCH * 2, device)
    tp_gnn_emb = torch.cat([tp_eb2, tp_ea2, tp_eb2 - tp_ea2], 1)
    # val embeddings
    vp2, v_eb2, v_ea2 = _gnn_eval_batch(gnn, gnn_head, v_gb, v_ga, GNN_BATCH * 2, device)
    v_gnn_emb = torch.cat([v_eb2, v_ea2, v_eb2 - v_ea2], 1)
    # test embeddings
    te_gnn_emb = torch.cat([te_eb, te_ea, te_eb - te_ea], 1)

    del gnn, gnn_head, gnn_opt, gnn_sc, best_gnn_state, best_gnn_head_state
    del tp_gb, tp_ga, v_gb, v_ga, te_gb, te_ga
    gc.collect(); torch.cuda.empty_cache()

    # ════════════════════════════════════════════
    # Sequential model fine-tuning
    # ════════════════════════════════════════════
    print(f"  [{MODEL_NAME}] Tokenizing...", flush=True)
    t_seq = time.time()
    tp_diffs = [f"{str(df.iloc[i][col_b])} </s> {str(df.iloc[i][col_a])}"
                for i in tp_idx]
    v_diffs  = [f"{str(df.iloc[i][col_b])} </s> {str(df.iloc[i][col_a])}"
                for i in val_idx]
    te_diffs = [f"{str(df.iloc[i][col_b])} </s> {str(df.iloc[i][col_a])}"
                for i in te_idx]
    tp_enc = tok(tp_diffs, padding=True, truncation=True,
                 max_length=512, return_tensors='pt')
    v_enc  = tok(v_diffs, padding=True, truncation=True,
                 max_length=512, return_tensors='pt')
    te_enc = tok(te_diffs, padding=True, truncation=True,
                 max_length=512, return_tensors='pt')
    print(f"  [{MODEL_NAME}] Train: {tp_enc['input_ids'].shape}, "
          f"Val: {v_enc['input_ids'].shape}, "
          f"Test: {te_enc['input_ids'].shape}", flush=True)

    print(f"  [{MODEL_NAME}] Fine-tuning (early-stop on val)...", flush=True)
    model, _ = load_model_and_tok()
    model = model.to(device)
    head = nn.Linear(768, 2).to(device)

    for p in model.parameters(): p.requires_grad = False
    layers = get_layers(model)
    n_unfreeze = min(FT_UNFREEZE, len(layers))
    for layer in layers[-n_unfreeze:]:
        for p in layer.parameters(): p.requires_grad = True

    opt = torch.optim.AdamW(
        list(filter(lambda p: p.requires_grad, model.parameters()))
        + list(head.parameters()), lr=FT_LR)
    loss_fn = nn.CrossEntropyLoss(weight=wt); sc = GradScaler()

    tp_ds = TensorDataset(tp_enc['input_ids'], tp_enc['attention_mask'],
                           torch.tensor(y_tp, dtype=torch.long))
    v_ds  = TensorDataset(v_enc['input_ids'], v_enc['attention_mask'],
                           torch.tensor(y_val, dtype=torch.long))
    te_ds = TensorDataset(te_enc['input_ids'], te_enc['attention_mask'],
                           torch.tensor(y_te, dtype=torch.long))
    tp_dl = DataLoader(tp_ds, batch_size=FT_BATCH, shuffle=True,
                       num_workers=0, pin_memory=True)
    v_dl  = DataLoader(v_ds, batch_size=FT_BATCH * 2, shuffle=False,
                       num_workers=0, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=FT_BATCH * 2, shuffle=False,
                       num_workers=0, pin_memory=True)

    best_v, pat = 0, 0
    best_model_state = None; best_head_state = None
    for ep in range(FT_EPOCHS):
        model.train(); head.train()
        for ids, mask, yb in tp_dl:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast():
                emb = encode(model, ids, mask)
                loss = loss_fn(head(emb), yb)
            sc.scale(loss).backward(); sc.step(opt); sc.update()

        # Early stop on **validation**
        model.eval(); head.eval()
        vpreds = _seq_eval_batch(model, head, v_dl, device)
        vauc = roc_auc_score(y_val, vpreds)
        if vauc > best_v:
            best_v = vauc; pat = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
        else:
            pat += 1
            if pat >= FT_PATIENCE: break

    # Restore best model and evaluate on TEST
    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
        head.load_state_dict({k: v.to(device) for k, v in best_head_state.items()})
    model.eval(); head.eval()
    best_preds = _seq_eval_batch(model, head, te_dl, device)

    pb = (best_preds > 0.5).astype(int)
    seq = {
        'seq_f1': f1_score(y_te, pb), 'seq_auc': roc_auc_score(y_te, best_preds),
        'seq_prec': precision_score(y_te, pb, zero_division=0),
        'seq_rec': recall_score(y_te, pb, zero_division=0),
        'seq_acc': accuracy_score(y_te, pb),
    }
    print(f"  [{MODEL_NAME}] FT done ep {ep+1} (val AUC={best_v:.3f}): "
          f"Test F1={seq['seq_f1']:.3f} AUC={seq['seq_auc']:.3f} "
          f"Prec={seq['seq_prec']:.3f} Rec={seq['seq_rec']:.3f} "
          f"({time.time()-t_seq:.0f}s)", flush=True)

    # Extract frozen embeddings for train_proper, val, test
    print(f"  [{MODEL_NAME}] Extracting embeddings...", flush=True)
    tp_seq_emb = _seq_extract_embs(model, tp_dl, device)
    v_seq_emb  = _seq_extract_embs(model, v_dl, device)
    te_seq_emb = _seq_extract_embs(model, te_dl, device)

    del model, head, opt, sc, best_model_state, best_head_state
    del tp_enc, v_enc, te_enc, tp_ds, v_ds, te_ds, tp_dl, v_dl, te_dl
    gc.collect(); torch.cuda.empty_cache()

    # ════════════════════════════════════════════
    # Multi-view MLP (seq 768-d + gnn 384-d = 1152-d)
    # ════════════════════════════════════════════
    print(f"  [Multi] Training MLP (1152-d, early-stop on val)...", flush=True)
    t_mlp = time.time()
    tp_m = torch.cat([tp_seq_emb, tp_gnn_emb], 1)
    v_m  = torch.cat([v_seq_emb,  v_gnn_emb],  1)
    te_m = torch.cat([te_seq_emb, te_gnn_emb], 1)

    mlp = SimpleMLP(tp_m.shape[1]).to(device)
    mlp_opt = torch.optim.Adam(mlp.parameters(), lr=CLS_LR)
    mlp_loss = nn.CrossEntropyLoss(weight=wt); mlp_sc = GradScaler()
    tp_ml = DataLoader(TensorDataset(tp_m, torch.tensor(y_tp, dtype=torch.long)),
                       batch_size=CLS_BATCH, shuffle=True, num_workers=0, pin_memory=True)
    v_ml  = DataLoader(TensorDataset(v_m, torch.tensor(y_val, dtype=torch.long)),
                       batch_size=CLS_BATCH * 2, shuffle=False, num_workers=0, pin_memory=True)
    te_ml = DataLoader(TensorDataset(te_m, torch.tensor(y_te, dtype=torch.long)),
                       batch_size=CLS_BATCH * 2, shuffle=False, num_workers=0, pin_memory=True)

    best_mv, mp = 0, 0; best_mlp_state = None
    for ep in range(CLS_EPOCHS):
        mlp.train()
        for xb, yb in tp_ml:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mlp_opt.zero_grad(set_to_none=True)
            with autocast():
                loss = mlp_loss(mlp(xb), yb)
            mlp_sc.scale(loss).backward()
            mlp_sc.step(mlp_opt); mlp_sc.update()

        # Early stop on **validation**
        mlp.eval(); vmps = []
        with torch.no_grad():
            for xb, _ in v_ml:
                xb = xb.to(device, non_blocking=True)
                with autocast():
                    vmps.append(torch.softmax(mlp(xb).float(), 1)[:, 1].cpu())
        vmps = torch.cat(vmps).numpy()
        mauc = roc_auc_score(y_val, vmps)
        if mauc > best_mv:
            best_mv = mauc; mp = 0
            best_mlp_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
        else:
            mp += 1
            if mp >= CLS_PATIENCE: break

    # Restore best MLP and evaluate on TEST
    if best_mlp_state is not None:
        mlp.load_state_dict({k: v.to(device) for k, v in best_mlp_state.items()})
    mlp.eval(); mps = []
    with torch.no_grad():
        for xb, _ in te_ml:
            xb = xb.to(device, non_blocking=True)
            with autocast():
                mps.append(torch.softmax(mlp(xb).float(), 1)[:, 1].cpu())
    best_mp = torch.cat(mps).numpy()
    mpb = (best_mp > 0.5).astype(int)
    multi = {
        'multi_f1': f1_score(y_te, mpb), 'multi_auc': roc_auc_score(y_te, best_mp),
        'multi_prec': precision_score(y_te, mpb, zero_division=0),
        'multi_rec': recall_score(y_te, mpb, zero_division=0),
        'multi_acc': accuracy_score(y_te, mpb),
    }
    print(f"  [Multi] Done ep {ep+1} (val AUC={best_mv:.3f}): "
          f"Test F1={multi['multi_f1']:.3f} AUC={multi['multi_auc']:.3f} "
          f"Prec={multi['multi_prec']:.3f} Rec={multi['multi_rec']:.3f} "
          f"({time.time()-t_mlp:.0f}s)", flush=True)

    del mlp, mlp_opt, mlp_sc, best_mlp_state, tp_ml, v_ml, te_ml
    del tp_m, v_m, te_m
    del tp_seq_emb, v_seq_emb, te_seq_emb
    del tp_gnn_emb, v_gnn_emb, te_gnn_emb
    gc.collect(); torch.cuda.empty_cache()

    fold_r = {
        'fold': fold + 1, 'seq_model': MODEL_NAME,
        **seq, **struct, **multi,
        'delta_multi_struct_f1': multi['multi_f1'] - struct['struct_f1'],
        'delta_multi_seq_f1': multi['multi_f1'] - seq['seq_f1'],
    }
    results.append(fold_r)
    print(f"  Fold {fold+1} time: {time.time()-t_fold:.0f}s | "
          f"Seq F1={seq['seq_f1']:.3f} | Struct F1={struct['struct_f1']:.3f} | "
          f"Multi F1={multi['multi_f1']:.3f} | "
          f"M-S={multi['multi_f1']-struct['struct_f1']:+.3f}", flush=True)

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)

# ─── SUMMARY ───
print(f"\n{'='*70}", flush=True)
print(f"SUMMARY: {MODEL_NAME} — {N_FOLDS}-fold CV (WITH val chunk) on {DATA_CSV}", flush=True)
print(f"{'='*70}", flush=True)

for r in results:
    print(f"  F{r['fold']:>2d}: Seq F1={r['seq_f1']:.3f} AUC={r['seq_auc']:.3f} | "
          f"Struct F1={r['struct_f1']:.3f} | "
          f"Multi F1={r['multi_f1']:.3f} AUC={r['multi_auc']:.3f} | "
          f"M-S={r['delta_multi_struct_f1']:+.3f}", flush=True)

keys = ['seq_f1', 'seq_auc', 'seq_prec', 'seq_rec', 'seq_acc',
        'struct_f1', 'struct_auc', 'struct_prec', 'struct_rec', 'struct_acc',
        'multi_f1', 'multi_auc', 'multi_prec', 'multi_rec', 'multi_acc',
        'delta_multi_struct_f1', 'delta_multi_seq_f1']
avg = {k: np.mean([r[k] for r in results]) for k in keys}
std = {k: np.std([r[k] for r in results]) for k in keys}

print(f"\n  AVG ± STD:", flush=True)
print(f"    Seq   F1 = {avg['seq_f1']:.3f} ± {std['seq_f1']:.3f}  "
      f"AUC = {avg['seq_auc']:.3f} ± {std['seq_auc']:.3f}  "
      f"Acc = {avg['seq_acc']:.3f} ± {std['seq_acc']:.3f}", flush=True)
print(f"    Struct F1 = {avg['struct_f1']:.3f} ± {std['struct_f1']:.3f}  "
      f"AUC = {avg['struct_auc']:.3f} ± {std['struct_auc']:.3f}  "
      f"Acc = {avg['struct_acc']:.3f} ± {std['struct_acc']:.3f}", flush=True)
print(f"    Multi F1 = {avg['multi_f1']:.3f} ± {std['multi_f1']:.3f}  "
      f"AUC = {avg['multi_auc']:.3f} ± {std['multi_auc']:.3f}  "
      f"Acc = {avg['multi_acc']:.3f} ± {std['multi_acc']:.3f}", flush=True)
print(f"    M-S F1   = {avg['delta_multi_struct_f1']:+.3f} ± {std['delta_multi_struct_f1']:.3f}", flush=True)

print(f"\nTotal time: {time.time()-t_global:.0f}s", flush=True)
print(f"Results saved to {OUT_JSON}", flush=True)
