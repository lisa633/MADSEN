import os, random, dgl, json
from BaseModel.BiGCN import DomainDiscriminator
from Data.BiGCN_Dataloader import MetaMCMCDataset, load_data
from transformers.models.bert import BertConfig, BertTokenizer
import torch, torch.nn as nn
from typing import List, Optional, Tuple
import copy
import time, datetime
import math
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
import threading

from backpack import extend, extensions
from BaseModel.BiGCN_Utils.GraphRumorDect import BiGCNRumorDetecV2
from BaseModel.modeling_bert import *
from transformers.models.bert import BertConfig, BertTokenizer

QWEN_PATH = os.environ.get("QWEN_PATH", "")
LLM_MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_NEW_TOKENS", "48"))  # shorter = faster
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0"))  # 0 = greedy (stable on torch 1.10)

_llm = None
_llm_lock = threading.Lock()


def _patch_fsdp_compat():
    """Avoid ModuleNotFoundError: torch.distributed.fsdp on old PyTorch."""
    try:
        import torch.distributed.fsdp  # noqa: F401
        return
    except Exception:
        pass

    def _is_fsdp_managed_module(module):
        return False

    try:
        import transformers.integrations.fsdp as fsdp_mod
        fsdp_mod.is_fsdp_managed_module = _is_fsdp_managed_module
    except Exception:
        pass
    try:
        import transformers.generation.utils as gen_utils
        if hasattr(gen_utils, "is_fsdp_managed_module"):
            gen_utils.is_fsdp_managed_module = _is_fsdp_managed_module
    except Exception:
        pass


class LocalQwenLLM:
    """Local HF Qwen chat model with a generate lock for multi-thread MCTS."""

    def __init__(self, model_path: str, max_new_tokens: int = 96, temperature: float = 0.0):
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if ver < (4, 37):
            raise RuntimeError(
                f"transformers=={transformers.__version__} too old; "
                f"pip install -U 'transformers>=4.37.0'"
            )
        _patch_fsdp_compat()

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[llm] loading local Qwen from {model_path} on {self.device} "
              f"(transformers={transformers.__version__}, torch={torch.__version__})")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        torch_mm = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        dtype = torch.float32 if (self.device == "cuda" and torch_mm <= (1, 10)) else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        if dtype == torch.float32 and self.device == "cuda":
            print("[llm] torch<=1.10: using float32 for numeric stability")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[llm] ready | max_new_tokens={self.max_new_tokens} temperature={self.temperature}")

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = system_prompt + "\n\n" + user_prompt + "\n\nAssistant:"

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        use_sample = self.temperature is not None and self.temperature > 1e-6
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": bool(use_sample),
            "use_cache": True,
        }
        if use_sample:
            gen_kwargs["temperature"] = max(float(self.temperature), 0.05)
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            try:
                out = self.model.generate(**enc, **gen_kwargs)
            except RuntimeError as e:
                msg = str(e).lower()
                if use_sample and ("nan" in msg or "inf" in msg or "probability" in msg):
                    gen_kwargs["do_sample"] = False
                    gen_kwargs.pop("temperature", None)
                    gen_kwargs.pop("top_p", None)
                    out = self.model.generate(**enc, **gen_kwargs)
                else:
                    raise

        gen_ids = out[0][input_len:]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            gen_ids = gen_ids[gen_ids != pad_id]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def get_llm() -> LocalQwenLLM:
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                _llm = LocalQwenLLM(
                    model_path=QWEN_PATH,
                    max_new_tokens=LLM_MAX_NEW_TOKENS,
                    temperature=LLM_TEMPERATURE,
                )
    return _llm


event_dics = {
    'charliehebdo': 0,
    'ferguson': 1,
    'germanwings-crash': 2,
    'ottawashooting': 3,
    'sydneysiege': 4
}

domain_ID = 0
temperature = 0.1
beam_K = 3
kappa = 0.8
# Parallel sample workers. Local LLM generate is serialized via _llm_lock.
# Default 1: multi-thread + CUDA (DataParallel) often looks hung / can deadlock.
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "1"))
MCTS_ITERS = int(os.environ.get("MCTS_ITERS", "20"))  # 20 is usually enough with early-stop
MCTS_THRESHOLD = float(os.environ.get("MCTS_THRESHOLD", "0.7"))
# Cap LLM calls per sample (modify/add). Remaining iters only do delete (no LLM).
MCTS_MAX_LLM_CALLS = int(os.environ.get("MCTS_MAX_LLM_CALLS", "12"))
# Stop if domain conf does not improve for this many accepted/tried iters.
MCTS_PATIENCE = int(os.environ.get("MCTS_PATIENCE", "8"))
# Action probs: modify, add, delete (default equal)
# Equal probs for modify/add/delete (same as original random.choice)
_ap = os.environ.get("MCTS_ACTION_PROBS", "0.333,0.333,0.334")
try:
    MCTS_ACTION_PROBS = [float(x) for x in _ap.split(",")]
    assert len(MCTS_ACTION_PROBS) == 3 and abs(sum(MCTS_ACTION_PROBS) - 1.0) < 1e-2
except Exception:
    MCTS_ACTION_PROBS = [1.0 / 3, 1.0 / 3, 1.0 / 3]
# If never reaches threshold, still keep best improved tree (raises accept rate a lot).
MCTS_RETURN_BEST = os.environ.get("MCTS_RETURN_BEST", "1").strip() not in ("0", "false", "False")
# Flush generated cache to disk every N accepted samples (incremental save).
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "5"))
# Resume from existing cache under event_dir (skip already accepted IDs).
RESUME = os.environ.get("RESUME", "1").strip() not in ("0", "false", "False")
GEN_NUM = int(os.environ.get("GEN_NUM", "1000"))  # target #accepted trees; keep generating until filled
SAMPLE_SEED = int(os.environ.get("SAMPLE_SEED", "42"))
VERBOSE = os.environ.get("VERBOSE", "0").strip() in ("1", "true", "True")
_target_sents_cache = None
_model_lock = threading.Lock()
_llm_call_budget = {"left": MCTS_MAX_LLM_CALLS}  # reset per sample

def _log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

def get_target_sent():
    """Sample a target-domain sentence from a prebuilt cache (avoids repeated indexing)."""
    global _target_sents_cache
    if not _target_sents_cache:
        return ""
    return random.choice(_target_sents_cache)

def build_target_sent_cache(unlabeled_target_ds, max_per_tree=8):
    """Flatten unlabeled target texts once for fast LLM prompting."""
    sents = []
    for d_ID in unlabeled_target_ds.data_ID:
        item = unlabeled_target_ds.data[d_ID]
        texts = item.get('sentence') or [" ".join(t) if isinstance(t, list) else t for t in item.get('text', [])]
        if isinstance(texts, list):
            sents.extend([t for t in texts[:max_per_tree] if isinstance(t, str) and t])
        elif isinstance(texts, str) and texts:
            sents.append(texts)
    return sents

def shallow_copy_dict(temp_dict):
    """Copy mutable list fields only — much cheaper than deepcopy for MCMC rollback."""
    return {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in temp_dict.items()
    }

def construct_graph(temp_dict, dedup=False):
    """Build TD/BU graphs. Set dedup=True only when preparing a tree for MCTS."""
    tweet_ids = temp_dict["tweet_id"]
    reply_to = temp_dict["reply_to"]
    if dedup:
        tIds_dic = {}
        dup_idxs = []
        for idx, ID in enumerate(tweet_ids):
            if ID in tIds_dic:
                dup_idxs.append(idx)
            else:
                tIds_dic[ID] = idx - len(dup_idxs)
        if dup_idxs:
            for i, idx in enumerate(dup_idxs):
                pop_i = idx - i
                temp_dict["tweet_id"].pop(pop_i)
                temp_dict["reply_to"].pop(pop_i)
                temp_dict["text"].pop(pop_i)
                temp_dict["sentence"].pop(pop_i)
                temp_dict["created_at"].pop(pop_i)
            tweet_ids = temp_dict["tweet_id"]
            reply_to = temp_dict["reply_to"]

    tIds_dic = {ID: i for i, ID in enumerate(tweet_ids)}
    data_len = len(tweet_ids)
    dst_idx = [tIds_dic[dst_ID] if dst_ID in tIds_dic else 0 for dst_ID in reply_to[:data_len]]
    src = np.arange(data_len, dtype=np.int64)
    dst = np.asarray(dst_idx, dtype=np.int64)
    g_TD = dgl.graph((dst, src), num_nodes=data_len)
    g_BU = dgl.graph((src, dst), num_nodes=data_len)
    return g_TD, g_BU

def _temp_dict_to_batch(temp_dict, device=None):
    """Build a model batch directly from temp_dict — skip MetaMCMCDataset/dataclear."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sents = list(temp_dict["sentence"])
    g_TD, g_BU = construct_graph(temp_dict)
    g_TD = dgl.add_self_loop(g_TD)
    g_BU = dgl.add_self_loop(g_BU)
    num_nodes = g_TD.num_nodes()
    A_TD = g_TD.adjacency_matrix().to_dense().to(device)
    A_BU = g_BU.adjacency_matrix().to_dense().to(device)
    # Batch2Vecs only needs (sents_batch, num_nodes, A_TD, A_BU)
    return ([sents], [num_nodes], A_TD, A_BU)

@torch.no_grad()
def eval_domain(temp_dict, model, discriminator) -> Tuple[float, float]:
    """One forward: returns (logit_score, softmax_confidence) for domain_ID."""
    with _model_lock:
        batch = _temp_dict_to_batch(temp_dict)
        vecs = model.Batch2Vecs(batch)
        logits = discriminator(vecs)
        score = logits[0, domain_ID].item()
        conf = logits.softmax(dim=1)[0, domain_ID].item()
    return score, conf

def compute_loss(temp_dict, model, discriminator):
    batch = _temp_dict_to_batch(temp_dict)
    with _model_lock:
        with torch.no_grad():
            vecs = model.Batch2Vecs(batch)
        logits = discriminator(vecs)
    topic_label = torch.tensor([domain_ID], device=logits.device)
    return F.cross_entropy(logits, topic_label)

def compute_score(temp_dict, model, discriminator):
    return eval_domain(temp_dict, model, discriminator)[0]

def compute_confidence(temp_dict, model, discriminator):
    return eval_domain(temp_dict, model, discriminator)[1]

def call_llm(system_prompt, user_prompt, fallback=""):
    if _llm_call_budget.get("left", 0) <= 0:
        return fallback
    try:
        llm = get_llm()
        with _llm_lock:
            text = llm.chat(system_prompt, user_prompt)
        _llm_call_budget["left"] = _llm_call_budget.get("left", 1) - 1
        return (text or "").strip() or fallback
    except Exception as e:
        _log("LLM call failed:", e)
        print(f"[llm] call failed: {e}")
        return fallback


def find_all_descendants(node_id,all_node_list):
    descendants = []
    for child_id in all_node_list[node_id].children:
        descendants.append(child_id)
        descendants.extend(find_all_descendants(child_id,all_node_list))
    return descendants

def find_leaf(all_node_list):
    leaf_list = []
    for node in all_node_list:
        if len(node.children) == 0:
            leaf_list.append(node)
    return leaf_list


class Node:
    def __init__(self,index,parent,children):
        self.index = index
        self.parent = parent
        self.children = children
        self.state = False
        self.visits = 0
        self.score = 0.0
        
    def get_child_node(self,all_node_list):
        child_node_list = []
        for node_id in self.children:
            if node_id<len(all_node_list):
                child_node_list.append(all_node_list[node_id])
        return child_node_list
    
    def get_parent_node(self,all_node_list):
        if len(self.parent) > 0:
            for node_id in self.parent:
                if node_id<len(all_node_list):
                    return all_node_list[node_id]
        return None

    
    def expand_modify(self,temp_dict,model,discriminator):
        prompt_sent = temp_dict["sentence"][self.index]
        target_sent = get_target_sent()
        generate_sents = call_llm(
            'You are a twitter user. You can rephrase twitter-form reply to make it like replies in the target domain',
            'here is an example in target domain: '+target_sent+' The given twitter is:'+prompt_sent+"Please rephrase the given twitter to make it a reply in the target domain in English no more than 64 words without 'Note'",
            fallback=prompt_sent,
        )
        _log("generate sents:", generate_sents)
        temp_dict["sentence"][self.index] = generate_sents
        temp_dict["text"][self.index] = generate_sents.split()
        return 1.0

    def expand_add(self,temp_dict,model,discriminator,all_node_list):
        new_id = int(str(temp_dict["tweet_id"][self.index]) + str(random.randint(0, 9)))
        prompt_sent = temp_dict["sentence"][self.index]
        target_sent = get_target_sent()
        generate_sents = call_llm(
            'You are a twitter user. You can generate twitter-form reply to make it like replies in the target domain',
            'here is an example in target domain: '+target_sent+' The given twitter is:'+prompt_sent+"Please generate a target-domain-form reply to the given twitter in English no more than 64 words without 'Note'",
            fallback="",
        )
        
        _log("generate_sent:", generate_sents)
        if len(generate_sents) > 0:
            start_date = datetime.datetime(2022,1,1)
            end_date = datetime.datetime(2022,12,31)
            random_date = start_date+random.random()*(end_date-start_date)
            time_str = random_date.strftime("%Y-%m-%d %H:%M:%S")
            d = datetime.datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            t = d.timetuple()  
            create_time = int(time.mktime(t))
            data_len = len(temp_dict["text"])
            temp_dict["text"].append(generate_sents.split())
            if len(temp_dict["tweet_id"]) > data_len:
                temp_dict["sentence"][data_len] = generate_sents
                temp_dict["tweet_id"][data_len] = new_id
                temp_dict["reply_to"][data_len] = temp_dict["tweet_id"][self.index]
                temp_dict["created_at"][data_len]= create_time
            else:
                temp_dict["sentence"].append(generate_sents)
                temp_dict["tweet_id"].append(new_id)
                temp_dict["reply_to"].append(temp_dict["tweet_id"][self.index])
                temp_dict["created_at"].append(create_time)
        else:
            _log("generate sentence is null!")

        leaf_list = find_leaf(all_node_list)
        leaf_idxs = {n.index for n in leaf_list}

        if self.index in leaf_idxs:
            accep_term_2 = (len(all_node_list)*beam_K) * 1.0 / max(len(leaf_list), 1)
        else:
            accep_term_2 = (len(all_node_list)*beam_K) * 1.0 / (len(leaf_list)+1)
        return accep_term_2

    def expand_delete(self,temp_dict,model,discriminator,all_node_list):
        delete_list = []
        if len(self.parent) > 0:
            delete_list = find_all_descendants(self.index,all_node_list)
            delete_list.append(self.index)
            delete_set = set(delete_list)
            temp_dict["sentence"] = [sentence for i,sentence in enumerate(temp_dict["sentence"]) if i not in delete_set]
            temp_dict["text"] = [text for i,text in enumerate(temp_dict["text"]) if i not in delete_set]
            temp_dict["tweet_id"] = [t_id for i,t_id in enumerate(temp_dict["tweet_id"]) if i not in delete_set]
            temp_dict["reply_to"] = [reply for i,reply in enumerate(temp_dict["reply_to"]) if i not in delete_set]
            temp_dict["created_at"] = [creat for i,creat in enumerate(temp_dict["created_at"]) if i not in delete_set]
            leaf_list = find_leaf(all_node_list)
            accep_term_2 = (len(leaf_list)*1.0)/ max((len(all_node_list)-1)*beam_K, 1e-8)
    
        else:
            _log("cannot delete root node!")
            accep_term_2 = 0
        
        return delete_list, accep_term_2
            
       

    def select(self,all_node_list):
        best_value = float('-inf')
        child_node_list = self.get_child_node(all_node_list)
        best_child = child_node_list[0]
        for child in child_node_list:
            if child.visits > 0:
                value = child.score/child.visits + 2*math.sqrt(2*math.log(self.visits)/child.visits)
            else:
                value = float('inf')
            if value > best_value:
                best_value = value
                best_child = child
        return best_child

    def backpropagate(self,all_node_list):
        self.visits += 1
        if len(self.parent) > 0:
            parent = self.get_parent_node(all_node_list)
            parent.visits += 1
            parent.score += self.score

            while len(parent.parent) != 0:
                parent = parent.get_parent_node(all_node_list)
                parent.visits += 1
                parent.score += self.score
                
class PseudoDataset(MetaMCMCDataset):
    expand_idxs:List=None # indicating which instances will be used to expand the meta validation set
    expand_logits:List=None # confidence on the expanded examples
    valid_indexs:List=None # some pseudo instances will be used to expand the meta validation set, we use a list
                            # 'valid_indexs' to mark which instances are preserved for constrcuting meta training set.
    logits:torch.Tensor=None # confidence on all unlabeled samples
    instance_weights:torch.Tensor=None

    def update_indexs(self, new_indexs:List):
        if self.expand_idxs is None:
            self.valid_indexs = new_indexs
        else:
            self.valid_indexs = [idx for idx in new_indexs if not idx in self.expand_idxs]

    def reinit_indexs(self):
        new_idxs = [*range(len(self._label))]
        return self.update_indexs(new_idxs)
                
def PseudoLabeling(model, dataset:PseudoDataset, temperature = 1.0):
    TD_graphs = [copy.deepcopy(dataset[idxs].g_TD).add_self_loop() for idxs in range(len(dataset))]
    BU_graphs = [copy.deepcopy(dataset[idxs].g_BU).add_self_loop() for idxs in range(len(dataset))]
    texts = [["".join(dataset[idxs]["text"][j]) for j in range(dataset[idxs].data_len)] for idxs in range(len(dataset))]

    num_nodes = [g.num_nodes() for g in TD_graphs]
    big_g_TD = dgl.batch(TD_graphs)
    big_g_BU = dgl.batch(BU_graphs)
    A_TD = big_g_TD.adjacency_matrix().to_dense().to(torch.device('cuda'))
    A_BU = big_g_BU.adjacency_matrix().to_dense().to(torch.device('cuda'))
    with torch.no_grad():
        logits = model.predict(
            (texts, num_nodes, A_TD, A_BU),
            temperature=temperature
        )
        confidence, label_idx = torch.max(logits, dim=1) #confidence保存最大概率，label_idx为该概率对应的类别
        print("confidence:",confidence)
        print("label_idx:",label_idx)
        class_num = 5
        eye = torch.eye(class_num, device=torch.device('cuda')) #创建一个形状为 (self.class_num, self.class_num) 的单位矩阵
        weak_label =eye[label_idx].cpu().tolist() #将最高置信度的类别转化为one-hot形式作为伪标签
        dataset.initLabel(weak_label)
        dataset.initConfidence(confidence.cpu().tolist())
        
def ComputeDomainConfidence(discriminator,model,dataset):
    batch = source_domain.collate_fn(dataset)
    with torch.no_grad():
        vecs = model.Batch2Vecs(batch)
    probs = discriminator(vecs).softmax(dim=1)
    softmax_value = probs[:,domain_ID]
    print(probs)
    print(softmax_value)
        


def mcts(root_node, all_node_list, iterations, temp_dict, model, discriminator,threshold=0.8):
    global _llm_call_budget
    _llm_call_budget = {"left": MCTS_MAX_LLM_CALLS}

    _, origin_score = eval_domain(temp_dict, model, discriminator)
    if origin_score >= threshold:
        return temp_dict

    init_score = origin_score
    best_dict = shallow_copy_dict(temp_dict)
    best_score = origin_score
    stagnant = 0

    for i in range(iterations):
        if (i + 1) % 10 == 0 or i == 0:
            print(
                f"[mcts] iter {i+1}/{iterations} conf={origin_score:.4f} "
                f"best={best_score:.4f} llm_left={_llm_call_budget.get('left', 0)} "
                f"nodes={len(temp_dict.get('sentence', []))}",
                flush=True,
            )
        _log("step:", i)
        origin_dict = shallow_copy_dict(temp_dict)
        explore = []
        node = root_node

        while len(node.children) > 0 and node.state == True:
            node = node.select(all_node_list)
            explore.append(node.index)
        _log("explore:", explore)

        # Prefer delete (no LLM) when LLM budget is exhausted
        if _llm_call_budget.get("left", 0) <= 0:
            action = 2
        else:
            action = random.choices([0, 1, 2], weights=MCTS_ACTION_PROBS, k=1)[0]

        accepted = False
        after_score = origin_score
        logit_score = 0.0

        if action == 0:
            _log("modify!")
            accept_term_2 = node.expand_modify(temp_dict, model, discriminator)
            logit_score, after_score = eval_domain(temp_dict, model, discriminator)
            _log("after_score:", after_score)
            delta_confidence = (after_score - origin_score) / temperature
            if delta_confidence > 3.0:
                delta_confidence = 3.0
            accept_term_1 = math.exp(delta_confidence)
            accept_term_3 = math.pow(math.exp(1), 1.0 / kappa)
            accept_ratio = (accept_term_1 * accept_term_2) / accept_term_3
            if random.random() < accept_ratio:
                _log("accept!")
                node.state = True
                node.score = logit_score
                node.backpropagate(all_node_list)
                accepted = True
            else:
                temp_dict = origin_dict

        elif action == 1:
            _log("add!")
            accept_term_2 = node.expand_add(temp_dict, model, discriminator, all_node_list)
            logit_score, after_score = eval_domain(temp_dict, model, discriminator)
            _log("after_score:", after_score)
            delta_confidence = (after_score - origin_score) / temperature
            if delta_confidence > 3.0:
                delta_confidence = 3.0
            accept_term_1 = math.exp(delta_confidence)
            delta_len = (len(all_node_list) + 1) * 1.0 / len(all_node_list)
            accept_term_3 = math.pow(math.exp(delta_len), 1.0 / kappa)
            accept_ratio = (accept_term_1 * accept_term_2) / accept_term_3
            if random.random() < accept_ratio:
                _log("accept!")
                parent = node.get_parent_node(all_node_list)
                if len(temp_dict["text"]) > len(all_node_list):
                    if parent != None:
                        if len(parent.children) > 1:
                            node.state = True
                    else:
                        if len(node.children) > 0:
                            node.state = True
                    node.score = logit_score
                    node.backpropagate(all_node_list)

                    new_node = Node(len(temp_dict["text"]) - 1, [node.index], [])
                    all_node_list.append(new_node)
                    all_node_list[node.index].children.append(new_node.index)
                    accepted = True
                else:
                    temp_dict = origin_dict
            else:
                temp_dict = origin_dict
       
        else:
            _log("delete!")
            delete_list, accept_term_2 = node.expand_delete(temp_dict, model, discriminator, all_node_list)
            if len(delete_list) == 0:
                stagnant += 1
                if stagnant >= MCTS_PATIENCE:
                    print(f"[mcts] early-stop patience={MCTS_PATIENCE} best={best_score:.4f}", flush=True)
                    break
                continue
            logit_score, after_score = eval_domain(temp_dict, model, discriminator)
            _log("after_score:", after_score)
            delta_confidence = (after_score - origin_score) / temperature
            if delta_confidence > 3.0:
                delta_confidence = 3.0
            accept_term_1 = math.exp(delta_confidence)
            accept_term_3 = math.pow(math.exp(1), 1.0 / kappa)
            accept_ratio = (accept_term_1 * accept_term_2) / accept_term_3
            if random.random() < accept_ratio:
                _log("accept!")
                node.state = True
                node.score = logit_score
                node.backpropagate(all_node_list)

                parent_node = node.get_parent_node(all_node_list)
                if parent_node is not None and node.index in parent_node.children:
                    all_node_list[parent_node.index].children.remove(node.index)

                delete_set = set(delete_list)
                new_node_list = [n for n in all_node_list if n.index not in delete_set]
                all_node_list = new_node_list
                change_dict = {}
                for ii, no in enumerate(all_node_list):
                    if no.index != ii:
                        change_dict[no.index] = ii
                        no.index = ii
                for nod in all_node_list:
                    nod.children = [change_dict.get(child_id, child_id) for child_id in nod.children]
                    nod.parent = [change_dict.get(parent_id, parent_id) for parent_id in nod.parent]
                if all_node_list:
                    root_node = all_node_list[0]
                    for n in all_node_list:
                        if len(n.parent) == 0:
                            root_node = n
                            break
                accepted = True
            else:
                temp_dict = origin_dict

        if accepted:
            origin_score = after_score
            if after_score > best_score:
                best_score = after_score
                best_dict = shallow_copy_dict(temp_dict)
                stagnant = 0
            else:
                stagnant += 1
            if after_score >= threshold:
                return temp_dict
        else:
            stagnant += 1

        if stagnant >= MCTS_PATIENCE:
            print(f"[mcts] early-stop patience={MCTS_PATIENCE} best={best_score:.4f}", flush=True)
            break

    # Keep if domain conf already reaches threshold (even without further improvement)
    if best_score >= threshold:
        return best_dict
    if MCTS_RETURN_BEST and best_score > init_score + 1e-4:
        return best_dict
    return None


def build_tree_nodes(temp_dict):
    g_TD, g_BU = construct_graph(temp_dict, dedup=True)
    tree = g_TD
    nodes = tree.nodes()
    s, d = tree.remove_self_loop().edges()
    nodes_list = nodes.cpu().tolist()
    source = s.cpu().tolist()
    des = d.cpu().tolist()
    child_lists = [[des[k] for k, nodes_id in enumerate(source) if nodes_id == n] for n in nodes_list]
    parent_lists = [[source[j] for j, nodes_id in enumerate(des) if nodes_id == n] for n in nodes_list]
    class_node_list = [Node(s, parent_lists[s], child_lists[s]) for s, n in enumerate(nodes_list)]
    root_node = class_node_list[0]
    for node in class_node_list:
        if len(node.parent) == 0:
            root_node = node
            break
    return root_node, class_node_list


def _lab_to_y(lab):
    if isinstance(lab, list):
        lab = lab[0] if lab else "0"
    s = str(lab).lower()
    if s in ("1", "rumours", "rumour"):
        return [0.0, 1.0]
    return [1.0, 0.0]


def rebuild_and_save_gen(gen_ds, event_dir, source_domain=None, tag=""):
    """Rebuild indexes from gen_ds.data and overwrite cache files (incremental save)."""
    if not gen_ds.data:
        return 0
    gen_ds.data_ID = list(gen_ds.data.keys())
    gen_ds.data_len = []
    gen_ds.data_y = []
    for d_ID in gen_ds.data_ID:
        item = gen_ds.data[d_ID]
        if not item.get("text"):
            sents = item.get("sentence") or []
            item["text"] = [s.split(" ") if isinstance(s, str) else list(s) for s in sents]
        if ("label" not in item or item["label"] in (None, "", [])) and source_domain is not None:
            src = source_domain.data.get(d_ID, {})
            if "label" in src:
                item["label"] = src["label"]
            elif d_ID in getattr(source_domain, "data_ID", []):
                try:
                    idx = source_domain.data_ID.index(d_ID)
                    y = source_domain.data_y[idx]
                    item["label"] = "rumours" if (isinstance(y, (list, tuple)) and len(y) > 1 and float(y[1]) >= float(y[0])) else "non-rumours"
                except Exception:
                    item["label"] = "non-rumours"
            else:
                item["label"] = "non-rumours"
        if isinstance(item.get("label"), list):
            item["label"] = item["label"][0] if item["label"] else "non-rumours"
        gen_ds.data_len.append(len(item["text"]))
        gen_ds.data_y.append(_lab_to_y(item.get("label", "non-rumours")))
    n = len(gen_ds.data_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen_ds.instance_weights = torch.ones(n, dtype=torch.float32, device=device)
    gen_ds._confidence = torch.ones(n, device=device)
    gen_ds._entrophy = torch.zeros(n, device=device)
    gen_ds.read_indexs = np.arange(n)
    parent = os.path.dirname(event_dir)
    if parent:
        os.makedirs(parent, exist_ok=True)
    gen_ds.Caches_Data(event_dir)
    print(f"[save] {tag} n={n} -> {event_dir}", flush=True)
    return n


def try_resume_gen(gen_ds, event_dir):
    """Load existing Caches_Data into gen_ds. Returns set of already-accepted IDs."""
    if not RESUME:
        gen_ds.data = {}
        gen_ds.data_ID = []
        gen_ds.data_y = []
        gen_ds.data_len = []
        return set()
    try:
        gen_ds.load_data_fast(event_dir)
        done = set(gen_ds.data.keys()) if getattr(gen_ds, "data", None) else set()
        if not done and getattr(gen_ds, "data_ID", None):
            done = set(gen_ds.data_ID)
        print(f"[resume] loaded {len(done)} existing samples from {event_dir}", flush=True)
        return done
    except Exception as e:
        print(f"[resume] no usable cache, start fresh ({e})", flush=True)
        gen_ds.data = {}
        gen_ds.data_ID = []
        gen_ds.data_y = []
        gen_ds.data_len = []
        return set()


def process_one_sample(d_ID, temp_dict, model, discriminator, iterations=50, threshold=0.7):
    """Run MCTS on one rumor tree; safe for thread pool (GPU locked in eval_domain)."""
    n_nodes = len(temp_dict.get("sentence") or [])
    print(f"[sample] start d_ID={d_ID} nodes={n_nodes} iters={iterations}", flush=True)
    t0 = time.time()
    temp_dict = shallow_copy_dict(temp_dict)
    temp_dict["text"] = [s.split(" ") if isinstance(s, str) else list(s) for s in temp_dict["sentence"]]
    root_node, class_node_list = build_tree_nodes(temp_dict)
    gen_dict = mcts(root_node, class_node_list, iterations, temp_dict, model, discriminator, threshold=threshold)
    print(f"[sample] done  d_ID={d_ID} ok={gen_dict is not None} {time.time()-t0:.1f}s", flush=True)
    return d_ID, gen_dict
            
        
        

class SentBert(nn.Module):
    def __init__(self, bertPath):
        super(SentBert, self).__init__()
        # Avoid BaseModel.modeling_bert.BertModel (star-import) vocab mismatch.
        from bert_load_utils import load_bert_model, load_bert_tokenizer
        bert, self.bert_config = load_bert_model(bertPath, num_labels=2)
        self.tokenizer = load_bert_tokenizer(bertPath)
        self.model = nn.DataParallel(
            bert.to(torch.device('cuda')),
            device_ids=[0],
        )

    def text_to_batch_transformer(self, text: List):
        """Turn a piece of text into a batch for transformer model

        :param text: The text to tokenize and encode
        :param tokenizer: The tokenizer to use
        :param: text_pair: An optional second string (for multiple sentence sequences)
        :return: A list of IDs and a mask
        """
        max_len = self.tokenizer.max_len if hasattr(self.tokenizer, 'max_len') else self.tokenizer.model_max_length
        items = [self.tokenizer.encode_plus(
            sent, text_pair=None, add_special_tokens=True, max_length=max_len,
            truncation=True, return_length=False, return_attention_mask=True,
            return_token_type_ids=True)
                 for sent in text]
        input_ids = [item['input_ids'] for item in items]
        masks = [item['attention_mask'] for item in items]
        seg_ids = [item['token_type_ids'] for item in items]
        max_length = max([len(i) for i in input_ids])

        input_ids = torch.tensor([(i + [0] * (max_length - len(i))) for i in input_ids], device=torch.device('cuda'))
        masks = torch.tensor([(m + [0] * (max_length - len(m))) for m in masks], device=torch.device('cuda'))
        seg_ids = torch.tensor([(s + [0] * (max_length - len(s))) for s in seg_ids], device=torch.device('cuda'))
        return input_ids, masks, seg_ids

    def forward(self, sents):
        input_ids, masks, seg_ids = self.text_to_batch_transformer(sents)
        encoder_dict = self.model.forward(
            input_ids=input_ids,
            attention_mask=masks,
            token_type_ids=seg_ids
        )
        return encoder_dict.pooler_output  # .unsqueeze(0)

    def save_model(self, model_file):
        torch.save(self.model.module.state_dict(), model_file)

    def load_model(self, pretrained_file):
        from bert_load_utils import load_state_dict_compatible
        load_state_dict_compatible(self.model.module, pretrained_file)
class GraphEncoder(nn.Module):
    def __init__(self, config, num_hidden_layers):
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(num_hidden_layers)])

    def set_aug_type(self, aug_type):
        for i in range(self.config.num_hidden_layers):
            self.layer[i].aug_type = aug_type

    def forward(
            self,
            hidden_states,
            root_idxs,
            attention_mask=None,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_values=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
    ):
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        all_cross_attentions = () if output_attentions and self.config.add_cross_attention else None

        assert hidden_states.dim() == 3
        lens = root_idxs + [hidden_states.data.size(1)]
        eye_mtx = torch.eye(len(root_idxs), device=hidden_states.data.device)
        trans_mtx = torch.stack([eye_mtx[jj - 1] for jj in range(1, len(root_idxs) + 1, 1) \
                                 for _ in range(lens[jj - 1], lens[jj])])

        next_decoder_cache = () if use_cache else None
        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_head_mask = head_mask[i] if head_mask is not None else None
            past_key_value = past_key_values[i] if past_key_values is not None else None

            if getattr(self.config, "gradient_checkpointing", False) and self.training:

                if use_cache:
                    logger.warning(
                        "`use_cache=True` is incompatible with `config.gradient_checkpointing=True`. Setting "
                        "`use_cache=False`..."
                    )
                    use_cache = False

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, past_key_value, output_attentions)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer_module),
                    hidden_states,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    past_key_value,
                    output_attentions,
                )

            new_hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
                if self.config.add_cross_attention:
                    all_cross_attentions = all_cross_attentions + (layer_outputs[2],)

            # hidden_states = #torch.matmul(trans_mtx, hidden_states[root_idxs]) \
            #                 + new_hidden_states
            hidden_states = torch.matmul(trans_mtx, hidden_states.squeeze(0)[root_idxs]).unsqueeze(0) \
                            + new_hidden_states

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    next_decoder_cache,
                    all_hidden_states,
                    all_self_attentions,
                    all_cross_attentions,
                ]
                if v is not None
            )
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=next_decoder_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            cross_attentions=all_cross_attentions,
        )


class TwitterTransformer(BiGCNRumorDetecV2):
    def __init__(self, sent2vec, prop_model, rdm_cls, **kwargs):
        super(TwitterTransformer, self).__init__(sent2vec, prop_model, rdm_cls)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise Exception(f"Attribute '{k}' is not a valid attribute of DaMSTF")
            self.__setattr__(k, v)
   

    def Batch2Vecs(self, batch):
        sentences = [text for s_list in batch[0] for text in s_list]
        assert len(sentences) == sum(batch[1])
        A_TD: torch.Tensor = batch[2].bool().float()
        A_BU: torch.Tensor = batch[3].bool().float()
        adj_mtx = (A_TD + A_BU).__ne__(0.0).float()
        attn_mask = (-10000 * (1.0 - adj_mtx)).unsqueeze(0).unsqueeze(0)
        inputs = self.sent2vec(sentences)
        num_nodes: List = batch[1]
        root_idxs = [sum(num_nodes[:idx]) for idx in range(len(num_nodes))]
        rst = self.prop_model(inputs.unsqueeze(0), attention_mask=attn_mask, root_idxs=root_idxs)
        hiddens = rst[0].squeeze(0)
        return hiddens[root_idxs]

    def meta_lossAndAcc(self, valid_data, temperature, label_weight):
        loss, acc = self.lossAndAcc(valid_data)
        return loss, acc

    def step(self, step_size): 
        for n, p in self.named_parameters():
            p.data = p.data - step_size * p.grad

    def lossAndAcc(self, batch, temperature=1.0, label_weight: torch.Tensor = None, reduction='mean'):

        preds = self.predict(batch, temperature=temperature)
        # 检查是否有可用的GPU
        epsilon = torch.ones_like(preds) * 1e-8
        preds = (preds - epsilon).abs()  # to avoid the prediction [1.0, 0.0], which leads to the 'nan' value in log operation
        labels = batch[-2].to(preds.device)
        loss, acc = self.loss_func(preds, labels, label_weight=label_weight, reduction=reduction)
        return loss, acc
    

    def get_CrossEntropyLoss(self,batch):
        seq_outs = self.Batch2Vecs(batch)
        logits = self.rdm_cls(seq_outs)
        labels = batch[-2].to(logits.device)
        loss_fn = extend(torch.nn.CrossEntropyLoss(reduction="mean"))
        loss=loss_fn(logits,labels)
        return loss
    
    def get_MetaLearningCrossEntropyLoss(self,batch,weights):
        seq_outs = self.Batch2Vecs(batch)
        logits = self.rdm_cls(seq_outs)
        labels = batch[-2].to(logits.device)
        loss_fn = extend(torch.nn.CrossEntropyLoss(reduction="mean"))
        loss=loss_fn(logits,labels)
        return loss
    
    def loss_func(self, preds: torch.Tensor, labels: torch.Tensor, label_weight=None, reduction='none'):
        # print("preds.shape",preds.shape)
        # print("labels.shape", labels.shape)
        if labels.dim() == 3:
            loss, acc = self.expandCrossEntropy(preds, labels, label_weight, reduction)
        elif labels.dim() == 2:
            # labels = labels.unsqueeze(dim=1)
            loss, acc = self.expandCrossEntropy(preds, labels, label_weight, reduction)
        elif labels.dim() == 1:
            loss = F.nll_loss(preds.log(), labels, weight=label_weight, reduction=reduction)
            acc_t = ((preds.argmax(dim=1) - labels).__eq__(0).float().sum()) / len(labels)
            acc = acc_t.data.item()
        else:
            raise Exception("weird label tensor!")
        return loss, acc


def obtain_Transformer(bertPath, device=None):
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
    lvec = SentBert(bertPath)
    prop = GraphEncoder(lvec.bert_config, 2).to(device)
    cls = extend(nn.Linear(768, 2)).to(device)
    BiGCN_model = TwitterTransformer(lvec, prop, cls)
    return BiGCN_model


def _progress(msg):
    print(msg, flush=True)


if __name__ == '__main__':
    # Avoid libgomp/OMP warnings when some launcher sets OMP_NUM_THREADS=0
    if os.environ.get("OMP_NUM_THREADS", "").strip() in ("", "0"):
        os.environ["OMP_NUM_THREADS"] = "1"

    data_dir1 = r"../../autodl-tmp/data/pheme-rnr-dataset/"
#     data_dir1 = r"../../autodl-tmp/data/test/"

    os.environ['CUDA_VISIBLE_DEVICES'] = "0"

    events_list = ['charliehebdo', 'ferguson', 'germanwings-crash', 'ottawashooting','sydneysiege']
    # for domain_ID in range(5):

    fewShotCnt = 0
    source_events = [os.path.join(data_dir1, dname)
                     for idx, dname in enumerate(events_list) if idx != domain_ID]
    # source_events = [os.path.join(data_dir1, dname)
    #                  for idx, dname in enumerate(events_list)]
    target_events = [os.path.join(data_dir1, events_list[domain_ID])]
    test_event_name = events_list[domain_ID]
    _progress(f"pheme MCTS: domain_ID={domain_ID}, target={test_event_name}")
    _progress(f"  source: {[os.path.basename(p) for p in source_events]}")
    _progress(f"  target: {[os.path.basename(p) for p in target_events]}")

    source_domain, labeled_target, val_set, test_set, unlabeled_target = load_data(
        source_events, target_events, fewShotCnt, unlabeled_ratio=0.3
    )
    bertPath = r"../../autodl-tmp/bert_en"
    bert_config = BertConfig.from_pretrained(bertPath, num_labels=2)
    model_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    _progress("[1/5] loading BERT / BiGCN (can take 1–3 min)...")
    model = obtain_Transformer(bertPath)
    _progress(f"[2/5] building source graphs initGraph ({len(source_domain)} trees, can take a few min)...")
    source_domain.initGraph()

    model_pkl = f"../../autodl-tmp/pkl/GpDANN/{test_event_name}/BiGCN_{test_event_name}.pkl"
    disc_pkl = f"../../autodl-tmp/pkl/GpDANN/DomainDiscriminator_{test_event_name}.pkl"
    _progress(f"[3/5] loading checkpoints:\n  model={model_pkl}\n  disc={disc_pkl}")
    if os.path.exists(model_pkl):
        model.load_model(model_pkl)
    else:
        _progress(f"warning: no model at {model_pkl}")

    discriminator = DomainDiscriminator(
        hidden_size=bert_config.hidden_size,
        model_device=model_device,
        learningRate=2e-5,
        domain_num=5,
    )
    if os.path.exists(disc_pkl):
        discriminator.load_state_dict(torch.load(disc_pkl))
    else:
        _progress(f"warning: no discriminator at {disc_pkl}")

    model.eval()
    discriminator.eval()

    _progress("[4/5] loading local Qwen (largest step; watch GPU with nvidia-smi)...")
    get_llm()

    _target_sents_cache = build_target_sent_cache(unlabeled_target)
    _progress(f"[5/5] cached {len(_target_sents_cache)} target-domain sentences")

    gen_target = MetaMCMCDataset()
    gen_target.data = {}

    cache_root = os.path.join(data_dir1, "mcmc_gen", "0")
    event_dir = os.path.join(cache_root, test_event_name)
    os.makedirs(cache_root, exist_ok=True)
    _progress(f"incremental save every {SAVE_EVERY} accepted -> {event_dir}")

    done_ids = try_resume_gen(gen_target, event_dir)
    # Shuffle all source trees; keep generating until GEN_NUM accepted
    all_candidates = list(source_domain.data_ID)
    rng = random.Random(SAMPLE_SEED)
    rng.shuffle(all_candidates)
    sample_ids = [d for d in all_candidates if d not in done_ids]
    remain_need = max(0, GEN_NUM - len(done_ids))
    _progress(
        f"[resume] RESUME={int(RESUME)} done={len(done_ids)} "
        f"need={remain_need}/{GEN_NUM} candidates_left={len(sample_ids)}"
    )
    if remain_need <= 0:
        _progress(f"already have {len(done_ids)} >= {GEN_NUM}; exit")
        raise SystemExit(0)
    if not sample_ids:
        _progress("nothing left to generate; exit")
        raise SystemExit(0)

    _progress(
        f"generating until {GEN_NUM} accepted | NUM_WORKERS={NUM_WORKERS} "
        f"MCTS_ITERS={MCTS_ITERS} THRESHOLD={MCTS_THRESHOLD} MAX_LLM={MCTS_MAX_LLM_CALLS} PATIENCE={MCTS_PATIENCE}"
    )
    _progress("note: each sample may call local Qwen up to ~MCTS_ITERS times; first sample can take several minutes")
    t0 = time.time()

    def _job(d_ID):
        return process_one_sample(
            d_ID,
            source_domain.data[d_ID],
            model,
            discriminator,
            iterations=MCTS_ITERS,
            threshold=MCTS_THRESHOLD,
        )

    save_lock = threading.Lock()
    state = {"ok": len(done_ids), "pending": 0, "new": 0, "tried": 0}
    stop_flag = {"stop": False}

    def _ingest(d_ID, gen_dict):
        with save_lock:
            state["tried"] += 1
            if stop_flag["stop"] or state["ok"] >= GEN_NUM:
                return False
            if gen_dict is None:
                return state["ok"] < GEN_NUM
            gen_target.data[d_ID] = gen_dict
            state["ok"] += 1
            state["new"] += 1
            state["pending"] += 1
            if state["pending"] >= SAVE_EVERY:
                rebuild_and_save_gen(
                    gen_target, event_dir, source_domain=source_domain, tag=f"batch ok={state['ok']}",
                )
                state["pending"] = 0
            if state["ok"] >= GEN_NUM:
                stop_flag["stop"] = True
                _progress(f"[target] reached {GEN_NUM} accepted samples")
                return False
            return True

    if NUM_WORKERS <= 1:
        for d_ID in sample_ids:
            if stop_flag["stop"] or state["ok"] >= GEN_NUM:
                break
            d_ID, gen_dict = _job(d_ID)
            _ingest(d_ID, gen_dict)
            _progress(
                f"progress tried={state['tried']} accepted={state['ok']}/{GEN_NUM} "
                f"elapsed={time.time()-t0:.1f}s"
            )
    else:
        it = iter(sample_ids)
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            futures = {}

            def _submit_one():
                if stop_flag["stop"] or state["ok"] >= GEN_NUM:
                    return False
                try:
                    d_ID = next(it)
                except StopIteration:
                    return False
                futures[pool.submit(_job, d_ID)] = d_ID
                return True

            for _ in range(NUM_WORKERS):
                if not _submit_one():
                    break

            while futures:
                done_set, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    futures.pop(fut, None)
                    d_ID, gen_dict = fut.result()
                    cont = _ingest(d_ID, gen_dict)
                    _progress(
                        f"progress tried={state['tried']} accepted={state['ok']}/{GEN_NUM} "
                        f"elapsed={time.time()-t0:.1f}s"
                    )
                    if cont:
                        _submit_one()
                if stop_flag["stop"] or state["ok"] >= GEN_NUM:
                    for fut in list(futures):
                        fut.cancel()
                    break

    _progress(
        f"done: total_accepted={state['ok']} new={state['new']} tried={state['tried']} "
        f"in {time.time()-t0:.1f}s"
    )

    if state["ok"] == 0:
        _progress("warning: 0 samples accepted; skip Caches_Data")
    elif state["new"] > 0 or state["pending"] > 0:
        rebuild_and_save_gen(gen_target, event_dir, source_domain=source_domain, tag="final")
    else:
        _progress("no new samples; cache unchanged")


    
#     event_dir1 = os.path.join(data_dir1,"qwen_gen_from_source_all","0",test_event_name)
#     print(event_dir1)
#     all_gen_target.Caches_Data(event_dir1)
    
    # PseudoLabeling(model, gen_target)
    
    # ComputeDomainConfidence(discriminator,model,gen_target)
        

    
    

    




