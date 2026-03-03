import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict


TARGET_MODULES = {
    'llama': ["q_proj", "v_proj"],
    'llava': ["q_proj", "v_proj"],
    'mistral': ["q_proj", "v_proj"],
    'opt': ["q_proj", "v_proj"],
    # 'gpt2': ["q_proj", "v_proj"],
    'gpt2': ["c_attn","c_proj"],
    't5-lm': ["q", "v"]
}


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def peft_model(plm, plm_type, rank, print_trainable=False, task_type=TaskType.FEATURE_EXTRACTION):
    for param in plm.parameters():
        param.requires_grad = False # 将所有原始参数都设为不计算梯度，保证只有 LoRA 插件部分参数会更新。
        if param.ndim == 1:
            param.data = param.data.to(torch.float32)

    plm.gradient_checkpointing_enable() # 在前向过程中丢弃部分中间激活，只在反向时重新计算，节省显存。
    plm.enable_input_require_grads() # 允许对输入 embedding 计算梯度，这对某些 LoRA 实现或额外优化（如 prompt tuning）很有用。

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x):
            return super().forward(x).to(torch.float32)

    config = LoraConfig(
        r=rank, # LoRA 的低秩矩阵维度，控制适配器容量。
        lora_alpha=32, # 缩放因子，用于调整 LoRA 更新幅度。
        target_modules=TARGET_MODULES[plm_type], # Transformer 注意力机制里的“Query 投影”线性层 和 “Value 投影”线性层。 只对这两个线性变换层插入可训练的低秩适配器，专门微调查询和取值这两部分的映射，而保持其它部分（包括 Key 投影和前馈网络）冻结不动。
        lora_dropout=0.05, # 在 LoRA 分支上使用的小概率 Dropout，增强泛化。
        bias="none", # 不对偏置做额外微调。
        task_type=task_type # 任务类型，默认为特征提取（FEATURE_EXTRACTION），也可设为序列分类、Seq2Seq 等。
    )

    model = get_peft_model(plm, config)
    model.from_pretrained
    if print_trainable:
        print_trainable_parameters(model)
    return model
