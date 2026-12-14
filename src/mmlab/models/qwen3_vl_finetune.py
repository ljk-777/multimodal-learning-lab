import torch

from transformers import (
    AutoConfig,
    Qwen3VLForConditionalGeneration,
)

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"

TARGET_PROJECTIONS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
}

def build_4bit_config():

    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=[
            "visual",
            "lm_head",
        ],
    )

def find_lora_targets(model):

    targets = []

    for name, module in model.named_modules():

        parts = name.split(".")

        if (
            "language_model" in parts
            and parts[-1] in TARGET_PROJECTIONS
            and hasattr(module, "in_features")
            and hasattr(module, "out_features")
        ):
            targets.append(name)

    expected = (
        model.config.text_config.num_hidden_layers
        * len(TARGET_PROJECTIONS)
    )

    if len(targets) != expected:
        raise RuntimeError(
            f"Expected {expected} LoRA targets, "
            f"but found {len(targets)}"
        )

    return targets

def load_trainable_model(
        model_name=MODEL_NAME,
        mode="lora",
        rank=8,
        alpha=16,
        dropout=0.05,
        gradient_checkpointing=True,
):
    # Import training dependencies only when needed
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    if mode not in ["lora","qlora"]:
        raise ValueError("Unsupported training mode")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    # 1. Load pretrained base model
    if mode == "qlora":

        from transformers import BitsAndBytesConfig

        quantization_config = build_4bit_config()

        model = (
            Qwen3VLForConditionalGeneration
            .from_pretrained(
                model_name,
                dtype=torch.bfloat16,
                quantization_config=quantization_config,
                device_map={"":0},
            )
        )

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,
        )

    else:

        model = (
            Qwen3VLForConditionalGeneration
            .from_pretrained(
                model_name,
                dtype = torch.bfloat16,
            )
            .to("cuda")
        )

    # 2. Freeze pretrained parameters
    model.requires_grad_(False)

    targets = find_lora_targets(model)

    print("Training mode:", mode)
    print("LoRA target modules:", len(targets))

    # 3. Configure LoRA
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. Inject trainable adapters
    model = get_peft_model(
        model,
        lora_config,
    )

    # 5. Training memory optimization
    model.config.use_cache = False
    model.config.text_config.use_cache = False

    if gradient_checkpointing:

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
            }
        )

    # 6. Verify trainable parameters
    trainable_names = [
        name
        for name ,param in model.named_parameters()
        if param.requires_grad
    ]   

    if not trainable_names:
        raise RuntimeError(
            "No trainable parameters found"
        )

    for name in trainable_names:

        if "lora_" not in name:
            raise RuntimeError(
                f"Unexpected trainable parameter: {name}"
            )
        
        if "language_model" not in name:
            raise RuntimeError(
                f"Unexpected LoRA location: {name}"
            )

    model.print_trainable_parameters()

    model.train()

    return model
