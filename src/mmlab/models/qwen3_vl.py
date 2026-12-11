
import torch

from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
)


class Qwen3VLRunner:

    def __init__(
        self,
        model_name="Qwen/Qwen3-VL-2B-Instruct",
        device="cuda",
    ):
        self.model_name = model_name
        self.device = torch.device(device)

        self.config = AutoConfig.from_pretrained(
            model_name
        )

        self.processor = AutoProcessor.from_pretrained(
            model_name
        )

        # Do not load model weights during initialization
        self.model = None

    def load_model(self):

        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available")

        if self.model is not None:
            return

        dtype = (
            torch.bfloat16
            if self.device.type == "cuda"
            else torch.float32
        )

        self.model = (
            Qwen3VLForConditionalGeneration
            .from_pretrained(
                self.model_name,
                dtype=dtype,
            )
            .to(self.device)
        )

        self.model.eval()

    def prepare_inputs(self, messages):

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        return inputs

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens=8):

        if self.model is None:
            raise RuntimeError(
                "Call load_model() before generation"
            )

        inputs = inputs.to(self.device)

        input_length = inputs["input_ids"].shape[1]

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            return_dict_in_generate=False,
        )

        new_ids = generated_ids[:, input_length:]

        output_text = self.processor.batch_decode(
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return output_text[0].strip()

    def predict(self, messages, max_new_tokens=8):

        inputs = self.prepare_inputs(messages)

        return self.generate(
            inputs,
            max_new_tokens=max_new_tokens,
        )
